# -*- coding: utf-8 -*-
"""统一训练入口。

    # 哈特曼：仿真数据
    python train.py --task hartmann --data sim --n_train 1000 --epochs 20

    # 哈特曼：实测数据
    python train.py --task hartmann --data real --data_dir ../dataset/hartmann

    # Zernike（输出为 Zernike 系数）
    python train.py --task zernike --data_dir ../dataset/zernike

    # Shack-Hartmann 子孔径阵列去噪与补全（在线仿真）
    python train.py --task shack --data sim --n_train 2000 --epochs 50

    # Shack 补全（先用 datasets.shack 落盘仿真缓存，再训练）
    python -m datasets.shack --cache_dir data/shack_train --n 20000 --seed 0
    python train.py --task shack --data cache --data_dir data/shack_train --epochs 50

    # Shack 补全（成对实测数据微调：--data_dir 原始帧，--target_dir 干净参考帧）
    python train.py --task shack --data real --data_dir real/raw --target_dir real/clean \
        --init_weights weights/shack_best.pth --lr 2e-4 --epochs 20

输出：weights/<model>_best.pth（模型名不含任务前缀时为
      weights/<task>_<model>_best.pth）、logs/<task>_history.csv、
      results/<task>_curves.png、results/<task>_test.txt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from datasets import build_dataloaders
from metrics import (ShackGeometry, ZernikeSlopeBasis, mode_breakdown,
                     shack_batch_stats, sign_error_ratio, slope_metrics,
                     summarize_shack_stats, wavefront_rms)
from models import (HartmannFFNet, ShackRestoreLoss, SlopeLoss, ZernikeNet,
                    ZernikeUNet, build_model)

torch.backends.cudnn.benchmark = True

LOSSES = {
    "mse": lambda: nn.MSELoss(),
    "slope": lambda: SlopeLoss(num_subap=148, cos_w=0.05),
    "shack": "shack_factory",       # 在 build_task 中按实际网格几何构造
}


def parse_args():
    p = argparse.ArgumentParser(description="统一训练入口")
    p.add_argument("--task", choices=["hartmann", "zernike", "shack"], default="hartmann")
    p.add_argument("--data", choices=["real", "sim", "cache"], default="sim",
                   help="sim 在线仿真 / real 实测 / cache 落盘仿真（仅 shack）")
    p.add_argument("--data_dir", type=str, default=None, help="实测或落盘缓存数据目录")
    p.add_argument("--target_dir", type=str, default=None,
                   help="shack 成对实测微调时的干净参考图目录（文件名主干与 data_dir 配对）")
    p.add_argument("--val_dir", type=str, default=None,
                   help="cache / 成对实测时单独指定验证集目录（默认从训练目录随机不重叠切分）")
    p.add_argument("--test_dir", type=str, default=None, help="单独指定测试集目录")
    p.add_argument("--val_target_dir", type=str, default=None)
    p.add_argument("--test_target_dir", type=str, default=None)

    p.add_argument("--model", type=str, default=None,
                   help="模型名；默认 hartmann→hartmann, zernike→zernike_unet, shack→shack")
    p.add_argument("--loss", type=str, default=None, choices=sorted(LOSSES))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base_ch", type=int, default=None,
                   help="卷积基础通道：hartmann 默认 24，shack 默认 32")
    p.add_argument("--base_channels", type=int, default=64, help="ZernikeUNet 基础通道")
    p.add_argument("--resnet_weight", type=str, default="./weights/resnet34-333f7ec4.pth")
    p.add_argument("--init_weights", type=str, default=None,
                   help="训练前加载的初始权重（用于微调，不传则从随机初始化训练）")
    p.add_argument("--select_metric", type=str, default=None,
                   help="选最优权重所用的验证指标名（默认 shack 用 cent_rmse，其余用 loss）")

    # Shack 网络与几何参数
    p.add_argument("--num_subap", type=int, default=148, help="有效子孔径数")
    p.add_argument("--cell_px", type=int, default=16, help="每个子孔径格子的像素边长（须为 8 的倍数）")
    p.add_argument("--outer_radius", type=float, default=0.90, help="最外圈子孔径中心归一化半径")
    p.add_argument("--dim", type=int, default=128, help="ShackRestoreNet token 维度")
    p.add_argument("--depth", type=int, default=6, help="ShackRestoreNet Transformer 层数")
    p.add_argument("--heads", type=int, default=4, help="ShackRestoreNet 注意力头数")
    p.add_argument("--no_cell_mask", action="store_true", help="关闭 shack 输出/输入固定格掩膜")

    # Shack 损失权重
    p.add_argument("--w_pixel", type=float, default=1.0, help="像素 Charbonnier 权重")
    p.add_argument("--w_half", type=float, default=0.5, help="半分辨率像素项相对权重")
    p.add_argument("--w_flux", type=float, default=0.5, help="子孔径光通量相对 L1 权重")
    p.add_argument("--w_centroid", type=float, default=0.2, help="可微子孔径质心损失权重（px）")
    p.add_argument("--missing_boost", type=float, default=1.0,
                   help="缺失子孔径额外损失权重倍数（默认 1.0 即缺失格权重为普通格 2 倍）")

    # 仿真数据参数（hartmann 直接参数；shack 用 --sim_set 覆盖 ShackSimConfig 任意字段）
    p.add_argument("--n_train", type=int, default=1000)
    p.add_argument("--n_val", type=int, default=120)
    p.add_argument("--n_test", type=int, default=120)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖 shack ShackSimConfig 字段，如 --sim_set d_over_r0='[0.8,1.6]'（可重复）")
    p.add_argument("--img_scale", type=str, default=None,
                   help="实测图像读数缩放系数：数值或 auto（shack 默认 auto 按位深取 255/65535；"
                        "hartmann 默认 255）；0 表示不缩放。必须与部署端预处理一致")
    p.add_argument("--no_center", action="store_true",
                   help="关闭 hartmann 实测数据的光斑质心归中预处理（shack 从不做整幅归中）")
    p.add_argument("--center_thr", type=float, default=0.05, help="hartmann 归中阈值比例")
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--noise", type=float, default=0.002)
    p.add_argument("--defocus", type=float, default=4.0)
    p.add_argument("--wavefront", type=float, default=0.4)
    p.add_argument("--no_shift", action="store_true")

    # Zernike 任务参数
    p.add_argument("--num_modes", type=int, default=35)
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--no_log", action="store_true", help="关闭 log1p 预处理")

    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true", help="冒烟测试（小数据、2 个 epoch）")
    return p.parse_args()


def _parse_img_scale(val, default):
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("auto", "none"):
        return "auto"
    f = float(val)
    return f


def _parse_sim_overrides(pairs):
    from dataclasses import fields
    from datasets.shack_sim import ShackSimConfig
    names = {f.name for f in fields(ShackSimConfig)}
    defaults = ShackSimConfig()
    out = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--sim_set 需要 key=value 格式，收到: {item}")
        k, v = item.split("=", 1)
        if k not in names:
            raise ValueError(f"未知 ShackSimConfig 参数 '{k}'，可选: {sorted(names)}")
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        if isinstance(getattr(defaults, k), tuple) and isinstance(val, list):
            val = tuple(val)
        out[k] = val
    return out


def _explicit_cli(flag):
    return flag in sys.argv or any(a.startswith(flag + "=") for a in sys.argv[1:])


def build_task(args):
    """构建模型、损失、DataLoader。"""
    prefixes = tuple(x for x in args.prefixes.split(",") if x)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = {}

    # 微调初始权重：提前读取 checkpoint 的 model_config，用于默认继承网络结构参数
    init_sd, init_mcfg = None, {}
    if args.init_weights:
        if not os.path.exists(args.init_weights):
            raise FileNotFoundError(f"--init_weights 不存在: {args.init_weights}")
        init_ck = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        init_sd = init_ck["state_dict"] if isinstance(init_ck, dict) and "state_dict" in init_ck else init_ck
        if isinstance(init_ck, dict) and isinstance(init_ck.get("model_config"), dict):
            init_mcfg = init_ck["model_config"]

    def _struct_param(key, cli_val, default, flag):
        if _explicit_cli(flag):
            return cli_val
        return init_mcfg.get(key, default)

    if args.task == "shack":
        if args.data not in ("sim", "cache", "real"):
            raise ValueError("shack 任务 --data 可选 sim / cache / real")
        if args.data == "cache" and not args.data_dir:
            raise ValueError("--data cache 需要提供 --data_dir（落盘缓存目录）")
        if args.data == "real" and not args.target_dir:
            raise ValueError(
                "shack 为有监督去噪补全任务，--data real 训练需要成对干净参考图目录 "
                "--target_dir（若只有无标签真实图，请用 test.py --task shack --data real 推理，"
                "或用 python -m datasets.shack --calibrate_dir 做噪声标定后仿真训练）")
        model_name = args.model or "shack"
        loss_name = args.loss or "shack"
        img_scale = _parse_img_scale(args.img_scale, "auto")
        sim_config = _parse_sim_overrides(args.sim_set)
        if args.data in ("cache", "real"):
            # 磁盘数据的样本数由目录/缓存文件数决定：未显式给 --n_train/--n_val/--n_test 时按比例自动切分
            n_tr = args.n_train if _explicit_cli("--n_train") else None
            n_va = args.n_val if _explicit_cli("--n_val") else None
            n_te = args.n_test if _explicit_cli("--n_test") else None
        else:
            n_tr, n_va, n_te = args.n_train, args.n_val, args.n_test
        kw = dict(image_size=args.image_size, cell_px=args.cell_px,
                  num_subap=args.num_subap, outer_radius=args.outer_radius,
                  n_train=n_tr, n_val=n_va, n_test=n_te,
                  img_scale=img_scale)
        if sim_config:
            kw["sim_config"] = sim_config
        for opt_k, opt_v in (("target_dir", args.target_dir), ("val_dir", args.val_dir),
                             ("test_dir", args.test_dir),
                             ("val_target_dir", args.val_target_dir),
                             ("test_target_dir", args.test_target_dir)):
            if opt_v is not None:
                kw[opt_k] = opt_v
        loaders = build_dataloaders(
            "shack", data=args.data, data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed, **kw)
        meta = loaders[3]
        loaders = loaders[:3]
        base_ch = (args.base_ch if _explicit_cli("--base_ch") and args.base_ch is not None
                   else int(init_mcfg.get("base_ch", 32)))
        model_config = dict(
            num_subap=meta["num_subap"], cell_px=meta["cell_px"],
            image_size=meta["image_size"],
            outer_radius=float(meta.get("outer_radius", args.outer_radius)),
            in_channels=1, base_ch=base_ch,
            dim=int(_struct_param("dim", args.dim, 128, "--dim")),
            depth=int(_struct_param("depth", args.depth, 6, "--depth")),
            heads=int(_struct_param("heads", args.heads, 4, "--heads")),
            use_cell_mask=bool(_struct_param("use_cell_mask", not args.no_cell_mask,
                                             True, "--no_cell_mask")))
        net = build_model(model_name, **model_config)
        if args.data == "real" and meta.get("unlabeled"):
            raise ValueError("未提供 --target_dir，真实无标签数据不能用于有监督训练")
        geom = ShackGeometry(num_subap=meta["num_subap"], cell_px=meta["cell_px"],
                             image_size=meta["image_size"],
                             outer_radius=meta.get("outer_radius", 0.90),
                             slope_per_px=meta.get("slope_per_px"),
                             spot_fwhm_px=meta.get("spot_fwhm_px", 3.0))
        criterion = ShackRestoreLoss(
            num_subap=meta["num_subap"], cell_px=meta["cell_px"],
            image_size=meta["image_size"], outer_radius=meta.get("outer_radius", 0.90),
            w_pixel=args.w_pixel, w_half=args.w_half, w_flux=args.w_flux,
            w_centroid=args.w_centroid, missing_boost=args.missing_boost)
        criterion.shack_geom = geom

    elif args.task == "hartmann":
        if args.data == "cache":
            raise ValueError("hartmann 任务不支持 data='cache'，可选 sim / real")
        model_name = args.model or "hartmann"
        loss_name = args.loss or "slope"
        base_ch = (args.base_ch if args.base_ch is not None
                   else int(init_mcfg.get("base_ch", 24)))
        model_config = dict(num_subap=args.num_subap, base_ch=base_ch, in_channels=len(prefixes))
        net = build_model(model_name, **model_config)
        img_scale = _parse_img_scale(args.img_scale, 255.0)
        kw = dict(extent=args.extent, noise_std=args.noise, defocus=args.defocus,
                  wavefront_rms_waves=args.wavefront, shift=not args.no_shift,
                  img_scale=img_scale, center=not args.no_center,
                  center_thr=args.center_thr, num_subap=args.num_subap)
        loaders = build_dataloaders(
            "hartmann", data=args.data, data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed, prefixes=prefixes, image_size=args.image_size,
            n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, **kw)
        meta = loaders[3]
        loaders = loaders[:3]
        if loss_name == "slope":
            criterion = SlopeLoss(num_subap=args.num_subap, cos_w=0.05)
        elif loss_name == "mse":
            criterion = nn.MSELoss()
        else:
            criterion = nn.MSELoss()

    else:
        if args.data == "cache":
            raise ValueError("zernike 任务不支持 data='cache'")
        model_name = args.model or "zernike_unet"
        loss_name = args.loss or "mse"
        if model_name == "zernike_resnet":
            model_config = dict(num_outputs=args.num_modes, in_channels=len(prefixes))
            net = ZernikeNet(**model_config, weight_path=args.resnet_weight)
        else:
            model_config = dict(num_outputs=args.num_modes, in_channels=len(prefixes),
                                base_channels=args.base_channels)
            net = build_model(model_name, **model_config)
        loaders = build_dataloaders(
            "zernike", data_dir=args.data_dir, batch_size=args.batch_size,
            num_workers=args.num_workers, num_modes=args.num_modes,
            prefixes=prefixes, use_log_preprocess=not args.no_log)
        meta = loaders[3]
        loaders = loaders[:3]
        criterion = LOSSES[loss_name]() if loss_name in LOSSES and loss_name != "shack" else nn.MSELoss()

    # 记录模型结构参数与任务名，供 test.py / build_engine.py 无参数自动复原
    net._model_config_public = dict(model_config)
    net._model_name = model_name
    if init_sd is not None:
        try:
            net.load_state_dict(init_sd, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                f"--init_weights 与当前网络结构不完全匹配（若只想加载部分权重或跨几何微调，"
                f"请检查 --base_ch/--dim/--depth/--heads/--num_subap 设置）: {args.init_weights}\n{e}"
            ) from e
        print(f">>> 已加载微调初始权重: {args.init_weights}（model_config={init_mcfg or '从当前配置构建'}）")
    return net.to(device), criterion.to(device), loaders, meta, model_name, loss_name, device


def _unpack_batch(batch, device):
    """兼容 tuple（hartmann/zernike）与 dict（shack）两种 batch 格式。"""
    if isinstance(batch, dict):
        imgs = batch["input"].to(device, non_blocking=True)
        targets = batch.get("target")
        if targets is not None and torch.is_tensor(targets):
            targets = targets.to(device, non_blocking=True)
        else:
            targets = None
        extra = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items() if k not in ("input", "target")}
        return imgs, targets, extra
    imgs, targets = batch
    return imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True), {}


def evaluate(net, loader, criterion, device, task, basis=None, coefs=None):
    """验证 / 测试：返回 (指标 dict, 预测 numpy, 真值 numpy)。"""
    net.eval()
    tot, nb = 0.0, 0
    comp_tot = {}
    preds, trues = [], []
    shack_batches = []
    is_shack = isinstance(criterion, ShackRestoreLoss) or task == "shack"
    geom = getattr(criterion, "shack_geom", None)
    if task == "shack" and geom is None:
        geom = ShackGeometry()

    with torch.no_grad():
        for batch in loader:
            imgs, targets, extra = _unpack_batch(batch, device)
            if targets is None:
                raise ValueError("验证/测试 DataLoader 没有 target（真实无标签推理请用 test.py）")
            out = net(imgs)
            if isinstance(criterion, ShackRestoreLoss):
                loss = criterion(out, targets, missing=extra.get("missing"))
                for k, v in criterion.last_components.items():
                    comp_tot[k] = comp_tot.get(k, 0.0) + v * imgs.size(0)
            else:
                loss = criterion(out, targets)
            bs = imgs.size(0)
            tot += float(loss.item()) * bs
            nb += bs
            preds.append(out.cpu().numpy())
            trues.append(targets.cpu().numpy())
            if task == "shack":
                shack_batches.append((
                    out.cpu().numpy(), targets.cpu().numpy(),
                    extra.get("missing").cpu().numpy() if torch.is_tensor(extra.get("missing")) else extra.get("missing"),
                    extra.get("cog_input").cpu().numpy() if torch.is_tensor(extra.get("cog_input")) else extra.get("cog_input"),
                    extra.get("slope").cpu().numpy() if torch.is_tensor(extra.get("slope")) else extra.get("slope"),
                ))

    res = dict(loss=tot / max(nb, 1))
    if comp_tot:
        for k, v in comp_tot.items():
            res[f"loss_{k}"] = v / max(nb, 1)
    if task == "hartmann":
        P = np.concatenate(preds, 0)
        T = np.concatenate(trues, 0)
        rel, cos = slope_metrics(P, T)
        res.update(rel=rel, cos=cos)
        if basis is not None and coefs is not None and len(coefs) == len(P):
            total, per = wavefront_rms(P, coefs, basis)
            bd = mode_breakdown(per, basis.mode_n)
            res.update(wave=total, **{f"wave_{k}": v for k, v in bd.items()
                                      if k != "total"})
    elif task == "shack":
        per_all = {}
        for p_i, t_i, m_i, ci_i, st_i in shack_batches:
            b_res = shack_batch_stats(p_i, t_i, geom, missing=m_i, cog_input=ci_i, slope_true=st_i)
            for k, arr in b_res.items():
                per_all.setdefault(k, []).append(np.asarray(arr, dtype=np.float64))
        per_cat = {k: np.concatenate(v, 0) for k, v in per_all.items()}
        res.update(summarize_shack_stats(per_cat))
        P = np.concatenate(preds, 0)
        T = np.concatenate(trues, 0)
    else:
        P = np.concatenate(preds, 0)
        T = np.concatenate(trues, 0)
        res.update(sign_err=sign_error_ratio(P, T))
    return res, P, T


def _meta_jsonable(obj, max_arr=100000):
    """把 meta 转为可安全 pickle / JSON 的纯 Python 结构（numpy 数组转 list）。"""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= max_arr else None
    if torch.is_tensor(obj):
        return obj.tolist() if obj.numel() <= max_arr else None
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("coefs_val", "coefs_test"):
                continue
            val = _meta_jsonable(v, max_arr)
            if val is not None:
                out[str(k)] = val
        return out
    if isinstance(obj, (list, tuple)):
        vals = [_meta_jsonable(v, max_arr) for v in obj]
        return [v for v in vals if v is not None]
    return None


def plot_history(history, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history)
    keys = [k for k in ("train_loss", "val_loss", "val_cent_rmse", "val_cent_rmse_miss",
                        "val_flux_rel", "val_psnr", "val_wave_res", "val_rel", "val_cos",
                        "val_wave", "val_sign_err", "lr") if k in df.columns]
    n = max(len(keys), 1)
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4 * nrow), squeeze=False)
    for ax, k in zip(axes.flatten(), keys):
        ax.plot(df["epoch"], df[k], lw=2)
        ax.set_title(k)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":")
    for ax in axes.flatten()[len(keys):]:
        ax.axis("off")
    plt.suptitle(title, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    训练曲线: {path}")


def main():
    args = parse_args()
    if args.quick:
        args.epochs, args.batch_size = 2, 4
        if args.data == "sim":
            args.n_train, args.n_val, args.n_test = 16, 8, 8

    for d in ("weights", "logs", "results"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net, criterion, loaders, meta, model_name, loss_name, device = build_task(args)
    train_loader, val_loader, test_loader = loaders
    if not meta.get("has_target", True) and args.task == "shack":
        raise RuntimeError("shack 训练需要带 target 的数据集（sim / cache / 成对 real）")
    if len(train_loader) == 0 or len(val_loader) == 0 or len(test_loader) == 0:
        raise RuntimeError(f"train/val/test DataLoader 不能为空："
                           f"{len(train_loader)}/{len(val_loader)}/{len(test_loader)}")
    print(f">>> task={args.task} model={model_name} loss={loss_name} device={device}")
    print(f"    参数量 {sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.3f} M")
    print(f"    批次步数 train/val/test: {len(train_loader)}/{len(val_loader)}/{len(test_loader)}")

    # 保存数据切分下标，保证实验可复现（外部独立 val_dir/test_dir 切分则 split_indices 为 None）
    if meta.get("split_indices") and all(meta["split_indices"].get(k) is not None
                                         for k in ("train", "val", "test")):
        with open(os.path.join(args.out_root, "logs", f"{args.task}_split.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta["split_indices"], f)

    # 评估用：Zernike 打分尺（仅 hartmann 仿真数据可算，网络前向不经过 Zernike）
    basis = None
    if args.task == "hartmann" and args.data == "sim":
        coords = meta.get("coords")
        if coords is None:
            from models.hartmann_geometry import build_circular_subap_coords
            coords = build_circular_subap_coords(meta["num_subap"])
        basis = ZernikeSlopeBasis(
            coords, n_max=7, image_size=meta["image_size"],
            extent=meta["extent"], sub_radius=meta["sub_radius"])

    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader),
        epochs=args.epochs, pct_start=0.1)

    select_metric = args.select_metric or ("cent_rmse" if args.task == "shack" else "loss")
    history, best = [], float("inf")
    task_prefix = "" if model_name.startswith(args.task) else f"{args.task}_"
    ckpt = os.path.join(args.out_root, "weights",
                        f"{task_prefix}{model_name}_best.pth")

    ckpt_meta = _meta_jsonable(meta)
    for ep in range(args.epochs):
        t0 = time.time()
        net.train()
        tot, nb = 0.0, 0
        train_comp = {}
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{args.epochs} [Train]")
        for batch in pbar:
            imgs, targets, extra = _unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = net(imgs)
            if isinstance(criterion, ShackRestoreLoss):
                loss = criterion(out, targets, missing=extra.get("missing"))
            else:
                loss = criterion(out, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"训练 loss 非有限值: {loss.item()}（请降低 --lr）")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = imgs.size(0)
            tot += float(loss.item()) * bs
            nb += bs
            if isinstance(criterion, ShackRestoreLoss):
                for k, v in criterion.last_components.items():
                    train_comp[k] = train_comp.get(k, 0.0) + v * bs
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1),
                   lr=scheduler.get_last_lr()[0])
        for k, v in train_comp.items():
            row[f"train_{k}"] = v / max(nb, 1)
        res, _, _ = evaluate(net, val_loader, criterion, device, args.task,
                             basis, meta.get("coefs_val"))
        row.update({f"val_{k}": v for k, v in res.items()})
        history.append(row)

        pd.DataFrame(history).to_csv(
            os.path.join(args.out_root, "logs", f"{args.task}_history.csv"), index=False)
        if select_metric not in res:
            raise KeyError(f"验证指标中没有 '{select_metric}'，可选: {sorted(res)}")
        cur = float(res[select_metric])
        if cur < best:
            best = cur
            torch.save({"state_dict": net.state_dict(),
                        "model_name": model_name,
                        "model_config": net._model_config_public,
                        "select_metric": select_metric,
                        "best_value": best,
                        "args": vars(args), "meta": ckpt_meta}, ckpt)
        msg = " ".join(f"{k}={v:.4f}" for k, v in list(res.items())[:8])
        print(f"    Epoch {ep+1}: {msg}  (best {select_metric}={best:.4f})  [{time.time()-t0:.1f}s]",
              flush=True)

    plot_history(history, f"{args.task} / {model_name} / {loss_name}",
                 os.path.join(args.out_root, "results", f"{args.task}_curves.png"))

    # ---- 测试：加载验证选出的最优权重，而不是最后一轮权重 ----
    if os.path.exists(ckpt):
        best_ck = torch.load(ckpt, map_location=device, weights_only=False)
        net.load_state_dict(best_ck["state_dict"])
        print(f">>> 已加载最优验证权重用于最终测试: {ckpt} "
              f"(best {best_ck.get('select_metric', 'metric')}={best_ck.get('best_value', float('nan')):.4f})")
    res, P, T = evaluate(net, test_loader, criterion, device, args.task,
                         basis, meta.get("coefs_test"))
    lines = ["=" * 60, f"测试结果（最优权重）  task={args.task}  model={model_name}",
             "-" * 60]
    lines += [f"{k:<24} {v:.4f}" for k, v in res.items()]
    lines += ["=" * 60, f"权重: {ckpt}"]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(args.out_root, "results", f"{args.task}_test.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(args.out_root, "results", f"{args.task}_test_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump({k: (float(v) if np.isfinite(v) else None) for k, v in res.items()},
                  f, indent=2, ensure_ascii=False, allow_nan=False)
    np.savez(os.path.join(args.out_root, "results", f"{args.task}_pred.npz"),
             pred=P, true=T)


if __name__ == "__main__":
    main()
