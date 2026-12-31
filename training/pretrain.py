# -*- coding: utf-8 -*-
"""预训练模块：常规仿真/实测监督预训练（hartmann / zernike / shack）与 AO 闭环仿真预训练（ao）。

- `run_supervised_training`：原 train.py 的训练主体（也供通用微调 `mode="finetune"` 复用）；
- `run_ao_pretrain`：AO 闭环环境预训练（原 train_transfer.py Stage 1）。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, fields

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from common import (explicit_cli, load_checkpoint, parse_hartmann_sim_overrides,
                    parse_img_scale, parse_kv_overrides, parse_shack_sim_overrides, save_json,
                    seed_everything, unpack_batch)
from datasets import build_dataloaders
from datasets.ao_loop import (AOClosedLoopConfig, AOLoopSimulator, AOLoopTorchDataset)
from metrics import ShackGeometry, ZernikeSlopeBasis
from models import (ShackRestoreLoss, SlopeLoss, WeightedSlopeLoss, ZernikeNet,
                    build_model)
from .engine import (CheckpointTracker, clean_meta, compute_supervised_loss,
                     evaluate_loader, make_adamw_onecycle, plot_history)

torch.backends.cudnn.benchmark = True

LOSSES = {"mse": lambda: nn.MSELoss(),
          "slope": lambda: SlopeLoss(num_subap=148, cos_w=0.05)}


# ===========================================================================
# 命令行参数
# ===========================================================================
def add_pretrain_args(p):
    p.add_argument("--task", choices=["hartmann", "zernike", "shack", "ao"], default="hartmann",
                   help="hartmann/zernike/shack 常规监督预训练；ao 为 PSF→斜率的闭环 AO 仿真预训练")
    p.add_argument("--data", choices=["real", "sim", "cache"], default="sim",
                   help="sim 在线仿真 / real 实测 / cache 落盘仿真（仅 shack）")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--target_dir", type=str, default=None)
    p.add_argument("--val_dir", type=str, default=None)
    p.add_argument("--test_dir", type=str, default=None)
    p.add_argument("--val_target_dir", type=str, default=None)
    p.add_argument("--test_target_dir", type=str, default=None)

    p.add_argument("--model", type=str, default=None,
                   help="模型名；默认 hartmann→hartmann, zernike→zernike_unet, shack→shack")
    p.add_argument("--loss", type=str, default=None, choices=["mse", "slope"])
    p.add_argument("--epochs", type=int, default=None, help="默认 ao=20，其余=50")
    p.add_argument("--batch_size", type=int, default=None, help="默认 ao=16，其余=32")
    p.add_argument("--lr", type=float, default=None, help="默认 1e-3")
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda:0 等")
    p.add_argument("--base_ch", type=int, default=None, help="卷积基础通道：hartmann 默认 24，shack 默认 32")
    p.add_argument("--base_channels", type=int, default=64, help="ZernikeUNet 基础通道")
    p.add_argument("--resnet_weight", type=str, default="./weights/resnet34-333f7ec4.pth")
    p.add_argument("--init_weights", type=str, default=None,
                   help="预训练暖启动权重（加载其模型权重并默认继承 model_config 结构参数）")
    p.add_argument("--select_metric", type=str, default=None,
                   help="选优验证指标：ao 默认 active_rel，shack 默认 cent_rmse，其余默认 loss")

    # Shack 网络与几何
    p.add_argument("--num_subap", type=int, default=148)
    p.add_argument("--cell_px", type=int, default=16)
    p.add_argument("--outer_radius", type=float, default=0.90)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--no_cell_mask", action="store_true")

    # Shack 损失权重
    p.add_argument("--w_pixel", type=float, default=1.0)
    p.add_argument("--w_half", type=float, default=0.5)
    p.add_argument("--w_flux", type=float, default=0.5)
    p.add_argument("--w_centroid", type=float, default=0.2)
    p.add_argument("--missing_boost", type=float, default=1.0)

    # 仿真数据参数
    p.add_argument("--n_train", type=int, default=None, help="默认 ao=2400，其余=1000")
    p.add_argument("--n_val", type=int, default=None, help="默认 ao=360，其余=120")
    p.add_argument("--n_test", type=int, default=120)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖仿真配置字段：hartmann→HartmannSimConfig，shack→ShackSimConfig，"
                        "如 --sim_set slope_rms_range='[0.4,16.0]'（可重复）")
    p.add_argument("--phase_mode", choices=["universal", "turbulence"], default="universal",
                   help="hartmann 仿真相位分布：universal=湍流+变形镜+自由相位六族分层均匀（默认）；"
                        "turbulence=纯大气湍流相位")
    p.add_argument("--img_scale", type=str, default=None)
    p.add_argument("--no_center", action="store_true")
    p.add_argument("--center_thr", type=float, default=0.05)
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--noise", type=float, default=0.002)
    p.add_argument("--defocus", type=float, default=4.0)
    p.add_argument("--wavefront", type=float, default=0.4)
    p.add_argument("--no_shift", action="store_true")

    # Zernike 任务参数
    p.add_argument("--num_modes", type=int, default=35)
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--no_log", action="store_true")

    # AO 闭环仿真预训练专属参数（--task ao）
    p.add_argument("--ao_set", action="append", default=[],
                   help="覆盖 AOClosedLoopConfig 字段，如 --ao_set defocus=4.5（可重复）")
    p.add_argument("--n_max", type=int, default=7, help="AO 预训练 Zernike 基最高径向阶")
    p.add_argument("--rel_loss_w", type=float, default=10.0, help="AO 斜率相对 L2 项权重")
    p.add_argument("--modal_loss_w", type=float, default=0.0, help="AO 可控模态一致性损失权重")
    p.add_argument("--hard_regime_boost", type=float, default=0.5,
                   help="AO 训练对难闭环状态额外采样权重倍数（0 关闭）")
    p.add_argument("--n_stress", type=int, default=720, help="AO 预训练后压力测试摘要帧数")

    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true", help="冒烟测试（小数据、2 个 epoch）")
    return p


def apply_pretrain_defaults(args):
    """填充依赖 task 的默认值，并在 --quick 下缩放数据与 epoch。"""
    is_ao = args.task == "ao"
    if args.epochs is None:
        args.epochs = 20 if is_ao else 50
    if args.batch_size is None:
        args.batch_size = 16 if is_ao else 32
    if args.lr is None:
        args.lr = 1e-3
    if args.n_train is None:
        args.n_train = 2400 if is_ao else 1000
    if args.n_val is None:
        args.n_val = 360 if is_ao else 120
    if args.select_metric is None:
        args.select_metric = "active_rel" if is_ao else ("cent_rmse" if args.task == "shack" else "loss")
    if args.quick:
        if is_ao:
            args.epochs, args.n_train, args.n_val = 2, 128, 64
            args.n_stress = min(args.n_stress, 96)
            args.batch_size = min(args.batch_size, 8)
        else:
            args.epochs, args.batch_size = 2, 4
            if args.data == "sim":
                args.n_train, args.n_val, args.n_test = 16, 8, 8
    return args


# ===========================================================================
# 常规监督预训练（也供通用微调复用）
# ===========================================================================
def build_task(args, init_weights=None):
    """构建模型、损失、DataLoader。返回 (net, criterion, loaders, meta, model_name, loss_name, device)。"""
    prefixes = tuple(x for x in args.prefixes.split(",") if x)
    device = torch.device(args.device) if getattr(args, "device", "auto") not in (None, "auto") \
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = {}
    init_weights = init_weights if init_weights is not None else getattr(args, "init_weights", None)

    init_sd, init_mcfg = None, {}
    if init_weights:
        _, init_sd, init_mcfg, _, _ = load_checkpoint(init_weights, device="cpu")

    def _struct_param(key, cli_val, default, flag):
        if explicit_cli(flag):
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
                "--target_dir（无标签真实推理请用 test.py --task shack --data real）")
        model_name = args.model or "shack"
        loss_name = args.loss or "shack"
        img_scale = parse_img_scale(args.img_scale, "auto")
        sim_config = parse_shack_sim_overrides(args.sim_set)
        if args.data in ("cache", "real"):
            n_tr = args.n_train if explicit_cli("--n_train") else None
            n_va = args.n_val if explicit_cli("--n_val") else None
            n_te = args.n_test if explicit_cli("--n_test") else None
        else:
            n_tr, n_va, n_te = args.n_train, args.n_val, args.n_test
        kw = dict(image_size=args.image_size, cell_px=args.cell_px,
                  num_subap=args.num_subap, outer_radius=args.outer_radius,
                  n_train=n_tr, n_val=n_va, n_test=n_te, img_scale=img_scale)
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
        base_ch = (args.base_ch if explicit_cli("--base_ch") and args.base_ch is not None
                   else int(init_mcfg.get("base_ch", args.base_ch if args.base_ch is not None else 32)))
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
        base_ch = (args.base_ch if args.base_ch is not None else int(init_mcfg.get("base_ch", 24)))
        model_config = dict(num_subap=args.num_subap, base_ch=base_ch, in_channels=len(prefixes))
        net = build_model(model_name, **model_config)
        img_scale = parse_img_scale(args.img_scale, 255.0)
        # --sim_set 优先于旧参数默认值；用户显式传入的旧 CLI flag 再覆盖 --sim_set。
        sim_ov = parse_hartmann_sim_overrides(getattr(args, "sim_set", []) or [])
        for flag, key, val in (("--extent", "extent", args.extent),
                               ("--noise", "noise_std", args.noise),
                               ("--defocus", "defocus", args.defocus),
                               ("--wavefront", "wavefront_rms_waves", args.wavefront),
                               ("--center_thr", "center_thr", args.center_thr)):
            if explicit_cli(flag):
                sim_ov[key] = val
        if explicit_cli("--no_shift"):
            sim_ov["shift"] = False
        if explicit_cli("--no_center"):
            sim_ov["center"] = False
        if explicit_cli("--phase_mode") or "phase_mode" not in sim_ov:
            sim_ov["phase_mode"] = getattr(args, "phase_mode", None) or "universal"
        kw = dict(extent=args.extent, noise_std=args.noise, defocus=args.defocus,
                  wavefront_rms_waves=args.wavefront, shift=not args.no_shift,
                  img_scale=img_scale, center=not args.no_center,
                  center_thr=args.center_thr, num_subap=args.num_subap,
                  phase_mode=sim_ov.get("phase_mode", "universal"), sim_config=sim_ov)
        loaders = build_dataloaders(
            "hartmann", data=args.data, data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed, prefixes=prefixes, image_size=args.image_size,
            n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, **kw)
        meta = loaders[3]
        loaders = loaders[:3]
        criterion = SlopeLoss(num_subap=args.num_subap, cos_w=0.05) if loss_name == "slope" else nn.MSELoss()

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
        criterion = LOSSES[loss_name]() if loss_name in LOSSES else nn.MSELoss()

    net._model_config_public = dict(model_config)
    net._model_name = model_name
    if init_sd is not None:
        try:
            net.load_state_dict(init_sd, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                f"初始权重与当前网络结构不完全匹配（请检查 --base_ch/--dim/--depth/--heads/"
                f"--num_subap 设置）: {init_weights}\n{e}") from e
        print(f">>> 已加载初始权重: {init_weights}（继承 model_config={bool(init_mcfg)}）")
    return net.to(device), criterion.to(device), loaders, meta, model_name, loss_name, device


def run_supervised_training(args, mode="pretrain", l2sp_reg=None, l2sp_weight=0.0):
    """常规监督训练主循环。mode="pretrain" 与 "finetune" 仅区分输出文件命名。"""
    is_ft = mode == "finetune"
    tag = args.task if not is_ft else f"{args.task}_ft"
    for d in ("weights", "logs", "results"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    seed_everything(args.seed)

    init_w = args.pretrain_weights if is_ft else args.init_weights
    net, criterion, loaders, meta, model_name, loss_name, device = build_task(args, init_weights=init_w)
    train_loader, val_loader, test_loader = loaders
    if not meta.get("has_target", True) and args.task == "shack":
        raise RuntimeError("shack 训练需要带 target 的数据集（sim / cache / 成对 real）")
    if len(train_loader) == 0 or len(val_loader) == 0 or len(test_loader) == 0:
        raise RuntimeError(f"train/val/test DataLoader 不能为空："
                           f"{len(train_loader)}/{len(val_loader)}/{len(test_loader)}")
    print(f">>> mode={mode} task={args.task} model={model_name} loss={loss_name} device={device}")
    print(f"    参数量 {sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.3f} M")
    print(f"    批次步数 train/val/test: {len(train_loader)}/{len(val_loader)}/{len(test_loader)}")

    if meta.get("split_indices") and all(meta["split_indices"].get(k) is not None
                                         for k in ("train", "val", "test")):
        with open(os.path.join(args.out_root, "logs", f"{tag}_split.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta["split_indices"], f)

    basis = None
    if args.task == "hartmann" and args.data == "sim":
        coords = meta.get("coords")
        if coords is None:
            from models.hartmann_geometry import build_circular_subap_coords
            coords = build_circular_subap_coords(meta["num_subap"])
        basis = ZernikeSlopeBasis(
            coords, n_max=7, image_size=meta["image_size"],
            extent=meta["extent"], sub_radius=meta["sub_radius"])

    optimizer, scheduler = make_adamw_onecycle(
        net, args.lr, args.weight_decay, len(train_loader), args.epochs, pct_start=0.1)

    select_metric = args.select_metric or ("cent_rmse" if args.task == "shack" else "loss")
    task_prefix = "" if model_name.startswith(args.task) else f"{args.task}_"
    ckpt_name = f"{task_prefix}{model_name}_best.pth" if not is_ft else f"{model_name}_ft_best.pth"
    ckpt = os.path.join(args.out_root, "weights", ckpt_name)
    tracker = CheckpointTracker(
        ckpt, os.path.join(args.out_root, "logs", f"{tag}_history.csv"),
        select_metric, model_name, net._model_config_public, vars(args))
    ckpt_meta = clean_meta(meta)
    if l2sp_reg is not None:
        ckpt_meta["l2sp_weight"] = float(l2sp_weight)

    for ep in range(args.epochs):
        t0 = time.time()
        train_ds = getattr(train_loader, "dataset", None)
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(ep)
        net.train()
        tot, nb = 0.0, 0
        train_comp = {}
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{args.epochs} [Train]")
        for batch in pbar:
            imgs, targets, extra = unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = compute_supervised_loss(criterion, net(imgs), targets, extra)
            if l2sp_reg is not None and l2sp_weight > 0:
                loss = loss + l2sp_weight * l2sp_reg.penalty(net)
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

        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), lr=scheduler.get_last_lr()[0])
        for k, v in train_comp.items():
            row[f"train_{k}"] = v / max(nb, 1)
        res, _, _ = evaluate_loader(net, val_loader, criterion, device, args.task,
                                    basis, meta.get("coefs_val"),
                                    groups=meta.get("sources_val"))
        row.update({f"val_{k}": v for k, v in res.items()})
        if select_metric not in res:
            raise KeyError(f"验证指标中没有 '{select_metric}'，可选: {sorted(res)}")
        if not np.isfinite(res[select_metric]):
            raise RuntimeError(f"Epoch {ep+1} 验证选优指标 {select_metric}={res[select_metric]} 非有限值")
        msg = " ".join(f"{k}={v:.4f}" for k, v in list(res.items())[:8])
        tracker.record(row, res[select_metric], net, ckpt_meta,
                       epoch_note=f"Epoch {ep+1}: {msg}  [{time.time()-t0:.1f}s]")

    plot_history(tracker.history, f"{args.task} / {model_name} / {loss_name}",
                 os.path.join(args.out_root, "results", f"{tag}_curves.png"))

    tracker.load_best(net, device)
    res, P, T = evaluate_loader(net, test_loader, criterion, device, args.task,
                                basis, meta.get("coefs_test"),
                                groups=meta.get("sources_test"))
    lines = ["=" * 60, f"测试结果（最优权重）  mode={mode}  task={args.task}  model={model_name}",
             "-" * 60]
    lines += [f"{k:<24} {v:.4f}" for k, v in res.items()]
    lines += ["=" * 60, f"权重: {ckpt}"]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(args.out_root, "results", f"{tag}_test.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    save_json(os.path.join(args.out_root, "results", f"{tag}_test_metrics.json"), res)
    np.savez(os.path.join(args.out_root, "results", f"{tag}_pred.npz"), pred=P, true=T)
    return dict(ckpt_path=ckpt, metrics=res, model=net, model_name=model_name,
                model_config=net._model_config_public, history=tracker.history)


# ===========================================================================
# AO 闭环仿真预训练（PSF → 斜率）
# ===========================================================================
def build_ao_config(args, overrides_from_ckpt=None):
    names = {f.name for f in fields(AOClosedLoopConfig)}
    over = parse_kv_overrides(args.ao_set, allowed=names)
    defaults = asdict(AOClosedLoopConfig())
    kw = dict(image_size=args.image_size, extent=args.extent, n_max=args.n_max,
              num_subap=args.num_subap)
    if overrides_from_ckpt:
        kw.update(overrides_from_ckpt)
    kw.update(over)
    for k, v in list(kw.items()):
        if k in defaults and isinstance(defaults[k], tuple) and isinstance(v, list):
            kw[k] = tuple(v)
    return AOClosedLoopConfig(**kw)


def make_sim_loader(images, slopes, regimes, batch_size, num_workers, seed,
                    shuffle=True, hard_regime_boost=0.0):
    from torch.utils.data import DataLoader, WeightedRandomSampler
    ds = AOLoopTorchDataset(images, slopes, regimes)
    g = torch.Generator()
    g.manual_seed(seed)
    sampler = None
    do_shuffle = shuffle
    if shuffle and hard_regime_boost > 0 and regimes is not None:
        hard_set = {"overshoot", "diverging", "saturated", "transient"}
        w = torch.tensor([1.0 + hard_regime_boost * (r in hard_set) for r in regimes],
                         dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=g)
        do_shuffle = False
    return DataLoader(ds, batch_size=batch_size, shuffle=do_shuffle, sampler=sampler,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False, generator=g if do_shuffle else None)


def run_ao_pretrain(args, device=None):
    from .transfer_eval import evaluate_slope_model

    print("\n" + "=" * 72)
    print("AO 闭环仿真预训练（含 DM 相位、饱和、收敛/发散/过校正状态）")
    print("=" * 72, flush=True)

    os.makedirs(os.path.join(args.out_root, "logs"), exist_ok=True)
    seed_everything(args.seed)
    device = device or (torch.device(args.device) if args.device != "auto" else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"))
    cfg = build_ao_config(args)
    sim = AOLoopSimulator(cfg, seed=args.seed + 11)

    Xtr, Ytr, _, reg_tr = sim.generate_dataset(args.n_train, seed=args.seed)
    Xva, Yva, coefs_va, reg_va = sim.generate_dataset(args.n_val, seed=args.seed + 77)
    Xsv, Ysv, coefs_sv, reg_sv = sim.generate_dataset(args.n_val, seed=args.seed + 7788)

    prefixes = [p for p in args.prefixes.split(",") if p]
    model_config = dict(num_subap=cfg.num_subap, in_channels=len(prefixes), base_ch=args.base_ch or 24)
    model = build_model("hartmann", **model_config)
    if args.init_weights:
        _, sd, mcfg, _, _ = load_checkpoint(args.init_weights, device="cpu")
        if mcfg and not explicit_cli("--base_ch"):
            model_config["base_ch"] = int(mcfg.get("base_ch", model_config["base_ch"]))
            model = build_model("hartmann", **model_config)
        model.load_state_dict(sd, strict=True)
        print(f">>> AO 预训练从暖启动权重加载: {args.init_weights}")
    model = model.to(device)

    criterion = WeightedSlopeLoss(num_subap=cfg.num_subap, cos_w=0.05, rel_w=args.rel_loss_w,
                                  modal_w=args.modal_loss_w, recon_matrix=sim.R_recon)
    tr_loader = make_sim_loader(Xtr, Ytr, reg_tr, args.batch_size, args.num_workers,
                                args.seed, shuffle=True, hard_regime_boost=args.hard_regime_boost)
    optimizer, scheduler = make_adamw_onecycle(
        model, args.lr, args.weight_decay, len(tr_loader), args.epochs, pct_start=0.1)

    ckpt_path = os.path.join(args.out_root, "weights", "hartmann_transfer_pretrain_best.pth")
    tracker = CheckpointTracker(
        ckpt_path, os.path.join(args.out_root, "logs", "pretrain_history.csv"),
        args.select_metric, "hartmann", model_config, vars(args))
    meta = dict(stage="pretrain", ao_config=asdict(cfg), mode_names=sim.names,
                coords=sim.coords.tolist(), sub_radius=sim.sub_radius,
                slope_unit_convention="residual phase gradient (rad/unit length), order [x0,y0,...]")

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in tqdm(tr_loader, desc=f"[AOPretrain] Epoch {ep+1}/{args.epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"AO 预训练 Epoch {ep+1} 训练 loss 非有限值: {float(loss.item())}（请降低 --lr 或检查仿真配置）")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot += float(loss.item()) * xb.size(0)
            nb += xb.size(0)

        res, _ = evaluate_slope_model(model, Xva, Yva, device, sim.basis, coefs_va, reg_va,
                                      criterion=criterion, R_recon=sim.R_recon,
                                      ctrl_cols=sim.ctrl_cols, batch_size=max(args.batch_size, 32))
        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), lr=scheduler.get_last_lr()[0])
        row.update({f"val_{k}": v for k, v in res.items()})
        if args.select_metric not in res:
            raise KeyError(f"--select_metric '{args.select_metric}' 不在验证指标中，可选 {sorted(res.keys())}")
        if not np.isfinite(res[args.select_metric]):
            raise RuntimeError(f"AO 预训练 Epoch {ep+1} 选优指标 {args.select_metric}={res[args.select_metric]} 非有限值")
        tracker.record(
            row, res[args.select_metric], model, meta,
            epoch_note=(f"Epoch {ep+1:2d}: val_loss={res['loss']:.3f} val_rel={res['rel']:.4f} "
                        f"val_active_rel={res.get('active_rel', float('nan')):.4f} "
                        f"val_worst_rel={res.get('worst_rel', float('nan')):.4f} "
                        f"val_cos={res['cos']:.4f} [{time.time()-t0:.1f}s]"))

    tracker.load_best(model, device, verbose=False)
    Xs, Ys, cs, rgs = sim.generate_dataset(args.n_stress, seed=args.seed + 9901)
    summary_metrics, _ = evaluate_slope_model(
        model, Xs, Ys, device, sim.basis, cs, rgs,
        R_recon=sim.R_recon, ctrl_cols=sim.ctrl_cols)
    save_json(os.path.join(args.out_root, "pretrain_summary.json"),
              dict(ckpt=ckpt_path, sim_stress_metrics=summary_metrics, ao_config=asdict(sim.cfg)))
    print(f">>> AO 闭环预训练完成，权重: {ckpt_path}")
    return dict(model=model, model_config=model_config, ckpt_path=ckpt_path,
                history=tracker.history, sim_val=(Xsv, Ysv, coefs_sv, reg_sv),
                ao_config=asdict(cfg), sim=sim, device=device)
