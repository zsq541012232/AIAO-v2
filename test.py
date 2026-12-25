# -*- coding: utf-8 -*-
"""统一测试 / 评估入口。

    # 哈特曼（仿真，含波前残差分解）
    python test.py --task hartmann --data sim --weights weights/hartmann_best.pth

    # 哈特曼（实测）
    python test.py --task hartmann --data real --data_dir ../dataset/hartmann \
        --weights weights/hartmann_best.pth

    # Zernike
    python test.py --task zernike --data_dir ../dataset/zernike \
        --weights weights/zernike_unet_best.pth

    # Shack-Hartmann 子孔径阵列去噪补全（有真值：sim / cache / 成对 real）
    python test.py --task shack --data cache --data_dir data/shack_train \
        --weights weights/shack_best.pth

    # Shack-Hartmann 真实无标签原始帧推理（统计 + 保存恢复图，不计算无意义真值指标）
    python test.py --task shack --data real --data_dir real/raw \
        --weights weights/shack_best.pth --img_scale auto

    默认自动从 checkpoint 的 model_config / args / meta 恢复网络结构、预处理参数、
    仿真参数与 train/val/test 切分，无需手工对齐 --base_ch 等参数。
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from datasets import build_dataloaders
from metrics import (ShackGeometry, ZernikeSlopeBasis, mode_breakdown,
                     shack_batch_stats, shack_unlabeled_stats, sign_error_ratio,
                     slope_metrics, summarize_shack_stats, wavefront_rms)
from models import build_model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="统一测试入口")
    p.add_argument("--task", choices=["hartmann", "zernike", "shack"], default="hartmann")
    p.add_argument("--data", choices=["real", "sim", "cache"], default=None,
                   help="默认取训练时 --data（若无则 hartmann 默认 sim、shack 默认 sim）")
    p.add_argument("--data_dir", type=str, default=None, help="默认取 checkpoint 中保存的 data_dir")
    p.add_argument("--target_dir", type=str, default=None, help="shack 成对实测的干净参考图目录")
    p.add_argument("--val_dir", type=str, default=None, help="shack 单独验证集图像/缓存目录")
    p.add_argument("--test_dir", type=str, default=None, help="shack 单独测试集图像/缓存目录")
    p.add_argument("--val_target_dir", type=str, default=None, help="shack 成对实测验证集目标目录")
    p.add_argument("--test_target_dir", type=str, default=None, help="shack 成对实测测试集目标目录")
    p.add_argument("--weights", type=str, required=False, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--base_ch", type=int, default=None)
    p.add_argument("--base_channels", type=int, default=None)
    p.add_argument("--num_subap", type=int, default=None)
    p.add_argument("--num_modes", type=int, default=None)
    p.add_argument("--cell_px", type=int, default=None)
    p.add_argument("--outer_radius", type=float, default=None)
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--prefixes", type=str, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--no_cell_mask", action="store_true",
                   help="shack：测试时强制关闭固定格掩膜（默认按 checkpoint model_config）")
    p.add_argument("--img_scale", type=str, default=None,
                   help="读数缩放：auto 或数值（shack 真实数据默认 auto 按位深 255/65535；"
                        "hartmann 默认 255）")
    p.add_argument("--no_center", action="store_true")
    p.add_argument("--center_thr", type=float, default=None)
    p.add_argument("--extent", type=float, default=None)
    p.add_argument("--n_test", type=int, default=None)
    p.add_argument("--noise", type=float, default=None)
    p.add_argument("--defocus", type=float, default=None)
    p.add_argument("--wavefront", type=float, default=None)
    p.add_argument("--no_shift", action="store_true")
    p.add_argument("--no_log", action="store_true")
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖测试用 ShackSimConfig 字段（如测试更强湍流泛化），默认沿用训练配置")
    p.add_argument("--num_visualize", type=int, default=10)
    p.add_argument("--save_preds", choices=["auto", "always", "never"], default="auto",
                   help="shack 有真值评估是否保存逐像素预测 shack_pred.npz："
                        "auto=样本数<=256 时保存（压缩格式），always=总是保存，never=不保存")
    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def _pick(cli_val, saved_args, key, default):
    if cli_val is not None:
        return cli_val
    v = saved_args.get(key) if isinstance(saved_args, dict) else None
    return v if v is not None else default


def _parse_img_scale(val, default):
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("auto", "none"):
        return "auto"
    return float(val)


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
            raise ValueError(f"未知 ShackSimConfig 参数 '{k}'")
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        if isinstance(getattr(defaults, k), tuple) and isinstance(val, list):
            val = tuple(val)
        out[k] = val
    return out


def build_model_from_ckpt(task, model_name, ckpt, args, prefixes, saved_args):
    """优先用 checkpoint['model_config'] 精确重建，旧 checkpoint 回退到 args 推断。"""
    mcfg = dict(ckpt.get("model_config") or {}) if isinstance(ckpt, dict) else {}
    default_model = ("shack" if task == "shack"
                     else "hartmann" if task == "hartmann" else "zernike_unet")
    model_name = model_name or (ckpt.get("model_name") if isinstance(ckpt, dict) else None) \
        or saved_args.get("model") or default_model

    def _mparam(key, cli_val, default):
        # 结构参数优先级：CLI 显式传入 > checkpoint['model_config'] > 训练 saved_args > 默认
        if cli_val is not None:
            return cli_val
        if mcfg.get(key) is not None:
            return mcfg[key]
        return saved_args.get(key, default)

    if model_name == "shack":
        cfg = dict(
            num_subap=_mparam("num_subap", args.num_subap, 148),
            cell_px=_mparam("cell_px", args.cell_px, 16),
            image_size=_mparam("image_size", args.image_size, 256),
            outer_radius=_mparam("outer_radius", args.outer_radius, 0.90),
            in_channels=1,
            base_ch=_mparam("base_ch", args.base_ch, 32),
            dim=_mparam("dim", args.dim, 128),
            depth=_mparam("depth", args.depth, 6),
            heads=_mparam("heads", args.heads, 4),
            use_cell_mask=(not args.no_cell_mask if args.no_cell_mask
                           else mcfg.get("use_cell_mask", not saved_args.get("no_cell_mask", False))),
        )
    elif model_name == "hartmann":
        cfg = dict(
            num_subap=_pick(args.num_subap, saved_args, "num_subap", mcfg.get("num_subap", 148)),
            base_ch=_pick(args.base_ch, saved_args, "base_ch", mcfg.get("base_ch", 24)),
            in_channels=mcfg.get("in_channels", len(prefixes)),
        )
    elif model_name == "zernike_resnet":
        cfg = dict(
            num_outputs=_pick(args.num_modes, saved_args, "num_modes", mcfg.get("num_outputs", 35)),
            in_channels=mcfg.get("in_channels", len(prefixes)),
            weight_path=None,
        )
    else:
        cfg = dict(
            num_outputs=_pick(args.num_modes, saved_args, "num_modes", mcfg.get("num_outputs", 35)),
            in_channels=mcfg.get("in_channels", len(prefixes)),
            base_channels=_pick(args.base_channels, saved_args, "base_channels",
                                mcfg.get("base_channels", 64)),
        )
    # 未显式在 CLI 覆盖的字段，若 mcfg 里已有则保持 mcfg（最忠实于训练结构）
    if mcfg and model_name != "shack" and args.base_ch is None and "base_ch" in mcfg:
        cfg["base_ch"] = mcfg["base_ch"]
    return build_model(model_name, **cfg), model_name, cfg


def _mparam_outer(args, model_cfg, saved_args):
    if args.outer_radius is not None:
        return args.outer_radius
    return model_cfg.get("outer_radius", saved_args.get("outer_radius", 0.90))


def _move_extra(extra, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in extra.items()}


def main():
    args = parse_args()
    results_dir = os.path.join(args.out_root, "results")
    samples_dir = os.path.join(results_dir, f"{args.task}_samples_plots")
    os.makedirs(samples_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = None
    if args.weights and os.path.exists(args.weights):
        ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    elif args.weights:
        raise FileNotFoundError(f"找不到权重文件: {args.weights}")

    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) and isinstance(ckpt.get("args"), dict) else {}
    data_mode = args.data or saved_args.get("data") or "sim"
    if args.task != "shack" and data_mode == "cache":
        raise ValueError(f"task={args.task} 不支持 data='cache'")

    # --task 若用户没显式传但 checkpoint 里能推断出来（保持显式 --task 优先）
    prefixes = tuple(x for x in (_pick(args.prefixes, saved_args, "prefixes", "IFimg,DFimg")).split(",") if x)
    net, model_name, model_cfg = build_model_from_ckpt(
        args.task, args.model, ckpt, args, prefixes, saved_args)
    net = net.to(device)

    if ckpt is not None:
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        net.load_state_dict(sd, strict=True)
        print(f">>> 加载权重: {args.weights}（model={model_name}, model_config={model_cfg}）")
    else:
        print(">>> 警告：未提供 --weights，使用随机初始化网络（结果仅用于链路冒烟）")
    net.eval()

    batch_size = args.batch_size or (4 if args.quick else int(saved_args.get("batch_size", 32) or 32))
    num_workers = args.num_workers if args.num_workers is not None else int(saved_args.get("num_workers", 0) or 0)
    seed = args.seed if args.seed is not None else int(saved_args.get("seed", 0) or 0)
    image_size = _pick(args.image_size, saved_args, "image_size", 256)
    n_test = 6 if args.quick else _pick(args.n_test, saved_args, "n_test", 120)

    saved_meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    saved_sp = saved_meta.get("split_indices")
    use_saved_split = (bool(saved_sp) and all(saved_sp.get(k) is not None
                                             for k in ("train", "val", "test"))
                       and args.seed is None)

    # ---- 数据参数组装 ----
    if args.task == "shack":
        img_scale_default = "auto" if data_mode == "real" else 1.0
        img_scale = _parse_img_scale(args.img_scale, img_scale_default)
        # 仿真配置：沿用训练时的 --sim_set，再叠加测试命令行的 --sim_set
        sim_ov = _parse_sim_overrides(saved_args.get("sim_set", []) or [])
        sim_ov.update(_parse_sim_overrides(args.sim_set))

        kw = dict(image_size=(args.image_size or model_cfg.get("image_size", image_size)),
                  cell_px=(args.cell_px or model_cfg.get("cell_px", 16)),
                  num_subap=(args.num_subap or model_cfg.get("num_subap", 148)),
                  outer_radius=_mparam_outer(args, model_cfg, saved_args),
                  img_scale=img_scale)
        if data_mode == "sim":
            kw["n_val"] = saved_args.get("n_val", 120)
            kw["n_test"] = n_test
            kw["n_train"] = saved_args.get("n_train", 1000)
            if sim_ov:
                kw["sim_config"] = sim_ov
        else:
            # cache / real：优先复现训练时的 split_indices；若训练用了外部 test_dir 或显式切分，按原配置重建
            kw["n_test"] = args.n_test if args.n_test is not None else (6 if args.quick else None)
            kw["val_dir"] = args.val_dir or saved_args.get("val_dir")
            kw["test_dir"] = args.test_dir or saved_args.get("test_dir")
            kw["val_target_dir"] = args.val_target_dir or saved_args.get("val_target_dir")
            kw["test_target_dir"] = args.test_target_dir or saved_args.get("test_target_dir")
            if use_saved_split:
                kw["split_indices"] = saved_sp
        if data_mode == "cache" or args.target_dir or saved_args.get("target_dir"):
            kw["target_dir"] = args.target_dir or saved_args.get("target_dir")
            if data_mode == "cache" and use_saved_split:
                kw["split_indices"] = saved_sp
        kw = {k: v for k, v in kw.items() if v is not None}
        data_dir = args.data_dir or saved_args.get("data_dir")
        _, _, test_loader, meta = build_dataloaders(
            "shack", data=data_mode, data_dir=data_dir,
            batch_size=batch_size, num_workers=num_workers, seed=seed, **kw)
    else:
        img_scale = _parse_img_scale(args.img_scale, 255.0)
        kw = dict(
            extent=_pick(args.extent, saved_args, "extent", 4.8),
            noise_std=_pick(args.noise, saved_args, "noise", 0.002),
            defocus=_pick(args.defocus, saved_args, "defocus", 4.0),
            wavefront_rms_waves=_pick(args.wavefront, saved_args, "wavefront", 0.4),
            shift=not (args.no_shift or saved_args.get("no_shift", False)),
            num_subap=_pick(args.num_subap, saved_args, "num_subap", 148),
            img_scale=img_scale,
            center=not (args.no_center or saved_args.get("no_center", False)),
            center_thr=_pick(args.center_thr, saved_args, "center_thr", 0.05),
        )
        data_dir = args.data_dir or saved_args.get("data_dir")
        _, _, test_loader, meta = build_dataloaders(
            args.task, data=data_mode, data_dir=data_dir,
            batch_size=batch_size, num_workers=num_workers, seed=seed,
            prefixes=prefixes, image_size=image_size, n_test=n_test,
            num_modes=_pick(args.num_modes, saved_args, "num_modes", 35),
            use_log_preprocess=not (args.no_log or saved_args.get("no_log", False)), **kw)

    # ---- 预热与推理 ----
    preds, trues, lat, imgs_all = [], [], [], []
    aux_all = {"missing": [], "cog_input": [], "centroid": [], "slope": [], "name": []}
    names_all = []
    has_target = True

    # 预热（排除 cuDNN benchmark 与首次惰性初始化开销）
    first_batch = next(iter(test_loader))
    first_in = first_batch["input"] if isinstance(first_batch, dict) else first_batch[0]
    with torch.no_grad():
        for _ in range(3):
            _ = net(first_in[:min(2, first_in.size(0))].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Infer"):
            if isinstance(batch, dict):
                imgs = batch["input"]
                targets = batch.get("target") if torch.is_tensor(batch.get("target")) else None
                for k in ("missing", "cog_input", "centroid", "slope"):
                    if k in batch and torch.is_tensor(batch[k]):
                        aux_all[k].append(batch[k].numpy())
                if "name" in batch:
                    names_all.extend(list(batch["name"]))
            else:
                imgs, targets = batch
            if targets is None:
                has_target = False

            imgs_gpu = imgs.to(device)
            bs = imgs.size(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = net(imgs_gpu)
            if device.type == "cuda":
                torch.cuda.synchronize()
            per = (time.perf_counter() - t0) / bs
            lat.extend([per] * bs)
            preds.append(out.cpu().numpy())
            imgs_all.append(imgs.numpy())
            if targets is not None:
                trues.append(targets.numpy())

    P = np.concatenate(preds, 0)
    I = np.concatenate(imgs_all, 0)
    T = np.concatenate(trues, 0) if has_target and trues else None
    aux = {k: np.concatenate(v, 0) for k, v in aux_all.items() if v}
    n = len(P)
    mean_lat_ms = float(np.mean(lat) * 1e3)
    print(f">>> 推理完成：{n} 个样本，平均单样本延迟 {mean_lat_ms:.2f} ms")

    if args.task == "shack":
        geom = ShackGeometry(
            num_subap=meta["num_subap"], cell_px=meta["cell_px"],
            image_size=meta["image_size"], outer_radius=meta.get("outer_radius", 0.90),
            slope_per_px=meta.get("slope_per_px"),
            spot_fwhm_px=meta.get("spot_fwhm_px", 3.0))
        if has_target and T is not None:
            _report_shack_labeled(P, T, I, aux, geom, lat, mean_lat_ms, model_name,
                                  model_cfg, meta, results_dir, samples_dir, args, data_mode, names_all)
        else:
            _report_shack_unlabeled(P, I, geom, lat, mean_lat_ms, model_name,
                                    results_dir, samples_dir, args, names_all)
        print(f">>> 结果已保存至 {results_dir}")
        return

    # ---- hartmann / zernike 原有评估 ----
    lines = ["=" * 62, f"评估报告  task={args.task}  model={model_name}",
             f"输入通道: {prefixes}", f"测试样本: {n}", "-" * 62]
    if args.task == "hartmann":
        rel, cos = slope_metrics(P, T)
        lines += [f"斜率 relRMSE          {rel:.4f}",
                  f"斜率 cos              {cos:.4f}",
                  f"输出形状              {P.shape}  (展平 [x0,y0,x1,y1,...])"]
        coefs = meta.get("coefs_test")
        if coefs is not None and len(coefs) == n:
            basis = ZernikeSlopeBasis(
                meta["coords"], n_max=7, image_size=meta["image_size"],
                extent=meta["extent"], sub_radius=meta["sub_radius"])
            total, per = wavefront_rms(P, coefs, basis)
            bd = mode_breakdown(per, basis.mode_n)
            zero, _ = wavefront_rms(np.zeros_like(P), coefs, basis)
            lines += ["-" * 62,
                      f"不校正基线残差        {zero:.4f} λ",
                      f"测试残差              {total:.4f} λ",
                      f"  tilt (n=1)          {bd['tilt']:.4f} λ",
                      f"  低阶 (n=2,3)        {bd['low']:.4f} λ",
                      f"  中阶 (n=4,5)        {bd['mid']:.4f} λ",
                      f"  高阶 (n=6,7)        {bd['high']:.4f} λ",
                      f"误差降低              {100*(1-total/zero):.1f}%"]
    else:
        mse = float(np.mean((P - T) ** 2))
        lines += [f"平均 MSE              {mse:.6f}",
                  f"符号错误比例          {sign_error_ratio(P, T):.2%}"]

    lines += [f"平均单样本延迟        {mean_lat_ms:.2f} ms", "=" * 62]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(results_dir, f"{args.task}_test_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt + "\n")

    rows = []
    for i in range(n):
        r = {"Sample": i, "Latency_ms": lat[i] * 1e3}
        if args.task == "hartmann":
            p2 = P[i].reshape(-1, 2)
            t2 = T[i].reshape(-1, 2)
            r["Slope_RMSE"] = float(np.sqrt(np.mean((p2 - t2) ** 2)))
            r["Slope_Cos"] = float((p2 * t2).sum()
                                   / (np.linalg.norm(p2) * np.linalg.norm(t2) + 1e-12))
        else:
            r["MSE"] = float(np.mean((P[i] - T[i]) ** 2))
            r["Sign_Err"] = int(np.sum(np.sign(P[i]) * np.sign(T[i]) < 0))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, f"{args.task}_samples.csv"), index=False)

    if args.task == "hartmann":
        _plot_hartmann(P, T, results_dir, samples_dir, args, I)
    else:
        _plot_zernike(P, T, results_dir, samples_dir, args, I)
    print(f">>> 结果已保存至 {results_dir}")


# ===========================================================================
# Shack 报告与可视化
# ===========================================================================
def _report_shack_labeled(P, T, I, aux, geom, lat, mean_lat_ms, model_name, model_cfg,
                          meta, results_dir, samples_dir, args, data_mode, names_all):
    per = shack_batch_stats(P, T, geom, missing=aux.get("missing"),
                            cog_input=aux.get("cog_input"), input_img=I,
                            slope_true=aux.get("slope"))
    summ = summarize_shack_stats(per)
    m_in = shack_batch_stats(I, T, geom, missing=aux.get("missing"),
                             cog_input=aux.get("cog_input"), input_img=I,
                             slope_true=aux.get("slope"))
    summ_in = summarize_shack_stats(m_in)
    n = len(P)

    def fget(k):
        return summ.get(k, float("nan"))

    def fmiss(k):
        v = fget(k)
        return f"{v:.4f}" if np.isfinite(v) else "N/A(0格)"

    lines = [
        "=" * 70,
        "Shack-Hartmann 子孔径阵列去噪与补全 评估报告",
        f"模型: {model_name}   数据来源: {data_mode}   测试样本: {n}",
        f"几何: {geom.num_subap} 子孔径 × {geom.cell_px}px，图像 {geom.image_size}²",
        "-" * 70,
        "【图像质量】",
        f"  PSNR (dB, 满量程1.0)     输入原图: {summ_in['psnr']:6.2f}  →  恢复后: {summ['psnr']:6.2f}",
        f"  PSNR 子孔径内 (dB)       输入原图: {summ_in['psnr_cell']:6.2f}  →  恢复后: {summ['psnr_cell']:6.2f}",
        f"  SSIM                     输入原图: {summ_in['ssim']:6.4f}  →  恢复后: {summ['ssim']:6.4f}",
        "-" * 70,
        "【光斑质心 RMSE（px，相对目标参考图格内 COG）】",
        f"  全部有效子孔径           输入直接COG: {fget('cog_in_cent_rmse'):.4f}  →  网络恢复COG: {fget('cent_rmse'):.4f}  "
        f"(降低 {100*(1 - fget('cent_rmse_vs_cog_ratio')):.1f}%)",
        f"  缺失子孔径               输入直接COG: {fmiss('cog_in_cent_rmse_miss')}  →  网络恢复COG: {fmiss('cent_rmse_miss')}",
        f"  未缺失子孔径             输入直接COG: {fget('cog_in_cent_rmse_ok'):.4f}  →  网络恢复COG: {fget('cent_rmse_ok'):.4f}",
        f"  缺失子孔径占比           {fget('missing_frac')*100:.2f}%",
        "-" * 70,
        "【光通量一致性（目标各格严格等光通量）】",
        f"  格间光通量 CV (std/mean) 输入原图: {summ_in['flux_cv']:.4f}"
        f"  →  恢复后: {fget('flux_cv'):.4f}   (目标参考 ≈ 0)",
        f"  光通量相对误差           输入原图: {summ_in['flux_rel']:.4f}  →  恢复后: {summ['flux_rel']:.4f}",
        "-" * 70,
        "【波前残差 RMS（λ，去除 piston；由恢复图 COG 斜率经 Zernike 最小二乘重建）】",
        f"  不校正（参考波前幅值）   {fget('wave_zero'):.4f} λ",
        f"  输入图直接 COG           {fget('wave_cog_in'):.4f} λ",
        f"  网络恢复后 COG           {fget('wave_res'):.4f} λ",
        f"  相对不校正误差降低       {fget('wave_improve_vs_zero_pct'):.1f}%",
        f"  相对输入直接COG误差降低  {fget('wave_improve_vs_cog_pct'):.1f}%",
    ]
    if "wave_phys_res" in summ:
        lines += [
            "-" * 70,
            "【附：相对相位梯度物理真值 slope 的绝对波前残差 RMS（含目标光斑窗口截断底噪）】",
            f"  不校正 / 输入直接COG     {fget('wave_phys_zero'):.4f} / {fget('wave_phys_cog_in'):.4f} λ",
            f"  网络恢复后 COG           {fget('wave_phys_res'):.4f} λ",
        ]
    lines += [
        "-" * 70,
        f"  平均单样本推理延迟       {mean_lat_ms:.2f} ms（不含 CPU 数据读取）",
        "=" * 70,
    ]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(results_dir, "shack_test_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(results_dir, "shack_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if np.isfinite(v) else None) for k, v in summ.items()},
                  f, indent=2, ensure_ascii=False, allow_nan=False)

    # 逐样本 CSV
    rows = []
    names = names_all if len(names_all) == n else [str(i) for i in range(n)]
    for i in range(n):
        r = {"Sample": i, "Name": names[i], "Latency_ms": lat[i] * 1e3}
        for k, arr in per.items():
            r[k] = float(arr[i])
        r["Input_PSNR"] = float(m_in["psnr"][i])
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, "shack_samples.csv"), index=False)
    if args.save_preds == "always" or (args.save_preds == "auto" and len(P) <= 256):
        np.savez_compressed(os.path.join(results_dir, "shack_pred.npz"),
                            pred=P.astype(np.float32), true=T.astype(np.float32),
                            input=I.astype(np.float32), **{k: v for k, v in aux.items()
                                                          if k in ("missing", "cog_input", "centroid", "slope")})
    else:
        print(">>> 样本数较多或 --save_preds=never，跳过保存 shack_pred.npz（可加 --save_preds always 强制保存）")

    _plot_shack(P, T, I, per, geom, summ, results_dir, samples_dir, args, aux)


def _report_shack_unlabeled(P, I, geom, lat, mean_lat_ms, model_name,
                            results_dir, samples_dir, args, names_all):
    u = shack_unlabeled_stats(I, P, geom)
    keys = list(u.keys())
    mean_u = {k: float(np.nanmean(u[k])) if np.isfinite(u[k]).any() else float("nan") for k in keys}
    n = len(P)
    c = geom.cell_px
    valid_cells = (geom.layout["token_index_map"] >= 0)
    full_mask = np.repeat(np.repeat(valid_cells, c, axis=0), c, axis=1)
    outside_max = float(np.abs(P[:, 0][:, ~full_mask]).max()) if (~full_mask).any() else 0.0
    lines = [
        "=" * 70,
        "Shack-Hartmann 真实无标签原始帧 去噪与补全推理报告",
        f"模型: {model_name}   输入帧数: {n}   （无真值，报告恢复统计而非 RMSE）",
        "-" * 70,
        f"  输入格内光通量 CV        {mean_u['flux_cv_in']:.4f}（闪烁导致的强弱不均）",
        f"  输出格内光通量 CV        {mean_u['flux_cv_out']:.4f}（补全+归一后越接近 0 越均匀）",
        f"  低光通量格占比 (输入)    {mean_u['low_flux_frac']*100:.2f}%（<0.25×全图中位格通量）",
        f"  低光通量格补全成功率     {mean_u['filled_low_flux_frac']*100:.1f}%（输出恢复到输出中位格通量一半以上）",
        f"  光斑位移 RMS (输入/输出) {mean_u['disp_rms_in']:.3f} px → {mean_u['disp_rms_out']:.3f} px",
        f"  输入背景 MAD σ           {mean_u['input_bg_mad_sigma']:.5f}（归一化读数单位）",
        f"  光瞳外无效格输出最大值   {outside_max:.6f}（use_cell_mask=True 时应为 0）",
        f"  平均单样本推理延迟       {mean_lat_ms:.2f} ms",
        "-" * 70,
        f"  恢复结果已保存目录       {os.path.join(results_dir, 'shack_restored')}",
        "=" * 70,
    ]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(results_dir, "shack_real_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    save_dir = os.path.join(results_dir, "shack_restored")
    os.makedirs(save_dir, exist_ok=True)
    from PIL import Image
    names = names_all if len(names_all) == n else [f"frame_{i}" for i in range(n)]
    rows = []
    for i in range(n):
        stem = os.path.splitext(os.path.basename(names[i]))[0]
        np.save(os.path.join(save_dir, f"{stem}_restored.npy"), P[i, 0].astype(np.float32))
        u16 = np.clip(np.round(P[i, 0] * 65535.0), 0, 65535).astype(np.uint16)
        Image.fromarray(u16).save(os.path.join(save_dir, f"{stem}_restored_u16.png"))
        r = {"Sample": i, "Name": names[i], "Latency_ms": lat[i] * 1e3}
        for k in keys:
            r[k] = float(u[k][i])
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, "shack_real_stats.csv"), index=False)

    # 可视化前 num_visualize 帧：输入 | 恢复 | 差异
    for i in range(min(args.num_visualize, n)):
        vmax = max(float(P[i].max()), float(I[i].max()), 1e-3) * 1.05
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
        ax[0].imshow(I[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        ax[0].set_title(f"Input ({names[i]})")
        ax[1].imshow(P[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        ax[1].set_title(f"Restored (CV {u['flux_cv_in'][i]:.2f} → {u['flux_cv_out'][i]:.2f})")
        ax[2].imshow(P[i, 0] - I[i, 0], cmap="RdBu_r",
                     vmin=-0.5 * vmax, vmax=0.5 * vmax)
        ax[2].set_title("Restored - Input")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"real_sample_{i}.png"), dpi=150)
        plt.close()


def _plot_shack(P, T, I, per, geom, summ, results_dir, samples_dir, args, aux):
    N = geom.num_subap
    layout = geom.layout
    y0, x0 = geom.y0, geom.x0
    ccx = x0 + geom.cell_px / 2.0
    ccy = y0 + geom.cell_px / 2.0

    cp, fp = geom.centroids(P)
    ct, ft = geom.centroids(T)
    ci, fi = geom.centroids(I, subtract_floor=True)
    if aux.get("cog_input") is not None:
        ci_disp = np.asarray(aux["cog_input"], dtype=np.float64).reshape(len(P), N, 2)
    else:
        ci_disp = ci

    # 1) 质心位移真值 vs 预测散点（区分缺失/非缺失）
    m = np.asarray(aux["missing"]).reshape(len(P), N) > 0.5 if aux.get("missing") is not None \
        else np.zeros((len(P), N), dtype=bool)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, ax_i, label in zip(axes, (0, 1), ("dx (px)", "dy (px)")):
        t_v, p_v = ct[..., ax_i].ravel(), cp[..., ax_i].ravel()
        m_v = m.ravel()
        ax.scatter(t_v[~m_v], p_v[~m_v], s=5, alpha=0.3, color="#2563eb", label="Non-missing")
        ax.scatter(t_v[m_v], p_v[m_v], s=12, alpha=0.7, color="#dc2626", label="Missing in input")
        lim = max(float(np.abs(t_v).max()), float(np.abs(p_v).max()), 0.5) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"Target {label}")
        ax.set_ylabel(f"Restored COG {label}")
        ax.set_title(f"{label}: corr={np.corrcoef(t_v, p_v)[0,1]:.4f}")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "shack_scatter.png"), dpi=200)
    plt.close()

    # 2) 逐子孔径 RMSE：输入直接 COG vs 网络恢复 COG
    rmse_in = np.sqrt(np.mean((ci_disp - ct) ** 2, axis=(0, 2)))
    rmse_out = np.sqrt(np.mean((cp - ct) ** 2, axis=(0, 2)))
    miss_rate = m.mean(axis=0)
    plt.figure(figsize=(14, 4.8))
    k = np.arange(N)
    w = 0.42
    plt.bar(k - w / 2, rmse_in, w, label=f"Input COG (mean {rmse_in.mean():.3f} px)", color="#94a3b8")
    plt.bar(k + w / 2, rmse_out, w, label=f"Restored COG (mean {rmse_out.mean():.3f} px)", color="#dc2626", alpha=0.85)
    for j in range(N):
        if miss_rate[j] > 0.05:
            plt.axvline(j, color="#f59e0b", lw=0.5, alpha=0.25)
    plt.xlabel("Subaperture Index (yellow tint lines mark subapertures frequently missing)")
    plt.ylabel("COG RMSE (px)")
    plt.title("Per-Subaperture Centroid RMSE: Input COG vs Network-Restored COG")
    plt.legend()
    plt.grid(axis="y", linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "shack_rmse_per_subap.png"), dpi=200)
    plt.close()

    # 3) 波前残差基线对比柱状图
    labels = ["Uncorrected\n(zero corr.)", "Input direct\nCOG", "Restored image\nCOG (ours)"]
    vals = [summ.get("wave_zero", np.nan), summ.get("wave_cog_in", np.nan), summ.get("wave_res", np.nan)]
    plt.figure(figsize=(7.5, 5))
    bars = plt.bar(labels, vals, color=["#64748b", "#3b82f6", "#dc2626"], alpha=0.88, width=0.55)
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f} λ", ha="center", va="bottom", fontsize=10)
    plt.ylabel("Wavefront Residual RMS (λ, non-piston)")
    plt.title("Wavefront Residual: Baselines vs ShackRestoreNet")
    plt.grid(axis="y", linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "shack_wavefront_rms.png"), dpi=200)
    plt.close()

    # 4) 逐样本对比图
    fp_ratio_in = fi / np.maximum(np.median(fi, axis=1, keepdims=True), 1e-12)
    fp_ratio_out = fp / np.maximum(fp.mean(axis=1, keepdims=True), 1e-12)
    for i in range(min(args.num_visualize, len(P))):
        vmax = max(float(T[i].max()), 1e-3) * 1.08
        fig = plt.figure(figsize=(17, 10))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
        a0 = fig.add_subplot(gs[0, 0])
        a0.imshow(I[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a0.set_title(f"Input (Sample {i})")

        a1 = fig.add_subplot(gs[0, 1])
        a1.imshow(T[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a1.set_title("Target (phase-only, complete)")

        a2 = fig.add_subplot(gs[0, 2])
        a2.imshow(P[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a2.set_title(f"Restored (RMSE {per['cent_rmse'][i]:.3f} px)")

        a3 = fig.add_subplot(gs[1, 0])
        rmax = 0.25 * vmax
        im = a3.imshow(P[i, 0] - T[i, 0], cmap="RdBu_r", vmin=-rmax, vmax=rmax)
        a3.set_title("Restored - Target")
        plt.colorbar(im, ax=a3, fraction=0.046)

        a4 = fig.add_subplot(gs[1, 1])
        # 质心位移矢量（屏幕坐标：ylim 倒置后 dy>0 向屏幕下方指，与图像行方向一致）
        a4.quiver(ccx, ccy, ct[i, :, 0], ct[i, :, 1], angles="xy", scale_units="xy",
                  scale=0.04, color="#2563eb", width=0.004, label="Target shift")
        a4.quiver(ccx, ccy, cp[i, :, 0], cp[i, :, 1], angles="xy", scale_units="xy",
                  scale=0.04, color="#dc2626", width=0.003, alpha=0.8, label="Restored shift")
        if m[i].any():
            a4.scatter(ccx[m[i]], ccy[m[i]], s=110, facecolors="none", edgecolors="#f59e0b",
                       linewidths=1.6, label=f"Missing in input ({int(m[i].sum())})")
        a4.set_xlim(0, geom.image_size)
        a4.set_ylim(geom.image_size, 0)
        a4.set_aspect("equal")
        a4.set_title("COG Displacement Vectors (screen coords)")
        a4.legend(fontsize=8, loc="upper right")

        a5 = fig.add_subplot(gs[1, 2])
        kk = np.arange(N)
        a5.plot(kk, np.clip(fp_ratio_in[i], 0, 2.5), ".", ms=3, color="#64748b", alpha=0.6, label="Input flux/median (clip 2.5)")
        a5.plot(kk, fp_ratio_out[i], "-", lw=1.2, color="#dc2626", label="Restored flux/mean")
        a5.axhline(1.0, color="#2563eb", ls="--", lw=1, label="Target (ideal uniform)")
        a5.set_ylim(0, 2.6)
        a5.set_xlabel("Subaperture Index")
        a5.set_ylabel("Relative Flux")
        a5.set_title("Flux Equalization (input scattered → restored flat)")
        a5.legend(fontsize=8)
        a5.grid(True, linestyle=":", alpha=0.4)

        for a in (a0, a1, a2):
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()


def _plot_hartmann(P, T, results_dir, samples_dir, args, I):
    n = len(P)
    plt.figure(figsize=(7, 7))
    plt.scatter(T.flatten(), P.flatten(), s=6, alpha=0.25, color="#2563eb")
    lim = max(np.abs(T).max(), np.abs(P).max()) * 1.05
    plt.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="y = x")
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.xlabel("True Slope")
    plt.ylabel("Predicted Slope")
    plt.title("Hartmann Slopes: True vs Predicted")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "hartmann_scatter.png"), dpi=200)
    plt.close()

    p2 = P.reshape(n, -1, 2)
    t2 = T.reshape(n, -1, 2)
    rmse = np.sqrt(np.mean((p2 - t2) ** 2, axis=(0, 2)))
    plt.figure(figsize=(11, 4))
    plt.bar(np.arange(len(rmse)), rmse, color="#2563eb", alpha=0.85)
    plt.xlabel("Subaperture Index")
    plt.ylabel("RMSE")
    plt.title("RMSE per Subaperture")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "hartmann_rmse_per_subap.png"), dpi=200)
    plt.close()

    for i in range(min(args.num_visualize, n)):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        axes[0].imshow(I[i, 0], cmap="gray")
        axes[0].set_title("In-Focus PSF")
        axes[1].imshow(I[i, 1] if I.shape[1] > 1 else I[i, 0], cmap="gray")
        axes[1].set_title("Defocus PSF")
        for a in axes[:2]:
            a.axis("off")
        k = np.arange(p2.shape[1])
        axes[2].plot(k, t2[i, :, 0], "o", ms=3, label="True x", color="#16a34a")
        axes[2].plot(k, p2[i, :, 0], "x", ms=3, label="Pred x", color="#dc2626")
        axes[2].plot(k, t2[i, :, 1], "o", ms=3, label="True y", color="#2563eb")
        axes[2].plot(k, p2[i, :, 1], "x", ms=3, label="Pred y", color="#ea580c")
        axes[2].set_title(f"Sample {i} Slopes")
        axes[2].set_xlabel("Subaperture")
        axes[2].legend(fontsize=7, ncol=2)
        axes[2].grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()


def _plot_zernike(P, T, results_dir, samples_dir, args, I):
    n, m = P.shape
    rmse = np.sqrt(np.mean((T - P) ** 2, axis=0))
    plt.figure(figsize=(10, 4))
    plt.bar([f"Z{i}" for i in range(m)], rmse, color="#2563eb", alpha=0.85)
    plt.ylabel("RMSE")
    plt.title("Absolute RMSE per Zernike Mode")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "zernike_rmse_per_mode.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.scatter(T.flatten(), P.flatten(), s=8, alpha=0.25, color="#2563eb")
    lim = max(np.abs(T).max(), np.abs(P).max()) * 1.05
    plt.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="y = x")
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.xlabel("True Coefficients")
    plt.ylabel("Predicted Coefficients")
    plt.title("Global True vs Predicted Zernike Coefficients")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "zernike_scatter.png"), dpi=200)
    plt.close()

    for i in range(min(args.num_visualize, n)):
        plt.figure(figsize=(12, 4))
        x = np.arange(m)
        w = 0.35
        plt.bar(x - w / 2, T[i], w, label="True", alpha=0.85, color="#16a34a")
        plt.bar(x + w / 2, P[i], w, label="Pred", alpha=0.85, color="#dc2626")
        plt.title(f"Sample {i} Zernike Coefficients")
        plt.xlabel("Mode Index")
        plt.legend()
        plt.grid(axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
