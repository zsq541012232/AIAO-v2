# -*- coding: utf-8 -*-
"""标准测试集评估与推理延迟基准（`test.py` 的核心实现）。

职责边界：
- 复现训练时的测试集切分（优先 checkpoint meta.split_indices 与 saved_args），
  批量评估有标签指标并做逐样本延迟测试，输出 summary / CSV / JSON / npz 与标准测试图件；
- 展示级代表帧挑选与跨条件鲁棒性大图请用 `analyze.py`（hartmann / shack / transfer 子命令）；
- 真实无标签 Shack 帧推理（--task shack --data real）也在这里完成并保存恢复图。
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import (build_model_from_ckpt, explicit_cli, load_model_from_checkpoint,
                    parse_hartmann_sim_overrides, parse_img_scale,
                    parse_shack_sim_overrides)
from datasets import build_dataloaders
from metrics import (ShackGeometry, ZernikeSlopeBasis, mode_breakdown,
                     shack_batch_stats, shack_unlabeled_stats, sign_error_ratio,
                     slope_metrics, summarize_shack_stats, wavefront_rms)
from metrics.viz import (plot_hartmann_test_suite, plot_shack_test_suite,
                         plot_zernike_test_suite, plot_shack_full_comparison)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def add_test_args(p):
    p.add_argument("--task", choices=["hartmann", "zernike", "shack"], default="hartmann")
    p.add_argument("--data", choices=["real", "sim", "cache"], default=None)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--target_dir", type=str, default=None)
    p.add_argument("--val_dir", type=str, default=None)
    p.add_argument("--test_dir", type=str, default=None)
    p.add_argument("--val_target_dir", type=str, default=None)
    p.add_argument("--test_target_dir", type=str, default=None)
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
    p.add_argument("--no_cell_mask", action="store_true")
    p.add_argument("--img_scale", type=str, default=None)
    p.add_argument("--no_center", action="store_true")
    p.add_argument("--center_thr", type=float, default=None)
    p.add_argument("--extent", type=float, default=None)
    p.add_argument("--n_test", type=int, default=None)
    p.add_argument("--noise", type=float, default=None)
    p.add_argument("--defocus", type=float, default=None)
    p.add_argument("--wavefront", type=float, default=None)
    p.add_argument("--no_shift", action="store_true")
    p.add_argument("--no_log", action="store_true")
    p.add_argument("--sim_set", action="append", default=[])
    p.add_argument("--phase_mode", choices=["free", "turbulence"], default=None,
                   help="hartmann 仿真相位分布（默认沿用训练 checkpoint 配置）")
    p.add_argument("--num_visualize", type=int, default=10)
    p.add_argument("--save_preds", choices=["auto", "always", "never"], default="auto")
    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true")
    return p


def _pick(cli_val, saved_args, key, default):
    if cli_val is not None:
        return cli_val
    v = saved_args.get(key) if isinstance(saved_args, dict) else None
    return v if v is not None else default


def _mparam_outer(args, model_cfg, saved_args):
    if args.outer_radius is not None:
        return args.outer_radius
    return model_cfg.get("outer_radius", saved_args.get("outer_radius", 0.90))


def _struct_overrides(args):
    keys = ("num_subap", "cell_px", "outer_radius", "dim", "depth", "heads",
            "base_ch", "num_modes", "base_channels", "image_size")
    ov = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
    if args.no_cell_mask:
        ov["use_cell_mask"] = False
    return ov


def _measure_single_sample_latency(net, dataset, device, num_workers, n, max_samples=128):
    """用 batch_size=1 实测逐样本前向延迟（秒），返回长度 n 的数组。

    前 min(n, max_samples) 个样本逐一实测，超出 max_samples 的剩余样本取实测均值，
    避免把「整批耗时 / batch_size」伪装成逐样本延迟。
    """
    from torch.utils.data import DataLoader, Subset
    m = min(int(n), int(max_samples))
    if m <= 0:
        return np.zeros(max(int(n), 0), dtype=np.float64)
    sub = Subset(dataset, list(range(m)))
    loader = DataLoader(sub, batch_size=1, shuffle=False, num_workers=int(num_workers or 0))
    net.eval()
    times = []
    with torch.no_grad():
        it = iter(loader)
        first = next(it)
        imgs0 = first["input"] if isinstance(first, dict) else first[0]
        x0 = imgs0.to(device)
        for _ in range(3):
            _ = net(x0)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # 首帧单独计时后，接着遍历剩余 m-1 帧（避免重新迭代 DataLoader 多取第 1 帧）
        for x in [x0] + [
                (b["input"] if isinstance(b, dict) else b[0]).to(device) for b in it]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    lat = np.full(n, float(np.mean(times)), dtype=np.float64)
    lat[:len(times)] = times
    return lat


def run_test(args):
    results_dir = os.path.join(args.out_root, "results")
    samples_dir = os.path.join(results_dir, f"{args.task}_samples_plots")
    os.makedirs(samples_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    overrides = _struct_overrides(args)
    if args.weights:
        net, info = load_model_from_checkpoint(
            args.weights, device=device, task=args.task if explicit_cli("--task") else None,
            model_name=args.model, overrides=overrides)
        ckpt, model_name, model_cfg = info["ckpt"], info["model_name"], info["cfg"]
        saved_args = info["saved_args"]
        if not explicit_cli("--task") and info["task"]:
            args.task = info["task"]
            samples_dir = os.path.join(results_dir, f"{args.task}_samples_plots")
            os.makedirs(samples_dir, exist_ok=True)
        print(f">>> 加载权重: {args.weights}（task={args.task}, model={model_name}, model_config={model_cfg}）")
    else:
        net, model_name, model_cfg, _ = build_model_from_ckpt(
            {}, task=args.task, model_name=args.model, overrides=overrides)
        net = net.to(device).eval()
        ckpt, saved_args = None, {}
        print(">>> 警告：未提供 --weights，使用随机初始化网络（结果仅用于链路冒烟）")
    net.eval()

    data_mode = args.data or saved_args.get("data") or "sim"
    if args.task != "shack" and data_mode == "cache":
        raise ValueError(f"task={args.task} 不支持 data='cache'")
    prefixes = tuple(x for x in (_pick(args.prefixes, saved_args, "prefixes", "IFimg,DFimg")).split(",") if x)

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

    if args.task == "shack":
        img_scale_default = "auto" if data_mode == "real" else 1.0
        img_scale = parse_img_scale(args.img_scale, img_scale_default)
        sim_ov = parse_shack_sim_overrides(saved_args.get("sim_set", []) or [])
        sim_ov.update(parse_shack_sim_overrides(args.sim_set))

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
        # 非 shack 任务默认沿用训练保存的 img_scale（如 16-bit 的 65535 或 0=不缩放），显式 --img_scale 优先
        img_scale = parse_img_scale(args.img_scale, saved_args.get("img_scale", 255.0))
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
        if args.task == "hartmann" and data_mode == "sim":
            saved_sc = saved_meta.get("sim_config") if isinstance(saved_meta, dict) else None
            if isinstance(saved_sc, dict):
                default_pm = saved_sc.get("phase_mode") or "free"
                sim_ov = dict(saved_sc)
            else:
                # 旧 checkpoint（无 sim_config 与 phase_mode 记录）默认回到旧纯湍流测试池
                default_pm = ("turbulence" if ckpt is not None else "free")
                sim_ov = parse_hartmann_sim_overrides(saved_args.get("sim_set", []) or [])
            pm_saved = args.phase_mode or saved_args.get("phase_mode") or default_pm
            if pm_saved == "universal":
                pm_saved = "free"
            # 过滤早期草稿 checkpoint sim_config 中已废弃的字段，避免构造新配置报错
            from dataclasses import fields as dc_fields
            from datasets.simulate import HartmannSimConfig
            valid_keys = {f.name for f in dc_fields(HartmannSimConfig)}
            sim_ov = {k: v for k, v in sim_ov.items() if k in valid_keys}
            sim_ov["phase_mode"] = pm_saved
            for k_cli, v_cli in (("extent", args.extent), ("noise_std", args.noise),
                                 ("defocus", args.defocus), ("wavefront_rms_waves", args.wavefront),
                                 ("center_thr", args.center_thr)):
                if v_cli is not None:
                    sim_ov[k_cli] = v_cli
            if args.no_shift:
                sim_ov["shift"] = False
            if args.no_center:
                sim_ov["center"] = False
            sim_ov.update(parse_hartmann_sim_overrides(args.sim_set))
            kw["sim_config"] = sim_ov
            kw["phase_mode"] = sim_ov.get("phase_mode", default_pm)
            kw["eval_only"] = True
        data_dir = args.data_dir or saved_args.get("data_dir")
        _, _, test_loader, meta = build_dataloaders(
            args.task, data=data_mode, data_dir=data_dir,
            batch_size=batch_size, num_workers=num_workers, seed=seed,
            prefixes=prefixes, image_size=image_size, n_test=n_test,
            num_modes=_pick(args.num_modes, saved_args, "num_modes", 35),
            use_log_preprocess=not (args.no_log or saved_args.get("no_log", False)), **kw)

    preds, trues, imgs_all = [], [], []
    aux_all = {"missing": [], "cog_input": [], "centroid": [], "slope": []}
    names_all = []
    has_target = True
    batch_ms = []
    n_batch_samples = 0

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
                for k in aux_all:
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
            batch_ms.append((time.perf_counter() - t0) * 1e3)
            n_batch_samples += bs
            preds.append(out.cpu().numpy())
            imgs_all.append(imgs.numpy())
            if targets is not None:
                trues.append(targets.numpy())

    P = np.concatenate(preds, 0)
    I = np.concatenate(imgs_all, 0)
    T = np.concatenate(trues, 0) if has_target and trues else None
    aux = {k: np.concatenate(v, 0) for k, v in aux_all.items() if v}
    n = len(P)
    lat = _measure_single_sample_latency(net, test_loader.dataset, device, num_workers, n)
    mean_lat_ms = float(np.mean(lat) * 1e3)
    batch_per_sample_ms = (sum(batch_ms) / max(n_batch_samples, 1))
    print(f">>> 推理完成：{n} 个样本，batch=1 实测平均单样本延迟 {mean_lat_ms:.2f} ms，"
          f"批量摊薄耗时 {batch_per_sample_ms:.2f} ms/样本")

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

    lines = ["=" * 62, f"评估报告  task={args.task}  model={model_name}",
             f"输入通道: {prefixes}", f"测试样本: {n}", "-" * 62]
    basis_h, coefs_h, coords_h = None, None, None
    src_test = meta.get("sources_test") if isinstance(meta, dict) else None
    if src_test is not None and len(src_test) != n:
        src_test = None
    if args.task == "hartmann":
        from models.hartmann_geometry import build_circular_subap_coords
        num_sub_h = int(meta.get("num_subap") or model_cfg.get("num_subap") or P.shape[-1] // 2)
        coords_h = meta.get("coords")
        if coords_h is None:
            coords_h = build_circular_subap_coords(num_sub_h)
        basis_h = ZernikeSlopeBasis(
            coords_h, n_max=7, image_size=int(meta.get("image_size", image_size)),
            extent=float(meta.get("extent", _pick(args.extent, saved_args, "extent", 4.8))),
            sub_radius=meta.get("sub_radius"))
        rel, cos = slope_metrics(P, T)
        lines += [f"斜率 relRMSE          {rel:.4f}",
                  f"斜率 cos              {cos:.4f}",
                  f"输出形状              {P.shape}  (展平 [x0,y0,x1,y1,...])"]
        if src_test is not None and T is not None:
            src_arr = np.asarray(src_test)
            present = set(src_arr.tolist())
            ordered = [s for s in (meta.get("source_names") or sorted(present)) if s in present]
            src_rels = []
            lines.append("-" * 62)
            for sname in ordered:
                m = src_arr == sname
                r_s, c_s = slope_metrics(P[m], T[m])
                src_rels.append(r_s)
                lines.append(f"  [{sname}] relRMSE / cos  {r_s:.4f} / {c_s:.4f}  (n={int(m.sum())})")
            if src_rels:
                lines.append(f"跨相位族最差 relRMSE   {max(src_rels):.4f}")
        coefs = meta.get("coefs_test")
        if coefs is not None and len(coefs) == n:
            coefs_h = coefs
            total, per = wavefront_rms(P, coefs, basis_h)
            bd = mode_breakdown(per, basis_h.mode_n)
            zero, _ = wavefront_rms(np.zeros_like(P), coefs, basis_h)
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
            if src_test is not None:
                r["Source"] = str(src_test[i])
        else:
            r["MSE"] = float(np.mean((P[i] - T[i]) ** 2))
            r["Sign_Err"] = int(np.sum(np.sign(P[i]) * np.sign(T[i]) < 0))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, f"{args.task}_samples.csv"), index=False)

    if args.task == "hartmann":
        plot_hartmann_test_suite(P, T, I, results_dir, samples_dir, args.num_visualize,
                                 basis=basis_h, true_coefs=coefs_h, coords=coords_h)
    else:
        plot_zernike_test_suite(P, T, results_dir, samples_dir, args.num_visualize)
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

    plot_shack_test_suite(P, T, I, per, geom, summ, results_dir, samples_dir, args.num_visualize, aux)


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

    # 汇总式两列对比大图（复用公共展示模块）
    show_n = min(max(args.num_visualize, 1), 6, n)
    items = []
    for i in range(show_n):
        items.append(dict(input=I[i, 0], pred=P[i, 0], target=None,
                          banner=f"{names[i]}  |  光通量 CV：{u['flux_cv_in'][i]:.3f} → {u['flux_cv_out'][i]:.3f}"))
    plot_shack_full_comparison(items, os.path.join(results_dir, "shack_real_overview.png"),
                               title="真实原始帧去噪补全前后对比（无真值）")
