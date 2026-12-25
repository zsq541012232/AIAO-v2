# -*- coding: utf-8 -*-
"""哈特曼去噪补全 & PSF→斜率链路的深度可视化与统一波前反演分析脚本。

与 `test.py` 的分工（避免功能重复）：
- `test.py`：面向**测试集批量指标统计**（自动复现 `split_indices`、均值/标准差、CSV/JSON、
  常规诊断图与无标签批量结果落盘），绘图统一调用 `metrics/viz.py`。
- `analyze_shack.py`：面向**论文/报告级单帧与少帧展示图**与**跨模型波前反演对比**：
  1) 自动挑选代表性样本，输出全幅「补全前 / 补全后 / 目标参考」大图与缺失格局部放大图
     （含光强剖面曲线和子孔径光通量柱状图）；真实无标签帧同样适用（自动两列模式）。
  2) 若同时提供 `--psf_weights`（PSF→子孔径斜率模型 `HartmannFFNet` 权重），在同一批湍流相位屏上
     同时跑「PSF→斜率网络」与「哈特曼图 → Shack 去噪补全 → COG 斜率」两条链路，把两组斜率投影到
     **同一个 `ZernikeSlopeBasis`** 上反演 Zernike 系数与二维波前分布（单位 λ），做同尺对比。

示例：
    # 1) 只看去噪补全展示图（仿真自动挑代表帧）
    python analyze_shack.py --shack_weights weights/shack_best.pth --out_dir analysis_out

    # 2) 真实无标签相机帧的去噪前后大图 + 缺失区域放大（自动识别 8/16-bit）
    python analyze_shack.py --shack_weights weights/shack_best.pth \
        --data real --data_dir path/to/frames --out_dir analysis_real

    # 3) PSF→斜率 与 Shack 去噪→COG 同波前联合反演对比
    python analyze_shack.py --shack_weights weights/shack_best.pth \
        --psf_weights weights/hartmann_best.pth --out_dir analysis_joint
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets.shack_sim import ShackSimConfig, simulate_sample, simulate_from_phase
from datasets.simulate import TurbulencePhaseScreen, _psf_from_phase, _to_image
from datasets.hartmann import center_psf
from datasets import read_gray_scaled
from metrics.shack import ShackGeometry
from metrics.wavefront import ZernikeSlopeBasis, wavefront_errors_from_slopes
from metrics.viz import (setup_cjk_font, scatter_true_vs_pred, summary_bar_chart,
                         per_index_bar_plot, plot_shack_full_comparison,
                         plot_shack_local_zoom, plot_wavefront_phase_and_residual,
                         plot_slope_quiver_panels)
from models.shack import ShackRestoreNet
from models.hartmann import HartmannFFNet
from models.hartmann_geometry import build_circular_subap_coords


def parse_args():
    p = argparse.ArgumentParser(description="Shack 去噪补全展示图 + PSF/哈特曼统一波前反演对比")
    p.add_argument("--shack_weights", type=str, required=True, help="ShackRestoreNet 权重 (.pth)")
    p.add_argument("--psf_weights", type=str, default=None,
                   help="可选：PSF→斜率模型 (HartmannFFNet) 权重；提供后启用同波前双链路波前反演对比")
    p.add_argument("--out_dir", type=str, default="analysis_out", help="输出目录")
    p.add_argument("--data", choices=["sim", "real"], default="sim",
                   help="shack 展示图的数据来源：sim 仿真（有目标）/ real 真实无标签帧")
    p.add_argument("--data_dir", type=str, default=None, help="data=real 时的图片目录")
    p.add_argument("--img_scale", default="auto", help="real 图像缩放：auto / 数值字符串（如 255、65535、4095）")
    p.add_argument("--num_pool", type=int, default=36, help="仿真候选池样本数（用于挑选代表帧）")
    p.add_argument("--num_show", type=int, default=3, help="全幅对比大图展示的行数")
    p.add_argument("--num_zoom", type=int, default=2, help="局部放大图的帧数")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--n_joint", type=int, default=16, help="联合波前反演对比采样的湍流相位屏帧数")
    p.add_argument("--wavefront_rms", type=float, default=None,
                   help="联合对比的入射波前非 tilt RMS（λ）；默认沿用 PSF 模型训练时的 --wavefront（0.4）")
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖 ShackSimConfig 参数，如 --sim_set dropout_prob=0.05（可重复）")
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--no_zh", action="store_true", help="强制使用英文图注（默认自动检测中文字体）")
    return p.parse_args()


def _parse_img_scale(v):
    if v is None or v == "auto":
        return "auto"
    f = float(v)
    return "auto" if f == 0 else f


def _parse_overrides(pairs):
    ov = {}
    for kv in pairs or []:
        if "=" not in kv:
            raise ValueError(f"--sim_set 需要 key=value 格式，收到 {kv}")
        k, v = kv.split("=", 1)
        try:
            ov[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            ov[k.strip()] = v
    return ov


def load_shack_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = dict(ck.get("model_config") or {}) if isinstance(ck, dict) else {}
    sa = ck.get("args") or {} if isinstance(ck, dict) else {}
    cfg = dict(
        num_subap=int(mcfg.get("num_subap") or sa.get("num_subap") or 148),
        cell_px=int(mcfg.get("cell_px") or sa.get("cell_px") or 16),
        image_size=int(mcfg.get("image_size") or sa.get("image_size") or 256),
        outer_radius=float(mcfg.get("outer_radius") or sa.get("outer_radius") or 0.90),
        in_channels=int(mcfg.get("in_channels") or 1),
        base_ch=int(mcfg.get("base_ch") or (sa.get("base_ch") if sa.get("base_ch") else 32)),
        dim=int(mcfg.get("dim") or (sa.get("dim") or 128)),
        depth=int(mcfg.get("depth") or (sa.get("depth") or 6)),
        heads=int(mcfg.get("heads") or (sa.get("heads") or 4)),
        use_cell_mask=bool(mcfg.get("use_cell_mask", not sa.get("no_cell_mask", False))),
    )
    net = ShackRestoreNet(**cfg).to(device)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, ck, cfg


def load_psf_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = dict(ck.get("model_config") or {}) if isinstance(ck, dict) else {}
    sa = ck.get("args") or {} if isinstance(ck, dict) else {}
    base_ch = mcfg.get("base_ch") or sa.get("base_ch") or 24
    num_subap = int(mcfg.get("num_subap") or sa.get("num_subap") or 148)
    in_ch = int(mcfg.get("in_channels") or 2)
    net = HartmannFFNet(num_subap=num_subap, in_channels=in_ch, base_ch=int(base_ch)).to(device)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, ck, dict(num_subap=num_subap, in_channels=in_ch, base_ch=int(base_ch))


@torch.no_grad()
def infer_batch(net, imgs_np, device, batch_size=8):
    outs = []
    for s in range(0, len(imgs_np), batch_size):
        x = torch.from_numpy(np.asarray(imgs_np[s:s+batch_size])).float().to(device)
        if x.ndim == 3:
            x = x[:, None]
        outs.append(net(x).cpu().numpy())
    return np.concatenate(outs, axis=0)


def pick_representatives(samples, num_show=3):
    """按「典型缺失 / 高缺失 / 大误差改善」挑选互不重复的样本（兼容无标签记录）。"""
    pool = list(samples)
    if not pool:
        return []
    has_t = "rmse_in" in pool[0]
    miss_counts = sorted(s["n_miss"] for s in pool)
    med_miss = miss_counts[len(miss_counts) // 2]

    def miss_tiebreak(s):
        return s["rmse_miss_in"] if has_t else s["flux_cv_in"]

    s_typ = min(pool, key=lambda s: abs(s["n_miss"] - med_miss) - 0.05 * miss_tiebreak(s))
    chosen = [s_typ]

    rest_cands = [s for s in pool if all(s is not c for c in chosen)]
    if num_show >= 2 and rest_cands:
        thresh = np.percentile([s["n_miss"] for s in pool], 75)
        band = [s for s in rest_cands if s["n_miss"] >= thresh]
        key_fn = ((lambda s: (s["n_miss"], s["rmse_miss_in"])) if has_t
                  else (lambda s: (s["n_miss"], s["flux_cv_in"])))
        chosen.append(max(band or rest_cands, key=key_fn))

    if num_show >= 3 and len(chosen) < num_show:
        rest3 = [s for s in pool if all(s is not c for c in chosen)]
        key3 = (lambda s: s["rmse_in"]) if has_t else (lambda s: s["flux_cv_in"])
        chosen.append(max(rest3, key=key3))

    for s in sorted(pool, key=(lambda s: (s["rmse_in"] - s["rmse_out"])) if has_t
                   else (lambda s: s["flux_cv_in"]), reverse=True):
        if len(chosen) >= num_show:
            break
        if all(s is not c for c in chosen):
            chosen.append(s)
    return chosen[:num_show]


def run_showcase(args, net_s, ck_s, geom, device, cfg_sim):
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    pool_samples = []

    if args.data == "sim":
        for i in range(args.num_pool):
            s = simulate_sample(args.seed + i, cfg_sim)
            pool_samples.append(s)
        imgs_in = np.stack([s["input"] for s in pool_samples])[:, None]
        targets = np.stack([s["target"] for s in pool_samples])
        names = [f"sim_{args.seed + i}" for i in range(len(pool_samples))]
    else:
        if not args.data_dir or not os.path.isdir(args.data_dir):
            raise ValueError("data=real 需要通过 --data_dir 指定真实图像目录")
        from datasets.shack import IMG_EXTS
        files = sorted(f for f in os.listdir(args.data_dir)
                       if os.path.splitext(f)[1].lower() in IMG_EXTS)
        files = files[:args.num_pool]
        if not files:
            raise FileNotFoundError(f"{args.data_dir} 中没有找到支持的图像文件")
        img_scale = _parse_img_scale(args.img_scale)
        raw_list = []
        for f in files:
            a, _ = read_gray_scaled(os.path.join(args.data_dir, f),
                                    img_scale=img_scale, image_size=geom.image_size)
            raw_list.append(a)
        imgs_in = np.stack(raw_list)[:, None].astype(np.float32)
        targets = None
        names = files

    preds = infer_batch(net_s, imgs_in, device, args.batch_size)
    cp, fp = geom.centroids(preds)
    ci_geom, fi = geom.centroids(imgs_in, subtract_floor=True)
    ct, ft = (geom.centroids(targets) if targets is not None else (None, None))

    records = []
    for i, s_in in enumerate(pool_samples if args.data == "sim" else [None] * len(imgs_in)):
        rec = dict(input=imgs_in[i, 0], pred=preds[i, 0], target=(targets[i] if targets is not None else None),
                   name=names[i], flux_cv_in=float(fi[i].std() / (fi[i].mean() + 1e-12)),
                   flux_cv_out=float(fp[i].std() / (fp[i].mean() + 1e-12)))
        if s_in is not None:
            rec["missing"] = np.asarray(s_in["missing"], dtype=bool)
        else:
            # 无标签时用低光通量阈值估计弱格（仅用于图上标注虚线框，不参与指标）
            med_f = float(np.median(fi[i]))
            rec["missing"] = (fi[i] < 0.35 * med_f)
        rec["n_miss"] = int(rec["missing"].sum())
        if ct is not None:
            diff_in = ci_geom[i] - ct[i]
            diff_out = cp[i] - ct[i]
            m = rec["missing"]
            rec["rmse_in"] = float(np.sqrt(np.mean(np.sum(diff_in ** 2, axis=1))))
            rec["rmse_out"] = float(np.sqrt(np.mean(np.sum(diff_out ** 2, axis=1))))
            rec["rmse_miss_in"] = float(np.sqrt(np.mean(np.sum(diff_in[m] ** 2, axis=1)))) if m.any() else 0.0
            rec["rmse_miss_out"] = float(np.sqrt(np.mean(np.sum(diff_out[m] ** 2, axis=1)))) if m.any() else 0.0
            banner = (f"{rec['name']}（缺失 {rec['n_miss']}/{geom.num_subap} 格）  |  "
                      f"光通量 CV：{rec['flux_cv_in']:.2f} → {rec['flux_cv_out']:.3f}  |  "
                      f"质心 RMSE：{rec['rmse_in']:.2f} → {rec['rmse_out']:.3f} px"
                      + (f"（缺失格 {rec['rmse_miss_in']:.2f} → {rec['rmse_miss_out']:.2f} px）" if m.any() else ""))
        else:
            banner = (f"{rec['name']}  |  光通量 CV：{rec['flux_cv_in']:.3f} → {rec['flux_cv_out']:.3f}  |  "
                      f"弱光/低通量格估计 {rec['n_miss']} 格（虚线框）")
        rec["banner"] = banner
        records.append(rec)

    picked = pick_representatives(records, args.num_show)
    overview_path = os.path.join(out_dir, "shack_overview.png")
    plot_shack_full_comparison(picked, overview_path, title=(
        "哈特曼子孔径阵列去噪与补全效果对比（256 × 256 全幅）"
        if args.data == "sim" else "真实原始帧去噪补全前后对比"))
    print(f">>> 已保存全幅对比大图: {overview_path}")

    zoom_infos = []
    zoom_dir = os.path.join(out_dir)
    for i in range(min(args.num_zoom, len(picked))):
        zp = os.path.join(zoom_dir, f"shack_local_zoom_{i}.png")
        r = picked[i]
        # 共用全幅色标观感：按该样本目标/输出上限归一色标
        vmax = float(np.percentile((r["target"] if r["target"] is not None else r["pred"]).ravel(), 99.5))
        info = plot_shack_local_zoom(r["input"], r["pred"], r["missing"], zp,
                                     target_img=r["target"], geom=geom, vmax=vmax)
        info["source"] = r["name"]
        zoom_infos.append(info)
        print(f">>> 已保存局部放大图: {zp}（示例格 #{info['cell_index']+1}）")

    summary = {
        "overview_image": os.path.basename(overview_path),
        "local_zoom_images": [f"shack_local_zoom_{i}.png" for i in range(len(zoom_infos))],
        "local_zoom_details": zoom_infos,
        "shown_samples": [
            {k: (v.tolist() if isinstance(v, np.ndarray) and k == "missing" else v)
             for k, v in r.items() if k not in ("input", "pred", "target", "missing")}
            for r in picked
        ],
    }
    with open(os.path.join(out_dir, "shack_showcase_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return records, picked


def run_joint_comparison(args, net_s, ck_s, geom, net_p, ck_p, psf_cfg, cfg_sim, device):
    """在同一批湍流相位屏下运行 PSF→斜率网络与 Shack 去噪补全链路，并统一做 Zernike 波前反演。"""
    sa_p = ck_p.get("args") or {}
    extent = float(sa_p.get("extent", 4.8))
    defocus = float(sa_p.get("defocus", 4.0))
    noise_std = float(sa_p.get("noise", 0.002))
    center = not bool(sa_p.get("no_center", False))
    center_thr = float(sa_p.get("center_thr", 0.05))
    w_rms = float(args.wavefront_rms if args.wavefront_rms is not None
                  else sa_p.get("wavefront", 0.4))

    sim = TurbulencePhaseScreen(image_size=256, extent=extent, n_max=7,
                                wavefront_rms_waves=w_rms, seed=args.seed)
    rng = np.random.default_rng(args.seed + 999)
    rho2 = np.minimum(sim.rho, 1.0) ** 2
    dph = defocus * (2.0 * rho2 - 1.0)

    # 1) 采样共同湍流相位屏并生成 PSF 对
    phis, coefs_true = [], []
    psf_in = []
    for _ in range(args.n_joint):
        phi, gx, gy, a_true = sim.sample()
        I1 = _to_image(_psf_from_phase(phi, sim.pupil), rng, noise_std)
        I2 = _to_image(_psf_from_phase(phi, sim.pupil, dph), rng, noise_std)
        if center:
            I1 = center_psf(I1, center_thr)
            I2 = center_psf(I2, center_thr)
        psf_in.append(np.stack([I1, I2]))
        phis.append(phi)
        coefs_true.append(a_true)
    coefs_true = np.stack(coefs_true)
    psf_in = np.stack(psf_in)

    # PSF→斜率网络推理 [N, 2N]（输出顺序为 build_circular_subap_coords 顺序）
    psf_outs = []
    with torch.no_grad():
        for s in range(0, len(psf_in), args.batch_size):
            x = torch.from_numpy(psf_in[s:s+args.batch_size]).float().to(device)
            psf_outs.append(net_p(x).cpu().numpy())
    S_psf = np.concatenate(psf_outs, axis=0)

    # 2) 同一相位屏生成 Shack 哈特曼图 → 去噪补全 → COG 斜率
    # 若 Shack 训练时的 outer_radius 与 PSF 坐标不一致，需重排/提示；两者默认均为 0.90 井字网格
    coords_psf = build_circular_subap_coords(psf_cfg["num_subap"], 0.90)
    coords_sh = geom.coords
    if (psf_cfg["num_subap"] != geom.num_subap) or (not np.allclose(coords_psf, coords_sh, atol=1e-4)):
        raise ValueError(
            f"两个模型的子孔径布局不一致（PSF num_subap={psf_cfg['num_subap']}，Shack num_subap={geom.num_subap}，"
            f"或 outer_radius 不同），无法在同一坐标系下直接对比斜率。")

    joint_basis = ZernikeSlopeBasis(coords_psf, n_max=7, image_size=256, extent=extent)
    S_true_lin = np.stack([joint_basis.G @ a for a in coefs_true])  # [N, 2N] 解析相位梯度标签

    sh_inputs, sh_targets, sh_missing, sh_s_true_phys, sh_cog_in = [], [], [], [], []
    for i, phi in enumerate(phis):
        s = simulate_from_phase(phi, extent=extent, seed=args.seed * 1000 + i, cfg=cfg_sim)
        sh_inputs.append(s["input"])
        sh_targets.append(s["target"])
        sh_missing.append(s["missing"])
        sh_s_true_phys.append(s["slope"].reshape(-1))
        sh_cog_in.append(s["cog_input"].reshape(-1))
    sh_inputs = np.stack(sh_inputs)
    sh_targets = np.stack(sh_targets)
    sh_missing = np.stack(sh_missing)

    P_rest = infer_batch(net_s, sh_inputs[:, None], device, args.batch_size)
    cp, _ = geom.centroids(P_rest)
    ct, _ = geom.centroids(sh_targets)
    S_cog_in = np.asarray(sh_cog_in) * geom.slope_per_px
    S_cog_out = geom.cog_to_slopes(cp)
    S_cog_tgt = geom.cog_to_slopes(ct)

    # 3) 统一经同一 ZernikeSlopeBasis 反演（剔除 piston 残差，单位 λ）
    methods = {
        "PSF": S_psf,
        "COG_IN": S_cog_in,
        "COG_OUT": S_cog_out,
        "COG_TARGET": S_cog_tgt,
    }
    errs = wavefront_errors_from_slopes(methods, joint_basis, ref_coefs=coefs_true)
    uncorr = wavefront_errors_from_slopes(
        {"zero": np.zeros_like(S_psf)}, joint_basis, ref_coefs=coefs_true)["zero"]

    print("\n" + "=" * 72)
    print(f"同一波前下双链路波前反演对比（{args.n_joint} 帧，实际入射非 piston 波前 RMS={uncorr['rms']:.4f} λ）")
    print("-" * 72)
    print(f"  不校正基线（零斜率）                {uncorr['rms']:.4f} λ")
    rows_cn = [
        ("PSF→斜率网络 (HartmannFFNet)", "PSF"),
        ("原始哈特曼图直接 COG", "COG_IN"),
        ("Shack 去噪补全后 COG", "COG_OUT"),
        ("干净目标参考图直接 COG (参考上限)", "COG_TARGET"),
    ]
    for label, key in rows_cn:
        e = errs[key]
        red_in = 100.0 * (1.0 - e["rms"] / uncorr["rms"]) if uncorr["rms"] > 1e-12 else 0.0
        print(f"  {label:<36} {e['rms']:.4f} λ  (较不校正降低 {red_in:.1f}%)")
    print("=" * 72)

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    disp_labels = {
        "PSF": "PSF 斜率网络反演",
        "COG_IN": "原始图直接 COG 反演",
        "COG_OUT": "去噪补全后 COG 反演",
    }

    # 3.1 选「三条链路表现都有代表性」的一帧做空间波前分布图（取去噪后 COG 残差中位数帧）
    med_rms = float(np.median(errs["COG_OUT"]["rms_per_sample"]))
    rep_idx = int(np.argmin(np.abs(errs["COG_OUT"]["rms_per_sample"] - med_rms)))
    mc = []
    for label, key in (("PSF 斜率网络", "PSF"), ("原始图直接 COG", "COG_IN"), ("去噪补全后 COG", "COG_OUT")):
        mc.append((label, errs[key]["coefs"][rep_idx], errs[key]["rms_per_sample"][rep_idx]))
    plot_wavefront_phase_and_residual(
        coefs_true[rep_idx], mc, joint_basis,
        os.path.join(out_dir, "joint_wavefront_maps.png"),
        title=f"同一入射波前的多链路波前反演（代表样本 #{rep_idx}，单位 λ，已去 piston）")

    # 3.2 全批波前残差 RMS 柱状图
    bar_labels = ["不校正\n(零斜率)", "PSF→斜率\n网络", "原始哈特曼图\n直接 COG", "去噪补全后\nCOG"]
    summary_bar_chart(
        bar_labels, [uncorr["rms"], errs["PSF"]["rms"], errs["COG_IN"]["rms"], errs["COG_OUT"]["rms"]],
        out_path=os.path.join(out_dir, "joint_wavefront_rms_bars.png"),
        title=f"{args.n_joint} 帧平均波前残差 RMS 对比（非 piston，单位 λ）")

    # 3.3 逐 Zernike 模态 RMSE（非 piston 模态）
    keep = joint_basis.mode_n > 0
    n_modes = int(keep.sum())
    series = [
        ("PSF 斜率网络", errs["PSF"]["per_mode_rmse"][keep], "#3b82f6"),
        ("原始图直接 COG", errs["COG_IN"]["per_mode_rmse"][keep], "#94a3b8"),
        ("去噪补全后 COG", errs["COG_OUT"]["per_mode_rmse"][keep], "#dc2626"),
    ]
    per_index_bar_plot(series, out_path=os.path.join(out_dir, "joint_per_mode_rmse.png"),
                       xlabels=[f"{i+1}" for i in range(n_modes)],
                       title="非 piston Zernike 模态重建 RMSE 对比（同一参考波前）",
                       xlabel="非 piston Zernike 模态序号（按 Noll 顺序，1/2 为 x/y-tilt）", ylabel="RMSE (λ)")

    # 3.4 斜率散点对比（统一相对解析相位梯度斜率 S_true_lin）
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, (title_s, key) in zip(axes, (("PSF→斜率网络", "PSF"), ("原始图直接 COG（红点=缺失格）", "COG_IN"), ("去噪补全后 COG（红点=原缺失格）", "COG_OUT"))):
        s_pred = S_psf if key == "PSF" else methods[key]
        m_flat = sh_missing.reshape(-1) if key in ("COG_IN", "COG_OUT") else None
        scatter_true_vs_pred(s_pred, S_true_lin, ax=ax, mask=m_flat, title=title_s,
                             xlabel="解析相位梯度斜率真值", ylabel="估计斜率")
    fig.suptitle(f"各链路输出斜率与解析相位梯度真值的散点对比（{args.n_joint} 帧）", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "joint_slope_scatter.png"), dpi=180)
    plt.close(fig)

    # 3.5 代表帧的斜率矢量场对比（原始 COG 面板圈出缺失子孔径位置）
    quiver_panels = [
        ("解析相位梯度斜率真值", coords_psf, S_true_lin[rep_idx].reshape(-1, 2), None),
        ("PSF→斜率网络", coords_psf, S_psf[rep_idx].reshape(-1, 2), None),
        ("原始哈特曼图直接 COG", coords_psf, S_cog_in[rep_idx].reshape(-1, 2), sh_missing[rep_idx]),
        ("去噪补全后哈特曼图 COG", coords_psf, S_cog_out[rep_idx].reshape(-1, 2), sh_missing[rep_idx]),
    ]
    plot_slope_quiver_panels(quiver_panels, os.path.join(out_dir, "joint_slope_quiver.png"),
                             title=f"代表样本 #{rep_idx} 的子孔径斜率矢量场对比（橙圈标出输入中缺失的子孔径位置）")

    summary = {
        "n_joint": int(args.n_joint),
        "wavefront_rms_setting_waves": w_rms,
        "rep_frame_index": rep_idx,
        "uncorrected_rms_waves": uncorr["rms"],
        "methods": {
            key: {"rms_waves": errs[key]["rms"],
                  "reduction_vs_uncorrected_pct": 100.0 * (1 - errs[key]["rms"] / uncorr["rms"]),
                  "breakdown": errs[key]["breakdown"]}
            for key in ("PSF", "COG_IN", "COG_OUT", "COG_TARGET")
        },
        "note": "全部斜率统一投影到同一个 ZernikeSlopeBasis；斜率单位为 rad/归一化光瞳半径。"
                "Shack 的 COG 斜率经标定增益 slope_per_px 换算，包含子孔径方形像素窗口截断带来的少量尺度差异。",
        "files": ["joint_wavefront_maps.png", "joint_wavefront_rms_bars.png",
                  "joint_per_mode_rmse.png", "joint_slope_scatter.png", "joint_slope_quiver.png"],
    }
    with open(os.path.join(out_dir, "joint_wavefront_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f">>> 联合波前反演对比图与 JSON 已保存至 {out_dir}")


def main():
    args = parse_args()
    zh = False if args.no_zh else None
    setup_cjk_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    net_s, ck_s, cfg_s = load_shack_model(args.shack_weights, device)
    geom = ShackGeometry(
        num_subap=cfg_s["num_subap"], cell_px=cfg_s["cell_px"], image_size=cfg_s["image_size"],
        outer_radius=cfg_s["outer_radius"])
    sim_ov = _parse_overrides((ck_s.get("args") or {}).get("sim_set") or [])
    sim_ov.update(_parse_overrides(args.sim_set))
    cfg_sim = ShackSimConfig(image_size=geom.image_size, cell_px=geom.cell_px,
                             num_subap=geom.num_subap, outer_radius=geom.outer_radius, **sim_ov)

    run_showcase(args, net_s, ck_s, geom, device, cfg_sim)

    if args.psf_weights:
        net_p, ck_p, psf_cfg = load_psf_model(args.psf_weights, device)
        run_joint_comparison(args, net_s, ck_s, geom, net_p, ck_p, psf_cfg, cfg_sim, device)


if __name__ == "__main__":
    main()
