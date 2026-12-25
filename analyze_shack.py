# -*- coding: utf-8 -*-
"""Shack-Hartmann 子孔径阵列图像去噪补全（`--task shack`）专属实验分析脚本。

任务边界（与 PSF→斜率任务严格分开）：
- 本任务输入是**存在噪声、强闪烁与部分子孔径缺失/暗格的哈特曼整幅图像**，网络 `ShackRestoreNet`
  输出复原后的干净完整哈特曼图像。
- 本脚本**只加载 Shack 复原模型**，只在本任务内部比较「原始输入基线 vs 网络复原图」相对
  「本任务干净目标参考图」的差异，**不加载 PSF→斜率模型，也不做跨任务链路对比**。
- PSF→斜率任务（`HartmannFFNet`）请使用独立的 `analyze_hartmann.py`。

公共模块复用：
- 工程辅助（权重读取、批量推理、参数解析、代表样本挑选、JSON）：`analysis_common.py`
- 指标与几何：`metrics/shack.py`（Shack 专属）、`metrics/wavefront.py`（Zernike 公共尺）
- 所有绘图实现：`metrics/viz.py`（与 `test.py --task shack` 共用同一套公共图件）

示例：
    # 1) 仿真有真值：全幅对比 + 局部放大 + 整套统计分析图（指标分布/残差热力/斜率误差/Zernike）
    python analyze_shack.py --shack_weights weights/shack_best.pth --out_dir analysis_shack_out

    # 2) 真实无标签帧：自动切两列大图 + 无标签统计分布与斜率矢量对比
    python analyze_shack.py --shack_weights weights/shack_best.pth \
        --data real --data_dir path/to/raw_frames --img_scale auto --out_dir analysis_shack_real

    # 3) 成对真实数据（输入目录 + 干净参考目录，按文件名排序一一对应）
    python analyze_shack.py --shack_weights weights/shack_best.pth \
        --data real --data_dir raw_dir --target_dir clean_dir --out_dir analysis_shack_paired
"""
from __future__ import annotations

import argparse
import os
from dataclasses import fields

import numpy as np
import torch

from datasets import read_gray_scaled
from datasets.shack_sim import ShackSimConfig, simulate_sample
from metrics.shack import ShackGeometry, shack_batch_stats, shack_unlabeled_stats
from metrics.viz import (setup_cjk_font, plot_shack_full_comparison, plot_shack_local_zoom,
                         plot_metric_boxstrip_grid, plot_slope_quiver_panels,
                         shack_statistical_figures, PALETTE, tr)
from models.shack import ShackRestoreNet

from analysis_common import (parse_kv_overrides, parse_img_scale, load_checkpoint,
                             infer_batches, pick_representatives, save_json)


def parse_args():
    p = argparse.ArgumentParser(description="Shack-Hartmann 图像去噪补全任务专属实验分析与展示图生成")
    p.add_argument("--shack_weights", "--weights", dest="shack_weights", type=str, required=True,
                   help="ShackRestoreNet 权重 (.pth)")
    p.add_argument("--out_dir", type=str, default="analysis_shack_out", help="输出目录")
    p.add_argument("--data", choices=["sim", "real"], default="sim",
                   help="数据来源：sim 在线仿真（有真值）/ real 真实帧（默认无标签，给 --target_dir 则有参考）")
    p.add_argument("--data_dir", type=str, default=None, help="data=real 时的原始输入图片目录")
    p.add_argument("--target_dir", type=str, default=None,
                   help="可选：data=real 时的干净目标参考图目录（按文件名排序与输入目录一一对应）")
    p.add_argument("--img_scale", default="auto", help="real 图像缩放：auto 或数值字符串（如 255、65535、4095）")
    p.add_argument("--num_pool", type=int, default=48, help="统计候选池样本数（用于指标分布、误差统计与代表帧挑选）")
    p.add_argument("--num_show", type=int, default=3, help="全幅对比大图展示的行数")
    p.add_argument("--num_zoom", type=int, default=2, help="局部放大图的帧数")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--image_size", type=int, default=None, help="默认按 checkpoint model_config 恢复")
    p.add_argument("--cell_px", type=int, default=None, help="默认按 checkpoint model_config 恢复")
    p.add_argument("--num_subap", type=int, default=None, help="默认按 checkpoint model_config 恢复")
    p.add_argument("--outer_radius", type=float, default=None, help="默认按 checkpoint model_config 恢复")
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖 ShackSimConfig 仿真参数，如 --sim_set dropout_prob=0.05（可重复）")
    p.add_argument("--seed", type=int, default=300, help="候选池随机种子")
    p.add_argument("--no_zh", action="store_true", help="强制使用英文图注（默认自动检测中文字体）")
    p.add_argument("--dpi", type=int, default=160)
    return p.parse_args()


def load_shack_model(ckpt_path, device, args):
    ck, sd, mcfg, sa, meta = load_checkpoint(ckpt_path, device)
    cfg = dict(
        num_subap=int(args.num_subap or mcfg.get("num_subap") or sa.get("num_subap") or 148),
        cell_px=int(args.cell_px or mcfg.get("cell_px") or sa.get("cell_px") or 16),
        image_size=int(args.image_size or mcfg.get("image_size") or sa.get("image_size") or 256),
        outer_radius=float(args.outer_radius or mcfg.get("outer_radius") or sa.get("outer_radius") or 0.90),
        in_channels=int(mcfg.get("in_channels") or 1),
        base_ch=int(mcfg.get("base_ch") or (sa.get("base_ch") if sa.get("base_ch") else 32)),
        dim=int(mcfg.get("dim") or (sa.get("dim") or 128)),
        depth=int(mcfg.get("depth") or (sa.get("depth") or 6)),
        heads=int(mcfg.get("heads") or (sa.get("heads") or 4)),
        use_cell_mask=bool(mcfg.get("use_cell_mask", not sa.get("no_cell_mask", False))),
    )
    net = ShackRestoreNet(**cfg).to(device)
    net.load_state_dict(sd, strict=True)
    net.eval()
    geom = ShackGeometry(
        num_subap=cfg["num_subap"], cell_px=cfg["cell_px"], image_size=cfg["image_size"],
        outer_radius=cfg["outer_radius"], slope_per_px=meta.get("slope_per_px"),
        spot_fwhm_px=meta.get("spot_fwhm_px", 3.0))
    return net, ck, geom, meta, sa


def build_cfg_sim(geom, sa, extra_sim_set):
    names = {f.name for f in fields(ShackSimConfig)}
    sim_ov = parse_kv_overrides(sa.get("sim_set") or [], allowed=names)
    sim_ov.update(parse_kv_overrides(extra_sim_set, allowed=names))
    base = dict(image_size=geom.image_size, cell_px=geom.cell_px,
                num_subap=geom.num_subap, outer_radius=geom.outer_radius)
    base.update(sim_ov)
    return ShackSimConfig(**base)


def main():
    args = parse_args()
    zh = False if args.no_zh else None
    setup_cjk_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    net_s, ck_s, geom, meta_s, sa_s = load_shack_model(args.shack_weights, device, args)
    cfg_sim = build_cfg_sim(geom, sa_s, args.sim_set)
    B_pool = max(int(args.num_pool), 1)

    I = T = aux = None
    names = None
    labeled = False

    if args.data == "sim":
        samples = [simulate_sample(args.seed + i, cfg_sim) for i in range(B_pool)]
        I = np.stack([s["input"] for s in samples]).astype(np.float32)[:, None]
        T = np.stack([s["target"] for s in samples]).astype(np.float32)
        aux = dict(
            missing=np.stack([s["missing"] for s in samples]),
            cog_input=np.stack([s["cog_input"] for s in samples]),
            slope=np.stack([s["slope"] for s in samples]),
        )
        names = [f"sim_{args.seed + i}" for i in range(B_pool)]
        labeled = True
    else:
        if not args.data_dir or not os.path.isdir(args.data_dir):
            raise ValueError("data=real 需要通过 --data_dir 指定真实输入图像目录")
        from datasets.shack import IMG_EXTS
        files = sorted(f for f in os.listdir(args.data_dir)
                       if os.path.splitext(f)[1].lower() in IMG_EXTS)[:B_pool]
        if not files:
            raise FileNotFoundError(f"{args.data_dir} 中没有找到支持的图像文件")
        img_scale = parse_img_scale(args.img_scale, "auto")
        I = np.stack([read_gray_scaled(os.path.join(args.data_dir, f),
                                       img_scale=img_scale, image_size=geom.image_size)[0]
                      for f in files]).astype(np.float32)[:, None]
        names = files
        B_pool = len(I)
        if args.target_dir:
            tfiles = sorted(f for f in os.listdir(args.target_dir)
                            if os.path.splitext(f)[1].lower() in IMG_EXTS)[:len(files)]
            if len(tfiles) != len(files):
                raise ValueError(f"输入图像数({len(files)})与目标参考图数({len(tfiles)})不一致")
            T = np.stack([read_gray_scaled(os.path.join(args.target_dir, f),
                                           img_scale=img_scale, image_size=geom.image_size)[0]
                          for f in tfiles]).astype(np.float32)
            labeled = True

    P = infer_batches(net_s, I, device, args.batch_size).reshape(len(I), geom.image_size, geom.image_size)
    I2 = I.reshape(len(I), geom.image_size, geom.image_size)
    cp, fp = geom.centroids(P)
    ct, ft = (geom.centroids(T) if T is not None else (None, None))
    ci, fi = geom.centroids(I, subtract_floor=True)
    if aux is None:
        aux = dict(cog_input=ci)
    if "missing" not in aux:
        med_f = np.maximum(np.median(fi, axis=1, keepdims=True), 1e-12)
        aux["missing"] = (fi < 0.35 * med_f)
    m = np.asarray(aux["missing"]).reshape(len(I), geom.num_subap) > 0.5

    # ---- 1) 代表样本挑选（Shack 任务专属规则） ----
    if labeled:
        per = shack_batch_stats(P, T, geom, missing=aux["missing"], cog_input=aux["cog_input"],
                                input_img=I, slope_true=aux.get("slope"))
        records = []
        for i in range(len(I)):
            rec = dict(input=I2[i], pred=P[i], target=T[i], name=names[i], pool_idx=i,
                       n_miss=int(m[i].sum()), missing=m[i],
                       flux_cv_in=float(fp[i].std() / (fp[i].mean() + 1e-12)),
                       rmse_in=float(per["cog_in_cent_rmse"][i]), rmse_out=float(per["cent_rmse"][i]),
                       psnr_in=float(-10.0 * np.log10(max(np.mean((I2[i] - T[i]) ** 2), 1e-12))),
                       psnr_out=float(per["psnr"][i]))
            records.append(rec)
        n_med_target = float(np.median([r["n_miss"] for r in records]))
        selectors = [
            ("典型缺失水平", lambda r: abs(r["n_miss"] - n_med_target), "min"),
            ("高缺失率样本", lambda r: r["n_miss"], "max"),
            ("质心改善最大", lambda r: r["rmse_in"] - r["rmse_out"], "max"),
        ]
    else:
        u = shack_unlabeled_stats(I, P, geom)
        records = []
        for i in range(len(I)):
            rec = dict(input=I2[i], pred=P[i], target=None, name=names[i], pool_idx=i,
                       n_miss=int(m[i].sum()), missing=m[i],
                       flux_cv_in=float(u["flux_cv_in"][i]), flux_cv_out=float(u["flux_cv_out"][i]))
            records.append(rec)
        selectors = [
            ("典型缺失水平", lambda r: r["n_miss"], "median"),
            ("输入闪烁最强", lambda r: r["flux_cv_in"], "max"),
            ("光通量拉平改善最大", lambda r: r["flux_cv_in"] - r["flux_cv_out"], "max"),
        ]

    num_show = min(max(1, args.num_show), len(records))
    picked = pick_representatives(records, selectors[:num_show], num_show=num_show)

    # ---- 2) 展示级美图：全幅对比 + 局部放大 ----
    overview_items = []
    for r in picked:
        if labeled:
            banner = tr(
                f"{r['name']}（输入缺失 {r['n_miss']}/{geom.num_subap} 格）  |  "
                f"质心 RMSE：{r['rmse_in']:.2f} → {r['rmse_out']:.2f} px  |  PSNR：{r['psnr_in']:.1f} → {r['psnr_out']:.1f} dB",
                f"{r['name']} | centroid RMSE: {r['rmse_in']:.2f} → {r['rmse_out']:.2f} px | PSNR: {r['psnr_in']:.1f} → {r['psnr_out']:.1f} dB",
                zh)
        else:
            banner = tr(
                f"{r['name']}  |  光通量 CV：{r['flux_cv_in']:.3f} → {r['flux_cv_out']:.3f}  |  "
                f"低光通量估计弱格 {r['n_miss']} 个（仅示意）",
                f"{r['name']} | flux CV: {r['flux_cv_in']:.3f} → {r['flux_cv_out']:.3f}", zh)
        overview_items.append(dict(input=r["input"], pred=r["pred"], target=r["target"], banner=banner))

    overview_path = os.path.join(args.out_dir, "shack_overview.png")
    plot_shack_full_comparison(
        overview_items, overview_path, zh=zh, dpi=args.dpi,
        title=tr("哈特曼子孔径阵列去噪与补全效果对比（256 × 256 全幅）",
                 "Shack-Hartmann Denoising & Completion Overview", zh) if labeled else
        tr("真实哈特曼原始帧去噪补全前后对比", "Raw Shack Frame Restoration", zh))
    print(f">>> 已保存全幅对比大图: {overview_path}")

    zoom_files, zoom_infos = [], []
    for i in range(min(args.num_zoom, len(picked))):
        r = picked[i]
        zp = os.path.join(args.out_dir, f"shack_local_zoom_{i}.png")
        vmax = float(np.percentile((r["target"] if r["target"] is not None else r["pred"]).ravel(), 99.5))
        info = plot_shack_local_zoom(r["input"], r["pred"], r["missing"], zp,
                                     target_img=r["target"], geom=geom, vmax=vmax,
                                     zh=zh, dpi=args.dpi)
        info["source"] = r["name"]
        zoom_files.append(os.path.basename(zp))
        zoom_infos.append(info)
        print(f">>> 已保存局部放大图: {zp}")

    # ---- 3) 统计分析图套件（全部走 metrics/viz.py 公共图件） ----
    stat_files, stat_summary = [], {}
    if labeled:
        rep_pool_indices = [r["pool_idx"] for r in picked[:3]]
        st = shack_statistical_figures(
            P, T, I, geom, args.out_dir, per=per, aux=aux,
            rep_indices=rep_pool_indices, zh=zh, dpi=args.dpi, prefix="shack")
        stat_files = st["files"]
        stat_summary = st
    else:
        # 真实无标签帧：绘制无监督一致性指标分布与代表帧 COG 斜率矢量对比
        panels = [
            (tr("格间光通量 CV（越小越均匀）", "Flux CV", zh),
             [(tr("补全前", "Before", zh), u["flux_cv_in"], PALETTE["slate"]),
              (tr("补全后", "After", zh), u["flux_cv_out"], PALETTE["red"])], "flux CV"),
            (tr("光斑质心位移 RMS", "Centroid displacement RMS", zh),
             [(tr("补全前", "Before", zh), u["disp_rms_in"], PALETTE["slate"]),
              (tr("补全后", "After", zh), u["disp_rms_out"], PALETTE["red"])], tr("位移 RMS（px）", "px", zh)),
            (tr("低光通量格占比（输入）", "Low-flux cell fraction", zh),
             [(tr("输入", "Input", zh), u["low_flux_frac"], PALETTE["amber"])], tr("占比", "Fraction", zh)),
            (tr("低光通量格补全成功率", "Low-flux filling rate", zh),
             [(tr("成功率", "Rate", zh), u["filled_low_flux_frac"], PALETTE["teal"])], tr("比例", "Fraction", zh)),
        ]
        p_ud = os.path.join(args.out_dir, "shack_metric_distributions.png")
        plot_metric_boxstrip_grid(
            panels, p_ud, zh=zh, ncols=2, dpi=args.dpi,
            title=tr("真实无标签帧去噪补全一致性统计（无需真值的指标）",
                     "Unlabeled Restoration Consistency Statistics", zh),
            subtitle=tr("统计口径：光通量 CV、格内位移 RMS、低光通量格（<0.25×全图中位通量）占比与补全率",
                        "Unsupervised consistency metrics", zh))
        r0 = picked[0]["pool_idx"]
        p_uq = os.path.join(args.out_dir, "shack_slope_quiver.png")
        plot_slope_quiver_panels([
            (tr("原始帧直接 COG 斜率", "Raw direct COG slopes", zh), geom.coords,
             geom.cog_to_slopes(ci[r0:r0+1])[0].reshape(geom.num_subap, 2), m[r0]),
            (tr("复原图像 COG 斜率", "Restored COG slopes", zh), geom.coords,
             geom.cog_to_slopes(cp[r0:r0+1])[0].reshape(geom.num_subap, 2), m[r0]),
        ], p_uq, zh=zh, dpi=args.dpi,
            title=tr(f"真实代表帧 #{r0} 的 COG 斜率矢量（无真值，橙圈为估计弱格位置）",
                     f"Representative COG Slope Field (frame #{r0})", zh))
        stat_files = [p_ud, p_uq]
        stat_summary = {k: float(np.nanmean(v)) for k, v in u.items()}

    summary = {
        "task": "shack（含噪/强闪烁哈特曼图像去噪与补全）",
        "note": "本分析仅针对 Shack 图像复原任务内部（输入基线 vs 复原输出，相对本任务目标参考图），不涉及 PSF→斜率任务。",
        "weights": os.path.abspath(args.shack_weights),
        "data_mode": args.data,
        "labeled": bool(labeled),
        "num_pool_samples": int(len(I)),
        "pool_mean_metrics": stat_summary,
        "showcase": {
            "overview_image": os.path.basename(overview_path),
            "local_zoom_images": zoom_files,
            "local_zoom_details": zoom_infos,
            "shown_samples": [{k: v for k, v in r.items()
                               if k not in ("input", "pred", "target", "missing")} for r in picked],
        },
        "statistical_figures": [os.path.basename(f) for f in stat_files],
    }
    save_json(os.path.join(args.out_dir, "shack_analysis_summary.json"), summary)
    print(f"\n>>> Shack 去噪补全独立分析完成，全部结果已保存至: {os.path.abspath(args.out_dir)}")
    for f in [overview_path] + stat_files:
        print("    -", os.path.basename(f))


if __name__ == "__main__":
    main()
