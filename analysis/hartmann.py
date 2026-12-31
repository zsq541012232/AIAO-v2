# -*- coding: utf-8 -*-
"""PSF → 哈特曼子孔径斜率反演（`--task hartmann`，HartmannFFNet）专属实验分析脚本。

任务边界（与 Shack 图像去噪补全任务严格分开）：
- 本任务输入是**在焦 / 离焦 PSF 图像对**（不存在强闪烁导致的子孔径光斑缺失），网络 `HartmannFFNet`
  直接预测 N 个子孔径的 `(sx, sy)` 斜率（展平为 `[2N]`，`[x0,y0,x1,y1,...]`）。
- 标签斜率是无噪声、无强闪烁的理想相位梯度子孔径均值（仿真由 `datasets/simulate.py` 的相位梯度生成，
  实测由 `HSSlop*.txt` 给出）；本任务**输出就是斜率本身**，不是哈特曼整幅图像。
- 本脚本只加载 PSF→斜率模型与 PSF/斜率数据链路，**不加载 Shack 去噪补全模型、不 import Shack 数据仿真或
  ShackGeometry，也不与 Shack 任务做对比**。

公共模块复用：
- 工程辅助：`common`（checkpoint/runtime）（读 checkpoint、批量推理、参数解析、JSON 序列化）
- 公共斜率与 Zernike 打分尺：`metrics/wavefront.py`（`ZernikeSlopeBasis`、`slope_metrics`、`wavefront_errors_from_slopes`）
- 子孔径坐标几何：`models/hartmann_geometry.py`（`build_circular_subap_coords`）
- 所有绘图实现：`metrics/viz.py`（与 `test.py --task hartmann` 共用同一套公共图件）

示例：
    # 1) 仿真独立测试样本：PSF 展示大图 + 斜率五联误差 + 矢量场 + 2D 波前 + Zernike 模态 + 指标分布
    python analyze.py hartmann --weights weights/hartmann_best.pth --out_dir analysis_hartmann_out

    # 2) 实测 PSF 目录（IFimg* / DFimg* / HSSlop*.txt）
    python analyze.py hartmann --weights weights/hartmann_best.pth \
        --data real --data_dir path/to/hartmann_psf_data --img_scale 255 --out_dir analysis_hartmann_real

    # 3) 测试更强湍流 / 更大 PSF 噪声下的鲁棒性图件（不改网络结构）
    python analyze.py hartmann --weights weights/hartmann_best.pth \
        --wavefront 0.8 --noise 0.01 --out_dir analysis_hartmann_strong
"""
from __future__ import annotations

import os

import numpy as np
import torch

from datasets.simulate import make_simulated_dataset
from metrics.wavefront import ZernikeSlopeBasis, slope_metrics
from metrics.viz import setup_cjk_font, hartmann_statistical_figures
from models.hartmann_geometry import build_circular_subap_coords

from common import (load_model_from_checkpoint, parse_hartmann_sim_overrides,
                    parse_img_scale, infer_batches, save_json)


def add_hartmann_analysis_args(p):
    p.add_argument("--weights", "--hartmann_weights", dest="weights", type=str, required=True,
                   help="HartmannFFNet 权重 (.pth)")
    p.add_argument("--data", choices=["sim", "real"], default="sim",
                   help="sim 独立仿真测试（有真值系数）/ real 实测 PSF 与 HSSlop 斜率标签目录")
    p.add_argument("--data_dir", type=str, default=None, help="data=real 时的数据目录")
    p.add_argument("--out_dir", type=str, default="analysis_hartmann_out", help="输出目录")
    p.add_argument("--num_pool", type=int, default=64, help="测试样本数（用于指标分布与误差统计）")
    p.add_argument("--num_show", type=int, default=3, help="展示大图挑选的代表帧数（默认典型/最好/最难各一）")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--img_scale", type=str, default=None, help="real 图像缩放（默认沿用训练，缺省 255）")
    p.add_argument("--prefixes", type=str, default=None, help="real 图像前缀（默认沿用训练 IFimg,DFimg）")
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--extent", type=float, default=None, help="仿真视场半宽（默认沿用训练 4.8）")
    p.add_argument("--defocus", type=float, default=None, help="离焦相位幅值（默认沿用训练 4.0）")
    p.add_argument("--noise", type=float, default=None, help="PSF 探测器噪声 std（默认沿用训练）")
    p.add_argument("--wavefront", type=float, default=None, help="入射非 tilt 波前 RMS（λ，默认沿用训练 0.4）")
    p.add_argument("--center_thr", type=float, default=None, help="质心归中阈值比例（默认沿用训练 0.05）")
    p.add_argument("--no_center", action="store_true", help="仿真测试关闭光斑质心归中（测漂移鲁棒性）")
    p.add_argument("--no_shift", action="store_true", help="仿真测试关闭随机机械平移")
    p.add_argument("--phase_mode", choices=["free", "turbulence"], default=None,
                   help="仿真相位分布：默认沿用权重 checkpoint 配置（旧 checkpoint 默认 turbulence）")
    p.add_argument("--sim_set", action="append", default=[],
                   help="覆盖 HartmannSimConfig 字段，如 slope_rms_range='[0.4,30.0]'（可重复）")
    p.add_argument("--seed", type=int, default=2026, help="独立测试仿真随机种子（默认与训练 seed 错开）")
    p.add_argument("--no_zh", action="store_true", help="强制英文图注（默认自动检测中文字体）")
    p.add_argument("--dpi", type=int, default=170)
    return p


def run_hartmann_analysis(args):
    zh = False if args.no_zh else None
    setup_cjk_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    net, info = load_model_from_checkpoint(args.weights, device=device, task="hartmann")
    sa, meta_ck = info["saved_args"], info["meta"]
    num_subap = int(info["cfg"]["num_subap"])

    image_size = int(args.image_size or meta_ck.get("image_size") or sa.get("image_size") or 256)
    extent = float(args.extent if args.extent is not None else (meta_ck.get("extent") or sa.get("extent") or 4.8))
    defocus = float(args.defocus if args.defocus is not None else sa.get("defocus", 4.0))
    noise_std = float(args.noise if args.noise is not None else meta_ck.get("noise_std", sa.get("noise", 0.002)))
    wavefront = float(args.wavefront if args.wavefront is not None else sa.get("wavefront", 0.4))
    center = bool(meta_ck.get("center", not sa.get("no_center", False))) and not args.no_center
    center_thr = float(args.center_thr if args.center_thr is not None
                       else meta_ck.get("center_thr", sa.get("center_thr", 0.05)))
    shift = bool(meta_ck.get("shift", not sa.get("no_shift", False))) and not args.no_shift
    prefixes = tuple(x for x in (args.prefixes or sa.get("prefixes") or "IFimg,DFimg").split(",") if x)
    img_scale = parse_img_scale(args.img_scale, meta_ck.get("img_scale", sa.get("img_scale") or 255.0))

    coords = meta_ck.get("coords")
    if coords is None or len(coords) != num_subap:
        coords = build_circular_subap_coords(num_subap)
    coords = np.asarray(coords, dtype=np.float32)
    sub_radius = meta_ck.get("sub_radius")
    basis = ZernikeSlopeBasis(
        coords, n_max=7, image_size=image_size, extent=extent, sub_radius=sub_radius)

    true_coefs = None
    sources_pool = None
    pm_used = None
    if args.data == "sim":
        saved_sc = meta_ck.get("sim_config") if isinstance(meta_ck, dict) else None
        default_pm = ((saved_sc or {}).get("phase_mode")
                      or sa.get("phase_mode")
                      or ("turbulence" if "sim_config" not in meta_ck and "phase_mode" not in sa else "free"))
        if default_pm == "universal":
            default_pm = "free"
        pm = args.phase_mode or default_pm
        pm_used = pm
        n_pool = max(int(args.num_pool), 1)
        if pm == "turbulence":
            # 纯湍流走旧版生成函数（不经过 sim_config 分支），保证与旧模型测试池逐位一致
            sim_ov_t = parse_hartmann_sim_overrides(sa.get("sim_set") or [])
            sim_ov_t.update(parse_hartmann_sim_overrides(args.sim_set))
            leg_kw = dict(image_size=image_size, extent=extent, defocus=defocus,
                          noise_std=noise_std, wavefront_rms_waves=wavefront,
                          shift=shift, center=center, center_thr=center_thr,
                          num_subap=num_subap)
            for k in tuple(leg_kw):
                if k in sim_ov_t:
                    leg_kw[k] = sim_ov_t[k]
            X, Y, C, meta_sim = make_simulated_dataset(
                n_pool, seed=int(args.seed), phase_mode="turbulence", **leg_kw)
        else:
            sim_ov = dict(saved_sc) if isinstance(saved_sc, dict) else \
                parse_hartmann_sim_overrides(sa.get("sim_set") or [])
            from dataclasses import fields as dc_fields
            from datasets.simulate import HartmannSimConfig
            valid_keys = {f.name for f in dc_fields(HartmannSimConfig)}
            sim_ov = {k: v for k, v in sim_ov.items() if k in valid_keys}
            sim_ov["phase_mode"] = pm
            for k, v in (("extent", args.extent), ("defocus", args.defocus),
                         ("noise_std", args.noise), ("wavefront_rms_waves", args.wavefront),
                         ("center_thr", args.center_thr if args.center_thr is not None else None)):
                if v is not None:
                    sim_ov[k] = v
            if args.no_shift:
                sim_ov["shift"] = False
            if args.no_center:
                sim_ov["center"] = False
            sim_ov["image_size"] = image_size
            sim_ov["num_subap"] = num_subap
            sim_ov.update(parse_hartmann_sim_overrides(args.sim_set))
            X, Y, C, meta_sim = make_simulated_dataset(
                n_pool, seed=int(args.seed), sim_config=sim_ov)
            sources_pool = meta_sim.get("sources")
        I = X.numpy().astype(np.float32)            # [B, C, H, W]
        T = Y.numpy().astype(np.float32)            # [B, 2N]
        true_coefs = C.numpy().astype(np.float32)   # [B, K] 真值斜率投影的 n<=7 Zernike 系数
    else:
        if not args.data_dir or not os.path.isdir(args.data_dir):
            raise ValueError("data=real 需要通过 --data_dir 指定 PSF 数据目录（含 HSSlop*.txt）")
        from datasets.hartmann import HartmannDataset, get_indices_from_dir
        indices = sorted(get_indices_from_dir(args.data_dir))[:max(int(args.num_pool), 1)]
        if not indices:
            raise FileNotFoundError(f"{args.data_dir} 下没有找到 HSSlop*.txt 标签文件")
        ds = HartmannDataset(args.data_dir, indices, prefixes=prefixes, num_subap=num_subap,
                             image_size=image_size if image_size else None,
                             img_scale=img_scale, center=center, center_thr=center_thr)
        pairs = [ds[i] for i in range(len(ds))]
        I = torch.stack([p[0] for p in pairs]).numpy().astype(np.float32)
        T = torch.stack([p[1] for p in pairs]).numpy().astype(np.float32)
        image_size = int(I.shape[-1])

    P = infer_batches(net, I, device, args.batch_size)
    rel_g, cos_g = slope_metrics(P, T)

    summary_stat = hartmann_statistical_figures(
        P, T, I, coords, basis, args.out_dir, true_coefs=true_coefs,
        zh=zh, dpi=args.dpi, num_show=max(1, args.num_show))
    if sources_pool is not None and len(sources_pool) == len(T):
        src_arr = np.asarray(sources_pool)
        per_src = {}
        for sname in sorted(set(src_arr.tolist())):
            m = src_arr == sname
            r_s, c_s = slope_metrics(P[m], T[m])
            per_src[str(sname)] = dict(n=int(m.sum()), rel_rmse=r_s, cos=c_s)
        summary_stat["per_source"] = per_src
        if per_src:
            summary_stat["worst_src_rel"] = max(v["rel_rmse"] for v in per_src.values())

    summary = {
        "task": "hartmann（PSF 对在焦/离焦图像 → 无强闪烁哈特曼子孔径斜率）",
        "note": "本分析仅针对 PSF→斜率任务内部（网络输出斜率 vs 本任务标签斜率/真值 Zernike 系数），不涉及 Shack 图像复原任务。",
        "weights": os.path.abspath(args.weights),
        "data_mode": args.data,
        "num_test_samples": int(len(P)),
        "num_subap": int(num_subap),
        "sim_config": dict(phase_mode=pm_used, image_size=image_size, extent=extent, defocus=defocus,
                           noise_std=noise_std, wavefront=wavefront, center=center,
                           shift=shift, center_thr=center_thr, seed=int(args.seed)),
        "metrics": summary_stat,
        "reference_wavefront": (("真值子孔径斜率最小二乘投影到 n<=7 Zernike 基的系数（非 Zernike 残差保留在斜率标签中）"
                                 if pm_used != "turbulence" else "仿真真值 Zernike 系数 coefs")
                                if true_coefs is not None
                                else "标签斜率经 ZernikeSlopeBasis 最小二乘拟合的参考系数"),
    }
    save_json(os.path.join(args.out_dir, "hartmann_analysis_summary.json"), summary)

    print("\n" + "=" * 68)
    print(f"PSF→斜率任务独立分析完成（{args.data}，{len(P)} 个样本）")
    print("-" * 68)
    print(f"  斜率 relRMSE（全局口径）        {summary_stat['slope_rel_rmse']:.4f}")
    print(f"  斜率 cos（全局口径）            {summary_stat['slope_cos']:.4f}")
    print(f"  逐样本 relRMSE 均值 / cos 均值   {summary_stat['per_sample_rel_rmse_mean']:.4f} / {summary_stat['per_sample_cos_mean']:.4f}")
    print(f"  不校正基线波前残差 RMS          {summary_stat['wavefront_rms_uncorrected_waves']:.4f} λ")
    print(f"  预测斜率拟合波前残差 RMS        {summary_stat['wavefront_rms_pred_waves']:.4f} λ "
          f"（降低 {summary_stat['wavefront_reduction_pct']:.1f}%）")
    print("=" * 68)
    print(f">>> 全部图件与 JSON 已保存至: {os.path.abspath(args.out_dir)}")
    for f in summary_stat["files"]:
        print("    -", os.path.basename(f))


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="PSF → 哈特曼子孔径斜率反演（HartmannFFNet）独立实验分析")
    add_hartmann_analysis_args(p)
    args = p.parse_args(argv)
    return run_hartmann_analysis(args)


if __name__ == "__main__":
    main()
