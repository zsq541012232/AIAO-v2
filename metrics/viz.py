# -*- coding: utf-8 -*-
"""统一可视化模块：公共绘图原语 + 两个独立任务各自的实验分析图件。

本模块按「**公共底层原语 / 各任务独立图件**」分层组织：

1. **公共底层原语（各任务共用）**：字体与中英文自适应、英寸绝对坐标排版、真值-预测散点、
   逐索引/汇总柱状图、箱线+散点分布图（`plot_metric_boxstrip_grid`）。
2. **公共斜率与 Zernike 打分尺图件（各任务传入自己的预测与参考独立调用，互不混合）**：
   `plot_slope_scatter_error`（散点+残差分布+光瞳误差热力+径向分布+CDF 五联分析）、
   `plot_slope_quiver_panels`（斜率矢量场）、`plot_wavefront_phase_and_residual`（2D 波前与残差）、
   `plot_zernike_modal_analysis`（逐模态 RMSE + 径向阶分解）。
3. **Shack 图像去噪补全任务专属图件**（`plot_shack_*` / `shack_statistical_figures`）：
   全幅对比大图、缺失格局部放大图、残差热力对比图、光通量/质心/PSNR 等复原指标分布图。
4. **Hartmann PSF→斜率任务专属图件**（`plot_hartmann_psf_showcase` / `hartmann_statistical_figures`）：
   PSF 对与斜率矢量展示大图、斜率误差分布与 Zernike 模态重建精度图。

`test.py` 与 `analyze_shack.py` / `analyze_hartmann.py` 均直接复用上述公共实现，不各自维护重复代码。
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.cm as mcm
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle, Circle

from .wavefront import (mode_breakdown, per_subaperture_slope_error, slope_metrics,
                        wavefront_errors_from_slopes)

PALETTE = {
    "blue": "#2563eb",
    "red": "#dc2626",
    "slate": "#94a3b8",
    "dark_slate": "#475569",
    "teal": "#0d9488",
    "amber": "#d97706",
    "purple": "#7c3aed",
    "green": "#16a34a",
    "orange": "#ea580c",
}


def _style_ax(ax, grid_axis="both", grid_alpha=0.28):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.8, alpha=grid_alpha, color="#64748b")
    ax.tick_params(labelsize=9.5)

# ===========================================================================
# 字体与中英文自适应
# ===========================================================================
_CJK_STATE = None

_CJK_FONT_FILES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]


def setup_cjk_font():
    """注册系统可用的中文字体并设置到 matplotlib，返回是否可用。"""
    global _CJK_STATE
    if _CJK_STATE is not None:
        return _CJK_STATE
    found_names = []
    for fp in _CJK_FONT_FILES:
        if os.path.isfile(fp):
            try:
                fm.fontManager.addfont(fp)
            except Exception:
                pass
    for f in fm.fontManager.ttflist:
        if any(k in f.name for k in ("CJK", "WenQuanYi", "SimHei", "YaHei", "PingFang", "Source Han")):
            found_names.append(f.name)
    # 去重且保持优先级（CJK 优先于 Serif）
    ordered = []
    for name in sorted(set(found_names), key=lambda s: ("Serif" in s, s)):
        if name not in ordered:
            ordered.append(name)
    plt.rcParams["font.sans-serif"] = ordered + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _CJK_STATE = bool(ordered)
    return _CJK_STATE


def tr(zh_s, en_s, zh=None):
    """根据中文字体可用性返回中文或英文文案。"""
    use_zh = setup_cjk_font() if zh is None else bool(zh)
    return zh_s if use_zh else en_s


# ===========================================================================
# 基础通用原语：散点 / 逐索引柱 / 汇总柱（供三类任务共用）
# ===========================================================================
def scatter_true_vs_pred(pred, target, out_path=None, mask=None, ax=None,
                         title=None, xlabel=None, ylabel=None, dpi=200, zh=None,
                         mask_label=None, normal_label=None):
    """真值 vs 预测散点图（支持 1D 数组、展平斜率或 [B,N,2] 双分量向量）。

    - `mask`（bool，与 `target` 同维可展平，或 [N] 子孔径掩膜自动对齐）非空时，
      普通点用蓝色、掩膜点用红色分开画；`mask_label` / `normal_label` 可自定义图例文案；
    - `ax` 给定时只画进该坐标轴（适合拼接多联图），否则新建画布并保存到 `out_path`。
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    is_2d_vec = (p.ndim == 3 and p.shape[-1] == 2)

    if ax is None:
        if is_2d_vec:
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
            own_fig = fig
        else:
            fig, ax = plt.subplots(figsize=(6.5, 6))
            own_fig = fig
            axes = [ax]
    else:
        axes = [ax]
        own_fig = None

    def _draw_one(a, pv, tv, mv, ttl, xl, yl):
        pv, tv = pv.ravel(), tv.ravel()
        has_mask = mv is not None and bool(np.asarray(mv).any())
        if mv is None:
            mv = np.zeros(tv.shape, dtype=bool)
        else:
            mv = np.asarray(mv).ravel().astype(bool)
            if mv.size != tv.size:
                if tv.size % mv.size == 0:
                    mv = np.repeat(mv, tv.size // mv.size)
                else:
                    mv = np.zeros(tv.shape, dtype=bool)
                    has_mask = False
        has_red = has_mask and mv.any()
        if (~mv).any():
            a.scatter(tv[~mv], pv[~mv], s=7 if has_red else 5, alpha=0.38 if has_red else 0.28,
                      color=PALETTE["blue"], edgecolors="none",
                      label=(normal_label or tr("未缺失/普通格", "Non-missing", zh)) if has_mask else None)
        if has_red:
            a.scatter(tv[mv], pv[mv], s=14, alpha=0.78, color=PALETTE["red"],
                      edgecolors="none",
                      label=mask_label or tr("输入中缺失的子孔径", "Missing in input", zh))
        lim = max(float(np.percentile(np.abs(tv), 99.5)) * 1.25,
                  float(np.percentile(np.abs(pv), 99.5)) * 1.25, 1e-4)
        a.plot([-lim, lim], [-lim, lim], color="#334155", ls="--", lw=1.1, label="y = x")
        a.axhline(0, color="#94a3b8", lw=0.6); a.axvline(0, color="#94a3b8", lw=0.6)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        corr = float(np.corrcoef(tv, pv)[0, 1]) if tv.size > 1 and tv.std() > 1e-12 and pv.std() > 1e-12 else 1.0
        rmse = float(np.sqrt(np.mean((pv - tv) ** 2)))
        a.set_xlabel(xl or tr("真值", "True", zh))
        a.set_ylabel(yl or tr("预测", "Predicted", zh))
        head = f"{ttl}  " if ttl else ""
        a.set_title(f"{head}corr={corr:.4f}, RMSE={rmse:.4g}".strip(), fontsize=11, fontweight="bold")
        _style_ax(a)
        a.legend(fontsize=8.5, loc="upper left", framealpha=0.9, edgecolor="none")

    if is_2d_vec:
        for i, (nm, sym) in enumerate((("x 分量", "dx (px)"), ("y 分量", "dy (px)"))):
            title_i = (f"{title} · {nm}" if title else tr(f"质心位移 {sym}", f"{sym}", zh))
            _draw_one(axes[i], p[..., i], t[..., i], mask, title_i, sym, f"Pred {sym}")
    else:
        ttl = title or tr("真值 vs 预测", "True vs Predicted", zh)
        _draw_one(axes[0], p, t, mask, ttl, xlabel, ylabel)

    if own_fig is not None:
        own_fig.tight_layout()
        own_fig.savefig(out_path, dpi=dpi)
        plt.close(own_fig)


def per_index_bar_plot(series, out_path=None, ax=None, xlabels=None, miss_freq=None,
                       title=None, xlabel=None, ylabel=None, rotate_labels=0, dpi=200):
    """逐子孔径 / 逐模态多系列柱状图。

    Args:
        series: `[(图例名, 一维数值数组, 颜色), ...]`
        miss_freq: 可选 [N] 缺失频率或布尔掩膜（>0.05 的位置画淡黄色背景竖带提示常缺失格）
    """
    own_fig = ax is None
    if own_fig:
        n = len(np.asarray(series[0][1]).ravel())
        fig, ax = plt.subplots(figsize=(max(10.0, min(16.0, n * 0.09 + 2)), 4.8))
    n = len(np.asarray(series[0][1]).ravel())
    x = np.arange(n)
    k = len(series)
    w = min(0.8 / max(k, 1), 0.42)
    offsets = (np.arange(k) - (k - 1) / 2.0) * w

    if miss_freq is not None:
        mf = np.asarray(miss_freq).ravel()
        for j in range(n):
            if mf[j] > 0.05:
                ax.axvspan(j - 0.5, j + 0.5, color="#f59e0b", alpha=0.10, lw=0)
    for off, (label, vals, color) in zip(offsets, series):
        ax.bar(x + off, np.asarray(vals).ravel(), w, label=label, color=color, alpha=0.88)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(x)
    if xlabels is not None:
        ax.set_xticklabels([str(s) for s in xlabels], rotation=rotate_labels, fontsize=8)
    elif n > 40:
        ax.set_xticks(x[::max(1, n // 15)])
        ax.set_xlabel(xlabel or "")
    ax.set_xlabel(xlabel or tr("子孔径 / 模态序号", "Subaperture / Mode Index", None))
    ax.set_ylabel(ylabel or "RMSE")
    if title:
        ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(fontsize=9)

    if own_fig:
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)


def summary_bar_chart(labels, values, out_path=None, ax=None, title=None, ylabel=None,
                      unit="λ", colors=None, zh=None, dpi=200):
    """波前残差/指标汇总柱状对比图（柱顶标注数值）。"""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(labels) + 1.5), 4.8))
    vals = [float(v) for v in values]
    cols = colors or ["#64748b", "#3b82f6", "#dc2626", "#16a34a", "#9333ea"][:len(labels)]
    bars = ax.bar(range(len(labels)), vals, color=cols[:len(labels)], alpha=0.88, width=0.56)
    finite_vals = [v for v in vals if np.isfinite(v)]
    top = max(finite_vals, default=1.0) * 1.22
    ax.set_ylim(0, top if top > 0 else 1.0)
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            txt = f"{v:.4f} {unit}".strip() if unit else f"{v:.4f}"
            ax.text(b.get_x() + b.get_width() / 2, v + (top * 0.01), txt,
                    ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel(ylabel or tr(f"非 piston 残差 RMS（{unit}）", f"Residual RMS ({unit})", zh))
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    if own_fig:
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)


# ===========================================================================
# Shack-Hartmann 图像展示图（全幅对比 + 缺失格局部放大）
# ===========================================================================
def _inch_ax(fig, fig_w, fig_h, x_in, y_top_in, w_in, h_in):
    return fig.add_axes([x_in / fig_w, (fig_h - y_top_in - h_in) / fig_h,
                         w_in / fig_w, h_in / fig_h])


def _inch_text(fig, fig_w, fig_h, x_in, y_top_in, s, **kw):
    return fig.text(x_in / fig_w, (fig_h - y_top_in) / fig_h, s, **kw)


def _text_units(s):
    """估算字符串宽度单位（中文按 1、西文按 0.55 倍字号宽计）。"""
    lines = str(s).split("\n")
    return max(sum(1.0 if ord(ch) > 127 else 0.55 for ch in ln) for ln in lines) if lines else 1.0


def _wrap_text_if_wide(s, max_w_in, fontsize, wrap_sep="；"):
    s = str(s)
    if wrap_sep and wrap_sep in s and "\n" not in s and _text_units(s) * fontsize / 72.0 > max_w_in:
        parts = [p.strip() for p in s.split(wrap_sep) if p.strip()]
        if len(parts) == 2:
            return parts[0] + wrap_sep + "\n" + parts[1]
    return s


def _inch_fit_text(fig, fig_w, fig_h, y_top_in, s, max_w_in, fontsize=11, min_fs=8.0,
                   wrap_sep=None, **kw):
    """居中绘制标题/副标题，超宽时先按分隔符折行，再自动缩字号，绝不溢出画布。"""
    s = _wrap_text_if_wide(s, max_w_in, fontsize, wrap_sep=wrap_sep)
    lines = s.split("\n")
    units = max(_text_units(ln) for ln in lines)
    est_w = units * fontsize / 72.0
    if est_w > max_w_in:
        fontsize = max(min_fs, fontsize * (max_w_in / est_w) * 0.98)
    line_h_in = fontsize * 1.35 / 72.0
    for i, ln in enumerate(lines):
        y_top = y_top_in + i * (line_h_in + 0.04)
        fig.text(0.5, (fig_h - y_top) / fig_h, ln, ha="center", va="center", fontsize=fontsize, **kw)
    return len(lines), (y_top_in + (len(lines) - 1) * (line_h_in + 0.04) + line_h_in / 2)


def plot_shack_full_comparison(items, out_path, vmax=None, cmap="inferno", title=None,
                               dpi=150, zh=None):
    """生成「去噪补全前 / 去噪补全后 / 干净目标参考图」全幅对比大图。

    Args:
        items: 列表，每项为 dict：
            - `input` [H, W]、``pred`` [H, W]：必需
            - ``target`` [H, W] 或 None：全为 None 时自动只画两列（无标签真实帧也适用）
            - ``banner`` str（可选）：每行上方的统计条文字；不给则用 `label` 字段
        vmax: 统一色标上限；None 时自动取目标图（或恢复图）99.5% 分位。
    """
    has_t = any(it.get("target") is not None for it in items)
    cols = 3 if has_t else 2
    col_titles = [tr("去噪补全前（原始输入）", "Before (Raw Input)", zh),
                  tr("去噪补全后（网络输出）", "After (Restored)", zh)]
    if has_t:
        col_titles.append(tr("干净目标参考图", "Clean Target Reference", zh))

    if vmax is None:
        ref_imgs = [np.asarray(it["target"] if it.get("target") is not None else it["pred"]).ravel()
                    for it in items]
        vmax = float(np.percentile(np.concatenate(ref_imgs), 99.5)) or 1.0

    nrows = len(items)
    S = 2.95
    tops = [1.72 + r * (S + 0.72) for r in range(nrows)]
    last_img_bottom = tops[-1] + S
    FIG_W, FIG_H = 11.5, last_img_bottom + 1.45
    DPI = dpi
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    fig.patch.set_facecolor("white")

    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.40,
               title or tr("哈特曼子孔径阵列去噪与补全效果对比", "Shack-Hartmann Denoising & Completion", zh),
               ha="center", va="center", fontsize=20, fontweight="bold")

    xs = [0.62, 4.30, 7.98][:cols]
    for c, ct in enumerate(col_titles):
        _inch_text(fig, FIG_W, FIG_H, xs[c] + S / 2, 0.96, ct,
                   ha="center", va="center", fontsize=15, fontweight="bold")

    im = None
    for r, (it, top) in enumerate(zip(items, tops)):
        banner = it.get("banner") or str(it.get("label", f"Sample {r}"))
        _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, top - 0.28, banner,
                   ha="center", va="center", fontsize=11.2, color="#1a1a1a",
                   bbox=dict(boxstyle="round,pad=0.38", facecolor="#eef3f8", edgecolor="none"))
        keys = ["input", "pred"] + (["target"] if has_t else [])
        for c, key in enumerate(keys):
            arr = it[key] if it.get(key) is not None else it["pred"]
            ax = _inch_ax(fig, FIG_W, FIG_H, xs[c], top, S, S)
            im = ax.imshow(np.asarray(arr), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cccccc"); sp.set_linewidth(0.8)

    cax = fig.add_axes([3.0 / FIG_W, 0.68 / FIG_H, 5.5 / FIG_W, 0.20 / FIG_H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(tr("归一化光强（所有子图统一色标）", "Normalized Intensity (shared scale)", zh), fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_shack_local_zoom(input_img, pred_img, missing, out_path, target_img=None,
                          geom=None, vmax=None, zh=None, dpi=150, title=None):
    """单帧缺失子孔径局部放大图：64×64 区域 + 光强剖面 + 32×32 特写 + 格内光通量柱状图。

    Args:
        input_img, pred_img: [H, W] 补全前与补全后图像（[0,1] 归一化量级）
        missing:             [N] bool/0-1 缺失标记（按 `geom.y0/x0` 或默认布局顺序）
        target_img:          可选 [H, W] 干净目标图；None 时不画参考列，适用于真实无标签帧
        geom:                `ShackGeometry` 实例（不给则按 148 子孔径默认几何构建）
        返回 dict：包含本图选中的示例子孔径序号 `cell_index`、质心位移与窗口位置 `window`。
    """
    if geom is None:
        from .shack import ShackGeometry
        geom = ShackGeometry()
    y0s, x0s = geom.y0, geom.x0
    H, W = input_img.shape
    cell_px = int(geom.cell_px)
    cp = int(cell_px / 2.0)
    use_t = target_img is not None
    missing = np.asarray(missing).ravel() > 0.5

    imgs = [np.asarray(input_img), np.asarray(pred_img)] + ([np.asarray(target_img)] if use_t else [])
    vmax = float(vmax) if vmax is not None else max(float(np.percentile(t.ravel(), 99.5)) for t in imgs)

    # 自动选含缺失格较多的 crop 窗口（大小 = 4*cell_px）
    win_sz = 4 * cell_px
    best_w, best_score = (max(0, H // 2 - win_sz // 2), max(0, W // 2 - win_sz // 2)), -1e9
    for wy in range(cell_px, max(cell_px + 1, H - win_sz - cell_px + 1), cell_px):
        for wx in range(cell_px, max(cell_px + 1, W - win_sz - cell_px + 1), cell_px):
            cnt = sum(1 for y0, x0, m in zip(y0s, x0s, missing)
                      if m and wy <= int(y0) + cp < wy + win_sz and wx <= int(x0) + cp < wx + win_sz)
            rdist = np.hypot(wy + win_sz / 2 - H / 2, wx + win_sz / 2 - W / 2)
            score = -abs(cnt - 2) * 3 - rdist * 0.02
            if score > best_score:
                best_score, best_w = score, (wy, wx)
    wy, wx = int(best_w[0]), int(best_w[1])
    miss_keys = [k for k in range(len(y0s))
                 if wy <= y0s[k] + cp < wy + win_sz and wx <= x0s[k] + cp < wx + win_sz and missing[k]]

    if miss_keys:
        mk = int(miss_keys[0])
    else:
        # 窗口内没有缺失格时选最靠近窗口中心的有效子孔径做剖面展示
        in_win = [k for k in range(len(y0s))
                  if wy <= y0s[k] + cp < wy + win_sz and wx <= x0s[k] + cp < wx + win_sz]
        mk = min(in_win, key=lambda k: np.hypot(y0s[k] - wy, x0s[k] - wx)) if in_win else 0
    my0, mx0 = int(y0s[mk]), int(x0s[mk])
    prof_y = int(np.clip(my0 + cp, 0, H - 1))

    # 示例格 COG 相对格中心的偏移（不依赖 geom 额外开关，直接算局部一阶矩）
    yy_l, xx_l = np.mgrid[0:cell_px, 0:cell_px]
    c_off = (cell_px - 1) / 2.0

    def local_cog(arr):
        cell = np.maximum(arr[my0:my0+cell_px, mx0:mx0+cell_px], 0.0)
        tot = cell.sum() + 1e-12
        return float((xx_l * cell).sum() / tot - c_off), float((yy_l * cell).sum() / tot - c_off)

    ci = local_cog(imgs[0])
    co = local_cog(imgs[1])
    ct_off = local_cog(imgs[2]) if use_t else None

    FIG_W, FIG_H = (14.2 if use_t else 11.8), 7.85
    dpi = min(dpi, 150)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.36,
               title or tr("缺失子孔径局部放大：补全、去噪与光通量拉平（青色虚线框 = 缺失子孔径）",
                           "Missing Subaperture Zoom (cyan dashed boxes = missing in input)", zh),
               ha="center", va="center", fontsize=15.5, fontweight="bold")

    n_img_cols = 3 if use_t else 2
    S2 = 2.25
    step = 2.63
    x_sq = [0.55 + i * step for i in range(n_img_cols)]
    x_side = x_sq[-1] + S2 + 0.62
    w_side = FIG_W - x_side - 0.50

    c_titles = ([tr("去噪补全前", "Before", zh), tr("去噪补全后", "After", zh)]
                + ([tr("目标参考", "Target", zh)] if use_t else []))
    use_zh_flag = setup_cjk_font() if zh is None else bool(zh)
    if use_zh_flag:
        cog_txt = (f"示例格 #{mk+1} 质心位移(px)：前 ({ci[0]:+.2f}, {ci[1]:+.2f}) → 后 ({co[0]:+.2f}, {co[1]:+.2f})"
                   + (f"（目标 ({ct_off[0]:+.2f}, {ct_off[1]:+.2f})）" if ct_off else ""))
        tag_lbl = "缺失子孔径" if use_t else "低光通量估计弱格"
        sub_banner = f"框选区域内{tag_lbl} {len(miss_keys)} 个  |  {cog_txt}"
    else:
        cog_txt = (f"Cell #{mk+1} COG shift (px): in ({ci[0]:+.2f}, {ci[1]:+.2f}) -> out ({co[0]:+.2f}, {co[1]:+.2f})"
                   + (f" (target {ct_off[0]:+.2f}, {ct_off[1]:+.2f})" if ct_off else ""))
        tag_lbl = "Missing cells" if use_t else "Estimated low-flux cells"
        sub_banner = f"{tag_lbl} in window: {len(miss_keys)}  |  {cog_txt}"
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.93, sub_banner,
               ha="center", va="center", fontsize=10.8, color="#1a1a1a",
               bbox=dict(boxstyle="round,pad=0.34", facecolor="#eef3f8", edgecolor="none"))

    # Row A: crops + profile
    rowA_top = 1.50
    for c, arr in enumerate(imgs):
        ax = _inch_ax(fig, FIG_W, FIG_H, x_sq[c], rowA_top, S2, S2)
        ax.imshow(arr[wy:wy+win_sz, wx:wx+win_sz], cmap="inferno", vmin=0, vmax=vmax,
                  interpolation="nearest", extent=[wx, wx+win_sz, wy+win_sz, wy])
        for k in miss_keys:
            ax.add_patch(Rectangle((int(x0s[k]), int(y0s[k])), cell_px, cell_px, fill=False,
                                   edgecolor="#00e5ff", linestyle="--", linewidth=1.7))
        ax.axhline(prof_y, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.9)
        ax.set_title(c_titles[c] + f"（{win_sz}×{win_sz}）", fontsize=11.5, fontweight="bold", pad=7)
        ax.tick_params(labelsize=8.5)

    axp = _inch_ax(fig, FIG_W, FIG_H, x_side, rowA_top, w_side, S2)
    xs_p = np.arange(wx, wx + win_sz)
    axp.plot(xs_p, imgs[0][prof_y, wx:wx+win_sz], "o-", color="#8c8c8c", ms=3, lw=1.2,
             label=tr("补全前输入", "Before", zh))
    axp.plot(xs_p, imgs[1][prof_y, wx:wx+win_sz], "s-", color="#e63946", ms=3, lw=1.5,
             label=tr("补全后输出", "After", zh))
    if use_t:
        axp.plot(xs_p, imgs[2][prof_y, wx:wx+win_sz], "-", color="#2a9d8f", lw=2.2,
                 label=tr("目标参考", "Target", zh))
    if my0 < prof_y + 1:
        axp.axvspan(mx0, mx0 + cell_px - 1, color="#00bcd4", alpha=0.13)
    prof_lbl = "示例缺失格" if use_t else "示例弱格"
    axp.set_title(tr(f"{prof_lbl} #{mk+1} 第 {prof_y} 行光强剖面",
                     f"Intensity Profile of Cell #{mk+1} (row {prof_y})", zh),
                  fontsize=11, fontweight="bold", pad=7)
    axp.grid(alpha=0.25, linestyle="--")
    axp.legend(fontsize=9, loc="upper left", framealpha=0.92)
    axp.tick_params(labelsize=9)
    axp.set_ylim(bottom=0)

    # Row B: 2x cell_px close-up + flux bars
    rowB_top = rowA_top + S2 + 0.72
    sub_sz = 2 * cell_px
    cy0, cx0 = my0 - cell_px // 2, mx0 - cell_px // 2
    cy0, cx0 = int(np.clip(cy0, 0, H - sub_sz)), int(np.clip(cx0, 0, W - sub_sz))
    for c, arr in enumerate(imgs):
        ax = _inch_ax(fig, FIG_W, FIG_H, x_sq[c], rowB_top, S2, S2)
        ax.imshow(arr[cy0:cy0+sub_sz, cx0:cx0+sub_sz], cmap="inferno", vmin=0, vmax=vmax,
                  interpolation="nearest", extent=[cx0, cx0+sub_sz, cy0+sub_sz, cy0])
        ax.add_patch(Rectangle((mx0, my0), cell_px, cell_px, fill=False,
                               edgecolor="#00e5ff", linestyle="--", linewidth=1.6))
        ax.set_title(tr(f"示例格 #{mk+1} 特写（{sub_sz}×{sub_sz}）",
                        f"Cell #{mk+1} Close-up ({sub_sz}×{sub_sz})", zh), fontsize=10.5)
        ax.set_xticks([]); ax.set_yticks([])

    axp2 = _inch_ax(fig, FIG_W, FIG_H, x_side, rowB_top, w_side, S2)
    cell_ids = [k for k in range(len(y0s))
                if wy <= y0s[k] + cp < wy + win_sz and wx <= x0s[k] + cp < wx + win_sz]
    xpos = np.arange(len(cell_ids))

    def cell_sum(arr):
        return np.array([arr[int(y0s[k]):int(y0s[k])+cell_px, int(x0s[k]):int(x0s[k])+cell_px].sum()
                         for k in cell_ids])

    fin, fout = cell_sum(imgs[0]), cell_sum(imgs[1])
    ftg = cell_sum(imgs[2]) if use_t else None
    scale = (ftg.mean() if (ftg is not None and ftg.mean() > 0)
             else (fout.mean() if fout.mean() > 0 else 1.0))
    kseries = 3 if use_t else 2
    w = 0.27 if use_t else 0.36
    off = np.arange(kseries) - (kseries - 1) / 2.0
    axp2.bar(xpos + off[0] * w, fin / scale, width=w, color="#9aa0a6", label=tr("补全前", "Before", zh))
    axp2.bar(xpos + off[1] * w, fout / scale, width=w, color="#e63946", label=tr("补全后", "After", zh))
    if use_t:
        axp2.bar(xpos + off[2] * w, ftg / scale, width=w, color="#2a9d8f", label=tr("目标参考", "Target", zh))

    labels = [f"{k+1}*" if missing[k] else str(k + 1) for k in cell_ids]
    axp2.set_xticks(xpos)
    axp2.set_xticklabels(labels, fontsize=8.5)
    for i, k in enumerate(cell_ids):
        if missing[k]:
            axp2.get_xticklabels()[i].set_color("#00838f")
            axp2.get_xticklabels()[i].set_fontweight("bold")
    axp2.set_xlabel(tr("窗口内子孔径编号（青色加粗带 * = 输入中缺失）", "Cell index (* = missing in input)", zh),
                    fontsize=9.5)
    axp2.set_ylabel(tr("格内总光通量（相对均值）", "Cell Flux (rel. mean)", zh), fontsize=9.5)
    ymax_bar = max(1.6, float(max((fin / scale).max(), (fout / scale).max())) * 1.18)
    axp2.set_ylim(0, ymax_bar * 1.18)
    axp2.set_title(tr("窗口内各子孔径光通量：闪烁与缺失被拉平", "Subaperture Flux Equalization", zh),
                   fontsize=11.5, fontweight="bold", pad=7)
    axp2.grid(axis="y", alpha=0.25, linestyle="--")
    axp2.legend(fontsize=9, loc="upper center", ncol=kseries, framealpha=0.92)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return dict(cell_index=mk, window=(wx, wy, win_sz), profile_row=prof_y,
                cog_in=ci, cog_out=co, cog_target=ct_off)


def plot_shack_local_zoom_gallery(samples, out_dir, prefix="shack_local_zoom", max_items=2,
                                  target_key="target", geom=None, zh=None, dpi=150):
    """对多帧样本批量输出局部放大图（配合自动挑样本逻辑）。"""
    paths = []
    for i, s in enumerate(samples[:max_items]):
        out_path = os.path.join(out_dir, f"{prefix}_{i}.png")
        vmax = float(np.percentile(np.concatenate([s["input"].ravel(), s["pred"].ravel()] +
                   ([s[target_key].ravel()] if s.get(target_key) is not None else [])), 99.5))
        info = plot_shack_local_zoom(s["input"], s["pred"], s["missing"], out_path,
                                     target_img=s.get(target_key), geom=geom,
                                     vmax=vmax, zh=zh, dpi=dpi)
        paths.append((out_path, info))
    return paths


# ===========================================================================
# 波前相位分布（2D 波前反演图）与斜率矢量可视化（hartmann / shack 共用）
# ===========================================================================
def plot_wavefront_phase_and_residual(true_coefs, method_coefs, basis, out_path,
                                      remove_tilt=False, dpi=150, zh=None, title=None,
                                      true_title=None, subtitle=None):
    """2D 波前展示图：上排为参考与候选斜率拟合的 2D 波前相位（λ），下排为相对参考的残差分布。

    Args:
        true_coefs:   [K] 参考 Zernike 系数（波长单位）
        method_coefs: ``[(名称, coefs [K] 或 None, rms_waves float 或 None), ...]``
        basis:        `ZernikeSlopeBasis`
        true_title:   左上角真值波前标题（默认「入射真值波前」）
        subtitle:     副标题说明（可自定义参考来源，例如「参考 = 目标参考图 COG 斜率拟合」）
    """
    ncols = len(method_coefs) + 1
    keep = basis.mode_n > (1 if remove_tilt else 0)
    t_c = np.asarray(true_coefs, dtype=np.float64).ravel()
    true_phi = basis.wavefront_map(t_c, remove_piston=True, remove_tilt=remove_tilt)
    # 裁剪到光瞳圆周围 ±1.12 半径区域，避免视场 extent 留白过多
    lin = np.linspace(-basis.extent, basis.extent, basis.image_size)
    idx_keep = np.where(np.abs(lin) <= 1.12)[0]
    i0, i1 = int(idx_keep[0]), int(idx_keep[-1]) + 1

    wave_maps = [true_phi]
    resid_maps = [true_phi]
    titles_row1 = [true_title or tr("入射真值波前（未校正）", "True Wavefront (Uncorrected)", zh)]
    rms_vals = [float(np.sqrt((t_c[keep] ** 2).sum()))]
    res_col_titles = [tr("未校正残差（即入射波前）", "Uncorrected Residual (= input)", zh)]

    for name, coefs, _ in method_coefs:
        c = np.zeros_like(t_c) if coefs is None else np.asarray(coefs, dtype=np.float64).ravel()
        phi = basis.wavefront_map(c, remove_piston=True, remove_tilt=remove_tilt)
        wave_maps.append(phi)
        resid_maps.append(phi - true_phi)
        rms_vals.append(float(np.sqrt(((c - t_c)[keep] ** 2).sum())))
        titles_row1.append(str(name))
        res_col_titles.append(tr("反演残差", "Residual", zh) + f"\nRMS = {rms_vals[-1]:.4f} λ")

    # 第一列下排标题单独写（其余列用 res_col_titles）
    res_col_titles[0] = tr(f"未校正残差\nRMS = {rms_vals[0]:.4f} λ",
                           f"Uncorrected Residual\nRMS = {rms_vals[0]:.4f} λ", zh)

    all_w = np.concatenate([m[i0:i1, i0:i1][np.isfinite(m[i0:i1, i0:i1])] for m in wave_maps])
    wmax = max(float(np.percentile(np.abs(all_w), 99.5)), 1e-4)
    all_r = np.concatenate([m[i0:i1, i0:i1][np.isfinite(m[i0:i1, i0:i1])] for m in resid_maps])
    rmax = max(float(np.percentile(np.abs(all_r), 99.5)), 1e-5)

    S = 2.50 if ncols <= 2 else 2.35
    gap_x = 0.44 if ncols <= 2 else 0.38
    gap_y = 0.80
    sub_s = subtitle or tr("上排：2D 波前相位分布（单位 λ，已去 piston）     下排：相对参考波前的残差分布（单位 λ，下排共享色标）",
                           "Top: 2D wavefront (λ, piston removed)   Bottom: residual vs reference (λ, shared scale)", zh)
    FIG_W = max(0.85 + ncols * S + (ncols - 1) * gap_x + 1.25, 7.6 if ncols <= 2 else 9.4)
    sub_s = _wrap_text_if_wide(sub_s, FIG_W - 1.0, 10.8, wrap_sep="；")
    n_sub_lines = sub_s.count("\n") + 1
    row1_top = 1.46 if n_sub_lines >= 2 else 1.28
    FIG_H = row1_top + 2 * S + gap_y + 0.92
    dpi = min(dpi, 150)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")

    _inch_fit_text(fig, FIG_W, FIG_H, 0.38,
                   title or tr("波前反演对比：二维相位分布与残差（由子孔径斜率经同一 Zernike 基最小二乘重建）",
                               "Wavefront Reconstruction: 2D Phase and Residual Maps (in λ)", zh),
                   max_w_in=FIG_W - 0.8, fontsize=16, fontweight="bold")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.86, sub_s,
                   max_w_in=FIG_W - 1.0, fontsize=10.8, color="#444444")

    ext = [lin[i0], lin[i1], lin[i1], lin[i0]]
    im_w = im_r = None
    for c in range(ncols):
        x_in = 0.65 + c * (S + gap_x)
        ax1 = _inch_ax(fig, FIG_W, FIG_H, x_in, row1_top, S, S)
        im_w = ax1.imshow(np.ma.masked_invalid(wave_maps[c][i0:i1, i0:i1]),
                          cmap="RdBu_r", vmin=-wmax, vmax=wmax, extent=ext)
        ax1.set_title(titles_row1[c], fontsize=11.5, fontweight="bold", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2 = _inch_ax(fig, FIG_W, FIG_H, x_in, row1_top + S + gap_y, S, S)
        im_r = ax2.imshow(np.ma.masked_invalid(resid_maps[c][i0:i1, i0:i1]),
                          cmap="RdBu_r", vmin=-rmax, vmax=rmax, extent=ext)
        ax2.set_title(res_col_titles[c], fontsize=10.5, pad=5)
        ax2.set_xticks([]); ax2.set_yticks([])

    # 右侧色标（预留足够刻度数字与右边距）
    cax1 = fig.add_axes([(FIG_W - 0.92) / FIG_W, (FIG_H - row1_top - S) / FIG_H, 0.16 / FIG_W, S / FIG_H])
    fig.colorbar(im_w, cax=cax1, label="λ")
    cax2 = fig.add_axes([(FIG_W - 0.92) / FIG_W, (FIG_H - (row1_top + S + gap_y) - S) / FIG_H,
                         0.16 / FIG_W, S / FIG_H])
    fig.colorbar(im_r, cax=cax2, label="λ")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _draw_quiver_ax(ax, coords, vec, missing_mask=None, scale=None, color=PALETTE["blue"],
                    xlim=(-1.05, 1.05), vec2=None, color2=PALETTE["red"],
                    label1=None, label2=None, mm_label=None, rms_ref=None):
    """在给定 ax 上以光瞳归一化直角坐标 (x, y) 绘制斜率矢量场（可选叠加第二组矢量）。"""
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    vec = np.asarray(vec, dtype=np.float64).reshape(-1, 2)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ls="--", lw=1.0, color="#94a3b8", zorder=1))
    # 淡光瞳底纹
    ax.add_patch(Circle((0, 0), 1.0, facecolor="#f8fafc", edgecolor="none", zorder=0))
    if scale is None:
        mv = float(np.linalg.norm(vec, axis=1).max()) if len(vec) else 1.0
        scale = max(mv, 1e-8) / 0.40
    ax.quiver(coords[:, 0], coords[:, 1], vec[:, 0], vec[:, 1],
              angles="xy", scale_units="xy", scale=scale, color=color, width=0.0042, zorder=3,
              label=label1)
    if vec2 is not None:
        vec2 = np.asarray(vec2, dtype=np.float64).reshape(-1, 2)
        ax.quiver(coords[:, 0], coords[:, 1], vec2[:, 0], vec2[:, 1],
                  angles="xy", scale_units="xy", scale=scale, color=color2, alpha=0.85,
                  width=0.0036, zorder=4, label=label2)
    if missing_mask is not None:
        m = np.asarray(missing_mask).ravel() > 0.5
        if m.any():
            ax.scatter(coords[m, 0], coords[m, 1], s=85, facecolors="none",
                       edgecolors="#f59e0b", linewidths=1.6, zorder=5,
                       label=mm_label or tr("缺失子孔径位置", "Missing cells", None))
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(xlim[0], xlim[1])
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.2)
    ax.tick_params(labelsize=8.5)


def plot_slope_quiver_panels(panels, out_path, dpi=150, zh=None, title=None, xlim=(-1.05, 1.05),
                             subtitle=None):
    """多组子孔径斜率矢量场对比图（各面板统一箭头尺度，确保可比）。

    Args:
        panels: 元素支持两种形式：
            - `(标题, coords [N,2], vec [N,2], missing_mask 或 None)`
            - `(标题, coords [N,2], vec [N,2], missing_mask 或 None, overlay_vec 或 None)`
              第 5 项给定时，在同一坐标系用红色箭头叠加 `overlay_vec`（例如真值/预测叠加对比）。
    """
    n = len(panels)
    S = 3.1
    gap = 0.38
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    FIG_W = 0.8 + cols * S + (cols - 1) * gap + 0.65
    top0 = 1.36 if subtitle else 0.98
    row_step = S + 0.78
    FIG_H = top0 + (rows - 1) * row_step + S + 0.72
    dpi = min(dpi, 150)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.40,
                   title or tr("子孔径斜率矢量场", "Subaperture Slope Vector Field", zh),
                   max_w_in=FIG_W - 1.0, fontsize=16, fontweight="bold")
    if subtitle:
        _inch_fit_text(fig, FIG_W, FIG_H, 0.88, subtitle,
                       max_w_in=FIG_W - 1.0, fontsize=10.5, color="#475569")

    all_vecs = [np.asarray(p[2], dtype=np.float64).reshape(-1, 2) for p in panels]
    for p in panels:
        if len(p) >= 5 and p[4] is not None:
            all_vecs.append(np.asarray(p[4], dtype=np.float64).reshape(-1, 2))
    max_v = max(float(np.linalg.norm(v, axis=1).max()) for v in all_vecs if len(v))
    scale = max(max_v, 1e-8) / 0.40

    for idx, item in enumerate(panels):
        name, coords, vec, mm = item[:4]
        vec2 = item[4] if len(item) >= 5 else None
        r, c = divmod(idx, cols)
        x_in = 0.55 + c * (S + gap)
        y_top = top0 + r * row_step
        ax = _inch_ax(fig, FIG_W, FIG_H, x_in, y_top, S, S)
        lbl1 = tr("真值/参考斜率", "Reference", zh) if vec2 is not None else None
        lbl2 = tr("预测斜率", "Predicted", zh) if vec2 is not None else None
        _draw_quiver_ax(ax, coords, vec, mm, scale=scale, xlim=xlim,
                        vec2=vec2, label1=lbl1, label2=lbl2)
        rms_v = float(np.sqrt(np.mean(np.asarray(vec) ** 2)))
        ax.set_title(f"{name}\nRMS = {rms_v:.4f}", fontsize=10.8, fontweight="bold", pad=6)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92, edgecolor="none")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# ===========================================================================
# 公共斜率与模态分析图件（两个任务各自传入自己的预测与参考调用，互不混合）
# ===========================================================================
def _auto_note(vals_list):
    """为箱线散点面板自动生成均值摘要文本（单序列或多序列）。"""
    means = []
    for v in vals_list:
        a = np.asarray(v, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        means.append(float(a.mean()) if a.size else float("nan"))
    if len(means) == 1:
        return tr(f"均值 {means[0]:.4g}", f"mean {means[0]:.4g}", None)
    if len(means) == 2 and np.isfinite(means[0]) and np.isfinite(means[1]) and abs(means[0]) > 1e-12:
        chg = 100.0 * (means[1] - means[0]) / abs(means[0])
        return tr(f"均值 {means[0]:.3g} → {means[1]:.3g}（{chg:+.1f}%）",
                  f"mean {means[0]:.3g} → {means[1]:.3g} ({chg:+.1f}%)", None)
    return tr("均值 " + " / ".join(f"{m:.3g}" for m in means),
              "mean " + " / ".join(f"{m:.3g}" for m in means), None)


def plot_metric_boxstrip_grid(panels, out_path, title=None, zh=None, dpi=170, ncols=3,
                              subtitle=None):
    """箱线图 + 抖动散点 + 顶部统计徽章的网格化分布图（任意任务通用原语）。

    Args:
        panels: ``[(面板标题, [(系列短标签, 数值数组, 颜色), ...], y轴标签[, 自定义徽章文本]), ...]``
        ncols:  每行面板数（Shack 指标常用 6 面板 2×3；Hartmann 指标常用 3 面板 1×3）
    """
    n = len(panels)
    ncols = min(max(int(ncols), 1), n)
    rows = int(np.ceil(n / ncols))
    W_ax, H_ax = 3.95, 3.55
    gap_x, gap_y = 0.64, 1.12
    left = 0.86
    FIG_W = left + ncols * W_ax + (ncols - 1) * gap_x + 0.62
    dpi = min(dpi, 145)
    top0 = 1.72 if subtitle else 1.36
    FIG_H = top0 + rows * H_ax + (rows - 1) * gap_y + 0.78

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.42,
                   title or tr("测试指标分布统计", "Test Metric Distributions", zh),
                   max_w_in=FIG_W - 1.0, fontsize=18, fontweight="bold")
    if subtitle:
        _inch_fit_text(fig, FIG_W, FIG_H, 0.96, subtitle,
                       max_w_in=FIG_W - 1.0, fontsize=11, color="#475569", wrap_sep="；")

    rng = np.random.default_rng(123)
    for idx, item in enumerate(panels):
        ptitle, series, ylabel = item[:3]
        note = item[3] if len(item) >= 4 and item[3] else None
        r, c = divmod(idx, ncols)
        x_in = left + c * (W_ax + gap_x)
        y_top = top0 + r * (H_ax + gap_y)
        ax = _inch_ax(fig, FIG_W, FIG_H, x_in, y_top, W_ax, H_ax)

        clean_series = []
        for lbl, arr, col in series:
            a = np.asarray(arr, dtype=np.float64).ravel()
            a = a[np.isfinite(a)]
            if a.size:
                clean_series.append((lbl, a, col))
        if not clean_series:
            ax.set_title(ptitle, fontsize=12, fontweight="bold")
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            continue

        data = [s[1] for s in clean_series]
        pos = np.arange(len(clean_series), dtype=float)
        bp = ax.boxplot(data, positions=pos, widths=0.46, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#0f172a", lw=1.8),
                        whiskerprops=dict(color="#475569", lw=1.1),
                        capprops=dict(color="#475569", lw=1.1))
        for patch, (_lbl, _a, col) in zip(bp["boxes"], clean_series):
            patch.set_facecolor(mcolors.to_rgba(col, 0.24))
            patch.set_edgecolor(col)
            patch.set_linewidth(1.5)
        for p_i, (_lbl, a, col) in zip(pos, clean_series):
            jitter = rng.normal(0.0, 0.075, size=a.size)
            ax.scatter(np.full(a.size, p_i) + jitter, a, s=14, alpha=0.42,
                       color=col, edgecolors="none", zorder=3)

        ax.set_xticks(pos)
        ax.set_xticklabels([s[0] for s in clean_series], fontsize=10.5, fontweight="bold")
        ax.set_xlim(-0.58, len(clean_series) - 0.42)
        allv = np.concatenate(data)
        lo, hi = float(np.percentile(allv, 1)), float(np.percentile(allv, 99))
        span = max(hi - lo, abs(hi) * 0.08, 1e-4)
        ax.set_ylim(lo - 0.20 * span, hi + 0.45 * span)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(ptitle, fontsize=12, fontweight="bold", pad=8)
        _style_ax(ax, grid_axis="y")
        ax.text(0.03, 0.97, note or _auto_note(data), transform=ax.transAxes,
                ha="left", va="top", fontsize=9.6, fontweight="bold", color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc",
                          edgecolor="#e2e8f0", alpha=0.95), zorder=6)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_slope_scatter_error(pred, target, coords, out_path, mask=None, mask_label=None,
                             title=None, zh=None, dpi=170, value_name=None):
    """一组斜率（相对本任务参考斜率）的五联综合误差分析大图。

    布局（2×3）：
      - 上排：x 分量斜率散点、y 分量斜率散点、分量残差直方图（含高斯拟合曲线与 σ）
      - 下排：光瞳面内各子孔径平均矢量误差热力图（真实方格尺寸）、误差随归一化半径 r 分布、
              逐子孔径矢量误差 CDF（标出 P50 / P90）

    Args:
        pred, target: [B, 2N] 或 [B, N, 2] 斜率
        coords:       [N, 2] 归一化子孔径中心坐标
        mask:         可选 [B, N]（或广播为 [B, N]）布尔掩膜，标记输入中的缺失/弱子孔径
        value_name:   斜率名称（图注用），默认「斜率」
    """
    from models.hartmann_geometry import grid_spacing_from_coords

    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    N = len(coords)
    pv = np.asarray(pred, dtype=np.float64).reshape(-1, N, 2)
    tv = np.asarray(target, dtype=np.float64).reshape(-1, N, 2)
    B = pv.shape[0]
    if mask is not None and np.asarray(mask).size in (N, B * N):
        ma = np.asarray(mask)
        m = np.broadcast_to(ma.reshape(B, N) if ma.size == B * N else ma, (B, N)).astype(bool)
    else:
        m = np.zeros((B, N), dtype=bool)

    err_vec = per_subaperture_slope_error(pv, tv)  # [B, N]
    rel = float(np.linalg.norm(pv - tv) / (np.linalg.norm(tv) + 1e-12))
    corr = float(np.corrcoef(pv.ravel(), tv.ravel())[0, 1])
    p50, p90 = float(np.percentile(err_vec, 50)), float(np.percentile(err_vec, 90))
    vn = value_name or tr("斜率", "Slope", zh)
    mask_lbl = mask_label or tr("缺失子孔径", "Missing cells", zh)

    if m.any():
        banner = tr(
            f"{B} 帧 × {N} 子孔径  |  整体 relRMSE = {rel:.4f}，斜率相关系数 r = {corr:.4f}  |  "
            f"矢量误差均值：未缺失格 {err_vec[~m].mean():.4f}，原缺失格 {err_vec[m].mean():.4f}",
            f"{B} frames × {N} cells | relRMSE={rel:.4f}, r={corr:.4f} | mean err: normal "
            f"{err_vec[~m].mean():.4f}, missing {err_vec[m].mean():.4f}", zh)
    else:
        banner = tr(f"{B} 帧 × {N} 子孔径  |  整体 relRMSE = {rel:.4f}，相关系数 r = {corr:.4f}  |  "
                    f"矢量误差 P50 = {p50:.4f}，P90 = {p90:.4f}",
                    f"{B} frames × {N} cells | relRMSE={rel:.4f}, r={corr:.4f} | vector err "
                    f"P50={p50:.4f}, P90={p90:.4f}", zh)

    FIG_W, FIG_H = 16.0, 10.7
    dpi = min(dpi, 135)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.42,
                   title or tr(f"{vn}预测误差与空间分布综合分析", f"{vn} Error & Spatial Analysis", zh),
                   max_w_in=FIG_W - 1.2, fontsize=18, fontweight="bold")
    _inch_fit_text(fig, FIG_W, FIG_H, 1.00, banner,
                   max_w_in=FIG_W - 1.6, fontsize=11, color="#1e293b")

    row1_top, row2_top = 1.62, 6.38
    w_ax, h_ax = 4.15, 3.38
    x1, x2, x3 = 0.72, 6.05, 11.05

    # (0,0) sx / (0,1) sy 散点
    ax0 = _inch_ax(fig, FIG_W, FIG_H, x1, row1_top, w_ax, h_ax)
    scatter_true_vs_pred(pv[..., 0], tv[..., 0], ax=ax0, mask=m, mask_label=mask_lbl,
                         title=tr("x 分量斜率", "Slope x-component", zh),
                         xlabel=tr("参考 sx", "Reference sx", zh),
                         ylabel=tr("估计 sx", "Estimated sx", zh), zh=zh)
    ax1 = _inch_ax(fig, FIG_W, FIG_H, x2, row1_top, w_ax, h_ax)
    scatter_true_vs_pred(pv[..., 1], tv[..., 1], ax=ax1, mask=m, mask_label=mask_lbl,
                         title=tr("y 分量斜率", "Slope y-component", zh),
                         xlabel=tr("参考 sy", "Reference sy", zh),
                         ylabel=tr("估计 sy", "Estimated sy", zh), zh=zh)

    # (0,2) 分量残差直方图
    ax2 = _inch_ax(fig, FIG_W, FIG_H, x3, row1_top, w_ax, h_ax)
    ex, ey = (pv[..., 0] - tv[..., 0]).ravel(), (pv[..., 1] - tv[..., 1]).ravel()
    lim_e = max(float(np.percentile(np.abs(ex), 99.5)), float(np.percentile(np.abs(ey), 99.5)), 1e-6) * 1.35
    bins = np.linspace(-lim_e, lim_e, 52)
    ax2.hist(ex, bins=bins, density=True, alpha=0.48, color=PALETTE["blue"],
             label=tr("x 分量残差", "Residual sx", zh), edgecolor="none")
    ax2.hist(ey, bins=bins, density=True, alpha=0.45, color=PALETTE["orange"],
             label=tr("y 分量残差", "Residual sy", zh), edgecolor="none")
    gx = np.linspace(-lim_e, lim_e, 400)
    for arr, col in ((ex, PALETTE["blue"]), (ey, PALETTE["orange"])):
        mu, sd = float(arr.mean()), max(float(arr.std()), 1e-9)
        pdf = np.exp(-0.5 * ((gx - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax2.plot(gx, pdf, color=col, lw=1.9,
                 label=f"{tr('高斯拟合', 'Gaussian fit', zh)} σ={sd:.4g}")
    ax2.set_xlim(-lim_e, lim_e)
    ax2.set_xlabel(tr("斜率残差（估计 − 参考）", "Slope residual (est. − ref.)", zh))
    ax2.set_ylabel(tr("概率密度", "Probability density", zh))
    ax2.set_title(tr(f"{vn}残差分布与高斯拟合", f"{vn} Residual Distribution", zh),
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left", framealpha=0.92, edgecolor="none")
    _style_ax(ax2)

    # (1,0) 光瞳内子孔径平均误差方格热力图
    ax3 = _inch_ax(fig, FIG_W, FIG_H, x1, row2_top, 3.95, h_ax)
    mean_err = err_vec.mean(axis=0)
    spacing = float(grid_spacing_from_coords(coords))
    half = 0.45 * spacing
    vmax_h = max(float(np.percentile(mean_err, 97)), 1e-8)
    cmap_h = plt.get_cmap("YlOrRd")
    norm_h = mcolors.Normalize(vmin=0.0, vmax=vmax_h)
    for k in range(N):
        cx, cy = coords[k]
        ax3.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                                facecolor=cmap_h(norm_h(mean_err[k])), edgecolor="white",
                                linewidth=0.6, zorder=2))
        if m[:, k].mean() > 0.5:
            ax3.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False,
                                    edgecolor="#0f766e", linestyle="--", linewidth=1.3, zorder=4))
    ax3.add_patch(Circle((0, 0), 1.0, fill=False, ls="--", lw=1.1, color="#475569", zorder=3))
    ax3.set_xlim(-1.12, 1.12); ax3.set_ylim(1.12, -1.12)
    ax3.set_aspect("equal")
    ax3.set_xticks([]); ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_visible(False)
    ax3.set_title(tr(f"光瞳面内各子孔径平均{vn}矢量误差\n（青色虚线框 = 半数以上帧中缺失）",
                     f"Mean Vector Error per Cell\n(teal dashed = missing in >50% frames)", zh)
                  if m.any() else
                  tr(f"光瞳面内各子孔径平均{vn}矢量误差", f"Mean Vector Error per Subaperture", zh),
                  fontsize=11, fontweight="bold", pad=8)
    cax = fig.add_axes([(x1 + 4.08) / FIG_W, (FIG_H - row2_top - h_ax) / FIG_H,
                        0.18 / FIG_W, h_ax / FIG_H])
    cb = fig.colorbar(mcm.ScalarMappable(norm=norm_h, cmap=cmap_h), cax=cax)
    cb.ax.tick_params(labelsize=9)
    cax.set_title(tr("误差幅值", "Error", zh), fontsize=9.5, pad=6)

    # (1,1) 误差随光瞳归一化半径 r 分布
    ax4 = _inch_ax(fig, FIG_W, FIG_H, x2, row2_top, w_ax, h_ax)
    rr = np.hypot(coords[:, 0], coords[:, 1])
    ax4.scatter(np.repeat(rr, B), err_vec.T.ravel(), s=6, alpha=0.10,
                color="#64748b", edgecolors="none")
    b_edges = np.linspace(rr.min(), rr.max(), 11)
    bx, by, berr = [], [], []
    for j in range(10):
        sel = (rr >= b_edges[j]) & ((rr < b_edges[j + 1]) if j < 9 else (rr <= b_edges[j + 1]))
        if sel.any():
            vals = err_vec[:, sel].ravel()
            bx.append(float(rr[sel].mean()))
            by.append(float(vals.mean()))
            berr.append(float(vals.std() / np.sqrt(vals.size)))
    ax4.errorbar(bx, by, yerr=berr, fmt="-o", color=PALETTE["red"], lw=2.0, ms=5,
                 capsize=3, label=tr("径向分箱均值 ± 标准误", "Binned mean ± SE", zh))
    rc = float(np.corrcoef(np.repeat(rr, B), err_vec.T.ravel())[0, 1]) if rr.std() > 0 else 0.0
    ax4.set_xlabel(tr("子孔径中心归一化半径 r", "Normalized pupil radius r", zh))
    ax4.set_ylabel(tr("斜率矢量误差幅值", "Vector error magnitude", zh))
    ax4.set_title(tr(f"误差与光瞳半径的关系（r-r 相关系数 = {rc:+.2f}）", f"Error vs Radius (corr={rc:+.2f})", zh),
                  fontsize=11, fontweight="bold")
    ax4.legend(fontsize=9, loc="upper left", framealpha=0.92, edgecolor="none")
    _style_ax(ax4)

    # (1,2) 逐子孔径矢量误差 CDF
    ax5 = _inch_ax(fig, FIG_W, FIG_H, x3, row2_top, w_ax, h_ax)
    sv = np.sort(err_vec.ravel())
    cdf = np.arange(1, len(sv) + 1) / len(sv)
    ax5.plot(sv, cdf, color=PALETTE["blue"], lw=2.4, label="CDF")
    for q, pct, col in ((0.50, p50, PALETTE["teal"]), (0.90, p90, PALETTE["red"])):
        ax5.axhline(q, color=col, ls="--", lw=1.1, alpha=0.8)
        ax5.axvline(pct, color=col, ls="--", lw=1.1, alpha=0.8)
        ax5.scatter([pct], [q], s=42, color=col, zorder=5,
                    label=f"P{int(q*100)} = {pct:.4f}")
    ax5.set_ylim(0, 1.03)
    ax5.set_xlim(left=0)
    ax5.set_xlabel(tr("单个子孔径斜率矢量误差阈值", "Vector error threshold", zh))
    ax5.set_ylabel(tr("累积比例", "Cumulative fraction", zh))
    ax5.set_title(tr("子孔径斜率误差累积分布（CDF）", "Cumulative Distribution of Cell Errors", zh),
                  fontsize=11, fontweight="bold")
    ax5.legend(fontsize=9.5, loc="lower right", framealpha=0.92, edgecolor="none")
    _style_ax(ax5)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_zernike_modal_analysis(mode_series, basis, out_path, title=None, zh=None,
                                dpi=170, subtitle=None):
    """Zernike 模态残差分析双联图：左为逐非 piston 模态 RMSE，右为径向阶分组分解。

    Args:
        mode_series: ``[(图例名, per_mode_rmse [K] 或 coefs [B,K], 颜色), ...]``
                     若传入二维 [B,K] 自动按 `sqrt(mean(d^2, axis=0))` 计算逐模态 RMSE。
        basis:       `ZernikeSlopeBasis`（用其 `mode_n` 识别 piston 与径向阶 n）
    """
    parsed = []
    for name, arr, col in mode_series:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 2:
            per_mode = np.sqrt(np.mean(a ** 2, axis=0))
        else:
            per_mode = a.ravel()
        parsed.append((name, per_mode, col))

    keep = basis.mode_n > 0
    n_modes = int(keep.sum())
    m_n = basis.mode_n[keep]

    S_l, S_r = 7.25, 4.35
    gap = 0.72
    left = 0.72
    FIG_W = left + S_l + gap + S_r + 0.85
    dpi = min(dpi, 150)
    top = 1.62 if subtitle else 1.30
    H = 3.95
    FIG_H = top + H + 0.88
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.40,
                   title or tr("Zernike 模态误差分析", "Zernike Modal Error Analysis", zh),
                   max_w_in=FIG_W - 1.0, fontsize=17, fontweight="bold")
    if subtitle:
        _inch_fit_text(fig, FIG_W, FIG_H, 0.94, subtitle,
                       max_w_in=FIG_W - 1.0, fontsize=10.8, color="#475569", wrap_sep="；")

    ax_l = _inch_ax(fig, FIG_W, FIG_H, left, top, S_l, H)
    x = np.arange(n_modes)
    k = len(parsed)
    w = min(0.80 / max(k, 1), 0.40)
    offs = (np.arange(k) - (k - 1) / 2.0) * w
    for off, (name, per_mode, col) in zip(offs, parsed):
        ax_l.bar(x + off, per_mode[keep], w, label=name, color=col, alpha=0.88)
    ax_l.set_xlim(-0.7, n_modes - 0.3)
    step = 1 if n_modes <= 22 else 2
    ax_l.set_xticks(x[::step])
    ax_l.set_xticklabels([str(i + 1) for i in range(0, n_modes, step)], fontsize=8.5)
    ax_l.set_xlabel(tr("非 piston Zernike 模态序号（Noll 顺序：1/2 为 x/y-tilt）",
                       "Non-piston Zernike mode index (Noll order)", zh), fontsize=10)
    ax_l.set_ylabel(tr("模态系数 RMSE（λ）", "Modal coefficient RMSE (λ)", zh), fontsize=10)
    ax_l.set_title(tr("逐 Zernike 模态重建误差", "Per-mode RMSE", zh), fontsize=12, fontweight="bold", pad=8)
    ax_l.legend(fontsize=9.5, loc="upper right", framealpha=0.92, edgecolor="none")
    _style_ax(ax_l, grid_axis="y")

    ax_r = _inch_ax(fig, FIG_W, FIG_H, left + S_l + gap, top, S_r, H)
    groups = [("tilt", "Tilt\n(n=1)"), ("low", tr("低阶", "Low") + "\n(n=2,3)"),
              ("mid", tr("中阶", "Mid") + "\n(n=4,5)"), ("high", tr("高阶", "High") + "\n(n=6,7)"),
              ("total", tr("总误差", "Total") + "\n(RSS)")]
    gx = np.arange(len(groups))
    for off, (name, per_mode, col) in zip(offs, parsed):
        bd = mode_breakdown(per_mode, basis.mode_n)
        vals = [bd[g[0]] for g in groups]
        bars = ax_r.bar(gx + off, vals, w, label=name, color=col, alpha=0.88)
        for b, v in zip(bars, vals):
            ax_r.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                      ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e293b")
    ax_r.set_xticks(gx)
    ax_r.set_xticklabels([g[1] for g in groups], fontsize=9)
    bds_all = [mode_breakdown(pm, basis.mode_n) for _, pm, _ in parsed]
    top_r = max(bd[g[0]] for bd in bds_all for g in groups)
    ax_r.set_ylim(0, max(1e-4, top_r * 1.30))
    ax_r.set_ylabel(tr("残差 RMS（λ）", "Residual RMS (λ)", zh), fontsize=10)
    ax_r.set_title(tr("按径向阶 n 分组汇总", "Error by Radial Order n", zh),
                   fontsize=12, fontweight="bold", pad=8)
    ax_r.legend(fontsize=9, loc="upper left", framealpha=0.92, edgecolor="none")
    _style_ax(ax_r, grid_axis="y")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# ===========================================================================
# Shack 图像去噪补全任务专属图件（不依赖 PSF→斜率任务）
# ===========================================================================
def plot_shack_residual_maps(samples, out_path, title=None, zh=None, dpi=150):
    """代表样本的「原图 / 复原 / 目标」与「补全前误差 / 补全后误差」五列对比大图。

    后两列共用同一个发散色标（±rmax，按输入误差 99% 分位定标），直观展示残差被压缩的程度。
    `samples` 每项需含 `input, pred, target`（二维图）以及可选 `banner`。
    """
    samples = [s for s in samples if s.get("target") is not None]
    if not samples:
        return None
    S = 2.25
    gap = 0.28
    left = 0.58
    xs = [left + c * (S + gap) for c in range(5)]
    tops = [1.78 + r * (S + 1.05) for r in range(len(samples))]
    last_bottom = tops[-1] + S
    FIG_W = xs[-1] + S + 0.55
    FIG_H = last_bottom + 1.75
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.42,
               title or tr("去噪补全误差抑制对比：原图残差 vs 复原后残差",
                           "Residual Suppression: Before vs After", zh),
               ha="center", va="center", fontsize=19, fontweight="bold")

    vmax = max(float(np.percentile(np.asarray(s["target"]).ravel(), 99.5)) for s in samples)
    rmax = max(float(np.percentile(np.abs(np.asarray(s["input"]) - np.asarray(s["target"])).ravel(), 99.0))
               for s in samples)
    rmax = max(rmax, 1e-4)

    col_titles = [tr("去噪补全前", "Before", zh), tr("去噪补全后", "Restored", zh),
                  tr("干净目标参考", "Clean Target", zh),
                  tr("补全前残差（输入 − 目标）", "Input − Target", zh),
                  tr("补全后残差（复原 − 目标）", "Restored − Target", zh)]
    for c, ct in enumerate(col_titles):
        _inch_text(fig, FIG_W, FIG_H, xs[c] + S / 2, 1.04, ct,
                   ha="center", va="center", fontsize=12.5, fontweight="bold")

    im_i = im_r = None
    for r, (it, top) in enumerate(zip(samples, tops)):
        banner = it.get("banner") or f"Sample {r}"
        _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, top - 0.28, banner,
                   ha="center", va="center", fontsize=10.8, color="#1e293b",
                   bbox=dict(boxstyle="round,pad=0.34", facecolor="#eef3f8", edgecolor="none"))
        arrs = [it["input"], it["pred"], it["target"], it["input"] - it["target"], it["pred"] - it["target"]]
        for c, a in enumerate(arrs):
            ax = _inch_ax(fig, FIG_W, FIG_H, xs[c], top, S, S)
            if c < 3:
                im_i = ax.imshow(a, cmap="inferno", vmin=0, vmax=vmax, interpolation="nearest")
            else:
                im_r = ax.imshow(a, cmap="RdBu_r", vmin=-rmax, vmax=rmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cbd5e1"); sp.set_linewidth(0.8)

    y_cb = (FIG_H - last_bottom - 0.78) / FIG_H
    cax1 = fig.add_axes([1.1 / FIG_W, y_cb, 4.6 / FIG_W, 0.17 / FIG_H])
    cb1 = fig.colorbar(im_i, cax=cax1, orientation="horizontal")
    cb1.set_label(tr("归一化光强（前 3 列共享）", "Normalized intensity (cols 1–3)", zh), fontsize=10)
    cb1.ax.tick_params(labelsize=9)
    cax2 = fig.add_axes([(FIG_W - 6.2) / FIG_W, y_cb, 4.6 / FIG_W, 0.17 / FIG_H])
    cb2 = fig.colorbar(im_r, cax=cax2, orientation="horizontal")
    cb2.set_label(tr("光强残差（后 2 列共享同一色标）", "Residual (cols 4–5, shared scale)", zh), fontsize=10)
    cb2.ax.tick_params(labelsize=9)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def shack_statistical_figures(P, T, I, geom, out_dir, per=None, m_in=None, aux=None,
                              rep_indices=None, zh=None, dpi=170, prefix="shack"):
    """生成 Shack 去噪补全任务的整套统计分析图（供 `test.py` 与 `analyze_shack.py` 共用）。

    只在本任务内部比较「原始输入基线 vs 复原输出」相对「本任务目标参考图」的指标与 COG 斜率，
    不涉及 PSF→斜率模型。返回 `{"files": [...], "rep_indices": [...], ...}`。
    """
    from .shack import shack_batch_stats

    os.makedirs(out_dir, exist_ok=True)
    aux = aux or {}
    B = len(P)
    N = geom.num_subap

    def _map(a):
        return np.asarray(a).reshape(B, *np.asarray(a).shape[-2:])

    Pm, Tm, Im = _map(P), _map(T), _map(I)
    if per is None:
        per = shack_batch_stats(Pm, Tm, geom, missing=aux.get("missing"),
                                cog_input=aux.get("cog_input"), input_img=Im,
                                slope_true=aux.get("slope"))
    if m_in is None:
        m_in = shack_batch_stats(Im, Tm, geom, missing=aux.get("missing"))

    cp, _ = geom.centroids(Pm)
    ct, _ = geom.centroids(Tm)
    if aux.get("cog_input") is not None:
        ci = np.asarray(aux["cog_input"], dtype=np.float64).reshape(B, N, 2)
    else:
        ci, _ = geom.centroids(Im, subtract_floor=True)
    if aux.get("missing") is not None:
        m = np.asarray(aux["missing"]).reshape(B, N) > 0.5
    else:
        m = np.zeros((B, N), dtype=bool)

    files = []

    # 1) 指标箱线散点分布（2×3）
    panels = [
        (tr("图像 PSNR（满量程 1.0）", "PSNR (dB)", zh),
         [(tr("补全前", "Before", zh), m_in["psnr"], PALETTE["slate"]),
          (tr("补全后", "After", zh), per["psnr"], PALETTE["red"])],
         tr("PSNR（dB）", "PSNR (dB)", zh)),
        (tr("结构相似度 SSIM", "SSIM", zh),
         [(tr("补全前", "Before", zh), m_in["ssim"], PALETTE["slate"]),
          (tr("补全后", "After", zh), per["ssim"], PALETTE["red"])],
         "SSIM"),
        (tr("全体子孔径质心 RMSE", "All-cell centroid RMSE", zh),
         [(tr("输入直接 COG", "Input COG", zh), per.get("cog_in_cent_rmse", per["cent_rmse"]), PALETTE["slate"]),
          (tr("复原后 COG", "Restored COG", zh), per["cent_rmse"], PALETTE["red"])],
         tr("质心 RMSE（px）", "Centroid RMSE (px)", zh)),
        (tr("缺失子孔径质心 RMSE", "Missing-cell centroid RMSE", zh),
         [(tr("输入直接 COG", "Input COG", zh), per.get("cog_in_cent_rmse_miss", np.full(B, np.nan)), PALETTE["slate"]),
          (tr("复原后 COG", "Restored COG", zh), per.get("cent_rmse_miss", np.full(B, np.nan)), PALETTE["red"])],
         tr("缺失格质心 RMSE（px）", "Missing-cell RMSE (px)", zh)),
        (tr("格间光通量 CV（越小越均匀）", "Inter-cell flux CV", zh),
         [(tr("补全前", "Before", zh), m_in["flux_cv"], PALETTE["slate"]),
          (tr("补全后", "After", zh), per["flux_cv"], PALETTE["red"])],
         tr("光通量 CV", "Flux CV", zh)),
        (tr("本任务 COG 波前残差 RMS（去 piston）", "COG wavefront residual (λ)", zh),
         [(tr("输入直接 COG", "Input COG", zh), per.get("wave_cog_in", np.full(B, np.nan)), PALETTE["slate"]),
          (tr("复原后 COG", "Restored COG", zh), per["wave_res"], PALETTE["red"])],
         tr("波前残差 RMS（λ）", "Wavefront RMS (λ)", zh)),
    ]
    p_dist = os.path.join(out_dir, f"{prefix}_metric_distributions.png")
    plot_metric_boxstrip_grid(panels, p_dist, zh=zh, ncols=3, dpi=dpi,
                              title=tr("去噪补全测试指标分布（输入基线 vs 网络复原）",
                                       "Restoration Metric Distributions (Before vs After)", zh),
                              subtitle=tr(f"共 {B} 帧统计；箱体为四分位距、黑线为中位数，散点为单帧样本",
                                          f"{B} frames; box = IQR, bar = median, dots = samples", zh))
    files.append(p_dist)

    # 2) 代表样本残差热力图（最多 3 帧）
    if rep_indices is None:
        order_med = int(np.argsort(per["cent_rmse"])[B // 2])
        chosen = []
        for cand in (order_med, int(np.argmax(per["cog_in_cent_rmse"] - per["cent_rmse"]))
                     if "cog_in_cent_rmse" in per else int(np.argmax(per["psnr"])),
                     int(np.argmax(per["cent_rmse"]))):
            if cand not in chosen:
                chosen.append(cand)
        rep_indices = chosen[:min(3, B)]
    rep_indices = list(rep_indices)[:min(3, B)]
    diff_items = []
    for i in rep_indices:
        mi = m_in["psnr"][i] if np.isfinite(m_in["psnr"][i]) else float("nan")
        diff_items.append(dict(
            input=Im[i], pred=Pm[i], target=Tm[i],
            banner=tr(f"样本 #{i}  |  质心 RMSE：{per.get('cog_in_cent_rmse', np.zeros(B))[i]:.2f} → "
                      f"{per['cent_rmse'][i]:.2f} px  |  PSNR：{mi:.1f} → {per['psnr'][i]:.1f} dB",
                      f"Sample #{i} | centroid RMSE: {per.get('cog_in_cent_rmse', np.zeros(B))[i]:.2f} → "
                      f"{per['cent_rmse'][i]:.2f} px | PSNR: {mi:.1f} → {per['psnr'][i]:.1f} dB", zh)))
    p_res = os.path.join(out_dir, f"{prefix}_residual_maps.png")
    plot_shack_residual_maps(diff_items, p_res, zh=zh, dpi=min(dpi, 160))
    files.append(p_res)

    # 3) 复原后 COG 斜率相对目标 COG 斜率的五联误差分析
    s_out = geom.cog_to_slopes(cp)
    s_ref = geom.cog_to_slopes(ct)
    s_in = geom.cog_to_slopes(ci)
    p_sse = os.path.join(out_dir, f"{prefix}_slope_scatter_error.png")
    plot_slope_scatter_error(s_out, s_ref, geom.coords, p_sse, mask=m, zh=zh, dpi=dpi,
                             mask_label=tr("输入中缺失的子孔径", "Missing in input", zh),
                             title=tr("复原图像 COG 斜率精度与空间误差分布",
                                      "Restored Image COG Slope Accuracy", zh))
    files.append(p_sse)

    # 4) 代表帧的 COG 斜率矢量场对比（橙圈标出原缺失子孔径位置）
    r0 = rep_indices[0]
    p_q = os.path.join(out_dir, f"{prefix}_slope_quiver.png")
    plot_slope_quiver_panels([
        (tr("目标参考图 COG 斜率", "Target COG slopes", zh), geom.coords, s_ref[r0].reshape(N, 2), None),
        (tr("原始输入图直接 COG（闪烁/缺失）", "Raw input direct COG", zh), geom.coords, s_in[r0].reshape(N, 2), m[r0]),
        (tr("复原后图像 COG（圈为原缺失格位置）", "Restored image COG", zh), geom.coords, s_out[r0].reshape(N, 2), m[r0]),
    ], p_q, zh=zh, dpi=dpi, title=tr(f"代表样本 #{r0} 的 COG 斜率矢量场复原对比",
                                    f"COG Slope Field (Sample #{r0})", zh))
    files.append(p_q)

    # 5) 本任务内部的 Zernike 波前拟合与模态误差（参考 = 目标参考图 COG 斜率拟合）
    basis = geom.basis
    errs = wavefront_errors_from_slopes({"in": s_in, "out": s_out}, basis, ref_slopes=s_ref)
    ref_coefs_all = basis.coefs_from_slopes(s_ref)
    med_idx = int(np.argmin(np.abs(errs["out"]["rms_per_sample"] - np.median(errs["out"]["rms_per_sample"]))))
    p_w = os.path.join(out_dir, f"{prefix}_wavefront_maps.png")
    plot_wavefront_phase_and_residual(
        ref_coefs_all[med_idx],
        [(tr("输入图直接 COG 拟合", "Input direct COG", zh), errs["in"]["coefs"][med_idx], None),
         (tr("复原图像 COG 拟合", "Restored COG", zh), errs["out"]["coefs"][med_idx], None)],
        basis, p_w, zh=zh, dpi=dpi,
        true_title=tr("参考波前（目标图 COG 拟合）", "Reference (Target COG fit)", zh),
        title=tr(f"本任务 COG 斜率的 Zernike 波前拟合与残差（代表样本 #{med_idx}）",
                 f"COG-based Zernike Fit & Residual (Sample #{med_idx})", zh),
        subtitle=tr("上排：COG 斜率经同一 Zernike 基拟合的 2D 波前（λ，去 piston）；"
                    "下排：相对参考波前的残差（首列即未校正基线残差）",
                    "Top: 2D phase from COG slopes (λ, piston removed); bottom: residual vs reference", zh))
    files.append(p_w)

    p_m = os.path.join(out_dir, f"{prefix}_zernike_modes.png")
    plot_zernike_modal_analysis([
        (tr("输入直接 COG", "Input direct COG", zh), errs["in"]["per_mode_rmse"], PALETTE["slate"]),
        (tr("复原图像 COG", "Restored COG", zh), errs["out"]["per_mode_rmse"], PALETTE["red"]),
    ], basis, p_m, zh=zh, dpi=dpi,
        title=tr("本任务 COG 斜率的 Zernike 模态重建误差（相对目标图 COG 参考）",
                 "Modal Errors Relative to Target COG Reference", zh))
    files.append(p_m)

    return {
        "files": files,
        "rep_indices": [int(i) for i in rep_indices],
        "wavefront_rep_index": med_idx,
        "mean_psnr_in": float(np.nanmean(m_in["psnr"])),
        "mean_psnr_out": float(np.nanmean(per["psnr"])),
        "mean_cent_rmse_in": float(np.nanmean(per.get("cog_in_cent_rmse", per["cent_rmse"]))),
        "mean_cent_rmse_out": float(np.nanmean(per["cent_rmse"])),
        "mean_flux_cv_in": float(np.nanmean(m_in["flux_cv"])),
        "mean_flux_cv_out": float(np.nanmean(per["flux_cv"])),
        "wave_rms_cog_in": errs["in"]["rms"],
        "wave_rms_cog_out": errs["out"]["rms"],
    }


# ===========================================================================
# Hartmann PSF→子孔径斜率任务专属图件（不依赖 Shack 图像复原任务）
# ===========================================================================
def plot_hartmann_psf_showcase(samples, coords, out_path, title=None, zh=None, dpi=150):
    """PSF→斜率任务代表样本展示大图。

    每行 4 列：在焦 PSF | 离焦 PSF | 预测（红）与真值（蓝）斜率矢量叠加 | 斜率残差矢量场（独立尺度放大）。
    `samples` 每项含：`psf_in [C,H,W]`、`pred [N,2]`（或展平）、`target [N,2]`（或展平）、可选 `banner`。
    """
    samples = list(samples)
    if not samples:
        return None
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    N = len(coords)
    S = 2.38
    gap = 0.46
    xs = [0.62 + c * (S + gap) for c in range(4)]
    tops = [2.06 + r * (S + 1.06) for r in range(len(samples))]
    last_bottom = tops[-1] + S
    FIG_W = xs[-1] + S + 0.62
    dpi = min(dpi, 145)
    FIG_H = last_bottom + 0.78
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_fit_text(fig, FIG_W, FIG_H, 0.38,
                   title or tr("PSF → 子孔径斜率反演效果展示", "PSF to Subaperture Slope Prediction Showcase", zh),
                   max_w_in=FIG_W - 1.0, fontsize=19, fontweight="bold")
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.88,
               tr("PSF 图经 γ=0.65 幂次拉伸显示以凸显衍射结构；左矢量列蓝/红统一比例尺，最右残差矢量独立放大",
                  "PSF with gamma=0.65 stretch; left vector scale shared, residual vectors rescaled", zh),
               ha="center", va="center", fontsize=10.5, color="#475569")

    col_titles = [
        tr("在焦 PSF", "In-Focus PSF", zh),
        tr("离焦 PSF", "Defocus PSF", zh),
        tr("真值（蓝）vs 预测（红）", "True (blue) vs Pred (red)", zh),
        tr("斜率残差矢量 (pred − true)\n（独立箭头尺度放大）", "Residual Vector (rescaled)", zh),
    ]
    for c, ct in enumerate(col_titles):
        _inch_text(fig, FIG_W, FIG_H, xs[c] + S / 2, 1.22, ct,
                   ha="center", va="center", fontsize=12, fontweight="bold", color="#1e293b")

    for r, (it, top) in enumerate(zip(samples, tops)):
        psf = np.asarray(it["psf_in"])
        pv = np.asarray(it["pred"], dtype=np.float64).reshape(N, 2)
        tv = np.asarray(it["target"], dtype=np.float64).reshape(N, 2)
        rel = float(np.linalg.norm(pv - tv) / (np.linalg.norm(tv) + 1e-12))
        cos = float(np.sum(pv * tv) / (np.linalg.norm(pv) * np.linalg.norm(tv) + 1e-12))
        rmse = float(np.sqrt(np.mean((pv - tv) ** 2)))
        banner = it.get("banner") or tr(
            f"样本 {it.get('name', r)}  |  斜率 relRMSE = {rel:.3f}，cos = {cos:.4f}  |  分量 RMSE = {rmse:.4f}",
            f"{it.get('name', r)} | relRMSE={rel:.3f}, cos={cos:.4f}, RMSE={rmse:.4f}", zh)
        _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, top - 0.30, banner,
                   ha="center", va="center", fontsize=10.8, color="#1e293b",
                   bbox=dict(boxstyle="round,pad=0.34", facecolor="#eef3f8", edgecolor="none"))

        for c, ch in enumerate((0, 1)):
            ax = _inch_ax(fig, FIG_W, FIG_H, xs[c], top, S, S)
            arr = np.clip(psf[ch] if ch < psf.shape[0] else psf[0], 0.0, None)
            vmax = max(float(arr.max()), 1e-6)
            ax.imshow(np.power(arr / vmax, 0.65), cmap="magma", vmin=0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cbd5e1"); sp.set_linewidth(0.8)

        # Col 3: 叠加箭头
        ax3 = _inch_ax(fig, FIG_W, FIG_H, xs[2], top, S, S)
        mv = max(float(np.linalg.norm(tv, axis=1).max()), float(np.linalg.norm(pv, axis=1).max()), 1e-8)
        _draw_quiver_ax(ax3, coords, tv, None, scale=mv / 0.40, xlim=(-1.06, 1.06),
                        color=PALETTE["blue"], vec2=pv, color2=PALETTE["red"])
        ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1])
        ax3.tick_params(labelsize=8)

        # Col 4: 残差矢量（独立放大）
        ax4 = _inch_ax(fig, FIG_W, FIG_H, xs[3], top, S, S)
        res = pv - tv
        mres = max(float(np.linalg.norm(res, axis=1).max()), 1e-8)
        _draw_quiver_ax(ax4, coords, res, None, scale=mres / 0.32, xlim=(-1.06, 1.06),
                        color=PALETTE["purple"])
        ax4.set_xticks([-1, 0, 1]); ax4.set_yticks([-1, 0, 1])
        ax4.tick_params(labelsize=8)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def hartmann_statistical_figures(P, T, I, coords, basis, out_dir, true_coefs=None,
                                 rep_indices=None, zh=None, dpi=170, prefix="hartmann",
                                 num_show=3):
    """生成 PSF→子孔径斜率任务的整套统计分析图（供 `test.py` 与 `analyze_hartmann.py` 共用）。

    只在本任务内部比较网络预测的斜率与**本任务标签斜率 / 真值 Zernike 系数**，
    不读取也不对比 Shack 去噪补全模型。返回文件清单与关键指标汇总 dict。
    """
    os.makedirs(out_dir, exist_ok=True)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    N = len(coords)
    B = len(P)
    pv = np.asarray(P, dtype=np.float64).reshape(B, N, 2)
    tv = np.asarray(T, dtype=np.float64).reshape(B, N, 2)
    p_flat = pv.reshape(B, -1)
    t_flat = tv.reshape(B, -1)

    rel_i = np.linalg.norm(pv - tv, axis=(1, 2)) / (np.linalg.norm(tv, axis=(1, 2)) + 1e-12)
    cos_i = np.sum(pv * tv, axis=(1, 2)) / (np.linalg.norm(pv, axis=(1, 2))
                                            * np.linalg.norm(tv, axis=(1, 2)) + 1e-12)
    ref_coefs = (np.asarray(true_coefs, dtype=np.float64).reshape(B, -1)
                 if (true_coefs is not None and np.asarray(true_coefs).shape[0] == B)
                 else basis.coefs_from_slopes(t_flat))
    errs = wavefront_errors_from_slopes(
        {"unc": np.zeros_like(t_flat), "pred": p_flat}, basis, ref_coefs=ref_coefs)

    files = []

    # 1) 斜率五联误差分析
    p_sse = os.path.join(out_dir, f"{prefix}_slope_scatter_error.png")
    plot_slope_scatter_error(
        p_flat, t_flat, coords, p_sse, mask=None, zh=zh, dpi=dpi,
        value_name=tr("PSF 反演斜率", "PSF-predicted slope", zh),
        title=tr("PSF 网络预测斜率的精度与空间误差分布",
                 "Predicted Slope Accuracy & Spatial Error Distribution", zh))
    files.append(p_sse)

    # 代表样本索引（默认：典型 relRMSE 中位帧、最好帧、最难帧 去重）
    if rep_indices is None:
        chosen = []
        for cand in (int(np.argmin(np.abs(rel_i - np.median(rel_i)))),
                     int(np.argmin(rel_i)), int(np.argmax(rel_i))):
            if cand not in chosen:
                chosen.append(cand)
        rep_indices = chosen
    rep_indices = list(rep_indices)[:max(1, int(num_show))]
    r0 = rep_indices[0]
    med_w = int(np.argmin(np.abs(errs["pred"]["rms_per_sample"] - np.median(errs["pred"]["rms_per_sample"]))))

    # 2) 代表样本 PSF 展示大图（若提供 I）
    p_show = None
    if I is not None:
        I_arr = np.asarray(I)
        show_samples = []
        for i in rep_indices:
            show_samples.append(dict(
                psf_in=I_arr[i], pred=pv[i], target=tv[i],
                banner=tr(f"样本 #{i}  |  relRMSE = {rel_i[i]:.3f}，cos = {cos_i[i]:.4f}  |  "
                          f"波前残差 RMS = {errs['pred']['rms_per_sample'][i]:.4f} λ（未校正 "
                          f"{errs['unc']['rms_per_sample'][i]:.4f} λ）",
                          f"Sample #{i} | relRMSE={rel_i[i]:.3f}, cos={cos_i[i]:.4f} | wavefront "
                          f"RMS={errs['pred']['rms_per_sample'][i]:.4f} λ", zh)))
        p_show = os.path.join(out_dir, f"{prefix}_psf_showcase.png")
        plot_hartmann_psf_showcase(show_samples, coords, p_show, zh=zh, dpi=dpi)
        files.append(p_show)

    # 3) 代表帧斜率矢量场对比（真值 / 预测 / 真值-预测叠加）
    p_q = os.path.join(out_dir, f"{prefix}_slope_quiver.png")
    plot_slope_quiver_panels([
        (tr("标签真值斜率", "Label slopes (GT)", zh), coords, tv[r0], None),
        (tr("PSF 网络预测斜率", "PSF network predicted", zh), coords, pv[r0], None),
        (tr("预测与真值叠加对照（红=预测）", "Overlay (red=pred)", zh), coords, tv[r0], None, pv[r0]),
    ], p_q, zh=zh, dpi=dpi, title=tr(f"代表样本 #{r0} 的子孔径斜率矢量场",
                                    f"Slope Vector Field (Sample #{r0})", zh))
    files.append(p_q)

    # 4) Zernike 波前反演相位图（PSF 斜率经 Zernike 最小二乘拟合）
    p_w = os.path.join(out_dir, f"{prefix}_wavefront_maps.png")
    plot_wavefront_phase_and_residual(
        ref_coefs[med_w],
        [(tr("PSF 斜率网络反演", "PSF slope network", zh), errs["pred"]["coefs"][med_w], None)],
        basis, p_w, zh=zh, dpi=dpi,
        true_title=tr("参考真值波前", "Reference wavefront", zh),
        title=tr(f"由 PSF 预测斜率拟合的 2D 波前相位与残差（代表样本 #{med_w}）",
                 f"2D Wavefront Fitted from Predicted Slopes (Sample #{med_w})", zh),
        subtitle=tr("上排：参考波前 vs 预测斜率 Zernike 拟合波前（λ，去 piston）；下排：不校正基线残差 vs 网络反演残差",
                    "Top: reference vs fitted wavefront (λ, piston removed); bottom: uncorrected vs network residual", zh))
    files.append(p_w)

    # 5) 非 piston 逐模态 RMSE 与径向阶分解
    p_m = os.path.join(out_dir, f"{prefix}_zernike_modes.png")
    plot_zernike_modal_analysis([
        (tr("不校正（零斜率基线）", "Uncorrected (zero slopes)", zh), errs["unc"]["per_mode_rmse"], PALETTE["slate"]),
        (tr("PSF 斜率网络", "PSF slope network", zh), errs["pred"]["per_mode_rmse"], PALETTE["blue"]),
    ], basis, p_m, zh=zh, dpi=dpi,
        title=tr("PSF 预测斜率的 Zernike 模态重建精度（相对本任务真值）",
                 "Modal Reconstruction Accuracy of PSF-Predicted Slopes", zh),
        subtitle=tr("左：非 piston 各模态系数 RMSE（λ）；右：按径向阶分组（tilt / 低阶 / 中阶 / 高阶）的误差平方和开根",
                    "Left: per-mode RMSE (λ); right: radial-order breakdown", zh))
    files.append(p_m)

    # 6) 指标分布箱线散点图
    panels = [
        (tr("逐样本斜率相对误差 relRMSE", "Per-sample relative RMSE", zh),
         [(tr("样本分布", "Samples", zh), rel_i, PALETTE["blue"])],
         "relRMSE",
         tr(f"均值 {rel_i.mean():.3f}，中位数 {np.median(rel_i):.3f}，P90 {np.percentile(rel_i, 90):.3f}",
            f"mean {rel_i.mean():.3f}, med {np.median(rel_i):.3f}, P90 {np.percentile(rel_i, 90):.3f}", zh)),
        (tr("逐样本斜率余弦相似度 cos", "Per-sample cosine similarity", zh),
         [(tr("样本分布", "Samples", zh), cos_i, PALETTE["teal"])],
         "cos similarity",
         tr(f"均值 {cos_i.mean():.4f}，中位数 {np.median(cos_i):.4f}",
            f"mean {cos_i.mean():.4f}, median {np.median(cos_i):.4f}", zh)),
        (tr("Zernike 波前残差 RMS（去 piston，λ）", "Wavefront residual RMS (λ)", zh),
         [(tr("不校正基线", "Uncorrected", zh), errs["unc"]["rms_per_sample"], PALETTE["slate"]),
          (tr("网络预测斜率", "Predicted", zh), errs["pred"]["rms_per_sample"], PALETTE["blue"])],
         tr("波前残差 RMS（λ）", "Residual RMS (λ)", zh)),
    ]
    p_dist = os.path.join(out_dir, f"{prefix}_metric_distributions.png")
    plot_metric_boxstrip_grid(panels, p_dist, zh=zh, ncols=3, dpi=dpi,
                              title=tr("PSF→斜率任务测试指标分布统计", "PSF-to-Slope Task Metric Distributions", zh),
                              subtitle=tr(f"共 {B} 个独立测试样本；波前残差由预测斜率经 Zernike 基投影求得",
                                          f"{B} samples; wavefront residual via Zernike projection", zh))
    files.append(p_dist)

    rel_g, cos_g = slope_metrics(p_flat, t_flat)
    return {
        "files": files,
        "rep_indices": [int(i) for i in rep_indices],
        "wavefront_rep_index": med_w,
        "slope_rel_rmse": float(rel_g),
        "slope_cos": float(cos_g),
        "per_sample_rel_rmse_mean": float(rel_i.mean()),
        "per_sample_cos_mean": float(cos_i.mean()),
        "wavefront_rms_uncorrected_waves": errs["unc"]["rms"],
        "wavefront_rms_pred_waves": errs["pred"]["rms"],
        "wavefront_reduction_pct": float(100.0 * (1.0 - errs["pred"]["rms"] / max(errs["unc"]["rms"], 1e-12))),
    }


# ===========================================================================
# 与 test.py 兼容的三个任务测试图套件（内部复用上面的公共原语与各任务图件）
# ===========================================================================
def plot_shack_test_suite(P, T, I, per, geom, summ, results_dir, samples_dir, num_visualize, aux,
                          zh=None):
    """`test.py --task shack` 的测试图入口：旧兼容文件 + 完整公共统计分析图套件。"""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    N = geom.num_subap
    y0, x0 = geom.y0, geom.x0
    ccx = x0 + geom.cell_px / 2.0
    ccy = y0 + geom.cell_px / 2.0

    cp, fp = geom.centroids(P)
    ct, ft = geom.centroids(T)
    ci, fi = geom.centroids(I, subtract_floor=True)
    ci_disp = (np.asarray(aux["cog_input"], dtype=np.float64).reshape(len(P), N, 2)
               if aux.get("cog_input") is not None else ci)
    m = (np.asarray(aux["missing"]).reshape(len(P), N) > 0.5
         if aux.get("missing") is not None else np.zeros((len(P), N), dtype=bool))

    # 1) 质心位移散点（dx, dy，保留原文件名，修复双面板绘制）
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    for i, ax in enumerate(axes):
        scatter_true_vs_pred(cp[..., i], ct[..., i], ax=ax,
                             mask=m, mask_label=tr("输入中缺失的子孔径", "Missing in input", zh),
                             normal_label=tr("未缺失子孔径", "Non-missing", zh),
                             title=f"COG {'dx' if i==0 else 'dy'}",
                             xlabel=f"Target d{'xy'[i]} (px)", ylabel=f"Restored COG d{'xy'[i]} (px)", zh=zh)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "shack_scatter.png"), dpi=180)
    plt.close(fig)

    # 1b) 完整统计分析图（与 analyze_shack.py 完全相同的公共实现）
    shack_statistical_figures(P, T, I, geom, out_dir=results_dir, per=per, aux=aux, zh=zh)

    # 2) 逐子孔径 RMSE
    rmse_in = np.sqrt(np.mean((ci_disp - ct) ** 2, axis=(0, 2)))
    rmse_out = np.sqrt(np.mean((cp - ct) ** 2, axis=(0, 2)))
    per_index_bar_plot(
        [(f"Input COG (mean {rmse_in.mean():.3f} px)", rmse_in, "#94a3b8"),
         (f"Restored COG (mean {rmse_out.mean():.3f} px)", rmse_out, "#dc2626")],
        out_path=os.path.join(results_dir, "shack_rmse_per_subap.png"),
        miss_freq=m.mean(axis=0), title="Per-Subaperture Centroid RMSE: Input COG vs Restored COG",
        ylabel="COG RMSE (px)")

    # 3) 波前残差基线对比
    summary_bar_chart(
        ["Uncorrected\n(zero corr.)", "Input direct\nCOG", "Restored image\nCOG (ours)"],
        [summ.get("wave_zero", np.nan), summ.get("wave_cog_in", np.nan), summ.get("wave_res", np.nan)],
        out_path=os.path.join(results_dir, "shack_wavefront_rms.png"),
        title="Wavefront Residual: Baselines vs ShackRestoreNet")

    # 4) 逐样本详细图（保留原有 quiver + 残差 + 光通量拉平信息）
    fp_ratio_in = fi / np.maximum(np.median(fi, axis=1, keepdims=True), 1e-12)
    fp_ratio_out = fp / np.maximum(fp.mean(axis=1, keepdims=True), 1e-12)
    for i in range(min(num_visualize, len(P))):
        vmax = max(float(T[i].max()), 1e-3) * 1.08
        fig = plt.figure(figsize=(17, 10))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
        a0 = fig.add_subplot(gs[0, 0]); a0.imshow(I[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a0.set_title(f"Input (Sample {i})")
        a1 = fig.add_subplot(gs[0, 1]); a1.imshow(T[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a1.set_title("Target (phase-only, complete)")
        a2 = fig.add_subplot(gs[0, 2]); a2.imshow(P[i, 0], cmap="inferno", vmin=0, vmax=vmax)
        a2.set_title(f"Restored (RMSE {per['cent_rmse'][i]:.3f} px)")
        a3 = fig.add_subplot(gs[1, 0])
        rmax = 0.25 * vmax
        im = a3.imshow(P[i, 0] - T[i, 0], cmap="RdBu_r", vmin=-rmax, vmax=rmax)
        a3.set_title("Restored - Target")
        plt.colorbar(im, ax=a3, fraction=0.046)

        a4 = fig.add_subplot(gs[1, 1])
        a4.quiver(ccx, ccy, ct[i, :, 0], ct[i, :, 1], angles="xy", scale_units="xy",
                  scale=0.04, color="#2563eb", width=0.004, label="Target shift")
        a4.quiver(ccx, ccy, cp[i, :, 0], cp[i, :, 1], angles="xy", scale_units="xy",
                  scale=0.04, color="#dc2626", width=0.003, alpha=0.8, label="Restored shift")
        if m[i].any():
            a4.scatter(ccx[m[i]], ccy[m[i]], s=110, facecolors="none", edgecolors="#f59e0b",
                       linewidths=1.6, label=f"Missing in input ({int(m[i].sum())})")
        a4.set_xlim(0, geom.image_size); a4.set_ylim(geom.image_size, 0)
        a4.set_aspect("equal")
        a4.set_title("COG Displacement Vectors (screen coords)")
        a4.legend(fontsize=8, loc="upper right")

        a5 = fig.add_subplot(gs[1, 2])
        kk = np.arange(N)
        a5.plot(kk, np.clip(fp_ratio_in[i], 0, 2.5), ".", ms=3, color="#64748b", alpha=0.6, label="Input flux/median")
        a5.plot(kk, fp_ratio_out[i], "-", lw=1.2, color="#dc2626", label="Restored flux/mean")
        a5.axhline(1.0, color="#2563eb", ls="--", lw=1, label="Target (ideal uniform)")
        a5.set_ylim(0, 2.6); a5.set_xlabel("Subaperture Index"); a5.set_ylabel("Relative Flux")
        a5.set_title("Flux Equalization (input scattered → restored flat)")
        a5.legend(fontsize=8); a5.grid(True, linestyle=":", alpha=0.4)
        for a in (a0, a1, a2):
            a.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close(fig)


def plot_hartmann_test_suite(P, T, I, results_dir, samples_dir, num_visualize,
                             basis=None, true_coefs=None, coords=None, zh=None):
    """`test.py --task hartmann` 的测试图入口（PSF→斜率）：旧兼容文件 + 完整公共斜率分析图件。"""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    n = len(P)
    scatter_true_vs_pred(P.reshape(-1), T.reshape(-1),
                         out_path=os.path.join(results_dir, "hartmann_scatter.png"),
                         title="Hartmann Slopes: True vs Predicted (from PSF)",
                         xlabel="True Slope", ylabel="Predicted Slope", zh=zh)

    p2 = P.reshape(n, -1, 2)
    t2 = T.reshape(n, -1, 2)
    rmse = np.sqrt(np.mean((p2 - t2) ** 2, axis=(0, 2)))
    per_index_bar_plot(
        [(f"Slope RMSE (mean {rmse.mean():.4f})", rmse, "#2563eb")],
        out_path=os.path.join(results_dir, "hartmann_rmse_per_subap.png"),
        title="Slope RMSE per Subaperture", ylabel="RMSE")

    if coords is None:
        from models.hartmann_geometry import build_circular_subap_coords
        coords = build_circular_subap_coords(p2.shape[1])
    if basis is None:
        from .wavefront import ZernikeSlopeBasis
        basis = ZernikeSlopeBasis(coords, n_max=7, image_size=256, extent=4.8)
    hartmann_statistical_figures(P, T, I, coords, basis, out_dir=results_dir,
                                 true_coefs=true_coefs, zh=zh, num_show=min(3, max(1, num_visualize)))

    for i in range(min(num_visualize, n)):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        axes[0].imshow(I[i, 0], cmap="magma"); axes[0].set_title("In-Focus PSF")
        axes[1].imshow(I[i, 1] if I.shape[1] > 1 else I[i, 0], cmap="magma")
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
        fig.tight_layout()
        fig.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close(fig)


def plot_zernike_test_suite(P, T, results_dir, samples_dir, num_visualize):
    """替代原 test.py 中的 `_plot_zernike`。"""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    n, m = P.shape
    rmse = np.sqrt(np.mean((T - P) ** 2, axis=0))
    per_index_bar_plot(
        [("Mode RMSE", rmse, "#2563eb")],
        out_path=os.path.join(results_dir, "zernike_rmse_per_mode.png"),
        xlabels=[f"Z{i}" for i in range(m)], title="Absolute RMSE per Zernike Mode", ylabel="RMSE")

    scatter_true_vs_pred(P, T, out_path=os.path.join(results_dir, "zernike_scatter.png"),
                         title="Global True vs Predicted Zernike Coefficients",
                         xlabel="True Coefficients", ylabel="Predicted Coefficients")

    for i in range(min(num_visualize, n)):
        plt.figure(figsize=(12, 4))
        x = np.arange(m)
        w = 0.35
        plt.bar(x - w / 2, T[i], w, label="True", alpha=0.85, color="#16a34a")
        plt.bar(x + w / 2, P[i], w, label="Pred", alpha=0.85, color="#dc2626")
        plt.title(f"Sample {i} Zernike Coefficients")
        plt.xlabel("Mode Index")
        plt.legend(); plt.grid(axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()
