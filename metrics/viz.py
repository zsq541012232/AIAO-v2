# -*- coding: utf-8 -*-
"""哈特曼 / 斜率 / 波前评估与展示的统一可视化模块。

`shack`（哈特曼去噪补全）、`hartmann`（PSF→斜率）与 `zernike` 三类任务共享底层绘图原语，
避免在 `test.py`、独立分析脚本中重复维护散点图、逐子孔径柱状图、波前图等代码。

特点：
- 自动检测系统 CJK 字体（Noto Sans CJK / 文泉驿 / 微软雅黑 / 黑体 / 苹方），有则中文标注、
  无则自动回退英文标注，保证在无中文字体的 GPU 服务器上也不会出现方框乱码（可用 `zh=` 强制指定）；
- 复杂多面板大图使用英寸绝对坐标排版，避免标题/色标/图例相互重叠；
- 波前相位分布统一用 Zernike 系数经 `ZernikeSlopeBasis.wavefront_map` 生成（单位：波长 λ）。
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle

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
                         title=None, xlabel=None, ylabel=None, dpi=200, zh=None):
    """真值 vs 预测散点图（支持 1D 斜率展平、Zernike 系数，或 [B,N,2] 双分量质心）。

    - `mask`（bool，与 `target` 同维可展平）非空时：非掩膜组蓝色、掩膜组红色分开画；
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
        if mv is None:
            mv = np.zeros(tv.shape, dtype=bool)
        else:
            mv = np.asarray(mv).ravel().astype(bool)
            if mv.size != tv.size and tv.size % mv.size == 0:
                mv = np.repeat(mv, tv.size // mv.size)
        if (~mv).any():
            a.scatter(tv[~mv], pv[~mv], s=6, alpha=0.32, color="#2563eb",
                      label=tr("普通子孔径/样本", "Non-missing", zh))
        if mv.any():
            a.scatter(tv[mv], pv[mv], s=13, alpha=0.75, color="#dc2626",
                      label=tr("输入中缺失的子孔径", "Missing in input", zh))
        lim = max(float(np.percentile(np.abs(tv), 99.5)) * 1.25,
                  float(np.percentile(np.abs(pv), 99.5)) * 1.25, 0.1)
        a.plot([-lim, lim], [-lim, lim], "k--", lw=1.1, label="y = x")
        a.axhline(0, color="k", lw=0.4); a.axvline(0, color="k", lw=0.4)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        corr = float(np.corrcoef(tv, pv)[0, 1]) if tv.size > 1 and tv.std() > 1e-12 and pv.std() > 1e-12 else 1.0
        rmse = float(np.sqrt(np.mean((pv - tv) ** 2)))
        a.set_xlabel(xl or tr("真值", "True", zh))
        a.set_ylabel(yl or tr("预测", "Predicted", zh))
        a.set_title(f"{ttl or ''} corr={corr:.4f}, RMSE={rmse:.4f}".strip(), fontsize=11)
        a.grid(True, linestyle=":", alpha=0.45)
        a.legend(fontsize=8, loc="upper left")

    if is_2d_vec:
        m_in = mask
        for i, (nm, sym) in enumerate((("x 分量", "dx (px)"), ("y 分量", "dy (px)"))):
            title_i = (f"{title} · {nm}" if title else tr(f"质心位移 {sym}", f"{sym}", zh))
            _draw_one(axes[i], p[..., i], t[..., i], m_in, title_i, sym, f"Pred {sym}")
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
                                      remove_tilt=False, dpi=150, zh=None, title=None):
    """2D 波前反演展示图：上排为各方法反演的 2D 波前相位（λ），下排为相对真值的残差分布。

    Args:
        true_coefs:   [K] 真值 Zernike 系数（波长单位）
        method_coefs: ``[(名称, coefs [K] 或 None, rms_waves float 或 None), ...]``；
                      第一个位置通常放「不校正基线」（coefs=None 即全零波前）
        basis:        `ZernikeSlopeBasis`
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
    titles_row1 = [tr("入射真值波前（未校正）", "True Wavefront (Uncorrected)", zh)]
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

    S = 2.35
    gap_x = 0.38
    gap_y = 0.78
    FIG_W = 0.85 + ncols * S + (ncols - 1) * gap_x + 0.65
    FIG_H = 1.85 + 2 * S + gap_y + 0.85
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")

    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2 - 0.2, 0.38,
               title or tr("波前反演对比：二维相位分布与残差（由子孔径斜率经同一 Zernike 基最小二乘重建）",
                           "Wavefront Reconstruction: 2D Phase and Residual Maps (in λ)", zh),
               ha="center", va="center", fontsize=16, fontweight="bold")
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2 - 0.2, 0.86,
               tr("上排：2D 波前相位分布（单位 λ，已去 piston）     下排：相对入射真值的残差分布（单位 λ，下排共享色标）",
                   "Top: 2D wavefront (λ, piston removed)   Bottom: residual vs truth (λ, shared color scale)", zh),
               ha="center", va="center", fontsize=11, color="#444444")

    ext = [lin[i0], lin[i1], lin[i1], lin[i0]]
    im_w = im_r = None
    for c in range(ncols):
        x_in = 0.65 + c * (S + gap_x)
        ax1 = _inch_ax(fig, FIG_W, FIG_H, x_in, 1.24, S, S)
        im_w = ax1.imshow(np.ma.masked_invalid(wave_maps[c][i0:i1, i0:i1]),
                          cmap="RdBu_r", vmin=-wmax, vmax=wmax, extent=ext)
        ax1.set_title(titles_row1[c], fontsize=11.5, fontweight="bold", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2 = _inch_ax(fig, FIG_W, FIG_H, x_in, 1.24 + S + gap_y, S, S)
        im_r = ax2.imshow(np.ma.masked_invalid(resid_maps[c][i0:i1, i0:i1]),
                          cmap="RdBu_r", vmin=-rmax, vmax=rmax, extent=ext)
        ax2.set_title(res_col_titles[c], fontsize=10.5, pad=5)
        ax2.set_xticks([]); ax2.set_yticks([])

    # 右侧色标
    cax1 = fig.add_axes([(FIG_W - 0.52) / FIG_W, (FIG_H - 1.24 - S) / FIG_H, 0.16 / FIG_W, S / FIG_H])
    fig.colorbar(im_w, cax=cax1, label="λ")
    cax2 = fig.add_axes([(FIG_W - 0.52) / FIG_W, (FIG_H - (1.24 + S + gap_y) - S) / FIG_H,
                         0.16 / FIG_W, S / FIG_H])
    fig.colorbar(im_r, cax=cax2, label="λ")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_slope_quiver_panels(panels, out_path, dpi=150, zh=None, title=None, xlim=(-1.05, 1.05)):
    """多组子孔径斜率矢量场对比图。

    Args:
        panels: `[(子图标题, coords [N,2] 归一化坐标, vec [N,2] 斜率向量, missing_mask 或 None), ...]`
    """
    n = len(panels)
    S = 3.1
    gap = 0.35
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    FIG_W = 0.8 + cols * S + (cols - 1) * gap + 0.5
    FIG_H = 1.45 + rows * (S + 0.65)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    _inch_text(fig, FIG_W, FIG_H, FIG_W / 2, 0.40,
               title or tr("子孔径斜率矢量场对比", "Subaperture Slope Vector Field", zh),
               ha="center", va="center", fontsize=16, fontweight="bold")

    # 统一箭头长度尺度，确保跨子图可比
    max_v = max(float(np.linalg.norm(np.asarray(p[2]).reshape(-1, 2), axis=1).max()) for p in panels)
    max_v = max(max_v, 1e-6)
    # 让最大矢量约画 0.45 个归一化半径长度：quiver scale = 数据长度 / 显示长度
    scale = max_v / 0.45

    for idx, (name, coords, vec, mm) in enumerate(panels):
        r, c = divmod(idx, cols)
        x_in = 0.55 + c * (S + gap)
        y_top = 0.98 + r * (S + 0.65)
        ax = _inch_ax(fig, FIG_W, FIG_H, x_in, y_top, S, S)
        coords = np.asarray(coords).reshape(-1, 2)
        vec = np.asarray(vec).reshape(-1, 2)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(th), np.sin(th), color="#94a3b8", lw=0.8, ls="--")
        ax.quiver(coords[:, 0], -coords[:, 1], vec[:, 0], -vec[:, 1],
                  angles="xy", scale_units="xy", scale=scale, color="#2563eb", width=0.004)
        if mm is not None:
            m = np.asarray(mm).ravel() > 0.5
            if m.any():
                ax.scatter(coords[m, 0], -coords[m, 1], s=75, facecolors="none",
                           edgecolors="#f59e0b", linewidths=1.5,
                           label=tr("缺失子孔径位置", "Missing cells", zh))
                ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(*xlim); ax.set_ylim(-xlim[1], -xlim[0])
        ax.set_aspect("equal")
        rms_v = float(np.sqrt(np.mean(vec ** 2)))
        ax.set_title(f"{name}\nRMS={rms_v:.3f}", fontsize=10.5)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.15)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# ===========================================================================
# 与 test.py 兼容的三个任务测试图套件（内部复用上面的公共原语）
# ===========================================================================
def plot_shack_test_suite(P, T, I, per, geom, summ, results_dir, samples_dir, num_visualize, aux):
    """替代原 test.py 中的 `_plot_shack`，输出文件名保持兼容。"""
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

    # 1) 质心位移散点（dx, dy）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for i, ax in enumerate(axes):
        scatter_true_vs_pred(cp[..., i:i+1], ct[..., i:i+1], ax=ax,
                             mask=m, title=f"{'dx' if i==0 else 'dy'} (px)",
                             xlabel=f"Target d{'xy'[i]} (px)", ylabel=f"Restored COG d{'xy'[i]} (px)")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "shack_scatter.png"), dpi=200)
    plt.close(fig)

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


def plot_hartmann_test_suite(P, T, I, results_dir, samples_dir, num_visualize):
    """替代原 test.py 中的 `_plot_hartmann`（PSF→斜率），内部复用公共散点/柱状原语。"""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    n = len(P)
    scatter_true_vs_pred(P, T, out_path=os.path.join(results_dir, "hartmann_scatter.png"),
                         title="Hartmann Slopes: True vs Predicted (from PSF)",
                         xlabel="True Slope", ylabel="Predicted Slope")

    p2 = P.reshape(n, -1, 2)
    t2 = T.reshape(n, -1, 2)
    rmse = np.sqrt(np.mean((p2 - t2) ** 2, axis=(0, 2)))
    per_index_bar_plot(
        [(f"Slope RMSE (mean {rmse.mean():.4f})", rmse, "#2563eb")],
        out_path=os.path.join(results_dir, "hartmann_rmse_per_subap.png"),
        title="Slope RMSE per Subaperture", ylabel="RMSE")

    for i in range(min(num_visualize, n)):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        axes[0].imshow(I[i, 0], cmap="gray"); axes[0].set_title("In-Focus PSF")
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
