# -*- coding: utf-8 -*-
"""PSF→斜率「仿真闭环预训练 → 真实数据微调迁移」实验分析图件。

全部图件只比较**同一任务内部**的不同训练阶段/训练策略模型（预训练、纯真实微调基线、
闭环回放+L2-SP 迁移微调），与 Shack 图像复原任务无关。

图件清单（`plot_all_transfer_figures` 一键生成）：
  1. `transfer_overview.png`：分闭环状态斜率精度、真实集波前误差与相对预训练的遗忘热力图；
  2. `transfer_closed_loop.png`：模型真正放入 AO 闭环迭代后的残余波前收敛曲线、
     收敛/发散率与 DM 行程饱和率对比；
  3. `transfer_training_curves.png`：预训练收敛曲线，以及微调阶段「真实验证集精度 vs
     保留的闭环仿真精度」曲线（直观呈现纯真实微调的灾难性遗忘与回放+L2-SP 的抑制作用）；
  4. `transfer_hard_showcase.png`：典型难闭环状态（过校正、发散、行程饱和等）下 PSF 对
     与各模型「真值蓝矢量 / 预测红矢量」叠加效果。
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from datasets.ao_loop import REGIME_NAMES, REGIME_LABEL_ZH
from .viz import PALETTE, _style_ax, setup_cjk_font


MODEL_COLORS = {
    "static_init": PALETTE["red"],
    "pretrain": PALETTE["blue"],
    "real_only_ft": PALETTE["orange"],
    "transfer_ft": PALETTE["teal"],
}

DEFAULT_MODEL_LABELS = {
    "static_init": "纯静态仿真模型(未闭环预训练)",
    "pretrain": "闭环仿真预训练",
    "real_only_ft": "纯真实数据微调",
    "transfer_ft": "迁移微调(回放+L2-SP)",
}


def _save(fig, out_path, dpi):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_transfer_overview(model_order, regime_table, real_table, out_path,
                           labels=None, dpi=145):
    """2×2 总览图：分状态斜率 relRMSE、相对预训练的误差比热力图、真实测试集波前抑制、模态方向余弦。

    Args:
        regime_table: `{mkey: {"rel": {regime: val}, "dir_cos": {regime: val}, "wave_err": {regime: val}}}`
        real_table:   `{mkey: {"rel":..., "wave_before":..., "wave_remaining":..., "suppression_pct":...}}`
    """
    setup_cjk_font()
    labels = {**DEFAULT_MODEL_LABELS, **(labels or {})}
    present_regimes = [r for r in REGIME_NAMES if any(r in regime_table[m]["rel"] for m in model_order)]
    r_labels = [REGIME_LABEL_ZH.get(r, r) for r in present_regimes]

    fig = plt.figure(figsize=(14.2, 10.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # (0,0) 分状态斜率 relRMSE
    x = np.arange(len(present_regimes))
    w = 0.8 / max(len(model_order), 1)
    for i, m in enumerate(model_order):
        vals = [regime_table[m]["rel"].get(r, np.nan) for r in present_regimes]
        bars = ax1.bar(x + (i - (len(model_order) - 1) / 2) * w, vals, w * 0.92,
                       label=labels.get(m, m), color=MODEL_COLORS.get(m, PALETTE["slate"]),
                       edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}",
                         ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax1.axhline(1.0, color=PALETTE["red"], ls="--", lw=1.1, label="误差=信号基线 (rel=1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(r_labels, fontsize=9)
    ax1.set_ylabel("子孔径斜率 relRMSE（越低越好）", fontsize=10.5)
    ax1.set_title("A. 各闭环状态斜率反演精度（虚线以上比不预测还差）", fontsize=11.5, fontweight="bold")
    all_vals = [regime_table[m]["rel"].get(r, np.nan) for m in model_order for r in present_regimes]
    all_vals = [float(v) for v in all_vals if np.isfinite(v)]
    ymax_bar = max(all_vals + [1.05])
    ax1.set_ylim(0.0, ymax_bar * 1.35)
    ax1.legend(fontsize=8.3, ncol=2, loc="upper center", framealpha=0.95)
    _style_ax(ax1, grid_axis="y")

    # (0,1) 相对预训练的误差比热力图（<1 绿=优于预训练，>1 红=遗忘退化）
    ratios = np.ones((len(present_regimes), len(model_order)), dtype=np.float64)
    for j, m in enumerate(model_order):
        for i, r in enumerate(present_regimes):
            base = regime_table["pretrain"]["rel"].get(r, np.nan) if "pretrain" in model_order else np.nan
            v = regime_table[m]["rel"].get(r, np.nan)
            ratios[i, j] = (v / base) if (np.isfinite(base) and base > 1e-8) else np.nan
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad("#e2e8f0")
    im = ax2.imshow(np.clip(ratios, 0, 3.0), cmap=cmap, vmin=0.0, vmax=2.0, aspect="auto")
    ax2.set_xticks(range(len(model_order)))
    ax2.set_xticklabels([labels.get(m, m) for m in model_order], fontsize=8.8, rotation=12, ha="right")
    ax2.set_yticks(range(len(present_regimes)))
    ax2.set_yticklabels(r_labels, fontsize=9)
    for i in range(len(present_regimes)):
        for j in range(len(model_order)):
            v = ratios[i, j]
            txt = f"{v:.2f}×" if np.isfinite(v) else "—"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=9.5, fontweight="bold",
                     color="white" if (np.isfinite(v) and (v < 0.35 or v > 1.75)) else "#0f172a")
    cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cb.set_label("斜率 relRMSE / 预训练 relRMSE（<1 更好）", fontsize=8.5)
    ax2.set_title("B. 各模型相对闭环预训练的斜率误差倍数（看危险态是否被遗忘）", fontsize=11.5, fontweight="bold")

    # (1,0) 真实测试集波前：不校正 vs 模型校正后剩余 RMS（λ）
    w_b = [real_table[m].get("wave_before", 0.0) for m in model_order]
    w_a = [real_table[m].get("wave_remaining", 0.0) for m in model_order]
    x3 = np.arange(len(model_order))
    bw = 0.34
    b1 = ax3.bar(x3 - bw / 2, w_b, bw, color=PALETTE["slate"], label="不校正入射波前 RMS")
    b2 = ax3.bar(x3 + bw / 2, w_a, bw, color=[MODEL_COLORS.get(m, PALETTE["blue"]) for m in model_order],
                 label="用模型斜率拟合校正后剩余 RMS")
    for b, v in zip(b2, w_a):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    w_max = max(w_b + w_a + [0.05])
    for i, m in enumerate(model_order):
        sup = real_table[m].get("suppression_pct", 0.0)
        # 放在两根柱子中较高者上方，避免负抑制时文字压进红柱；负抑制标红提示
        y_txt = max(w_b[i], w_a[i]) + w_max * 0.075
        ax3.text(i, y_txt, f"抑制 {sup:.1f}%", ha="center", va="bottom",
                 fontsize=9, color=PALETTE["green"] if sup >= 0 else PALETTE["red"], fontweight="bold")
    ax3.set_ylim(0.0, w_max * 1.40)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([labels.get(m, m) for m in model_order], fontsize=8.8, rotation=8)
    ax3.set_ylabel("Zernike 波前 RMS（λ，去 piston/tilt）", fontsize=10)
    ax3.set_title("C. 真实测试集（ZerCof 标签）：模型对畸变波前的校正抑制能力", fontsize=11.5, fontweight="bold")
    ax3.legend(fontsize=8.5, loc="upper center", ncol=2)
    _style_ax(ax3, grid_axis="y")

    # (1,1) 分状态可控模态方向余弦
    for i, m in enumerate(model_order):
        vals = [regime_table[m]["dir_cos"].get(r, np.nan) for r in present_regimes]
        ax4.plot(x, vals, "-o", lw=2.0, ms=5, color=MODEL_COLORS.get(m, PALETTE["blue"]),
                 label=labels.get(m, m))
    ax4.axhline(0.0, color="#64748b", ls=":", lw=1.2, label="零方向相关（闭环不可用线）")
    ax4.set_xticks(x)
    ax4.set_xticklabels(r_labels, fontsize=8.8)
    ax4.set_ylabel("可控模态方向余弦 cos(û, u_true)", fontsize=10)
    ax4.set_ylim(-1.05, 1.05)
    ax4.set_title("D. 各状态下「往哪个方向校正」的方向正确性（越接近 1 越安全）", fontsize=11.5, fontweight="bold")
    ax4.legend(fontsize=8, ncol=2, loc="lower left")
    _style_ax(ax4)

    fig.suptitle("PSF→子孔径斜率任务：仿真闭环预训练与真实迁移微调实验总览",
                 fontsize=15, fontweight="bold")
    _save(fig, out_path, min(dpi, 145))


def plot_closed_loop_benchmark(rollouts_by_model, out_path, labels=None, dpi=140):
    """2×3 闭环在环测试图：上排残余波前收敛曲线（含 P10-P90 带），下排收敛/发散/DM饱和率。"""
    setup_cjk_font()
    labels = {**DEFAULT_MODEL_LABELS, **(labels or {})}
    # 取所有模型共有的增益键
    first = next(iter(rollouts_by_model.values()))
    gains = list(first.keys())[:3]
    ng = len(gains)

    fig = plt.figure(figsize=(14.8, 9.0), constrained_layout=True)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3)
    steps = first[gains[0]]["steps"]

    for j, gk in enumerate(gains):
        ax = fig.add_subplot(gs[0, j])
        gval = first[gk]["metrics"]["gain"]
        for m in rollouts_by_model:
            r = rollouts_by_model[m][gk]
            col = MODEL_COLORS.get(m, PALETTE["blue"])
            mean = np.asarray(r["rms_curve_mean"], dtype=np.float64)
            lo = np.asarray(r["rms_curve_p10"], dtype=np.float64)
            hi = np.asarray(r["rms_curve_p90"], dtype=np.float64)
            ax.fill_between(r["steps"], lo, hi, color=col, alpha=0.13, linewidth=0)
            ax.plot(r["steps"], mean, color=col, lw=2.2, label=labels.get(m, m))
        ax.axhline(first[gk]["rms_curve_mean"][0] * 0.5, color="#94a3b8", ls=":", lw=1.0)
        ax.set_xlabel("闭环迭代步数 k", fontsize=10)
        ax.set_ylabel("残余波前 RMS（λ）", fontsize=10)
        ax.set_title(f"{chr(65 + j)}. 回路积分增益 g = {gval:g} 的残余波前演化", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7.4 if len(rollouts_by_model) >= 4 else 8.2, loc="upper right")
        max_hi = max(float(np.nanmax(rollouts_by_model[m][gk]["rms_curve_p90"])) for m in rollouts_by_model)
        ax.set_ylim(0.0, max_hi * 1.22)
        _style_ax(ax)

    bottom_specs = [
        ("converged_rate", "D. 闭环收敛率（最终 RMS < 0.5×初始）", "收敛率（越高越好）"),
        ("diverged_rate", "E. 闭环发散/超调率（越低越安全）", "发散率（越低越好）"),
        ("stroke_sat_rate", "F. DM 行程饱和触发率（越低越不伤镜）", "饱和触发比例"),
    ]
    for j, (key, title, ylabel) in enumerate(bottom_specs):
        ax = fig.add_subplot(gs[1, j])
        x = np.arange(ng)
        w = 0.8 / max(len(rollouts_by_model), 1)
        for i, (m, rd) in enumerate(rollouts_by_model.items()):
            vals = [100.0 * float(rd[gk]["metrics"][key]) for gk in gains]
            bars = ax.bar(x + (i - (len(rollouts_by_model) - 1) / 2) * w, vals, w * 0.9,
                          color=MODEL_COLORS.get(m, PALETTE["blue"]), label=labels.get(m, m))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{v:.0f}",
                        ha="center", va="bottom",
                        fontsize=7.0 if len(rollouts_by_model) >= 4 else 8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"g={first[gk]['metrics']['gain']:g}" for gk in gains], fontsize=9.5)
        ax.set_ylim(0, 118)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        _style_ax(ax, grid_axis="y")

    fig.suptitle("模型在环闭环部署仿真：网络直接看 PSF 驱动变形镜时的收敛性与安全性",
                 fontsize=14.5, fontweight="bold")
    _save(fig, out_path, min(dpi, 140))


def plot_training_curves(pre_history, ft_histories, out_path, labels=None, dpi=145):
    """训练与微调过程曲线（可选 pre_history 为 None 时只画微调）。"""
    setup_cjk_font()
    labels = {**DEFAULT_MODEL_LABELS, **(labels or {})}
    has_pre = bool(pre_history)

    if has_pre:
        fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), constrained_layout=True)
        ft_axes = (axes[1], axes[2])
    else:
        fig, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
        axes = (None, axes2[0], axes2[1])
        ft_axes = (axes2[0], axes2[1])
    fig.patch.set_facecolor("white")

    if has_pre:
        ax = axes[0]
        ep = [r["epoch"] for r in pre_history]
        ax.plot(ep, [r["train_loss"] for r in pre_history], "-o", ms=3, lw=1.8,
                color=PALETTE["blue"], label="训练损失")
        ax.plot(ep, [r["val_loss"] for r in pre_history], "-s", ms=3, lw=1.8,
                color=PALETTE["red"], label="验证损失")
        ax.set_yscale("log")
        ax.set_xlabel("预训练 Epoch", fontsize=10)
        ax.set_ylabel("加权斜率损失（对数坐标）", fontsize=10)
        ax.set_title("A. 闭环仿真预训练损失收敛曲线", fontsize=11.5, fontweight="bold")
        ax.legend(fontsize=8.5)
        _style_ax(ax)

    ft_list = list(ft_histories.items())
    letters = ("B", "C") if has_pre else ("A", "B")
    for letter, ax, (metric_key, ylabel, title) in zip(letters, ft_axes, (
        ("val_rel", "真实验证集斜率 relRMSE（越低越好）", "微调在真实验证集上的表现"),
        ("sim_val_worst_rel", "闭环仿真最难状态 relRMSE（越低越好）", "微调对闭环危险状态的「记忆保持」"),
    )):
        for mkey, hist in ft_list:
            if not hist:
                continue
            xs = [r["epoch"] for r in hist]
            ys = [r.get(metric_key, np.nan) for r in hist]
            ax.plot(xs, ys, "-o", ms=4, lw=2.0, color=MODEL_COLORS.get(mkey, PALETTE["blue"]),
                    label=labels.get(mkey, mkey))
        ax.set_xlabel("微调 Epoch", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{letter}. {title}", fontsize=11.5, fontweight="bold")
        ax.legend(fontsize=8.5)
        _style_ax(ax)

    fig.suptitle("训练过程诊断：纯真实微调提升静态集精度时是否遗忘闭环状态？",
                 fontsize=14, fontweight="bold")
    fw = fig.get_size_inches()[0]
    _save(fig, out_path, min(dpi, 145, 2150.0 / max(fw, 1.0)))


def plot_hard_state_showcase(samples, model_order, out_path, labels=None, dpi=135):
    """典型难闭环状态展示：前两列为在焦/离焦 PSF，后三列为各模型 真值(蓝)+预测(红) 矢量叠加。

    Args:
        samples: `[{"regime": str, "images": [2,H,W], "true_slope": [2N], "preds": {mkey: [2N]}}]`
    """
    from models.hartmann_geometry import build_circular_subap_coords

    setup_cjk_font()
    labels = {**DEFAULT_MODEL_LABELS, **(labels or {})}
    # 矢量图面板默认聚焦微调阶段的 3 个核心模型（static_init 在总览与闭环图中对比）
    core_order = [m for m in model_order if m in samples[0]["preds"] and m != "static_init"]
    model_order = core_order or model_order
    n_rows = len(samples)
    n_models = len(model_order)
    n_cols = 2 + n_models

    # 固定像素布局（英寸定位），避免 quiver 文字互相重叠
    S = 2.55
    row_step = S + 0.52
    col_step = S + 0.30
    left0, top0 = 1.15, 1.45
    FIG_W = left0 + (n_cols - 1) * col_step + S + 0.35
    FIG_H = top0 + (n_rows - 1) * row_step + S + 0.85
    dpi = min(dpi, 135, 2150.0 / max(FIG_W, 1.0))
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
    fig.patch.set_facecolor("white")

    coords = build_circular_subap_coords(samples[0]["true_slope"].size // 2)
    # 全局统一箭头尺度（保证不同模型之间幅度可比）
    all_vec = []
    for s in samples:
        all_vec.append(s["true_slope"].reshape(-1, 2))
        for m in model_order:
            all_vec.append(np.asarray(s["preds"][m]).reshape(-1, 2))
    vmax = max(float(np.abs(np.concatenate(all_vec, axis=0)).max()), 1e-6)
    quiver_scale = vmax * 2.8

    fig.text(0.5, 0.962, "典型闭环危险状态观测与斜率预测叠加（蓝=真实斜率，红=模型预测）",
             ha="center", va="center", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.928, "所有矢量面板共享同一箭头比例尺；行标签给出闭环状态与样本真值波前 RMS",
             ha="center", va="center", fontsize=10, color=PALETTE["dark_slate"])

    for i, s in enumerate(samples):
        y_top = top0 + i * row_step
        # 左侧行说明
        r = s["regime"]
        zh = REGIME_LABEL_ZH.get(r, r)
        true_c = s.get("wave_rms")
        side_txt = f"样本 {i+1}\n{zh}"
        if true_c is not None:
            side_txt += f"\n真值RMS\n{true_c:.3f} λ"
        fig.text(0.03, (FIG_H - (y_top - 0.18 + S * 0.5)) / FIG_H, side_txt,
                 fontsize=9.5, fontweight="bold", color=PALETTE["dark_slate"], va="center", linespacing=1.5)

        # 在焦 / 离焦 PSF
        for ch, ttl in ((0, "在焦 PSF 输入"), (1, "离焦 PSF 输入")):
            x0 = left0 + ch * col_step
            ax = fig.add_axes([x0 / FIG_W, (FIG_H - (y_top + S)) / FIG_H, S / FIG_W, S / FIG_H])
            img = np.asarray(s["images"][ch], dtype=np.float32)
            # gamma 拉伸让 PSF 弱衍射环结构可见
            im_show = np.power(np.clip(img / (img.max() + 1e-8), 0, 1), 0.55)
            ax.imshow(im_show, cmap="magma", origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(ttl if i == 0 else "", fontsize=10.5, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_color("#cbd5e1")

        # 模型矢量叠加面板
        t = np.asarray(s["true_slope"]).reshape(-1, 2)
        for j, m in enumerate(model_order):
            col_idx = 2 + j
            x0 = left0 + col_idx * col_step
            ax = fig.add_axes([x0 / FIG_W, (FIG_H - (y_top + S)) / FIG_H, S / FIG_W, S / FIG_H])
            p = np.asarray(s["preds"][m]).reshape(-1, 2)
            err = np.linalg.norm(p - t) / (np.linalg.norm(t) + 1e-12)
            ax.add_patch(Circle((0, 0), 0.96, fill=False, ec="#cbd5e1", lw=1.0, ls="--"))
            ax.quiver(coords[:, 0], coords[:, 1], t[:, 0], t[:, 1], color=PALETTE["blue"],
                      angles="xy", scale_units="xy", scale=quiver_scale, width=0.007, alpha=0.92)
            ax.quiver(coords[:, 0], coords[:, 1], p[:, 0], p[:, 1], color=PALETTE["red"],
                      angles="xy", scale_units="xy", scale=quiver_scale, width=0.007, alpha=0.88)
            ax.scatter(coords[:, 0], coords[:, 1], s=3, color="#64748b", alpha=0.5)
            ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(labels.get(m, m), fontsize=10.5, fontweight="bold",
                             color=MODEL_COLORS.get(m, "black"))
            ax.text(0.5, -0.055, f"relRMSE = {err:.3f}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=9, fontweight="bold",
                    color=PALETTE["green"] if err < 0.6 else PALETTE["red"])

    _save(fig, out_path, dpi)


def plot_all_transfer_figures(out_dir, model_order, regime_table, real_table,
                              rollouts_by_model, pre_history, ft_histories,
                              showcase_samples, labels=None, dpi=145):
    """一次生成全部 4 张迁移分析图，返回 `{文件名: 绝对/相对路径}`。"""
    paths = {
        "overview": os.path.join(out_dir, "transfer_overview.png"),
        "closed_loop": os.path.join(out_dir, "transfer_closed_loop.png"),
        "training_curves": os.path.join(out_dir, "transfer_training_curves.png"),
        "showcase": os.path.join(out_dir, "transfer_hard_showcase.png"),
    }
    plot_transfer_overview(model_order, regime_table, real_table, paths["overview"], labels, dpi)
    plot_closed_loop_benchmark(rollouts_by_model, paths["closed_loop"], labels, dpi)
    plot_training_curves(pre_history, ft_histories, paths["training_curves"], labels, dpi)
    plot_hard_state_showcase(showcase_samples, model_order, paths["showcase"], labels, dpi)
    return paths
