# -*- coding: utf-8 -*-
"""生成专利交底书附图：图 1~7 原理示意图 + 图 8~12 实验验证图。

依赖：
  - patent/experiment_results/results_mapping.json
  - patent/experiment_results/results_eval.json
  - patent/experiment_results/datasets.npz
输出：patent/figures/fig01.png ... fig12.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from metrics.viz import setup_cjk_font  # noqa: E402

FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "experiment_results")
os.makedirs(FIG_DIR, exist_ok=True)
setup_cjk_font()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

C_BLUE = "#2F6DB5"
C_LBLUE = "#EAF2FB"
C_ORANGE = "#D9822B"
C_LORANGE = "#FDF1E3"
C_GREEN = "#2E8B57"
C_LGREEN = "#E8F5EC"
C_RED = "#C0392B"
C_LRED = "#FBEAE8"
C_GRAY = "#5A6470"
C_LGRAY = "#F2F4F7"
C_PURPLE = "#6C4AB6"
C_LPURPLE = "#F0EBFA"


# ---------------------------------------------------------------------------
# 通用绘图工具
# ---------------------------------------------------------------------------
def new_canvas(w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), fc=C_LBLUE, ec=C_BLUE, title_size=11.5,
        body_size=9.2, lw=1.7, title_color="#123B66", align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    cx = x + w / 2 if align == "center" else x + 0.16
    if lines:
        ax.text(cx, y + h * 0.77, title, ha=align, va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3)
        ys = np.linspace(y + h * 0.56, y + h * 0.18, len(lines))
        for yy, ln in zip(ys, lines):
            ax.text(cx, yy, ln, ha=align, va="center", fontsize=body_size, color="#2B2B2B", zorder=3)
    else:
        ax.text(cx, y + h / 2, title, ha=align, va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3)


def arrow(ax, p1, p2, color=C_BLUE, lw=2.0, ls="-", rad=0.0, zorder=4):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=15, lw=lw,
                                 color=color, linestyle=ls, zorder=zorder,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def elbow(ax, pts, color=C_BLUE, lw=2.0, ls="-", zorder=4):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 1 系统整体架构
# ---------------------------------------------------------------------------
def fig01():
    fig, ax = new_canvas(15.5, 8.8, (0, 16), (0, 9.2))
    # 顶部提示
    ax.add_patch(FancyBboxPatch((0.35, 8.15), 4.6, 0.72, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=C_LGRAY, ec="#B8C0CC", lw=1.2))
    ax.text(2.65, 8.51, "闭环帧周期 4 ms（250 Hz）", ha="center", va="center",
            fontsize=10.5, color=C_GRAY, fontweight="bold")

    y_top, h_top, w_top = 5.75, 1.75, 2.15
    xs = [0.35, 2.95, 5.55, 8.15, 10.75, 13.35]
    top_boxes = [
        ("大气湍流 φ_atm(t)", ["Taylor 冻结流", "φ(ρ,t)=φ(ρ−vt,0)"], C_LBLUE, C_BLUE),
        ("残余波前", ["φ_res = φ_atm − φ_DM", "15 阶泽尼克展开"], C_LGREEN, C_GREEN),
        ("相位多样性成像", ["在焦 PSF + 离焦 PSF", "离焦 2 rad（Noll j=4）"], C_LBLUE, C_BLUE),
        ("图像预处理", ["单帧截负 + 最大值归一化", "双通道堆叠 + log1p"], C_LBLUE, C_BLUE),
        ("ZernikeNet 波前传感", ["轻量化卷积神经网络", "输出 15 阶残差系数"], C_LPURPLE, C_PURPLE),
        ("残差系数预测", ["â_res(k)", "Noll j=2~16"], C_LORANGE, C_ORANGE),
    ]
    for x, (t, lns, fc, ec) in zip(xs, top_boxes):
        box(ax, x, y_top, w_top, h_top, t, lns, fc=fc, ec=ec, title_size=10.8, body_size=8.8)
    for i in range(5):
        arrow(ax, (xs[i] + w_top + 0.03, y_top + h_top / 2), (xs[i + 1] - 0.03, y_top + h_top / 2))

    # 底部控制链路（右→左）
    y_bot, h_bot, w_bot = 2.05, 1.75, 2.85
    box(ax, 10.35, y_bot, w_bot, h_bot, "积分控制律",
        ["a_DM(k+1) = a_DM(k) + g·â_res(k)", "默认 g = 0.3（可调）"], fc=C_LORANGE, ec=C_ORANGE)
    box(ax, 6.55, y_bot, w_bot, h_bot, "Zernike→DM 物理映射",
        ["M = H$^{+}$·λZ/(4π)", "Tikhonov α = 1e-3"], fc=C_LGREEN, ec=C_GREEN)
    box(ax, 2.75, y_bot, w_bot, h_bot, "11×11 连续面形 DM",
        ["高斯影响函数 H（121 致动器）", "反射式相位放大 4π/λ"], fc=C_LGRAY, ec=C_GRAY)

    # 6 → 7（右侧下折）
    elbow(ax, [(14.42, y_top), (14.42, 2.93), (13.25, 2.93)], color=C_ORANGE)
    # 7 → 8 → 9
    arrow(ax, (10.35, y_bot + h_bot / 2), (9.43, y_bot + h_bot / 2), color=C_ORANGE)
    arrow(ax, (6.55, y_bot + h_bot / 2), (5.63, y_bot + h_bot / 2), color=C_GREEN)
    # 9 → 2（左侧上折，反馈回残余波前）
    elbow(ax, [(4.17, y_bot + h_bot), (4.17, 4.75), (4.02, 4.75), (4.02, y_top)], color=C_GRAY)
    ax.text(4.28, 4.42, "施加 DM 相位", fontsize=8.8, color=C_GRAY, ha="left", va="center")

    # 底部监控条
    ax.add_patch(FancyBboxPatch((0.35, 0.35), 15.15, 1.12, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#F7F9FC", ec="#B8C0CC", lw=1.3, ls="--"))
    ax.text(7.92, 0.91, "性能监控与可视化：残余波前 RMS 收敛曲线 · 收敛率 / 发散率 · DM 指令与致动器行程 · 在焦/离焦 PSF · 扩展目标成像",
            ha="center", va="center", fontsize=9.8, color=C_GRAY)
    for x0 in (4.0, 11.0):
        arrow(ax, (x0, 1.47), (x0, y_bot - 0.03), color="#9AA4B2", lw=1.4, ls=(0, (4, 3)))
    return save(fig, "fig01.png")


# ---------------------------------------------------------------------------
# 图 2 泽尼克模态-致动器映射原理
# ---------------------------------------------------------------------------
def fig02(res_map=None):
    fig, ax = new_canvas(15.5, 8.6, (0, 16), (0, 9.0))
    # 左侧：11×11 致动器阵列示意
    ax.add_patch(Rectangle((0.35, 1.55), 4.75, 5.9, fc="#FAFBFD", ec="#C9D2DE", lw=1.2, zorder=1))
    ax.text(2.72, 7.06, "11×11 连续面形致动器阵列", ha="center", va="center", fontsize=10.8,
            fontweight="bold", color="#123B66")
    axs = fig.add_axes([0.045, 0.215, 0.275, 0.56])
    g = np.linspace(-1, 1, 11)
    GX, GY = np.meshgrid(g, g)
    axs.scatter(GX.ravel(), GY.ravel(), s=34, c="#DCE6F2", edgecolors="#7A93B5", linewidths=0.8, zorder=3)
    axs.add_patch(Circle((0, 0), 0.86, fill=False, ec=C_ORANGE, lw=1.8, ls="--", zorder=4))
    axs.scatter([0.2], [0.2], s=110, c=C_ORANGE, edgecolors="white", linewidths=1.2, zorder=5)
    axs.annotate("高斯影响函数", xy=(0.2, 0.2), xytext=(0.35, 0.62), fontsize=8.5, color=C_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2))
    axs.text(0.0, -1.12, "虚线圆：有效通光孔径；相邻致动器间距 d", ha="center", fontsize=8.2, color=C_GRAY)
    axs.set_xlim(-1.25, 1.25); axs.set_ylim(-1.25, 1.1); axs.set_aspect("equal"); axs.axis("off")

    # 中间流程
    flow = [
        (7.35, "泽尼克系数向量 a（15 维）", "φ(ρ) = Σ a_k Z_k(ρ)"),
        (5.80, "目标镜面高度", "h_target = λ·φ / (4π)（反射 2 倍光程）"),
        (4.25, "Tikhonov 正则化最小二乘", r"$H^{+}=(H^{T}H+\alpha I)^{-1}H^{T}$，α = 1e-3"),
        (2.70, "致动器高度向量 u（121 维）", "u = H$^{+}$·h_target = M·a"),
        (1.15, "DM 实际相位", "φ_DM = (4π/λ)·H·u"),
    ]
    for i, (y, t, sub) in enumerate(flow):
        fc, ec = (C_LGREEN, C_GREEN) if i in (2, 3) else (C_LBLUE, C_BLUE)
        box(ax, 5.35, y, 4.75, 1.12, t, [sub], fc=fc, ec=ec, title_size=9.8, body_size=8.8)
        if i < len(flow) - 1:
            arrow(ax, (7.72, y), (7.72, flow[i + 1][0] + 1.12))

    # 右侧矩阵公式
    ax.add_patch(FancyBboxPatch((10.45, 1.55), 5.15, 5.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#FFFDF8", ec=C_ORANGE, lw=1.4, zorder=1))
    ax.text(13.02, 7.06, "映射矩阵与维度", ha="center", va="center", fontsize=10.8,
            fontweight="bold", color="#8A4B12")
    lines = [
        ("Z：瞳面采样点 × 15（泽尼克基矩阵）", 6.45, C_BLUE),
        ("H：瞳面采样点 × 121（高斯影响函数）", 5.72, C_BLUE),
        ("H$^{+}$：121 × 瞳面采样点（正则化伪逆）", 4.99, C_GREEN),
        ("M = H$^{+}$ · λZ/(4π)：121 × 15", 4.26, C_ORANGE),
        ("u = M·a：一次矩阵乘法，复杂度 O(121×15)", 3.53, C_ORANGE),
        ("闭环单帧映射耗时 < 0.1 ms（CPU）", 2.80, C_GRAY),
    ]
    for txt, y, c in lines:
        ax.text(10.75, y, "•  " + txt, ha="left", va="center", fontsize=9.4, color=c)

    if res_map:
        dm = res_map.get("dm", {})
        err = 100 * dm.get("mapping_rel_err_mean", 0.0)
        err_max = 100 * dm.get("mapping_rel_err_max", 0.0)
        ax.add_patch(FancyBboxPatch((10.45, 1.85), 5.15, 0.72, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=C_LORANGE, ec=C_ORANGE, lw=1.0))
        ax.text(13.02, 2.21, f"映射精度：15 阶组合平均相对 RMS 误差 {err:.2f}%（最大 {err_max:.2f}%）",
                ha="center", va="center", fontsize=9.2, color="#8A4B12", fontweight="bold")

    ax.text(8.0, 0.55, "反射式变形镜：入射光经镜面反射后光程差为 2 倍镜面高度，故校正相位与镜面高度满足 φ_corr(ρ) = 4π·h(ρ)/λ",
            ha="center", va="center", fontsize=9.6, color=C_GRAY)
    return save(fig, "fig02.png")


# ---------------------------------------------------------------------------
# 图 3 相位多样性成像光路与扩展目标成像
# ---------------------------------------------------------------------------
def fig03(ds=None):
    fig, ax = new_canvas(15.5, 9.4, (0, 16), (0, 9.0))
    # 顶部光路示意
    ax.add_patch(Rectangle((0.35, 5.15), 15.15, 3.75, fc="#FAFBFD", ec="#C9D2DE", lw=1.2, zorder=1))
    box(ax, 0.65, 6.35, 2.35, 1.55, "入射畸变波前", ["P(ρ)·exp(jφ_res(ρ))"], fc=C_LBLUE, ec=C_BLUE,
        title_size=9.8, body_size=8.8)
    # 分束器
    ax.add_patch(Rectangle((3.55, 6.55), 0.75, 1.15, angle=45, fc="#DCE6F2", ec=C_GRAY, lw=1.2, zorder=3))
    ax.text(3.92, 6.1, "分束器 BS", ha="center", fontsize=8.6, color=C_GRAY)
    arrow(ax, (3.0, 7.12), (3.75, 7.12))
    # 在焦支路
    box(ax, 5.25, 6.45, 2.2, 1.35, "在焦成像", ["PSF_IF = |F{P·e^{jφ_res}}|²"], fc=C_LGREEN, ec=C_GREEN,
        title_size=9.4, body_size=8.6)
    arrow(ax, (4.25, 7.12), (5.25, 7.12))
    box(ax, 8.15, 6.45, 1.85, 1.35, "相机 1", ["在焦图像 I_IF"], fc=C_LGRAY, ec=C_GRAY, title_size=9.4, body_size=8.6)
    arrow(ax, (7.45, 7.12), (8.15, 7.12))
    # 离焦支路（向下折）
    box(ax, 5.25, 5.42, 2.2, 0.82, "离焦相位 φ_def = 2 rad · Z_4", [], fc=C_LORANGE, ec=C_ORANGE, title_size=8.6)
    elbow(ax, [(4.05, 6.55), (4.05, 5.83), (5.25, 5.83)], color=C_ORANGE)
    box(ax, 8.15, 5.42, 1.85, 0.82, "相机 2：离焦图像 I_DF", [], fc=C_LGRAY, ec=C_GRAY, title_size=8.6)
    arrow(ax, (7.45, 5.83), (8.15, 5.83), color=C_ORANGE)
    ax.text(11.0, 7.55, "双路同时成像：单次曝光获得在焦 / 离焦 PSF 对", fontsize=10.0, color="#123B66",
            fontweight="bold", ha="left")
    ax.text(11.0, 6.85, "相位多样性消除单幅图像相位反演的多解与停滞", fontsize=9.4, color=C_GRAY, ha="left")
    ax.text(11.0, 6.15, "离焦模式：Noll 第 4 阶（n=2, m=0）", fontsize=9.4, color=C_GRAY, ha="left")
    ax.text(11.0, 5.55, "扩展目标成像：I_img = O * PSF", fontsize=9.4, color=C_GRAY, ha="left")

    # 底部：扩展目标示例（真实渲染的十字靶标图像）
    if ds is not None:
        Xt, Xte, St, Yt = ds["Xt"], ds["Xte"], ds["St"], ds["Yt"]
        idxs = []
        for s in ("open", "closed_mid", "error_edge", "lost_lock"):
            m = np.flatnonzero(St == s)
            if len(m):
                idxs.append(m[len(m) // 3])
        idx = int(idxs[1]) if len(idxs) > 1 else 0
        imgs = [
            ("在焦 PSF（点目标）", Xt[idx, 0], "gray"),
            ("离焦 PSF（点目标）", Xt[idx, 1], "gray"),
            ("在焦图像（十字扩展目标）", Xte[idx, 0], "gray"),
            ("离焦图像（十字扩展目标）", Xte[idx, 1], "gray"),
        ]
        x0, y0, w, h = 0.55, 1.02, 3.30, 3.05
        for j, (title, im, cmap) in enumerate(imgs):
            axs = ax.inset_axes([x0 + j * (w + 0.55), y0, w, h], transform=ax.transData)
            axs.imshow(im, cmap=cmap, vmin=0, vmax=255)
            axs.set_title(title, fontsize=9.6, color="#123B66")
            axs.set_xticks([]); axs.set_yticks([])
        ax.text(8.0, 0.50, "扩展目标：中心横竖亮线的十字靶标 O(x,y)，总能量归一化为 1；"
                            "成像为 O 与 PSF 的二维卷积", ha="center", fontsize=9.4, color=C_GRAY)
    return save(fig, "fig03.png")


# ---------------------------------------------------------------------------
# 图 4 抗发散数据集构造流程与场景分布
# ---------------------------------------------------------------------------
def fig04():
    fig, ax = new_canvas(15.5, 8.3, (0, 16), (0.95, 9.0))
    # 顶部流程
    steps = [
        (0.35, "① 环境初始化", ["Taylor 冻结流相位屏", "DM 指令 a(0) = 0"]),
        (3.55, "② 施加 DM 指令 a(k)", ["经映射矩阵驱动 DM", "得到残余波前 φ_res"]),
        (6.75, "③ 生成训练样本", ["渲染在焦/离焦图像", "标签 a_res(k)（15 阶）"]),
        (9.95, "④ 按场景概率更新", ["四类场景 20/40/20/20", "随机切换下一帧状态"]),
        (13.15, "⑤ 下一帧 k+1", ["闭环迭代生成", "直至达到样本总数"]),
    ]
    for x, t, lns in steps:
        box(ax, x, 7.05, 2.65, 1.45, t, lns, fc=C_LBLUE, ec=C_BLUE, title_size=9.8, body_size=8.6)
    for i in range(4):
        arrow(ax, (steps[i][0] + 2.65 + 0.03, 7.77), (steps[i + 1][0] - 0.03, 7.77))
    elbow(ax, [(14.48, 7.05), (14.48, 6.35), (1.68, 6.35), (1.68, 7.05)], color=C_GRAY, ls=(0, (4, 3)))
    ax.text(8.0, 6.47, "闭环迭代循环（每条轨迹连续演化）", ha="center", fontsize=8.8, color=C_GRAY)

    # 四场景卡片
    cards = [
        ("场景 A · 开环态（20%）", ["a(k+1) = 0（不校正）", "覆盖原始大气湍流全范围畸变", "保证基础波前感知能力"],
         C_LBLUE, C_BLUE),
        ("场景 B · 闭环中间态（40%）", ["a(k+1) = a(k) + g·â_res(k)", "g ~ U(0.2, 0.8) 随机增益", "模拟闭环不同收敛阶段的中小残差"],
         C_LGREEN, C_GREEN),
        ("场景 C · 误差边缘态（20%）", ["a(k+1) = a(k) + g·â_res(k) + ε", "g ~ U(1.0, 1.8)（25% 取负）", "注入随机噪声，模拟越校越歪的临界发散"],
         C_LORANGE, C_ORANGE),
        ("场景 D · 完全失锁态（20%）", ["a(k+1) = 随机大幅畸变指令", "RMS 2.5 ~ 4.5 rad（约 0.4~0.72 λ）", "图像完全碎裂，训练失锁恢复能力"],
         C_LRED, C_RED),
    ]
    for i, (t, lns, fc, ec) in enumerate(cards):
        x = 0.35 + i * 3.62
        box(ax, x, 3.45, 3.35, 2.80, t, lns, fc=fc, ec=ec, title_size=10.4, body_size=8.9)

    # 场景配比堆叠条
    x0, wtot = 0.35, 15.30
    segs = [("A 开环态 20%", 20, C_BLUE), ("B 闭环中间态 40%", 40, C_GREEN),
            ("C 误差边缘态 20%", 20, C_ORANGE), ("D 完全失锁态 20%", 20, C_RED)]
    xc = x0
    for label, v, c in segs:
        wseg = wtot * v / 100.0
        ax.add_patch(Rectangle((xc, 2.55), wseg, 0.42, fc=c, ec="white", lw=1.2, alpha=0.90, zorder=2))
        ax.text(xc + wseg / 2, 2.76, label, ha="center", va="center", fontsize=8.8, color="white",
                fontweight="bold", zorder=3)
        xc += wseg
    ax.text(x0, 3.16, "四场景样本配比（每 100 帧）", ha="left", va="center", fontsize=8.8, color="#123B66")

    ax.text(0.35, 1.72, "数据集生成逻辑：每步先生成当前状态下的样本（双帧图像 → 残差泽尼克真值），再按 20/40/20/20 的概率切换场景并更新下一帧 DM 指令；",
            ha="left", va="center", fontsize=8.9, color=C_GRAY)
    ax.text(0.35, 1.26, "样本图像经最大值归一化后保存为 8 位灰度图，泽尼克系数以 CSV 文件存储，文件名按序号一一对应，便于批量读取训练。",
            ha="left", va="center", fontsize=8.9, color=C_GRAY)
    return save(fig, "fig04.png")


# ---------------------------------------------------------------------------
# 图 5 神经网络波前传感模块结构
# ---------------------------------------------------------------------------
def fig05(res=None):
    fig, ax = new_canvas(11.8, 5.5, (0, 12), (0, 5.5))

    def blk(x, y, title, lines, fc, ec):
        box(ax, x, y, 2.40, 1.62, title, lines, fc=fc, ec=ec, title_size=9.8, body_size=7.9)

    y1, y2 = 3.42, 1.12
    blk(0.30, y1, "双帧输入", ["在焦图像 I_IF", "离焦图像 I_DF", "2 × 64 × 64"], C_LBLUE, C_BLUE)
    blk(2.95, y1, "预处理", ["单帧截负", "÷ 最大值归一化", "双通道堆叠 + log1p"], C_LGRAY, C_GRAY)
    blk(5.60, y1, "卷积块 1", ["Conv 3×3 + BN + ReLU", "MaxPool 2×2", "16 通道 · 32×32"], C_LPURPLE, C_PURPLE)
    blk(8.25, y1, "卷积块 2", ["Conv 3×3 + BN + ReLU", "MaxPool 2×2", "32 通道 · 16×16"], C_LPURPLE, C_PURPLE)
    blk(8.25, y2, "卷积块 3", ["Conv 3×3 + BN + ReLU", "MaxPool 2×2", "64 通道 · 8×8"], C_LPURPLE, C_PURPLE)
    blk(5.60, y2, "卷积块 4", ["Conv 3×3 + BN + ReLU", "MaxPool 2×2", "128 通道 · 4×4"], C_LPURPLE, C_PURPLE)
    blk(2.95, y2, "回归头", ["Flatten 128×4×4", "FC 256 + ReLU", "FC 15"], C_LORANGE, C_ORANGE)
    blk(0.30, y2, "输出", ["15 阶残差", "泽尼克系数 â_res"], C_LORANGE, C_ORANGE)

    yc1, yc2 = y1 + 0.81, y2 + 0.81
    for xa, xb in [(2.70, 2.95), (5.35, 5.60), (8.00, 8.25)]:
        arrow(ax, (xa, yc1), (xb, yc1))
    arrow(ax, (9.45, y1), (9.45, y2 + 1.62))
    for xa, xb in [(8.25, 8.00), (5.60, 5.35), (2.95, 2.70)]:
        arrow(ax, (xa, yc2), (xb, yc2))

    n_params = res.get("model", {}).get("params") if res else None
    infer_ms = res.get("model", {}).get("infer_ms_cpu") if res else None
    note = "损失函数：L2（MSE） · 优化器：AdamW + 余弦退火 · 批大小 64 · 训练 20 epoch"
    if n_params:
        note += f" · 参数量约 {n_params/1e4:.1f} 万 · CPU 单帧推理约 {infer_ms:.2f} ms（250 Hz 帧周期为 4 ms）"
    ax.text(6.0, 0.50, note, ha="center", va="center", fontsize=8.8, color=C_GRAY)
    return save(fig, "fig05.png")


# ---------------------------------------------------------------------------
# 图 6 闭环控制时序图
# ---------------------------------------------------------------------------
def fig06():
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=150)
    fig.patch.set_facecolor("white")
    rows = ["相机曝光与读出", "图像预处理", "ZernikeNet 推理", "控制律与 DM 映射", "DM 驱动更新"]
    spans = [
        [(0.0, 1.10), (4.0, 1.10)],
        [(1.10, 0.45), (5.10, 0.45)],
        [(1.55, 0.85), (5.55, 0.85)],
        [(2.40, 0.65), (6.40, 0.65)],
        [(3.05, 0.85), (7.05, 0.85)],
    ]
    colors = ["#9ECAE1", "#A1D99B", "#BCBDDC", "#FDD0A2", "#D9D9D9"]
    for i, (row, sp, c) in enumerate(zip(rows, spans, colors)):
        y = len(rows) - 1 - i
        ax.broken_barh(sp, (y - 0.32, 0.64), facecolors=c, edgecolors="#4A5568", linewidth=0.8)
        for x0, w in sp:
            ax.text(x0 + w / 2, y, f"{w:.2f} ms", ha="center", va="center", fontsize=8.2, color="#222222")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(rows)), fontsize=9.8)
    ax.set_xlim(0, 8.0)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8])
    ax.set_xticklabels([f"{t} ms" for t in range(9)], fontsize=9)
    ax.set_ylim(-0.6, len(rows) + 0.95)
    ax.axvline(0, color=C_RED, lw=1.2, ls="--")
    ax.axvline(4, color=C_RED, lw=1.4)
    ax.axvline(8, color=C_RED, lw=1.2, ls="--")
    ax.text(2.0, len(rows) + 0.62, "第 k 帧（4 ms）", ha="center", fontsize=10.5, color=C_RED, fontweight="bold")
    ax.text(6.0, len(rows) + 0.62, "第 k+1 帧（4 ms）", ha="center", fontsize=10.5, color=C_RED, fontweight="bold")
    ax.grid(axis="x", ls=":", color="#B0B7C3", lw=0.8)
    ax.set_title("闭环控制时序：250 Hz 帧周期内完成“成像 → 推理 → 控制 → DM 更新”", fontsize=12, fontweight="bold", pad=14)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig06.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 7 闭环验证系统可视化界面布局
# ---------------------------------------------------------------------------
def fig07():
    fig, ax = new_canvas(15.0, 10.3, (0, 15), (0, 10.2))
    ax.add_patch(Rectangle((0.25, 0.25), 14.5, 9.75, fc="#F4F6FA", ec="#9AA4B2", lw=1.6))
    ax.add_patch(Rectangle((0.25, 9.10), 14.5, 0.85, fc="#2F6DB5", ec="#2F6DB5"))
    ax.text(7.5, 9.52, "无波前自适应光学闭环验证系统 · 实时监控界面（3 行 × 4 列面板）",
            ha="center", va="center", fontsize=12, color="white", fontweight="bold")
    titles = [
        ["大气输入相位", "DM 校正相位", "残余相位", "收敛性能曲线"],
        ["开环 焦面 PSF", "开环 离焦 PSF", "开环 扩展目标焦面", "开环 扩展目标离焦"],
        ["闭环 焦面 PSF", "闭环 离焦 PSF", "闭环 扩展目标焦面", "闭环 扩展目标离焦"],
    ]
    w, h = 3.25, 2.28
    for r in range(3):
        for c in range(4):
            x = 0.55 + c * (w + 0.35)
            y = 6.55 - r * (h + 0.35)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc="white", ec="#B8C0CC", lw=1.2, zorder=2))
            ax.text(x + w / 2, y + h - 0.25, titles[r][c], ha="center", va="center",
                    fontsize=9.6, color="#123B66", fontweight="bold", zorder=3)
            if r == 0 and c < 3:
                # 相位图占位：伪彩色圆盘
                axs = fig.add_axes([(x + 0.35) / 15, (y + 0.15) / 10.2, (w - 0.7) / 15, (h - 0.6) / 10.2])
                yy, xx = np.mgrid[-1:1:80j, -1:1:80j]
                rr = np.sqrt(xx ** 2 + yy ** 2)
                if c == 0:
                    z = (xx ** 2 - yy ** 2) + 0.6 * xx + 0.4 * yy
                elif c == 1:
                    z = -(xx ** 2 - yy ** 2) - 0.5 * xx
                else:
                    z = 0.35 * (xx ** 2 - yy ** 2) + 0.2 * yy
                z = np.where(rr <= 0.92, z, np.nan)
                axs.imshow(z, cmap="RdBu_r", origin="lower")
                axs.axis("off")
            elif r == 0 and c == 3:
                axs = fig.add_axes([(x + 0.3) / 15, (y + 0.15) / 10.2, (w - 0.55) / 15, (h - 0.55) / 10.2])
                t = np.linspace(0, 60, 61)
                axs.plot(t, 0.35 * np.exp(-t / 12) + 0.04, color=C_BLUE, lw=1.8, label="抗发散")
                axs.plot(t, 0.35 * np.exp(-t / 30) + 0.10 + 0.03 * np.sin(t / 3), color=C_ORANGE, lw=1.5, ls="--", label="开环数据")
                axs.set_xlabel("帧", fontsize=6.5); axs.set_ylabel("RMS (λ)", fontsize=6.5)
                axs.tick_params(labelsize=6)
                axs.legend(fontsize=5.5, loc="upper right")
                axs.set_ylim(0, 0.42)
            else:
                # 图像占位：中心亮斑 / 十字
                axs = fig.add_axes([(x + 0.45) / 15, (y + 0.12) / 10.2, (w - 0.9) / 15, (h - 0.55) / 10.2])
                yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
                if "扩展目标" in titles[r][c]:
                    img = np.exp(-((xx - 0.1) ** 2 + (yy - 0.1) ** 2) / 0.02)
                    img += 0.8 * (np.exp(-(xx ** 2) / 0.008) * (np.abs(yy) < 0.55)
                                  + np.exp(-(yy ** 2) / 0.008) * (np.abs(xx) < 0.55))
                else:
                    img = np.exp(-(xx ** 2 + yy ** 2) / 0.04)
                axs.imshow(img, cmap="inferno", origin="lower")
                axs.axis("off")
    ax.text(7.5, 0.62, "逐帧抓取画布内容，经 FFmpeg 编码为 H.264 监控视频（30 fps），同时输出收敛曲线与全流程相位 / 成像统计数据",
            ha="center", va="center", fontsize=9.2, color=C_GRAY)
    return save(fig, "fig07.png")


# ---------------------------------------------------------------------------
# 图 8 DM 映射精度验证
# ---------------------------------------------------------------------------
def fig08(res_map):
    dm = res_map["dm"]
    err = np.array(dm["mapping_rel_err_per_mode"]) * 100
    stroke = np.array(dm["stroke_per_rad_lambda"])
    modes = [f"j={j}" for j in range(2, 17)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("white")
    colors = [C_GREEN if v < 1.0 else (C_ORANGE if v < 2.0 else C_RED) for v in err]
    bars = axes[0].bar(range(len(err)), err, color=colors, edgecolor="#4A5568", linewidth=0.6)
    axes[0].set_xticks(range(len(err)))
    axes[0].set_xticklabels(modes, rotation=45, fontsize=8.2)
    axes[0].set_ylabel("映射相对 RMS 误差（%）", fontsize=9.8)
    axes[0].set_title(f"A. 15 阶泽尼克模式映射误差（平均 {dm['mapping_rel_err_mean']*100:.2f}%）",
                      fontsize=10.8, fontweight="bold")
    for b, v in zip(bars, err):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    axes[0].set_ylim(0, max(err) * 1.25)
    axes[0].grid(axis="y", ls=":", color="#C9D2DE", lw=0.7)
    axes[0].set_axisbelow(True)
    for sp in ("top", "right"):
        axes[0].spines[sp].set_visible(False)

    bars2 = axes[1].bar(range(len(stroke)), stroke, color=C_BLUE, edgecolor="#4A5568", linewidth=0.6)
    axes[1].set_xticks(range(len(stroke)))
    axes[1].set_xticklabels(modes, rotation=45, fontsize=8.2)
    axes[1].set_ylabel("单位模式系数（1 rad）致动器最大行程（λ）", fontsize=9.8)
    axes[1].set_title("B. 各模式致动器行程需求（α=1e-3）", fontsize=10.8, fontweight="bold")
    axes[1].grid(axis="y", ls=":", color="#C9D2DE", lw=0.7)
    axes[1].set_axisbelow(True)
    for sp in ("top", "right"):
        axes[1].spines[sp].set_visible(False)
    fig.suptitle("11×11 连续面形 DM：高斯影响函数 + Tikhonov 映射精度验证", fontsize=12.5, fontweight="bold")
    path = os.path.join(FIG_DIR, "fig08.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 9 四场景数据集样本示例
# ---------------------------------------------------------------------------
def fig09(ds):
    Xt, Xte, St, Yt = ds["Xt"], ds["Xte"], ds["St"], ds["Yt"]
    scenes = ["open", "closed_mid", "error_edge", "lost_lock"]
    names = ["A 开环态", "B 闭环中间态", "C 误差边缘态", "D 完全失锁态"]
    fig, axes = plt.subplots(4, 4, figsize=(11.0, 11.4), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("white")
    for r, (s, nm) in enumerate(zip(scenes, names)):
        idx = int(np.flatnonzero(St == s)[len(np.flatnonzero(St == s)) // 3])
        rms_w = float(np.linalg.norm(Yt[idx]) / (2 * np.pi))
        imgs = [Xt[idx, 0], Xt[idx, 1], Xte[idx, 0], Xte[idx, 1]]
        titles = ["在焦 PSF", "离焦 PSF", "扩展目标在焦", "扩展目标离焦"]
        for c in range(4):
            axes[r, c].imshow(imgs[c], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10, color="#123B66")
            if c == 0:
                axes[r, c].set_ylabel(f"{nm}\nRMS={rms_w:.2f}λ", fontsize=9.6, color="#123B66")
    fig.suptitle("抗发散数据集四类场景样本示例（图像最大值归一化后保存为 8 位灰度图）",
                 fontsize=12.5, fontweight="bold")
    path = os.path.join(FIG_DIR, "fig09.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 10 抗发散数据集 vs 开环数据集
# ---------------------------------------------------------------------------
def fig10(res):
    ev = res["prediction_eval"]
    cl = res["closed_loop"]
    scenes = ["open", "closed_mid", "error_edge", "lost_lock"]
    zh = ["开环态 A", "闭环中间态 B", "误差边缘态 C", "完全失锁态 D"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("white")

    # A: 分场景预测 relRMSE
    ax = axes[0, 0]
    w = 0.36
    x = np.arange(len(scenes))
    anti = [ev["anti_point"]["per_scene"][s]["rel"] for s in scenes]
    opn = [ev["open_point"]["per_scene"][s]["rel"] for s in scenes]
    ax.bar(x - w / 2, anti, w, color=C_GREEN, edgecolor="#4A5568", lw=0.6, label="抗发散数据集训练")
    ax.bar(x + w / 2, opn, w, color=C_ORANGE, edgecolor="#4A5568", lw=0.6, label="开环数据集训练")
    for i in range(len(scenes)):
        ax.text(x[i] - w / 2, anti[i] + 0.012, f"{anti[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w / 2, opn[i] + 0.012, f"{opn[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(zh, fontsize=8.8)
    ax.set_ylabel("斜率系数相对 L2 误差（relRMSE）", fontsize=9.4)
    ax.set_title("A. 独立压力测试集：四类状态预测误差", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # B: 分场景方向余弦
    ax = axes[0, 1]
    anti_c = [ev["anti_point"]["per_scene"][s]["cos"] for s in scenes]
    opn_c = [ev["open_point"]["per_scene"][s]["cos"] for s in scenes]
    ax.bar(x - w / 2, anti_c, w, color=C_GREEN, edgecolor="#4A5568", lw=0.6)
    ax.bar(x + w / 2, opn_c, w, color=C_ORANGE, edgecolor="#4A5568", lw=0.6)
    for i in range(len(scenes)):
        ax.text(x[i] - w / 2, anti_c[i] + 0.012, f"{anti_c[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w / 2, opn_c[i] + 0.012, f"{opn_c[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(zh, fontsize=8.8)
    ax.set_ylabel("预测与真值方向余弦", fontsize=9.4)
    ax.set_ylim(0, 1.12)
    ax.set_title("B. 分场景方向余弦（闭环校正方向正确性）", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # C: 闭环残余曲线（g=0.3 / 0.5 / 0.7）
    ax = axes[1, 0]
    for g, ls in zip(("0.3", "0.5", "0.7"), ("-", "--", ":")):
        ca = np.array(cl["anti_point"][g]["curve_mean"])
        co = np.array(cl["open_point"][g]["curve_mean"])
        ax.plot(ca, ls=ls, color=C_GREEN, lw=1.9, label=f"抗发散 g={g}")
        ax.plot(co, ls=ls, color=C_ORANGE, lw=1.6, label=f"开环 g={g}")
    ax.set_xlabel("闭环帧数", fontsize=9.4)
    ax.set_ylabel("残余波前 RMS（λ）", fontsize=9.4)
    ax.set_title("C. 常规湍流启动的闭环残余波前收敛曲线", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # D: 扰动恢复（2.0 / 3.0 / 4.5 rad）
    ax = axes[1, 1]
    sweep = res["perturbation_sweep"]
    amps = ["2", "3", "4.5"]
    xa = np.arange(len(amps))
    conv_a = [sweep[a]["anti_point"]["converged_rate"] for a in amps]
    conv_o = [sweep[a]["open_point"]["converged_rate"] for a in amps]
    div_a = [sweep[a]["anti_point"]["diverged_rate"] for a in amps]
    div_o = [sweep[a]["open_point"]["diverged_rate"] for a in amps]
    w2 = 0.20
    ax.bar(xa - 1.5 * w2, conv_a, w2, color=C_GREEN, edgecolor="#4A5568", lw=0.5, label="抗发散-收敛率")
    ax.bar(xa - 0.5 * w2, div_a, w2, color="#8FD19E", edgecolor="#4A5568", lw=0.5, hatch="//", label="抗发散-发散率")
    ax.bar(xa + 0.5 * w2, conv_o, w2, color=C_ORANGE, edgecolor="#4A5568", lw=0.5, label="开环-收敛率")
    ax.bar(xa + 1.5 * w2, div_o, w2, color="#F3B77A", edgecolor="#4A5568", lw=0.5, hatch="//", label="开环-发散率")
    ax.set_xticks(xa); ax.set_xticklabels([f"初始扰动 {a} rad" for a in amps], fontsize=8.8)
    ax.set_ylabel("比例", fontsize=9.4); ax.set_ylim(0, 1.18)
    ax.set_title("D. 误差边缘 / 失锁扰动下的闭环恢复能力", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.0, ncol=2, loc="upper right")
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.suptitle("抗发散数据集 vs 开环数据集：闭环分布偏移下的预测精度与稳定性", fontsize=13, fontweight="bold")
    path = os.path.join(FIG_DIR, "fig10.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 11 大扰动 / 失锁恢复曲线
# ---------------------------------------------------------------------------
def fig11(res):
    sweep = res["perturbation_sweep"]
    amps = ["2", "3", "4.5"]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("white")
    for j, a in enumerate(amps):
        ax = axes[j // 2][j % 2]
        ra = sweep[a]["anti_point"]; ro = sweep[a]["open_point"]
        ca = np.array(ra["curve_mean"]); co = np.array(ro["curve_mean"])
        ax.fill_between(range(len(ca)), ra["curve_p10"], ra["curve_p90"], color=C_GREEN, alpha=0.15)
        ax.fill_between(range(len(co)), ro["curve_p10"], ro["curve_p90"], color=C_ORANGE, alpha=0.15)
        ax.plot(ca, color=C_GREEN, lw=2.0, label="抗发散数据集训练")
        ax.plot(co, color=C_ORANGE, lw=1.8, label="开环数据集训练")
        ax.set_title(f"{chr(65+j)}. 初始扰动 {a} rad（{float(a)/(2*np.pi):.2f}λ）", fontsize=10.4, fontweight="bold")
        ax.set_xlabel("闭环帧数", fontsize=9.2)
        if j % 2 == 0:
            ax.set_ylabel("残余波前 RMS（λ）", fontsize=9.4)
        ax.set_ylim(0, max(1.2, float(np.max(np.array(co)[:80])) * 1.15))
        ax.grid(ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
        ax.legend(fontsize=7.8, loc="upper right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    # 第 4 幅：最终残余 RMS 对比
    ax = axes[1][1]
    x = np.arange(len(amps)); w = 0.36
    fa = [sweep[a]["anti_point"]["final_rms"] for a in amps]
    fo = [sweep[a]["open_point"]["final_rms"] for a in amps]
    ax.bar(x - w / 2, fa, w, color=C_GREEN, edgecolor="#4A5568", lw=0.6, label="抗发散数据集训练")
    ax.bar(x + w / 2, fo, w, color=C_ORANGE, edgecolor="#4A5568", lw=0.6, label="开环数据集训练")
    for i in range(len(amps)):
        ax.text(x[i] - w / 2, fa[i] + 0.03, f"{fa[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w / 2, fo[i] + 0.03, f"{fo[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{a} rad" for a in amps], fontsize=8.8)
    ax.set_ylabel("80 帧后残余波前 RMS（λ）", fontsize=9.2)
    ax.set_title("D. 恢复后残余误差对比", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("失锁 / 大扰动状态下的闭环恢复能力对比", fontsize=12.5, fontweight="bold")
    path = os.path.join(FIG_DIR, "fig11.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 12 扩展目标预测与闭环验证
# ---------------------------------------------------------------------------
def fig12(res):
    ev = res["prediction_eval"]
    cl = res["closed_loop"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("white")

    # A: 预测精度对比
    ax = axes[0]
    names = ["点目标训练\n→ 点目标测试", "扩展目标训练\n→ 扩展目标测试", "点目标训练\n→ 扩展目标测试"]
    rels = [ev["anti_point"]["rel"], ev["anti_extended"]["rel"], ev["anti_point_on_extended"]["rel"]]
    coss = [ev["anti_point"]["cos"], ev["anti_extended"]["cos"], ev["anti_point_on_extended"]["cos"]]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, rels, w, color=C_BLUE, edgecolor="#4A5568", lw=0.6, label="relRMSE")
    ax.bar(x + w / 2, coss, w, color=C_GREEN, edgecolor="#4A5568", lw=0.6, label="方向余弦")
    for i in range(3):
        ax.text(x[i] - w / 2, rels[i] + 0.03, f"{rels[i]:.2f}", ha="center", va="bottom", fontsize=7.4)
        ax.text(x[i] + w / 2, coss[i] + 0.03, f"{coss[i]:.2f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.8)
    ax.set_ylabel("指标值", fontsize=9.4)
    ax.set_title("A. 扩展目标预测精度对比", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # B: 扩展目标闭环曲线
    ax = axes[1]
    re = np.array(cl["anti_extended"]["0.3"]["curve_mean"])
    rp = np.array(cl["point_on_extended"]["0.3"]["curve_mean"])
    ax.plot(re, color=C_GREEN, lw=2.0, label="扩展目标数据训练")
    ax.plot(np.minimum(rp, 1.2), color=C_RED, lw=1.8, ls="--", label="点目标数据训练（扩展目标成像）")
    ax.annotate("点目标模型在此发散（RMS 51λ，曲线截断）", xy=(20, 1.12), xytext=(24, 0.78),
                fontsize=7.2, color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    ax.set_xlabel("闭环帧数", fontsize=9.4)
    ax.set_ylabel("残余波前 RMS（λ）", fontsize=9.4)
    ax.set_title("B. 扩展目标闭环残余曲线（g=0.3）", fontsize=10.6, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # C: 扩展目标闭环收敛/发散率
    ax = axes[2]
    gains = ["0.3", "0.5", "0.7"]
    x = np.arange(3); w = 0.36
    ce = [cl["anti_extended"][g]["converged_rate"] for g in gains]
    de = [cl["anti_extended"][g]["diverged_rate"] for g in gains]
    cp = [cl["point_on_extended"][g]["converged_rate"] for g in gains]
    dp = [cl["point_on_extended"][g]["diverged_rate"] for g in gains]
    ax.bar(x - w / 2, ce, w, color=C_GREEN, edgecolor="#4A5568", lw=0.6, label="扩展目标训练-收敛率")
    ax.bar(x - w / 2, de, w, bottom=ce, color="#8FD19E", edgecolor="#4A5568", lw=0.6, hatch="//", label="扩展目标训练-发散率")
    ax.bar(x + w / 2, cp, w, color=C_ORANGE, edgecolor="#4A5568", lw=0.6, label="点目标训练-收敛率")
    ax.bar(x + w / 2, dp, w, bottom=cp, color="#F3B77A", edgecolor="#4A5568", lw=0.6, hatch="//", label="点目标训练-发散率")
    ax.set_xticks(x); ax.set_xticklabels([f"g={g}" for g in gains], fontsize=8.8)
    ax.set_ylabel("比例", fontsize=9.4); ax.set_ylim(0, 1.18)
    ax.set_title("C. 扩展目标闭环收敛 / 发散率", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=6.6, loc="upper right", ncol=1)
    ax.grid(axis="y", ls=":", color="#C9D2DE", lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.suptitle("扩展目标成像下的波前传感学习与闭环校正验证", fontsize=12.5, fontweight="bold")
    path = os.path.join(FIG_DIR, "fig12.png")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", path)
    return path


def main():
    res_map_path = os.path.join(RES_DIR, "results_mapping.json")
    res_eval_path = os.path.join(RES_DIR, "results_eval.json")
    ds_path = os.path.join(RES_DIR, "datasets.npz")
    res_map = json.load(open(res_map_path, encoding="utf-8")) if os.path.isfile(res_map_path) else None
    res = json.load(open(res_eval_path, encoding="utf-8")) if os.path.isfile(res_eval_path) else None
    ds = np.load(ds_path) if os.path.isfile(ds_path) else None

    fig01()
    fig02(res_map)
    fig03(ds)
    fig04()
    fig05(res)
    fig06()
    fig07()
    if res_map:
        fig08(res_map)
    if ds is not None:
        fig09(ds)
    if res:
        fig10(res)
        fig11(res)
        fig12(res)


if __name__ == "__main__":
    main()
