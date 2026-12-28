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
# 专业专利附图（黑白线稿）制图辅助函数
# 遵循中国发明专利附图惯例：纯黑白线条、白底/浅灰标题栏/纹理填充、方角矩形、
# 正交走线、mathtext 规范数学符号、附图标记（三位数编号）、框内只写简短术语与公式。
# ---------------------------------------------------------------------------
from matplotlib.patches import Polygon  # noqa: E402

BW_K = "#000000"
BW_GRAY = "#F2F2F2"
BW_GRAY2 = "#E4E4E4"


def _patent_rc():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False


def pbox(ax, x, y, w, h, title, lines=(), ref=None, lw=1.4, ls="-",
         header=True, title_size=10.5, body_size=9.2, line_sp=None, body_ys=None):
    """方角矩形模块框：可选浅灰标题栏 + 分隔线 + 右上角附图标记。"""
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=BW_K, lw=lw, ls=ls, zorder=2))
    if ref is not None:
        ax.text(x + w - 0.07, y + h - 0.07, str(ref), ha="right", va="top",
                fontsize=title_size - 1.5, color=BW_K, zorder=5)
    if lines:
        hh = min(0.46, h * 0.28) if header else 0.0
        if header and hh > 0:
            ax.add_patch(Rectangle((x, y + h - hh), w, hh, fc=BW_GRAY, ec="none", zorder=3))
            ax.plot([x, x + w], [y + h - hh, y + h - hh], color=BW_K, lw=lw * 0.85, zorder=4)
        if header and hh > 0:
            ax.text(x + w / 2 - (0.14 if ref else 0), y + h - hh / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=BW_K, zorder=5)
        else:
            ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=BW_K, zorder=5)
            hh = 0.52
        body_top = y + h - hh
        body_bot = y
        if body_ys is not None:
            ys = body_ys
        else:
            n = len(lines)
            if line_sp is not None:
                y_mid = 0.5 * (body_top + body_bot)
                ys = [y_mid + 0.5 * (n - 1) * line_sp - i * line_sp for i in range(n)]
            else:
                step = (body_top - body_bot) / (n + 1)
                ys = [body_top - step * (i + 1) for i in range(n)]
        for yy, ln in zip(ys, lines):
            ax.text(x + w / 2, yy, ln, ha="center", va="center",
                    fontsize=body_size, color=BW_K, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=BW_K, zorder=5)


def pgroup(ax, x, y, w, h, label, ls=(0, (5, 3)), lw=1.15):
    """虚线分组边界框，标签置于上边框左段（带白底避免压线）。"""
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=BW_K, lw=lw, ls=ls, zorder=1))
    ax.text(x + 0.16, y + h, "  " + label + "  ", ha="left", va="center",
            fontsize=9.8, fontweight="bold", color=BW_K, zorder=6,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def parrow(ax, p1, p2, lw=1.35, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13.5,
                                 lw=lw, color=BW_K, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=6))


def pelbow(ax, pts, lw=1.35, ls="-"):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=BW_K, lw=lw, ls=ls, solid_capstyle="butt", zorder=5)
    parrow(ax, pts[-2], pts[-1], lw=lw, ls=ls)


def pdiamond(ax, cx, cy, w, h, lines, title_size=10.0, body_size=9.0):
    pts = [(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec=BW_K, lw=1.4, zorder=3))
    if isinstance(lines, str):
        lines = [lines]
    n = len(lines)
    step = 0.33
    y0 = cy + step * (n - 1) / 2
    for i, ln in enumerate(lines):
        ax.text(cx, y0 - i * step, ln, ha="center", va="center",
                fontsize=title_size if i == 0 and n > 1 else body_size,
                fontweight="bold" if i == 0 and n > 1 else "normal", color=BW_K, zorder=5)


def plabel(ax, x, y, s, size=9.0, ha="center", va="center", rot=0, bold=False):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=BW_K, rotation=rot,
            fontweight="bold" if bold else "normal", zorder=7,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def check_text_overflow(fig, ax, named_rects):
    """检查文本是否越出所属矩形边界或超出画布（返回问题列表供目检参考）。"""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    issues = []
    texts = list(ax.texts)
    for name, (x, y, w, h) in named_rects:
        p0 = ax.transData.transform((x, y))
        p1 = ax.transData.transform((x + w, y + h))
        bx0, by0 = min(p0[0], p1[0]), min(p0[1], p1[1])
        bx1, by1 = max(p0[0], p1[0]), max(p0[1], p1[1])
        for t in texts:
            tx, ty = t.get_position()
            if not (x + 1e-6 < tx < x + w - 1e-6 and y + 1e-6 < ty < y + h - 1e-6):
                continue
            if t.get_bbox_patch() is not None and name.startswith("GROUP"):
                continue
            bb = t.get_window_extent(renderer=ren)
            # 允许中心落在框内但属于外部分组标签（位于框上方/下方）的情况：若文本底边高于框顶则跳过
            if bb.y0 > by1 - 2 or bb.y1 < by0 + 2:
                continue
            if bb.x0 < bx0 - 3 or bb.x1 > bx1 + 3 or bb.y0 < by0 - 3 or bb.y1 > by1 + 3:
                issues.append(f"[{name}] 文本越界: {t.get_text()[:36]} (dx0={bb.x0-bx0:.0f}, dx1={bb.x1-bx1:.0f}, dy0={bb.y0-by0:.0f}, dy1={bb.y1-by1:.0f})")
    return issues


# ---------------------------------------------------------------------------
# 图 1 系统整体架构（黑白专利线稿）
# ---------------------------------------------------------------------------
def pbox_v2(ax, x, y, w, h, title, lines=(), ref=None, lw=1.6,
            title_size=12.0, body_size=11.0, line_sp=0.29, header=True, ls="-"):
    K = "#000000"
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=K, lw=lw, ls=ls, zorder=2))
    if ref is not None:
        ax.text(x + w, y + h + 0.04, str(ref), ha="right", va="bottom",
                fontsize=10.5, fontweight="bold", color=K, zorder=7)
    if not header:
        if lines:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=K, zorder=5)
            ax.text(x + w / 2, y + h * 0.28, lines[0], ha="center", va="center",
                    fontsize=body_size, color=K, zorder=5)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=K, zorder=5)
        return
    hh = min(0.38, h * 0.30)
    ax.plot([x, x + w], [y + h - hh, y + h - hh], color=K, lw=lw * 0.85, zorder=4)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=K, zorder=5)
    body_top = y + h - hh
    n = len(lines)
    if n:
        ymid = 0.5 * (body_top + y)
        for i, ln in enumerate(lines):
            yy = ymid + 0.5 * (n - 1) * line_sp - i * line_sp
            ax.text(x + w / 2, yy, ln, ha="center", va="center",
                    fontsize=body_size, color=K, zorder=5)


def pgroup_v2(ax, x, y, w, h, label, ls=(0, (5, 3)), lw=1.5, size=11.5):
    K = "#000000"
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=K, lw=lw, ls=ls, zorder=1))
    ax.text(x + 0.14, y + h, "  " + label + "  ", ha="left", va="center",
            fontsize=size, fontweight="bold", color=K, zorder=6,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def fig01():
    _patent_rc()
    fig, ax = new_canvas(8.4, 6.8, (0, 8.4), (0, 6.8))
    K = "#000000"
    rects = []

    def arr(p1, p2, ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12.5,
                                     lw=1.6, color=K, linestyle=ls, shrinkA=0, shrinkB=0, zorder=6))

    # 离线训练部署框 108
    ax.add_patch(Rectangle((4.85, 5.92), 3.30, 0.76, fc="white", ec=K, lw=1.5, ls=(0, (5, 3)), zorder=2))
    ax.text(6.50, 6.43, "离线抗发散数据集训练模块", ha="center", va="center", fontsize=11.5, fontweight="bold", color=K, zorder=5)
    ax.text(6.50, 6.11, "四场景数据训练（图 4）→ 固化权重", ha="center", va="center", fontsize=10.5, color=K, zorder=5)
    ax.text(8.15, 6.70, "108", ha="right", va="bottom", fontsize=10.5, fontweight="bold", color=K)
    arr((7.11, 5.92), (7.11, 5.70))
    ax.text(7.24, 5.81, "部署", ha="left", va="center", fontsize=10.5, color=K,
            bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none"))

    # 在线闭环容器
    pgroup_v2(ax, 0.18, 1.20, 8.04, 4.50, "在线闭环控制回路（帧周期 T = 4 ms，250 Hz）")

    # 第一行：101 -> 求和点 -> 102 -> 103 -> 104
    y1, h1 = 3.85, 1.50
    pbox_v2(ax, 0.30, y1, 1.62, h1, "大气相位屏",
            ["Taylor 冻结流", r"$\phi_{\mathrm{atm}}=\phi_0-vt$"], ref="101")
    rects.append(("101", (0.30, y1, 1.62, h1)))

    sx, sy = 2.20, y1 + h1 / 2
    ax.add_patch(Circle((sx, sy), 0.14, fc="white", ec=K, lw=1.6, zorder=5))
    ax.text(sx - 0.22, sy + 0.17, "+", ha="center", va="center", fontsize=12, color=K, fontweight="bold")
    ax.text(sx - 0.19, sy - 0.22, "−", ha="center", va="center", fontsize=13, color=K, fontweight="bold")
    arr((1.92, sy), (sx - 0.14, sy))
    arr((sx + 0.14, sy), (2.50, sy))
    plabel(ax, sx, sy + 0.38, r"$\phi_{\mathrm{res}}$", size=11)

    pbox_v2(ax, 2.50, y1, 1.65, h1, "相位多样性成像",
            ["在焦 / 离焦双支路", r"离焦 $2\,\mathrm{rad}\cdot Z_4$"], ref="102")
    rects.append(("102", (2.50, y1, 1.65, h1)))
    pbox_v2(ax, 4.36, y1, 1.62, h1, "图像预处理",
            ["截负与最大值归一化", "通道堆叠与对数变换"], ref="103")
    rects.append(("103", (4.36, y1, 1.62, h1)))
    pbox_v2(ax, 6.20, y1, 1.82, h1, "神经网络波前传感",
            ["ZernikeNet 网络", r"残差 $\hat{\mathbf{a}}_{\mathrm{res}}(k)$"], ref="104")
    rects.append(("104", (6.20, y1, 1.82, h1)))
    arr((4.15, sy), (4.36, sy))
    arr((5.98, sy), (6.20, sy))

    # 第二行：105 -> 106 -> 107（右向左）
    y2, h2 = 1.45, 1.40
    pbox_v2(ax, 6.05, y2, 1.97, h2, "积分控制模块",
            ["模态域积分更新", "环路增益 g = 0.3"], ref="105")
    rects.append(("105", (6.05, y2, 1.97, h2)))
    pbox_v2(ax, 3.65, y2, 1.95, h2, "模态—致动器映射",
            [r"$\mathbf{u}=\mathbf{M}\mathbf{a}_{\mathrm{DM}}$", "预存矩阵一次相乘"], ref="106")
    rects.append(("106", (3.65, y2, 1.95, h2)))
    pbox_v2(ax, 1.30, y2, 1.85, h2, "连续面形变形镜",
            ["11×11 阵列（121 个）", "高斯影响函数矩阵 H"], ref="107")
    rects.append(("107", (1.30, y2, 1.85, h2)))

    arr((7.11, y1), (7.11, y2 + h2))
    plabel(ax, 7.25, 3.35, r"$\hat{\mathbf{a}}_{\mathrm{res}}(k)$", size=11, ha="left")
    arr((6.05, 2.15), (5.60, 2.15))
    plabel(ax, 5.82, 2.34, r"$\mathbf{a}_{\mathrm{DM}}$", size=10.5)
    arr((3.65, 2.15), (3.15, 2.15))
    plabel(ax, 3.40, 2.34, r"$\mathbf{u}$", size=10.5)

    # DM 相位反馈回到求和点（沿 x=2.22 干净通道，无交叉）
    ax.plot([2.22, 2.22], [y2 + h2, sy - 0.14], color=K, lw=1.6, zorder=4)
    ax.add_patch(FancyArrowPatch((2.22, sy - 0.45), (2.22, sy - 0.14), arrowstyle="-|>",
                                 mutation_scale=12.5, lw=1.6, color=K, zorder=6))
    plabel(ax, 2.34, 3.32, "DM 补偿相位反馈", size=11, ha="left")

    # 性能监控旁路 109
    pbox_v2(ax, 1.30, 0.10, 5.80, 0.78, "性能监控与可视化模块（只读旁路）",
            ["记录残余 RMS、收敛率与 PSF，不参与控制计算"], ref="109",
            header=False, title_size=11.5, body_size=10.5)
    arr((2.05, y2), (2.05, 0.88), ls=(0, (4, 3)))
    arr((4.60, y2), (4.60, 0.88), ls=(0, (4, 3)))

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig01 WARN:", s)
    return save_bw(fig, "fig01.png")




def save_bw(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 2 泽尼克模态—致动器映射原理（黑白专利线稿）
# ---------------------------------------------------------------------------
def fig02(res_map=None):
    _patent_rc()
    fig, ax = new_canvas(8.4, 7.2, (0, 8.4), (0, 7.2))
    K = "#000000"
    rects = []

    def arr(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12.5,
                                     lw=1.6, color=K, shrinkA=0, shrinkB=0, zorder=6))

    ax.text(0.22, 7.02, "离线预计算（标定阶段执行一次，结果以矩阵形式预存）",
            ha="left", va="center", fontsize=12, fontweight="bold", color=K)

    xs = [0.22, 2.98, 5.74]
    w = 2.44
    y1, h1 = 5.15, 1.50
    pbox_v2(ax, xs[0], y1, w, h1, "目标模态与泽尼克基",
            [r"模态向量 $\mathbf{a}\in\mathbb{R}^{15}$", r"基矩阵 $\mathbf{Z}$（15 列）"], ref="201")
    pbox_v2(ax, xs[1], y1, w, h1, "目标相位与镜面高度",
            [r"$\boldsymbol{\phi}_{\mathrm{target}}=\mathbf{Z}\mathbf{a}$",
             r"$\mathbf{h}_{\mathrm{target}}=\frac{\lambda}{4\pi}\boldsymbol{\phi}_{\mathrm{target}}$"], ref="202")
    pbox_v2(ax, xs[2], y1, w, h1, "影响函数矩阵 H",
            [r"$\mathbf{H}\in\mathbb{R}^{N_{\mathrm{px}}\times121}$", "高斯影响函数叠加"], ref="203")
    for r in rects:
        pass
    arr((2.66, 5.90), (2.98, 5.90))
    arr((5.42, 5.90), (5.74, 5.90))

    # 第二行右向左：204 -> 205 -> 206
    y2, h2 = 3.05, 1.50
    pbox_v2(ax, xs[2], y2, w, h2, "正则化伪逆求解",
            [r"$\mathbf{H}^{+}$（Tikhonov 正则化）", r"正则参数 $\alpha=1\times10^{-3}$"], ref="204")
    pbox_v2(ax, xs[1], y2, w, h2, "映射矩阵离线合成",
            [r"$\mathbf{M}=\mathbf{H}^{+}\frac{\lambda}{4\pi}\mathbf{Z}$",
             r"$\mathbf{M}\in\mathbb{R}^{121\times15}$（含 $4\pi/\lambda$）"], ref="205")
    pbox_v2(ax, xs[0], y2, w, h2, "在线致动器高度求解",
            [r"$\mathbf{u}(k)=\mathbf{M}\mathbf{a}_{\mathrm{DM}}(k)$", "一次矩阵乘法，输出 121 维"], ref="206")
    arr((6.96, y1), (6.96, y2 + h2))
    arr((5.74, 3.80), (5.42, 3.80))
    arr((2.98, 3.80), (2.66, 3.80))
    plabel(ax, 2.82, 3.98, r"$\mathbf{M}$", size=10.5)

    # 底部：影响函数叠加示意（左）+ 相位响应校核 207（右）
    ax.add_patch(Rectangle((0.22, 0.18), 4.78, 2.20, fc="white", ec=K, lw=1.6, zorder=2))
    ax.text(2.61, 2.12, "影响函数叠加原理（一维截面示意）", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=K, zorder=5)
    xp = np.linspace(0.40, 2.75, 300)
    centers = [0.80, 1.25, 1.70, 2.15, 2.60]
    for c in centers:
        yg = 0.42 + 1.15 * np.exp(-((xp - c) ** 2) / (2 * 0.29 ** 2))
        ax.plot(xp, yg, color=K, lw=1.1, ls="--", zorder=3)
    ysum = 0.42 + sum(1.15 * np.exp(-((xp - c) ** 2) / (2 * 0.29 ** 2)) for c in centers)
    ax.plot(xp, 0.42 + 1.15 * np.exp(-((xp - 1.70) ** 2) / (2 * 0.29 ** 2)), color=K, lw=2.0, zorder=4)
    ax.plot([0.40, 2.75], [0.42, 0.42], color=K, lw=1.5, zorder=4)
    for c in centers:
        ax.plot([c, c], [0.42, 0.31], color=K, lw=1.3, zorder=4)
    ax.text(1.57, 0.24, "相邻致动器位置（间距 d）", ha="center", va="center", fontsize=9.5, color=K)
    ax.text(3.02, 1.42, r"影响函数宽度 $\sigma=0.65d$", ha="left", va="center", fontsize=10.5, color=K)
    ax.text(3.02, 0.92, r"反射相位放大 $\phi=\frac{4\pi}{\lambda}h$", ha="left", va="center", fontsize=10.5, color=K)
    ax.text(3.02, 0.46, "虚线：单元响应  实线：目标", ha="left", va="center", fontsize=9.5, color=K)

    pbox_v2(ax, 5.25, 0.18, 2.93, 2.20, "变形镜相位响应校核",
            [r"$\boldsymbol{\phi}_{\mathrm{DM}}=\frac{4\pi}{\lambda}\mathbf{H}\mathbf{u}$",
             "平均相对 RMS 误差 0.77%", "最大相对误差 1.64%"], ref="207", line_sp=0.40)
    rects.append(("207", (5.25, 0.18, 2.93, 2.20)))

    # 206 -> 207 控制量输出
    ax.plot([1.44, 1.44, 6.71], [3.05, 2.76, 2.76], color=K, lw=1.6, zorder=4)
    arr((6.71, 2.76), (6.71, 2.38))
    plabel(ax, 4.05, 2.76, r"致动器控制量 $\mathbf{u}$ 驱动 DM", size=10.5)

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig02 WARN:", s)
    return save_bw(fig, "fig02.png")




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
    _patent_rc()
    fig, ax = new_canvas(8.8, 7.9, (0, 8.8), (0, 7.9))
    K = "#000000"
    rects = []

    def arr(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12.5,
                                     lw=1.6, color=K, shrinkA=0, shrinkB=0, zorder=6))

    # 顶部主流程 401 -> 402 -> 403
    yt, ht, wt = 5.95, 1.30, 2.30
    pbox_v2(ax, 0.35, yt, wt, ht, "环境初始化（仅一次）",
            ["Kolmogorov 相位屏", r"$\mathbf{a}_{\mathrm{DM}}(0)=\mathbf{0},\ k=0$"], ref="401")
    pbox_v2(ax, 3.25, yt, wt, ht, "相位屏连续平移演化",
            [r"冻结流平移 $x_k=o_x+k\Delta x$", r"计算残差 $\phi_{\mathrm{res}}$"], ref="402")
    pbox_v2(ax, 6.15, yt, wt, ht, "双帧成像与样本记录",
            ["渲染双通道图像", "先记录图像与真值标签"], ref="403")
    arr((2.65, 6.60), (3.25, 6.60))
    arr((5.55, 6.60), (6.15, 6.60))

    # 场景抽样条 404
    pbox_v2(ax, 0.70, 4.85, 7.40, 0.62,
            r"按概率 $p_A,\,p_B,\,p_C,\,p_D$ 独立抽取下一帧场景（括号内为优选示例）",
            ref="404", header=False, title_size=11.5)
    arr((7.30, yt), (7.30, 5.47))

    # 四场景框 405~408
    ys, hs, ws = 2.95, 1.50, 1.88
    xs = [0.35, 2.51, 4.67, 6.83]
    # 调整最后一个右边界不超过 8.6：间距微调
    xs = [0.30, 2.46, 4.62, 6.78]
    # 最右 6.78+1.88=8.66，画布 8.8，留有 0.14 边距，可用
    specs = [
        ("场景 A：开环态", [r"$\mathbf{a}_{\mathrm{DM}}(k+1)=\mathbf{0}$", "覆盖原始湍流畸变"], "405", r"$p_A$ (20%)"),
        ("场景 B：闭环中间态", [r"$g\in[0.2,\,0.8]$ 正增益", "按比例积分更新"], "406", r"$p_B$ (40%)"),
        ("场景 C：误差边缘态", [r"$|g|\in[1.0,1.8]$，25% 取负", "加随机噪声积分"], "407", r"$p_C$ (20%)"),
        ("场景 D：完全失锁态", [r"随机方向向量 $\mathbf{v}$ 覆盖", r"$\|\mathbf{v}\|_2\in[2.5,4.5]$ rad"], "408", r"$p_D$ (20%)"),
    ]
    centers = []
    for x, (title, lines, ref, plab) in zip(xs, specs):
        pbox_v2(ax, x, ys, ws, hs, title, lines, ref=ref, title_size=11.5, body_size=10.5)
        rects.append((ref, (x, ys, ws, hs)))
        xc = x + ws / 2
        centers.append(xc)
        arr((xc, 4.85), (xc, ys + hs))
        ax.text(xc - 0.07, 4.65, plab, ha="right", va="center", fontsize=10.5, color=K,
                bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none"))

    # 汇总母线 -> 409
    for xc in centers:
        ax.plot([xc, xc], [ys, 2.66], color=K, lw=1.6, zorder=3)
    ax.plot([centers[0], centers[-1]], [2.66, 2.66], color=K, lw=1.6, zorder=3)
    arr((2.55, 2.66), (2.55, 2.25))

    pbox_v2(ax, 0.50, 1.55, 4.10, 0.70, r"生成下一帧指令 $\mathbf{a}_{\mathrm{DM}}(k+1)$，$k\leftarrow k+1$",
            [], ref="409", header=False, title_size=11.0)

    # 410 判断菱形
    cx_d, cy_d, wd, hd = 5.85, 1.90, 1.80, 1.16
    pts = [(cx_d - wd / 2, cy_d), (cx_d, cy_d + hd / 2), (cx_d + wd / 2, cy_d), (cx_d, cy_d - hd / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec=K, lw=1.6, zorder=3))
    ax.text(cx_d, cy_d + 0.14, "样本步数", ha="center", va="center", fontsize=10.5, fontweight="bold", color=K, zorder=5)
    ax.text(cx_d, cy_d - 0.15, r"$k\geq K$？", ha="center", va="center", fontsize=10.5, color=K, zorder=5)
    ax.text(cx_d + wd / 2 - 0.05, cy_d + 0.42, "410", ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=K)
    arr((4.60, 1.90), (cx_d - wd / 2, 1.90))

    # 411 输出训练集
    pbox_v2(ax, 7.05, 1.52, 1.48, 0.76, "输出训练集",
            ["双帧图像与真值"], ref="411", header=True, title_size=10.5, body_size=9.8)
    arr((cx_d + wd / 2, 1.90), (7.05, 1.90))
    ax.text(6.89, 2.03, "是", ha="center", va="bottom", fontsize=10.5, color=K,
            bbox=dict(boxstyle="square,pad=0.02", fc="white", ec="none"))

    # 否：循环反馈到 402（沿左外侧通道 x=0.12，从上方回到 402 顶部，不穿过任何框）
    ax.plot([cx_d, cx_d, 0.12, 0.12, 4.40], [cy_d - hd / 2, 1.02, 1.02, 7.64, 7.64],
            color=K, lw=1.5, zorder=1)
    arr((4.40, 7.64), (4.40, yt + ht))
    ax.text(5.98, 1.14, "否，继续下一帧演化", ha="left", va="center", fontsize=10, color=K,
            bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none"))
    plabel(ax, 2.15, 7.64, "相位屏继续平移，不重新初始化", size=10.5)

    # 底部优选配比条（纯黑白边框，无灰阶填充）
    bx0, by, bh, bw_tot = 1.75, 0.16, 0.42, 5.60
    segs = [("A 20%", 0.20), ("B 40%", 0.40), ("C 20%", 0.20), ("D 20%", 0.20)]
    cur = bx0
    for lbl, frac in segs:
        sw = bw_tot * frac
        ax.add_patch(Rectangle((cur, by), sw, bh, fc="white", ec=K, lw=1.4, zorder=3))
        ax.text(cur + sw / 2, by + bh / 2, lbl, ha="center", va="center", fontsize=10.5, fontweight="bold", color=K, zorder=4)
        cur += sw
    ax.text(bx0 - 0.12, by + bh / 2, "优选配比", ha="right", va="center", fontsize=10.5, fontweight="bold", color=K)

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig04 WARN:", s)
    return save_bw(fig, "fig04.png")




# ---------------------------------------------------------------------------
# 图 5 神经网络波前传感模块结构
# ---------------------------------------------------------------------------
def fig05(res=None):
    _patent_rc()
    fig, ax = new_canvas(8.4, 5.0, (0, 8.4), (0, 5.0))
    K = "#000000"
    rects = []

    def arr(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12.5,
                                     lw=1.6, color=K, shrinkA=0, shrinkB=0, zorder=6))

    w = 1.72
    xs = [0.24, 2.30, 4.36, 6.42]
    y1, h1 = 2.85, 1.45
    y2, h2 = 0.92, 1.45

    # 输入框（无标号）
    pbox_v2(ax, xs[0], y1, w, h1, "在焦 / 离焦双帧",
            [r"$I_{\mathrm{IF}},\ I_{\mathrm{DF}}$", r"输入 $2\times64\times64$"], ref=None)
    pbox_v2(ax, xs[1], y1, w, h1, "预处理模块",
            ["截负与最大值归一化", r"堆叠后 $\log(1+x)$"], ref="501", title_size=11.5, body_size=10.5)

    # 502 虚线分组框：包含四行两列网格中的 4 个卷积块（col3、col4 × 两行）
    pgroup_v2(ax, 4.14, 0.70, 4.14, 3.86, "502 卷积特征提取模块")

    conv_specs = [
        (xs[2], y1, "卷积块 1", "16 通道", r"$32\times32$"),
        (xs[3], y1, "卷积块 2", "32 通道", r"$16\times16$"),
        (xs[3], y2, "卷积块 3", "64 通道", r"$8\times8$"),
        (xs[2], y2, "卷积块 4", "128 通道", r"$4\times4$"),
    ]
    for x, y, t, ch, sp in conv_specs:
        pbox_v2(ax, x, y, w, h1, t, ["Conv 3×3", ch, sp],
                title_size=11.5, body_size=10.5, line_sp=0.28)

    pbox_v2(ax, xs[1], y2, w, h2, "全连接回归头",
            ["展平 2048 维", "FC 2048→256", "FC 256→15"], ref="503",
            title_size=11.5, body_size=10.5, line_sp=0.27)
    rects.append(("503", (xs[1], y2, w, h2)))
    pbox_v2(ax, xs[0], y2, w, h2, "系数输出",
            [r"$\hat{\mathbf{a}}_{\mathrm{res}}(k)$", "15 维残差系数"], ref="504",
            title_size=11.5, body_size=10.5)

    # 流向箭头（第一行左→右，右端向下，第二行右→左）
    arr((1.96, 3.575), (2.30, 3.575))
    arr((4.02, 3.575), (4.36, 3.575))
    arr((6.08, 3.575), (6.42, 3.575))
    arr((7.28, y1), (7.28, y2 + h2))
    arr((6.42, 1.645), (6.08, 1.645))
    arr((4.36, 1.645), (4.02, 1.645))
    arr((2.30, 1.645), (1.96, 1.645))

    ax.text(4.20, 0.28,
            "注：各卷积块均含 BN+ReLU 与 2×2 池化；总参数 626,175；CPU 推理实测均值 0.72 ms（预算 0.85 ms）",
            ha="center", va="center", fontsize=10, color=K)

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig05 WARN:", s)
    return save_bw(fig, "fig05.png")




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
