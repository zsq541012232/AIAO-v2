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
def fig01():
    _patent_rc()
    fig, ax = new_canvas(14.0, 10.0, (0, 14.0), (0, 10.0))
    rects = []

    # 在线闭环容器
    pgroup(ax, 0.35, 3.30, 13.30, 5.25, "在线闭环控制回路（帧周期 T = 4 ms，250 Hz）")

    y_top, h_top = 6.30, 1.80
    # 101 动态大气相位屏
    pbox(ax, 0.65, y_top, 2.30, h_top, "动态大气相位屏",
         ["Taylor 冻结流", r"$\phi_{\mathrm{atm}}(\rho,t)=\phi_0(\rho-vt)$"], ref="101",
         title_size=10.2, body_size=8.8)
    rects.append(("101", (0.65, y_top, 2.30, h_top)))

    # 汇流点：大气相位与 DM 补偿相位相减得到残余相位
    sx, sy = 3.45, y_top + h_top / 2
    ax.add_patch(Circle((sx, sy), 0.17, fc="white", ec=BW_K, lw=1.3, zorder=4))
    ax.text(sx - 0.24, sy + 0.16, "+", ha="center", va="center", fontsize=10, color=BW_K, zorder=5)
    ax.text(sx - 0.20, sy - 0.24, "−", ha="center", va="center", fontsize=11, color=BW_K, zorder=5)
    parrow(ax, (2.95, sy), (sx - 0.17, sy))
    parrow(ax, (sx + 0.17, sy), (3.95, sy))
    plabel(ax, sx, sy + 0.42, r"$\phi_{\mathrm{res}}$", size=9.2)

    # 102 相位多样性成像
    pbox(ax, 3.95, y_top, 2.30, h_top, "相位多样性成像",
         ["在焦 / 离焦双支路", r"离焦量 $2\,\mathrm{rad}\cdot Z_4$", "双路同时成像"], ref="102",
         title_size=10.2, body_size=8.8)
    rects.append(("102", (3.95, y_top, 2.30, h_top)))

    # 103 图像采集与预处理
    pbox(ax, 7.05, y_top, 2.45, h_top, "图像采集与预处理",
         [r"在焦 $I_{\mathrm{IF}}$ / 离焦 $I_{\mathrm{DF}}$", "截负、按帧最大值归一化", r"通道堆叠与 $\log(1+x)$"], ref="103",
         title_size=10.2, body_size=8.6)
    rects.append(("103", (7.05, y_top, 2.45, h_top)))
    arrow_y = y_top + h_top / 2
    parrow(ax, (6.25, arrow_y), (7.05, arrow_y))
    plabel(ax, 6.65, arrow_y + 0.28, "双帧图像", size=8.8)

    # 104 神经网络波前传感
    pbox(ax, 10.30, y_top, 2.70, h_top, "神经网络波前传感",
         ["卷积回归网络 ZernikeNet", "预测残差泽尼克系数", r"$\hat{\mathbf{a}}_{\mathrm{res}}(k)\in\mathbb{R}^{15}$"], ref="104",
         title_size=10.2, body_size=8.8)
    rects.append(("104", (10.30, y_top, 2.70, h_top)))
    parrow(ax, (9.50, arrow_y), (10.30, arrow_y))
    plabel(ax, 9.90, arrow_y + 0.28, "特征张量", size=8.8)

    # 105 积分控制模块（右下）
    y_bot, h_bot = 3.75, 1.85
    pbox(ax, 10.30, y_bot, 2.70, h_bot, "积分控制模块",
         [r"$\mathbf{a}_{\mathrm{DM}}(k+1)=$", r"$\mathbf{a}_{\mathrm{DM}}(k)+g\,\hat{\mathbf{a}}_{\mathrm{res}}(k)$",
          "环路增益 $g=0.3$（可调）"], ref="105", title_size=10.2, body_size=8.9)
    rects.append(("105", (10.30, y_bot, 2.70, h_bot)))
    parrow(ax, (11.65, y_top), (11.65, y_bot + h_bot))
    plabel(ax, 11.82, 6.02, r"$\hat{\mathbf{a}}_{\mathrm{res}}(k)$", size=9.2, ha="left")

    # 106 物理映射模块
    pbox(ax, 7.05, y_bot, 2.45, h_bot, "泽尼克—致动器映射",
         [r"$\mathbf{M}=\mathbf{H}^{+}\lambda\mathbf{Z}/(4\pi)$", r"$\mathbf{u}(k+1)=\mathbf{M}\mathbf{a}_{\mathrm{DM}}(k+1)$",
          "预计算矩阵一次相乘"], ref="106", title_size=10.0, body_size=8.4)
    rects.append(("106", (7.05, y_bot, 2.45, h_bot)))
    parrow(ax, (10.30, y_bot + h_bot / 2), (9.50, y_bot + h_bot / 2))
    plabel(ax, 9.90, y_bot + h_bot / 2 + 0.28, "模态指令", size=8.8)

    # 107 连续面形变形镜
    pbox(ax, 3.95, y_bot, 2.30, h_bot, "连续面形变形镜",
         [r"$11\times11$ 致动器（121 个）", r"高斯影响函数矩阵 $\mathbf{H}$", r"反射相位放大 $4\pi/\lambda$"], ref="107",
         title_size=10.2, body_size=8.7)
    rects.append(("107", (3.95, y_bot, 2.30, h_bot)))
    parrow(ax, (7.05, y_bot + h_bot / 2), (6.25, y_bot + h_bot / 2))
    plabel(ax, 6.65, y_bot + h_bot / 2 + 0.28, r"高度 $\mathbf{u}$", size=8.8)

    # DM 反馈：107 左侧 -> 左侧竖直通道 -> 汇流点底部（负号输入）
    pelbow(ax, [(3.95, y_bot + h_bot / 2), (3.45, y_bot + h_bot / 2), (3.45, sy - 0.17)])
    plabel(ax, 2.05, 4.70, "DM 补偿相位反馈", size=9.2)
    plabel(ax, 2.05, 4.25, r"$\phi_{\mathrm{DM}}=(4\pi/\lambda)\mathbf{H}\mathbf{u}$", size=9.2)

    # 108 离线训练模块（在线回路外上方，虚线箭头指向 104）
    pbox(ax, 9.95, 8.92, 3.40, 0.98, "", [], ref="108", header=False, lw=1.2, ls=(0, (4, 3)))
    ax.texts[-1].set_visible(False) if ax.texts and ax.texts[-1].get_text() == "" else None
    # 清掉空标题文本并写双行说明
    for t in list(ax.texts):
        if t.get_text() == "":
            t.remove()
    ax.text(11.65, 9.61, "离线抗发散数据集训练模块", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=BW_K, zorder=5)
    ax.text(11.65, 9.20, "四场景数据监督训练（图 4）→ 固化权重部署", ha="center", va="center",
            fontsize=8.5, color=BW_K, zorder=5)
    parrow(ax, (11.65, 8.92), (11.65, y_top + h_top), ls=(0, (4, 3)))
    plabel(ax, 11.65, 8.66, "训练部署", size=8.4, ha="left")

    # 109 性能监控模块（旁路读取，箭头只进不出）
    pbox(ax, 4.10, 0.65, 5.80, 1.80, "性能监控与可视化模块",
         ["旁路读取残余 RMS、收敛/发散率、双帧 PSF 与 DM 指令", "仅作记录与可视化，不参与控制量计算"], ref="109",
         title_size=10.2, body_size=8.9, line_sp=0.45)
    rects.append(("109", (4.10, 0.65, 5.80, 1.80)))
    pelbow(ax, [(5.10, y_bot), (5.10, 2.45)])
    pelbow(ax, [(8.20, y_bot), (8.20, 2.45)])
    plabel(ax, 5.10, 2.80, "DM 状态", size=8.6, ha="right")
    plabel(ax, 8.20, 2.80, "指令与映射量", size=8.6, ha="left")

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig01 WARN:", s)
    return save_bw(fig, "fig01.png")


def save_bw(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 2 泽尼克模态—致动器映射原理（黑白专利线稿）
# ---------------------------------------------------------------------------
def fig02(res_map=None):
    _patent_rc()
    fig, ax = new_canvas(14.0, 8.8, (0, 14.0), (0, 8.8))
    rects = []

    plabel(ax, 0.40, 8.35, "离线预计算（标定阶段执行一次，结果以矩阵形式存储）", size=10.2, ha="left", bold=True)
    # 第一行：201 -> 202 -> 203
    y1, h1, w1 = 6.15, 1.85, 3.55
    pbox(ax, 0.45, y1, w1, h1, "目标模态与泽尼克基",
         [r"模态向量 $\mathbf{a}\in\mathbb{R}^{15}$（$j=2\sim16$）",
          r"基矩阵 $\mathbf{Z}\in\mathbb{R}^{N_{\mathrm{px}}\times15}$"], ref="201", title_size=10.3, body_size=9.0)
    rects.append(("201", (0.45, y1, w1, h1)))

    pbox(ax, 5.05, y1, w1, h1, "目标相位与镜面高度",
         [r"目标相位 $\boldsymbol{\phi}_{\mathrm{target}}=\mathbf{Z}\mathbf{a}$",
          r"目标高度 $\mathbf{h}_{\mathrm{target}}=\frac{\lambda}{4\pi}\boldsymbol{\phi}_{\mathrm{target}}$"],
         ref="202", title_size=10.3, body_size=9.0)
    rects.append(("202", (5.05, y1, w1, h1)))
    parrow(ax, (4.00, y1 + h1 / 2), (5.05, y1 + h1 / 2))

    pbox(ax, 9.65, y1, w1, h1, "影响函数矩阵 H",
         [r"$\mathbf{H}\in\mathbb{R}^{N_{\mathrm{px}}\times121}$",
          r"元素 $H_{ij}=\exp(-\|\mathbf{p}_i-\mathbf{q}_j\|^2/2\sigma^2)$"],
         ref="203", title_size=10.3, body_size=8.7)
    rects.append(("203", (9.65, y1, w1, h1)))
    parrow(ax, (8.60, y1 + h1 / 2), (9.65, y1 + h1 / 2))
    plabel(ax, 9.12, y1 + h1 / 2 + 0.27, "面形叠加", size=8.6)

    # 第二行：204 -> 205 -> 206（203 绕左侧走廊进入 204）
    y2, h2 = 3.55, 1.95
    pbox(ax, 0.45, y2, w1, h2, "正则化伪逆求解",
         [r"$\mathbf{H}^{+}=(\mathbf{H}^{\mathrm{T}}\mathbf{H}+\alpha\mathbf{I})^{-1}\mathbf{H}^{\mathrm{T}}$",
          r"Tikhonov 参数 $\alpha=1\times10^{-3}$（抑制病态振荡）"],
         ref="204", title_size=10.3, body_size=8.6)
    rects.append(("204", (0.45, y2, w1, h2)))
    pelbow(ax, [(11.42, y1), (11.42, 5.72), (0.22, 5.72), (0.22, y2 + h2 / 2), (0.45, y2 + h2 / 2)])

    pbox(ax, 5.05, y2, w1, h2, "映射矩阵离线合成",
         [r"$\mathbf{M}=\mathbf{H}^{+}\frac{\lambda\mathbf{Z}}{4\pi}$",
          r"$\mathbf{M}\in\mathbb{R}^{121\times15}$（含 $4\pi/\lambda$ 换算）"],
         ref="205", title_size=10.3, body_size=8.9)
    rects.append(("205", (5.05, y2, w1, h2)))
    parrow(ax, (4.00, y2 + h2 / 2), (5.05, y2 + h2 / 2))

    # 在线求解框（实线加粗 + 左侧标签）
    pbox(ax, 9.65, y2, w1, h2, "在线致动器高度求解",
         [r"在线输入 $\mathbf{a}$：$\mathbf{u}=\mathbf{M}\mathbf{a}$",
          r"一次矩阵乘法（$<0.1\,\mathrm{ms}$，CPU）", "输出 $121$ 维致动器高度控制量"],
         ref="206", title_size=10.3, body_size=8.7, lw=1.8)
    rects.append(("206", (9.65, y2, w1, h2)))
    parrow(ax, (8.60, y2 + h2 / 2), (9.65, y2 + h2 / 2))
    plabel(ax, 9.12, y2 + h2 / 2 + 0.28, r"矩阵 $\mathbf{M}$", size=8.6)

    # 右下：207 DM 相位响应与校核
    y3, h3 = 0.35, 2.45
    pbox(ax, 9.65, y3, w1, h3, "变形镜相位响应校核",
         [r"实际相位 $\boldsymbol{\phi}_{\mathrm{DM}}=\frac{4\pi}{\lambda}\mathbf{H}\mathbf{u}$",
          "300 组随机组合平均相对 RMS 误差：0.77%", "最大相对误差：1.64%（单阶最大 2.30%）"],
         ref="207", title_size=10.3, body_size=8.5)
    rects.append(("207", (9.65, y3, w1, h3)))
    parrow(ax, (11.42, y2), (11.42, y3 + h3))
    plabel(ax, 11.58, 3.10, r"$\mathbf{u}$ 驱动 DM", size=8.6, ha="left")

    # 左下：高斯影响函数与致动器排布示意（直接在当前数据坐标系绘制，无嵌套坐标轴遮挡）
    pbox(ax, 0.45, 0.35, 8.85, 2.45, "", [], header=False, lw=1.2)
    for t in list(ax.texts):
        if t.get_text() == "":
            t.remove()
    ax.text(0.65, 2.56, "影响函数叠加原理（致动器一维截面示意）", ha="left", va="center",
            fontsize=9.4, fontweight="bold", color=BW_K)
    xbase0, xbase1, ybase = 0.85, 4.05, 0.78
    xs = np.linspace(0.0, 1.0, 300)
    xp = xbase0 + xs * (xbase1 - xbase0)
    pitch_d = 0.40
    centers = np.linspace(1.05, 3.85, 8)
    for c in centers:
        yc = ybase + 1.05 * np.exp(-((xp - c) / pitch_d) ** 2 / 2.0)
        ax.plot(xp, yc, color="#777777", lw=0.9, ls="--", zorder=2)
        ax.plot([c, c], [ybase, ybase - 0.13], color=BW_K, lw=1.2, zorder=3)
    ax.plot([xbase0, xbase1], [ybase, ybase], color=BW_K, lw=1.3, zorder=3)
    ymain = ybase + 1.05 * np.exp(-((xp - 2.45) / pitch_d) ** 2 / 2.0)
    ax.plot(xp, ymain, color=BW_K, lw=1.8, zorder=4)
    ax.text(2.45, ybase + 1.10, "目标致动器响应", ha="center", va="bottom", fontsize=8.3, color=BW_K)
    ax.text(2.45, 0.47, "相邻致动器位置（间距 $d$）", ha="center", va="center", fontsize=8.0, color=BW_K)

    ax.text(4.55, 2.12, r"影响函数宽度 $\sigma=0.65\,d$，间距 $d=0.1725\,D$",
            ha="left", va="center", fontsize=8.7, color=BW_K)
    ax.text(4.55, 1.60, r"致动器排布范围 $\pm0.8625$（通光孔径外扩 $15\%$）",
            ha="left", va="center", fontsize=8.7, color=BW_K)
    ax.text(4.55, 1.08, r"反射相位放大：$\phi_{\mathrm{corr}}=4\pi h/\lambda$（光程为 $2h$）",
            ha="left", va="center", fontsize=8.7, color=BW_K)
    ax.text(4.55, 0.56, r"伪逆求解条件：$\mathbf{H}\mathbf{u}\approx\mathbf{h}_{\mathrm{target}}$",
            ha="left", va="center", fontsize=8.7, color=BW_K)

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
    fig, ax = new_canvas(16.4, 11.2, (0, 16.4), (0, 11.2))
    rects = []

    # 顶部主流程 y=9.15..10.85
    yt, ht = 9.15, 1.70
    pbox(ax, 0.55, yt, 3.30, ht, "环境初始化（仅一次）",
         ["Kolmogorov 相位屏标定", r"$\mathbf{a}_{\mathrm{DM}}(0)=\mathbf{0}$，$k=0$", "初始偏移 $(o_x,o_y)$"],
         ref="401", title_size=9.8, body_size=8.4)
    rects.append(("401", (0.55, yt, 3.30, ht)))

    pbox(ax, 4.55, yt, 3.65, ht, "环境演化与残差计算",
         [r"相位屏平移 $x_k=o_x+k\Delta x$", "施加当前指令 $\mathbf{a}_{\mathrm{DM}}(k)$",
          r"$\phi_{\mathrm{res}}=\phi_{\mathrm{atm}}-\phi_{\mathrm{DM}}$"],
         ref="402", title_size=9.8, body_size=8.5)
    rects.append(("402", (4.55, yt, 3.65, ht)))
    parrow(ax, (3.85, yt + ht / 2), (4.55, yt + ht / 2))

    pbox(ax, 8.90, yt, 3.55, ht, "双帧成像与样本记录",
         [r"渲染 $I_{\mathrm{IF},k}$、$I_{\mathrm{DF},k}$（含扩展目标卷积）",
          "最大值归一化量化为 8 位无符号张量", r"标签真值 $\mathbf{a}_{\mathrm{res}}(k)=\mathbf{Z}^{+}\boldsymbol{\phi}_{\mathrm{res}}$"],
         ref="403", title_size=9.8, body_size=8.2)
    rects.append(("403", (8.90, yt, 3.55, ht)))
    parrow(ax, (8.20, yt + ht / 2), (8.90, yt + ht / 2))

    pdiamond(ax, 14.45, yt + ht / 2, 3.10, 1.95,
             ["场景概率抽样", r"$s_{k+1}\sim(p_A,p_B,p_C,p_D)$"], title_size=9.4, body_size=8.0)
    ax.text(14.45, yt + ht / 2 + 1.05, "404", ha="center", va="bottom", fontsize=9, color=BW_K)
    parrow(ax, (12.45, yt + ht / 2), (12.90, yt + ht / 2))

    # 抽样分支汇流排 y=8.05
    bus_y = 8.05
    ax.plot([14.45, 14.45], [yt + ht / 2 - 0.975, bus_y], color=BW_K, lw=1.3, zorder=4)
    xc_list = [2.25, 6.15, 10.05, 13.95]
    ax.plot([xc_list[0], xc_list[-1]], [bus_y, bus_y], color=BW_K, lw=1.3, zorder=4)
    plabel(ax, 10.85, bus_y + 0.26, r"独立随机抽样：$p_i>0$，$\sum_i p_i=1$（括号内为优选配比示例）", size=8.7)

    ys, hs, ws = 4.55, 2.40, 3.65
    xs = [x - ws / 2 for x in xc_list]
    branches = [
        ("p_A", "20%", "场景 A：开环态", "405",
         ["更新：$\mathbf{a}_{\mathrm{DM}}(k+1)=\mathbf{0}$", "不校正，覆盖大气全范围畸变", "保证基础波前感知能力"], 8.4),
        ("p_B", "40%", "场景 B：闭环中间态", "406",
         [r"$\mathbf{a}_{\mathrm{DM}}(k+1)=$", r"$\mathbf{a}_{\mathrm{DM}}(k)+g\,\mathbf{a}_{\mathrm{res}}(k)$", r"$g\sim U(0.2,0.8)$ 随机增益"], 8.4),
        ("p_C", "20%", "场景 C：误差边缘态", "407",
         [r"$\mathbf{a}_{\mathrm{DM}}(k+1)=\mathbf{a}_{\mathrm{DM}}(k)$", r"$\quad +g\,\mathbf{a}_{\mathrm{res}}(k)+\boldsymbol{\varepsilon}$",
          r"$g\sim U(1.0,1.8)$（25% 取负）", r"噪声范数 $0.5\max(\|\mathbf{a}_{\mathrm{res}}\|_2,0.05)$"], 8.1),
        ("p_D", "20%", "场景 D：完全失锁态", "408",
         [r"$\mathbf{a}_{\mathrm{DM}}(k+1)=\mathbf{v}$", r"$\mathbf{v}$ 为随机方向模态向量", r"幅值 $\|\mathbf{v}\|_2\sim U(2.5,4.5)$ rad"], 8.3),
    ]
    for x, xc, (pk, pv, title, ref, lns, bsz) in zip(xs, xc_list, branches):
        pbox(ax, x, ys, ws, hs, title, lns, ref=ref, title_size=10.0, body_size=bsz,
             line_sp=0.44 if len(lns) == 4 else 0.52)
        parrow(ax, (xc, bus_y), (xc, ys + hs))
        plabel(ax, xc + 0.10, 7.48, f"${pk}$（{pv}）", size=8.7, ha="left")
        rects.append((ref, (x, ys, ws, hs)))

    # 底部汇聚总线 y=3.85
    conv_y = 3.85
    for xc in xc_list:
        ax.plot([xc, xc], [ys, conv_y], color=BW_K, lw=1.25, zorder=4)
    ax.plot([xc_list[0], xc_list[-1]], [conv_y, conv_y], color=BW_K, lw=1.25, zorder=4)

    # 指令汇总更新框 + 步数判断菱形 + 数据集输出框
    yb, hb = 2.25, 1.10
    pbox(ax, 2.20, yb, 8.00, hb, "", [], ref="409", header=False, lw=1.4)
    for t in list(ax.texts):
        if t.get_text() == "":
            t.remove()
    ax.text(6.20, yb + hb / 2, r"汇总生成 $\mathbf{a}_{\mathrm{DM}}(k+1)$，令 $k\leftarrow k+1$",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=BW_K)
    parrow(ax, (6.20, conv_y), (6.20, yb + hb))

    cx_d, cy_d = 11.95, yb + hb / 2
    pdiamond(ax, cx_d, cy_d, 2.30, 1.70, ["样本步数", r"$k\geq K$？"], title_size=9.0, body_size=8.6)
    ax.text(cx_d, cy_d + 0.92, "410", ha="center", va="bottom", fontsize=9, color=BW_K)
    parrow(ax, (10.20, cy_d), (cx_d - 1.15, cy_d))

    # 411 输出数据集框（菱形右侧，留出充足间距）
    pbox(ax, 13.95, yb - 0.10, 2.20, 1.30, "输出训练集",
         ["双帧图像张量", "与残差真值标签"], ref="411", title_size=9.2, body_size=8.0)
    rects.append(("411", (13.95, yb - 0.10, 2.20, 1.30)))
    parrow(ax, (cx_d + 1.15, cy_d), (13.95, cy_d))
    plabel(ax, (cx_d + 1.15 + 13.95) / 2, cy_d + 0.24, "是", size=8.8)

    # 否：菱形底部 -> 底部走廊 -> 左外缘 -> 顶部通道 -> 402 底边（回到环境步进而非初始化）
    return_y = 1.25
    up_x = 0.20
    top_corridor_y = 8.60
    target_x = 4.55 + 3.65 / 2
    pelbow(ax, [(cx_d, cy_d - 0.85), (cx_d, return_y), (up_x, return_y), (up_x, top_corridor_y),
                (target_x, top_corridor_y), (target_x, yt)])
    plabel(ax, cx_d - 0.14, 1.58, "否", size=9.0, ha="right")
    plabel(ax, 5.6, return_y - 0.28, "循环反馈：相位屏不重置，继续下一帧演化（非重新初始化）", size=8.6)

    # 底部优选配比灰度比例条（纯灰度填充，黑白打印友好且文字清晰）
    bx0, bw_tot = 2.20, 8.00
    segs = [("A 20%", 20, "#FFFFFF", "black"), ("B 40%", 40, "#D4D4D4", "black"),
            ("C 20%", 20, "#A6A6A6", "black"), ("D 20%", 20, "#595959", "white")]
    xc_cur = bx0
    plabel(ax, bx0 - 0.14, 0.50, "优选配比示例", size=8.6, ha="right")
    for lbl, val, fc, tc in segs:
        wseg = bw_tot * val / 100.0
        ax.add_patch(Rectangle((xc_cur, 0.28), wseg, 0.44, fc=fc, ec=BW_K, lw=1.0, zorder=2))
        ax.text(xc_cur + wseg / 2, 0.50, lbl, ha="center", va="center", fontsize=8.3,
                color=tc, fontweight="bold", zorder=4)
        xc_cur += wseg

    issues = check_text_overflow(fig, ax, rects)
    for s in issues:
        print("fig04 WARN:", s)
    return save_bw(fig, "fig04.png")


# ---------------------------------------------------------------------------
# 图 5 神经网络波前传感模块结构
# ---------------------------------------------------------------------------
def fig05(res=None):
    _patent_rc()
    fig, ax = new_canvas(16.8, 6.8, (0, 16.8), (0, 6.8))
    rects = []

    # 输入双通道叠放示意（前框在焦、后框离焦）
    ax.add_patch(Rectangle((0.22, 3.42), 1.25, 1.95, fc=BW_GRAY, ec=BW_K, lw=1.2, zorder=2))
    ax.text(0.85, 5.48, "离焦 $I_{\\mathrm{DF}}$", ha="center", va="center", fontsize=8.4, color=BW_K, zorder=4)
    ax.add_patch(Rectangle((0.40, 3.18), 1.25, 1.95, fc="white", ec=BW_K, lw=1.4, zorder=3))
    ax.text(1.025, 4.15, "在焦", ha="center", va="center", fontsize=9.5, fontweight="bold", color=BW_K, zorder=5)
    ax.text(1.025, 3.65, r"$I_{\mathrm{IF}}$", ha="center", va="center", fontsize=9.5, color=BW_K, zorder=5)
    plabel(ax, 0.95, 2.58, "输入张量 $2\\times64\\times64$", size=8.8)

    # 501 预处理模块
    pbox(ax, 2.08, 3.18, 1.98, 2.20, "预处理模块",
         ["单帧截负", "最大值归一化", "通道堆叠", r"$\log(1+x)$ 变换"], ref="501",
         title_size=9.4, body_size=8.4, line_sp=0.37)
    plabel(ax, 3.07, 2.58, r"输出 $2\times64\times64$", size=8.8)
    rects.append(("501", (2.08, 3.18, 1.98, 2.20)))
    parrow(ax, (1.65, 4.28), (2.08, 4.28))

    # 502 卷积特征提取骨干（虚线分组框）
    pgroup(ax, 4.48, 1.98, 6.88, 4.10, "502 卷积特征提取模块")
    blocks = [
        ("卷积块 1", "16", r"$16\times32\times32$"),
        ("卷积块 2", "32", r"$32\times16\times16$"),
        ("卷积块 3", "64", r"$64\times8\times8$"),
        ("卷积块 4", "128", r"$128\times4\times4$"),
    ]
    bxs = [4.64, 6.32, 8.00, 9.68]
    for i, (bx, (title, ch, shp)) in enumerate(zip(bxs, blocks)):
        pbox(ax, bx, 3.18, 1.40, 2.20, title,
             [r"Conv $3\times3$", f"{ch} 通道", "BN + ReLU", r"Pool $2\times2$"],
             title_size=9.4, body_size=8.2, line_sp=0.37)
        plabel(ax, bx + 0.70, 2.55, shp, size=8.6)
        rects.append((f"conv{i+1}", (bx, 3.18, 1.40, 2.20)))
    parrow(ax, (4.06, 4.28), (4.64, 4.28))
    for i in range(3):
        parrow(ax, (bxs[i] + 1.40, 4.28), (bxs[i + 1], 4.28))

    # 503 全连接回归模块
    pbox(ax, 11.80, 3.18, 2.90, 2.20, "全连接回归头",
         ["展平 Flatten（2048 维）", r"全连接 $2048\to256$（ReLU）", r"全连接 $256\to15$"], ref="503",
         title_size=9.8, body_size=8.7, line_sp=0.45)
    plabel(ax, 13.25, 2.58, r"输入特征图 $128\times4\times4$", size=8.6)
    rects.append(("503", (11.80, 3.18, 2.90, 2.20)))
    parrow(ax, (11.08, 4.28), (11.80, 4.28))

    # 输出模块（参考标记 504 与模块 501~503 衔接）
    pbox(ax, 15.10, 3.18, 1.48, 2.20, "系数输出",
         [r"$\hat{\mathbf{a}}_{\mathrm{res}}(k)$", "15 维向量", r"Noll $j=2\sim16$"], ref="504",
         title_size=9.2, body_size=8.2, line_sp=0.44)
    rects.append(("504", (15.10, 3.18, 1.48, 2.20)))
    parrow(ax, (14.70, 4.28), (15.10, 4.28))

    # 底部简短规格注记
    n_params = (res or {}).get("model", {}).get("params", 626175)
    infer_ms = (res or {}).get("model", {}).get("infer_ms_cpu", 0.7194)
    ax.text(8.4, 1.05, f"网络总参数量：{n_params:,}（约 {n_params/1e4:.1f} 万）      CPU 单帧推理实测均值：约 {infer_ms:.2f} ms（帧周期预算 0.85 ms）",
            ha="center", va="center", fontsize=9.6, color=BW_K)
    ax.text(8.4, 0.45, "注：卷积块均为 Conv 3×3（padding=1）+ BN + ReLU + MaxPool 2×2；监督损失为均方误差（MSE），训练参数见正文。",
            ha="center", va="center", fontsize=8.6, color="#222222")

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
