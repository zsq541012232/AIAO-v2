# -*- coding: utf-8 -*-
"""评估指标。

Zernike 在这里**只作为打分尺**：把预测的 148×2 斜率重建成波前，算残差 RMS（λ）。
网络前向不经过 Zernike。
"""
import math

import numpy as np

from models.hartmann_geometry import grid_spacing_from_coords
from datasets.simulate import _radial_poly, _zernike_modes


class ZernikeSlopeBasis:
    """由子孔径坐标构建「斜率 → Zernike 系数」的最小二乘矩阵。

    G_pinv: [2N, K]，满足 coef = slopes.reshape(-1) @ G_pinv.T
    """

    def __init__(self, coords, n_max=7, image_size=256, extent=4.8, sub_radius=None):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.n_max = n_max
        self.sub_radius = (0.5 * grid_spacing_from_coords(self.coords)
                           if sub_radius is None else sub_radius)

        lin = np.linspace(-extent, extent, image_size)
        X, Y = np.meshgrid(lin, lin, indexing="xy")
        rho = np.sqrt(X ** 2 + Y ** 2)
        theta = np.arctan2(Y, X)
        modes, names = _zernike_modes(n_max, np.minimum(rho, 1.0), theta)
        self.mode_n = np.array([nm[0] for nm in names])
        self.names = names

        px = X[0, 1] - X[0, 0]
        # 每个模式在每个子孔径内的平均梯度（rad / 单位长度）
        G = np.zeros((2 * len(self.coords), modes.shape[0]), dtype=np.float64)
        for i, (cx, cy) in enumerate(self.coords):
            m = ((X - cx) ** 2 + (Y - cy) ** 2) <= self.sub_radius ** 2
            if not m.any():
                j = np.argmin((X - cx) ** 2 + (Y - cy) ** 2)
                sel = (np.array([j // image_size]), np.array([j % image_size]))
            else:
                sel = m
            for k in range(modes.shape[0]):
                phi = modes[k].astype(np.float64) * (2 * math.pi)
                gx = np.gradient(phi, px, axis=1)
                gy = np.gradient(phi, px, axis=0)
                G[2 * i, k] = gx[sel].mean()
                G[2 * i + 1, k] = gy[sel].mean()
        self.G = G
        self.G_pinv = np.linalg.pinv(G)


def wavefront_rms(pred_slopes, true_coefs, basis):
    """斜率预测 → 模态重建 → 残差相位 RMS（λ）。

    系数单位为波长（waves），故残差直接是 λ，不再做 2π 换算。

    Args:
        pred_slopes: [N, 296] 或 [N, 148, 2]
        true_coefs:  [N, K] 真值 Zernike 系数（波长单位）
        basis:       ZernikeSlopeBasis

    Returns:
        (总残差 RMS, 逐模态 RMS [K])
    """
    p = np.asarray(pred_slopes, dtype=np.float64).reshape(len(true_coefs), -1)
    a_hat = p @ basis.G_pinv.T
    d = a_hat - np.asarray(true_coefs, dtype=np.float64)
    total = float(np.mean(np.sqrt((d ** 2).sum(1))))
    per_mode = np.sqrt((d ** 2).mean(0))
    return total, per_mode


def mode_breakdown(per_mode, mode_n):
    """按径向阶分解残差（λ）：tilt / 低阶 / 中阶 / 高阶。

    各阶为其包含模态的 RMS 平方和开方；total 为逐模态 RMS 的平方和开方
    （与 wavefront_rms 的样本平均总残差口径略有不同，仅用于观察误差分布）。
    """
    out = {}
    for nm, ns in (("tilt", (1,)), ("low", (2, 3)), ("mid", (4, 5)), ("high", (6, 7))):
        m = np.isin(mode_n, ns)
        out[nm] = float(np.sqrt((per_mode[m] ** 2).sum())) if m.any() else 0.0
    out["total"] = float(np.sqrt((per_mode ** 2).sum()))
    return out


def slope_metrics(pred, target):
    """斜率层面的相对误差与余弦相似度（子孔径数按输入形状自动推断）。"""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    n_sub = p.shape[1] if (p.ndim >= 2 and p.shape[-1] == 2 and p.ndim == 3) else p.shape[-1] // 2
    p = p.reshape(-1, n_sub, 2)
    t = t.reshape(-1, n_sub, 2)
    rel = float(np.linalg.norm(p - t) / (np.linalg.norm(t) + 1e-12))
    cos = float((p * t).sum() / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))
    return rel, cos


def sign_error_ratio(pred, target):
    """符号错误比例（逐元素）。"""
    p, t = np.asarray(pred), np.asarray(target)
    return float(np.mean(np.sign(p) * np.sign(t) < 0))
