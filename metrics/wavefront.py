# -*- coding: utf-8 -*-
"""斜率与 Zernike 波前公共评估指标（各任务独立调用的「打分尺」）。

Zernike 在这里只作为公共数学尺：把任意一组与 `coords` 同顺序的子孔径斜率投影成 Zernike 系数并合成波前，
再与**本任务自身真值**（如 PSF→斜率任务的相位梯度真值/系数，或图像复原任务的目标参考 COG 斜率）比较。
本模块不做跨任务比较，网络前向也不经过 Zernike。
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
        self.image_size = int(image_size)
        self.extent = float(extent)
        self._modes_cache = None
        self._pupil_mask_cache = None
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
        # 先把 K 个模式的梯度算一次，再对各子孔径掩膜求均值（与逐孔径重算 np.gradient 完全等价）
        n_modes = modes.shape[0]
        phi_modes = modes.astype(np.float64) * (2 * math.pi)
        gx_all = np.stack([np.gradient(phi_modes[k], px, axis=1).ravel() for k in range(n_modes)])
        gy_all = np.stack([np.gradient(phi_modes[k], px, axis=0).ravel() for k in range(n_modes)])
        G = np.zeros((2 * len(self.coords), n_modes), dtype=np.float64)
        for i, (cx, cy) in enumerate(self.coords):
            m = ((X - cx) ** 2 + (Y - cy) ** 2) <= self.sub_radius ** 2
            if m.any():
                idx = np.flatnonzero(m.ravel())
            else:
                d2 = (X - cx) ** 2 + (Y - cy) ** 2
                idx = np.array([int(np.argmin(d2.ravel()))])
            G[2 * i] = gx_all[:, idx].mean(axis=1)
            G[2 * i + 1] = gy_all[:, idx].mean(axis=1)
        self.G = G
        self.G_pinv = np.linalg.pinv(G)

    def slopes_from_coefs(self, coefs):
        """由 Zernike 系数（波长 λ 单位）正向合成子孔径平均斜率 [B, 2N]。

        与 `compute_slope_labels` 完全等价（`G` 即各模态单位系数的子孔径平均梯度），
        可用于把真实 `ZerCof` 标签换算成 PSF→斜率网络的监督标签。
        """
        c = np.asarray(coefs, dtype=np.float64)
        c = c.reshape(1, -1) if c.ndim == 1 else c
        s = c @ self.G.T
        return s[0] if np.asarray(coefs).ndim == 1 else s

    def modal_reconstructor(self, mode_mask):
        """给定允许校正的模态掩膜 [K]（bool），返回由斜率直接估计可控模态系数的矩阵 [B_c, 2N]。

        闭环控制中只对变形镜可控模态求指令，避免把不可控高阶模态的噪声反馈进 DM。
        """
        mask = np.asarray(mode_mask, dtype=bool)
        cols = np.flatnonzero(mask)
        return np.linalg.pinv(self.G[:, cols]).astype(np.float64), cols

    def modes_grid(self):
        """[K, H, W] Zernike 模式（峰值-归一化定义与 `simulate.py` 一致，光瞳半径 = 1.0）。"""
        if self._modes_cache is None:
            lin = np.linspace(-self.extent, self.extent, self.image_size)
            X, Y = np.meshgrid(lin, lin, indexing="xy")
            rho = np.sqrt(X ** 2 + Y ** 2)
            theta = np.arctan2(Y, X)
            self._modes_cache, _ = _zernike_modes(self.n_max, np.minimum(rho, 1.0), theta)
        return self._modes_cache

    @property
    def pupil_mask(self):
        """[H, W] bool，光瞳圆（rho <= 1.0）内的像素为 True。"""
        if self._pupil_mask_cache is None:
            lin = np.linspace(-self.extent, self.extent, self.image_size)
            X, Y = np.meshgrid(lin, lin, indexing="xy")
            self._pupil_mask_cache = (np.sqrt(X ** 2 + Y ** 2) <= 1.0)
        return self._pupil_mask_cache

    def coefs_from_slopes(self, slopes):
        """把 [B, 2N] 或 [B, N, 2] 斜率最小二乘反演为 Zernike 系数 [B, K]（单位：波长 λ）。"""
        s = np.asarray(slopes, dtype=np.float64)
        s = s.reshape(-1, 2 * len(self.coords))
        return s @ self.G_pinv.T

    def wavefront_map(self, coefs, remove_piston=True, remove_tilt=False):
        """由 Zernike 系数（波长单位）合成 2D 波前相位分布（单位 λ，光瞳外为 NaN）。

        Args:
            coefs:         [K] 或 [B, K]
            remove_piston: 去除 piston（n=0）
            remove_tilt:   去除整体倾斜（n=1），只比较像差形状时设为 True

        Returns:
            2D（输入为 [K]）或 3D（输入为 [B, K]）数组，形状末尾为 (image_size, image_size)。
        """
        c = np.array(coefs, dtype=np.float64, copy=True)
        single = (c.ndim == 1)
        c = c.reshape(-1, self.modes_grid().shape[0])
        if remove_piston:
            c[:, self.mode_n == 0] = 0.0
        if remove_tilt:
            c[:, self.mode_n == 1] = 0.0
        phi = np.einsum("bk,khw->bhw", c, self.modes_grid())
        phi[:, ~self.pupil_mask] = np.nan
        return phi[0] if single else phi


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


def per_subaperture_slope_error(pred, target):
    """逐子孔径斜率矢量误差幅值 sqrt((sx_p-sx_t)^2 + (sy_p-sy_t)^2)。

    Args:
        pred, target: [B, 2N] 展平斜率或 [B, N, 2] 斜率
    Returns:
        float64 [B, N] 逐样本逐子孔径误差幅值
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.ndim == 2:
        p = p.reshape(p.shape[0], p.shape[1] // 2, 2)
    if t.ndim == 2:
        t = t.reshape(t.shape[0], t.shape[1] // 2, 2)
    return np.sqrt(np.sum((p - t) ** 2, axis=-1))


def wavefront_errors_from_slopes(slope_dict, basis, ref_coefs=None, ref_slopes=None,
                                 remove_tilt=False):
    """对同一任务内部的一组候选斜率集合统一用 `basis` 做 Zernike 投影并计算相对参考的残差。

    例如：图像复原任务内比较「不校正基线 / 原始图 COG / 复原后 COG」相对目标参考 COG 的残差；
    或斜率反演任务内比较「不校正基线 / 网络预测斜率」相对相位真值系数的残差。
    `slope_dict` 中的每一项都属于同一任务、同一 `coords` 顺序与斜率量纲。

    Args:
        slope_dict:  ``{候选名: slopes [B,2N] 或 [B,N,2]}``
        basis:       `ZernikeSlopeBasis`
        ref_coefs:   可选真值 Zernike 系数 [B, K]（波长单位）；与 `ref_slopes` 二选一
        ref_slopes:  可选参考斜率（例如目标参考图 COG 斜率），内部经 `basis` 投影为参考系数
        remove_tilt: 除 piston 外是否一并剔除整体 tilt（n=1）

    Returns:
        dict：``{候选名: {"rms": float, "rms_per_sample": [B], "coefs": [B,K],
        "per_mode_rmse": [K], "breakdown": {"tilt","low","mid","high","total"}}}``
    """
    if ref_coefs is None and ref_slopes is None:
        raise ValueError("ref_coefs 与 ref_slopes 至少提供一个")
    ref = (np.asarray(ref_coefs, dtype=np.float64).reshape(-1, basis.G.shape[1])
           if ref_coefs is not None else basis.coefs_from_slopes(ref_slopes))
    keep = basis.mode_n > (1 if remove_tilt else 0)
    out = {}
    for name, slopes in slope_dict.items():
        a_hat = basis.coefs_from_slopes(slopes)
        diff = (a_hat - ref) * keep[None, :]
        per_sample = np.sqrt((diff ** 2).sum(axis=1))
        per_mode = np.sqrt((diff ** 2).mean(axis=0))
        out[name] = dict(rms=float(per_sample.mean()), rms_per_sample=per_sample,
                         coefs=a_hat, per_mode_rmse=per_mode,
                         breakdown=mode_breakdown(per_mode, basis.mode_n))
    return out
