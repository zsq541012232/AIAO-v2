# -*- coding: utf-8 -*-
"""湍流波前 / PSF / 哈特曼斜率标签仿真。

用途：在没有实测数据时生成训练数据，或做算法验证。
输出与实测数据格式完全一致，因此 train_pretrain.py 的 --data sim 与 --data real 走同一套代码。

    make_simulated_dataset(n) → images [N,2,256,256], slopes [N,296], meta

网络输入为**原始强度图**（不做 sqrt / log1p 等压缩），与部署端一致。
"""
import math

import numpy as np
import torch

from models.hartmann_geometry import (build_circular_subap_coords,
                                      grid_spacing_from_coords)
from .hartmann import center_psf


# ===========================================================================
# Zernike 基（仅用于生成仿真波前与评估，网络前向不使用）
# ===========================================================================
def _radial_poly(n, m, rho):
    """Zernike 径向多项式 R_n^m(rho)。"""
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        num = ((-1) ** k * math.factorial(n - k)
               * rho ** (n - 2 * k))
        den = (math.factorial(k)
               * math.factorial((n + m) // 2 - k)
               * math.factorial((n - m) // 2 - k))
        out += num / den
    return out


def _zernike_modes(n_max, rho, theta):
    """生成 ANSI/OSA 排序的 Zernike 模式 [K, H, W]（含归一化）。"""
    modes, names = [], []
    for n in range(n_max + 1):
        for m in range(-n, n + 1, 2):
            R = _radial_poly(n, abs(m), rho)
            if m > 0:
                modes.append(R * np.cos(m * theta) * math.sqrt(2 * (n + 1)))
                names.append((n, m))
            elif m < 0:
                modes.append(R * np.sin(-m * theta) * math.sqrt(2 * (n + 1)))
                names.append((n, m))
            else:
                modes.append(R * math.sqrt(n + 1))
                names.append((n, m))
    return np.stack(modes).astype(np.float32), names


class TurbulencePhaseScreen:
    """Kolmogorov 湍流相位屏生成器。

    生成的波前**不含 tilt（n=1）**：tilt 在输入里只表现为光斑整体位移、在标签里表现为
    全体子孔径的公共斜率，无论是否做质心归中都不可观测，因此输入 PSF 与斜率标签都不含
    倾斜；光斑的位置漂移由 `make_simulated_dataset` 的 `shift` 单独模拟。

    Args:
        image_size:          图像边长（像素）
        extent:              视场半宽（光瞳半径归一化为 1）
        n_max:               Zernike 最高径向阶
        wavefront_rms_waves: 入射波前 RMS（波长为单位）；tilt 不参与，实际 RMS 为
                             去掉 tilt 分量后的部分
        seed:                随机种子
    """

    def __init__(self, image_size=256, extent=4.8, n_max=7,
                 wavefront_rms_waves=0.4, seed=0):
        self.image_size = image_size
        self.extent = extent
        self.n_max = n_max
        self.wavefront_rms_waves = wavefront_rms_waves
        self.rng = np.random.default_rng(seed)

        lin = np.linspace(-extent, extent, image_size)
        self.X, self.Y = np.meshgrid(lin, lin, indexing="xy")
        self.rho = np.sqrt(self.X ** 2 + self.Y ** 2)
        self.theta = np.arctan2(self.Y, self.X)
        self.pupil = (self.rho <= 1.0).astype(np.float32)

        self.modes, self.names = _zernike_modes(n_max, np.minimum(self.rho, 1.0), self.theta)
        self.K = self.modes.shape[0]
        # Kolmogorov 功率谱权重 ~ (n+1)^(-11/6)
        self._n = np.array([nm[0] for nm in self.names], dtype=np.float64)
        self._w = (self._n + 1.0) ** (-11.0 / 6.0)
        self._w[0] = 0.0                       # piston 不影响 PSF
        self._w /= np.sqrt((self._w ** 2).sum())
        # tilt 不参与：归一化之后置零，其余模态的幅度与随机序列都不变
        self._w[self._n == 1] = 0.0

    def sample(self, d_over_r0=3.0):
        """采样一个相位屏。

        Returns:
            phi:  相位 [H, W]（rad）
            gx, gy: 相位梯度 [H, W]
            a:    Zernike 系数 [K]（波长单位）
        """
        c = self.rng.normal(size=self.K) * self._w
        a = c * self.wavefront_rms_waves          # 波长单位
        phi = np.tensordot(a.astype(np.float32), self.modes, axes=1) * (2 * math.pi)

        px = self.X[0, 1] - self.X[0, 0]
        gx = np.gradient(phi, px, axis=1)
        gy = np.gradient(phi, px, axis=0)
        return phi.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32), a

    def gradient_from_coeffs(self, a):
        """由 Zernike 系数解析求梯度（评估用）。"""
        px = self.X[0, 1] - self.X[0, 0]
        phi = np.tensordot(a.astype(np.float32), self.modes, axes=1) * (2 * math.pi)
        return (np.gradient(phi, px, axis=1).astype(np.float32),
                np.gradient(phi, px, axis=0).astype(np.float32))


def _psf_from_phase(phi, pupil, extra_phase=None, pad=2):
    """由相位屏计算 PSF 强度图（归一化到峰值 1）。

    输出尺寸与输入相位屏一致（[H, W]）：`pad` 倍过采样只用于避免混叠，随后按
    `pad×pad` 平均回 [H, W]，对应相机像素积分，因此与实测图像同为 256×256。

    Args:
        phi:          相位 [H, W]（rad）
        pupil:        光瞳掩膜 [H, W]
        extra_phase:  附加相位（如离焦）[H, W]
        pad:          零填充倍数（避免混叠）
    """
    p = phi if extra_phase is None else phi + extra_phase
    field = pupil * np.exp(1j * p)
    N = field.shape[0]
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field), s=(N * pad, N * pad)))
    I = np.abs(F) ** 2
    if pad > 1:
        I = I.reshape(N, pad, N, pad).mean(axis=(1, 3))     # 像素积分 → [N, N]
    I /= I.max() + 1e-12
    return I.astype(np.float32)


def _to_image(I, rng, noise_std):
    """加读出噪声，返回 float32 强度图（不做压缩变换）。"""
    if noise_std > 0:
        I = I + rng.normal(0.0, noise_std, I.shape).astype(np.float32)
    return np.clip(I, 0.0, None).astype(np.float32)


def compute_slope_labels(gx, gy, coords, X, Y, sub_radius):
    """在子孔径内平均相位梯度 → 斜率标签 [N, 2]。

    斜率定义：子孔径内相位梯度的平均值（rad / 单位长度）。
    """
    out = np.zeros((len(coords), 2), dtype=np.float32)
    for i, (cx, cy) in enumerate(coords):
        m = ((X - cx) ** 2 + (Y - cy) ** 2) <= sub_radius ** 2
        if not m.any():
            j = np.argmin((X - cx) ** 2 + (Y - cy) ** 2)
            out[i] = (gx.flat[j], gy.flat[j])
        else:
            out[i] = (gx[m].mean(), gy[m].mean())
    return out


def _r_energy(inten, q=0.95):
    """包含 q 比例能量的半径（像素）。"""
    N = inten.shape[0]
    yy, xx = np.mgrid[:N, :N]
    rr = np.sqrt((yy - (N - 1) / 2.0) ** 2 + (xx - (N - 1) / 2.0) ** 2).astype(int)
    w = (inten / (inten.sum() + 1e-12)).ravel()
    cdf = np.cumsum(np.bincount(rr.ravel(), weights=w))
    return int(np.searchsorted(cdf, q))


def _shift(img, dy, dx):
    """整数像素平移（调用方保证不越界，此时 roll 等价零填充）。"""
    if dx == 0 and dy == 0:
        return img
    return np.roll(np.roll(img, int(dy), axis=0), int(dx), axis=1)


def make_simulated_dataset(n, image_size=256, seed=0, extent=4.8, d_over_r0=3.0,
                           defocus=4.0, noise_std=0.002, wavefront_rms_waves=0.4,
                           shift=True, center=True, center_thr=0.05, num_subap=148):
    """生成仿真数据集。

    在焦图与离焦图**各自独立**地整体平移到视场内随机位置（模拟真实采集时光斑
    不在中心），标签不变——斜率是波前的属性，与光斑落在探测器哪里无关。
    波前不含 tilt（见 `TurbulencePhaseScreen`），因此这里的平移纯属机械漂移，
    图像里不携带任何倾斜信息。

    随后按与实测相同的流程做**光斑质心归中**（`center=True`，阈值 `center_thr`，
    直接复用 `datasets.hartmann.center_psf`，顺序为 加噪 → 归中，与实测读图后归中
    一致）。这样仿真与实测的输入分布一致：都是"带噪声、已归中"的 PSF 对。

    Args:
        shift:      是否随机平移（模拟每天不同的光斑位置漂移）
        center:     是否做质心归中（默认 True，与实测一致）
        center_thr: 归中阈值比例（须与实测/部署端一致）

    Returns:
        images: [N, 2, H, W] float32 原始强度图
        slopes: [N, 296]     float32 展平斜率标签
        coefs:  [N, K]       float32 真值 Zernike 系数（仅评估用）
        meta:   dict
    """
    sim = TurbulencePhaseScreen(image_size=image_size, extent=extent, n_max=7,
                                wavefront_rms_waves=wavefront_rms_waves, seed=seed)
    coords = build_circular_subap_coords(num_subap)
    sub_radius = 0.5 * grid_spacing_from_coords(coords)
    rng = np.random.default_rng(seed + 1)
    rho2 = np.minimum(sim.rho, 1.0) ** 2
    dph = defocus * (2.0 * rho2 - 1.0)

    # 先估光斑包围半径（95% 能量），决定可平移余量
    probes = []
    for _ in range(3):
        phi, _, _, _ = sim.sample(d_over_r0)
        probes.append(max(_r_energy(_psf_from_phase(phi, sim.pupil)),
                          _r_energy(_psf_from_phase(phi, sim.pupil, dph))))
    lim = max(1, int(image_size // 2 - max(probes) * 1.05 - 3))

    imgs, labs, coefs = [], [], []
    for _ in range(n):
        phi, gx, gy, a = sim.sample(d_over_r0)
        I1 = _psf_from_phase(phi, sim.pupil)
        I2 = _psf_from_phase(phi, sim.pupil, dph)
        if shift:
            dy1, dx1 = rng.integers(-lim, lim + 1, 2)
            dy2, dx2 = rng.integers(-lim, lim + 1, 2)      # 与在焦独立
            I1, I2 = _shift(I1, dy1, dx1), _shift(I2, dy2, dx2)
        I1 = _to_image(I1, rng, noise_std)
        I2 = _to_image(I2, rng, noise_std)
        if center:
            # 与实测一致：加噪之后再归中（实测是读图后直接归中，噪声已在图里）
            I1 = center_psf(I1, center_thr)
            I2 = center_psf(I2, center_thr)
        imgs.append(np.stack([I1, I2]))
        labs.append(compute_slope_labels(gx, gy, coords, sim.X, sim.Y, sub_radius))
        coefs.append(a)

    meta = dict(coords=coords, sub_radius=sub_radius, extent=extent,
                image_size=image_size, shift_limit=lim, noise_std=noise_std,
                shift=shift, center=center, center_thr=center_thr,
                num_subap=num_subap, mode_names=sim.names,
                simulated=True)
    return (torch.from_numpy(np.stack(imgs)),
            torch.from_numpy(np.stack(labs)).reshape(n, -1),
            torch.from_numpy(np.stack(coefs)), meta)
