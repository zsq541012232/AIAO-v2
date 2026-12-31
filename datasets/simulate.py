# -*- coding: utf-8 -*-
"""自由相位 / PSF 对 / 哈特曼斜率标签仿真（不假设大气湍流或变形镜器件模型）。

用途：在没有实测数据时生成训练数据，或做算法验证。
输出与实测数据格式完全一致，因此 train_pretrain.py 的 --data sim 与 --data real 走同一套代码。

    make_simulated_dataset(n) → images [N,2,256,256], slopes [N,2N_sub], coefs [N,36], meta
    默认 phase_mode="free"：把相位当作光瞳上的**任意二维函数 φ(x,y)**，在函数空间本身做
    5 个纯数学形态层的精确配额 + 层内拉丁超立方（LHS）分层 + 目标斜率幅值对数均匀分层；
    大气湍流、变形镜面形都只是任意相位的特殊子集，不被任何器件约束所限制。
    phase_mode="turbulence" 始终走历史原版纯 Kolmogorov 湍流函数（逐位兼容旧结果）。

标签严格由最终净相位（去 tilt/活塞后）的像素梯度在子孔径内平均得到，不做有限阶 Zernike 截断；
coefs 仅为真值斜率在 n<=7 Zernike 梯度基上的最小二乘投影（供既有波前指标/绘图使用）。

网络输入为**原始强度图**（不做 sqrt / log1p 等压缩），与部署端一致。
"""
import hashlib
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from scipy import fft as sfft
from scipy.sparse import csr_matrix
from scipy.stats import qmc
from torch.utils.data import Dataset

from models.hartmann_geometry import (build_circular_subap_coords,
                                      grid_spacing_from_coords)
from .hartmann import center_psf


# ===========================================================================
# Zernike 基（仅用于旧湍流生成与评估投影，网络前向与自由相位合成均不使用）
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


def _make_turbulence_simulated_dataset(n, image_size=256, seed=0, extent=4.8, d_over_r0=3.0,
                                       defocus=4.0, noise_std=0.002, wavefront_rms_waves=0.4,
                                       shift=True, center=True, center_thr=0.05, num_subap=148):
    """生成纯 Kolmogorov 大气湍流仿真数据集（旧版默认行为，保留用于复现与对照）。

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


# ===========================================================================
# 自由相位函数空间采样（无任何器件/大气先验）与分布均匀分层
# ===========================================================================
PHASE_SOURCE_NAMES = (
    "spectral",          # 连续方向随机波矢平面波叠加（功率律指数从蓝谱到红谱连续采样）
    "isotropic_field",   # 各向同性径向核滤波随机场（相关长度跨尺度对数均匀）
    "localized_bumps",   # 局部椭圆凸起/凹陷随机叠加（跨尺度宽度、随机朝向、非高斯幅值）
    "piecewise",         # 随机分块相位（随机 Voronoi 种子，softmax 温度从锐台阶到平滑过渡）
    "free_mix",          # 上述四类单位斜率相位的自由凸组合（单纯形分层权重）
)

PLAN_U_S_DIM = 64        # 每层独立的 LHS 标量列数；第 0 列固定留给目标斜率 RMS 幅值
_MAX_WAVES = 48          # spectral 单层最大平面波数（u_m 预留 48*3 列）
_MAX_BUMPS = 24          # localized_bumps 单层最大凸点数（u_m 预留 24*8 列）
_MAX_SEEDS = 32          # piecewise 单层最大种子数（u_m 预留 32*3 列）


@dataclass
class HartmannSimConfig:
    """PSF 在焦/离焦对 → 子孔径斜率任务的自由相位仿真配置。

    核心思想：不假设相位来自大气湍流，也不假设相位来自变形镜（无执行器、影响函数、
    可控模态、行程限幅等器件约束），直接把相位看作光瞳上的**任意二维函数 φ(x, y)**，
    从函数空间的不同数学形态层均匀采样参数，经精确衍射得到在焦/离焦 PSF 对，并对
    **同一个最终净相位**计算子孔径平均梯度作为斜率标签。湍流与 DM 面形自然作为子集被包含。

    相位与斜率物理约定（与实测、`ZernikeSlopeBasis`、`center_psf` 完全对齐）：
      - 相位 `phi` 单位 rad，定义在光瞳半径 = 1 的归一化坐标 `(X, Y)` 上；
      - 斜率标签是最终净相位在子孔径圆域内的平均相位梯度 `rad / 单位光瞳半径`，
        顺序 `[x0, y0, x1, y1, ...]`，直接由像素相位中心差分后做孔径平均，非 Zernike 近似；
      - 默认 `exclude_tilt=True`：先从相位中扣除最佳拟合线性倾斜平面（`mx*X + my*Y`），
        再算 PSF 与斜率。因此所有子孔径平均斜率的均值精确为 0，与质心归中/机械漂移下
        公共 tilt 不可观测的物理事实一致；
      - `slope_rms_range` 使用子孔径**矢量斜率 RMS** `sqrt(mean(sx^2 + sy^2))`（rad/单位长度），
        `amp_log_uniform=True` 时在该区间对数均匀分层（默认 0.4~30.0，跨近两个数量级：
        从近衍射极限微弱相位到强像差散斑相位；作为参照，旧湍流 wavefront_rms_waves=0.4 的中位数约 8.3）。

    `phase_mode`：
      - `"free"`（默认）：5 个纯数学形态层按 `source_weights` 精确配额 + 层内 LHS 分层采样，
        训练集默认在线逐 epoch 重新分层（`online_train=True`）；
      - `"turbulence"`：纯大气湍流，始终逐位走旧版 `_make_turbulence_simulated_dataset`
        （仅使用 `image_size/extent/d_over_r0/defocus/noise_std/wavefront_rms_waves/shift/center/
        center_thr/num_subap` 这组原生参数，强制 `online_train=False`）。

    `source_weights`：非空时视为完整配比（未列出的层权重为 0）；空字典 `{}` 表示 5 层等权。
    """

    # 几何与衍射（与历史接口兼容）
    image_size: int = 256
    extent: float = 4.8
    num_subap: int = 148
    d_over_r0: float = 3.0
    pad: int = 2                        # PSF FFT 零填充倍数（2 = 与旧版一致的像素积分抗混叠）
    wavefront_rms_waves: float = 0.4    # 仅 turbulence 模式使用的入射非 tilt 波前 RMS（λ）

    # 分布与幅值
    phase_mode: str = "free"
    source_weights: dict = field(default_factory=dict)
    slope_rms_range: tuple = (0.4, 30.0)
    amp_log_uniform: bool = True        # True: 斜率 RMS 对数均匀 LHS；False: 线性均匀 LHS
    max_sub_slope: float = 100.0        # 单个最大子孔径矢量斜率安全上限（rad/单位光瞳半径），保证光斑主要能量留在视场内；<=0 关闭
    max_phase_rms_waves: float = 4.0    # 光瞳相位 RMS 安全上限（λ）；<=0 关闭
    exclude_tilt: bool = True
    online_train: bool | None = None    # None 时 free→True，turbulence→False（强制逐位旧路径）

    # 自由相位形态层范围参数（全部由 LHS 列连续/整数分层驱动，无固定基方向或器件结构假设）
    spectral_alpha_range: tuple = (-0.8, 3.0)      # 平面波振幅谱指数 f^{-alpha}（alpha<0 偏蓝谱，Kolmogorov alpha≈1.83 仅为普通一点）
    spectral_fmin_range: tuple = (0.2, 1.2)        # 谱下限（cycles / 光瞳半径）
    spectral_fmax_range: tuple = (1.8, 6.0)        # 谱上限（cycles / 光瞳半径），内部保证 >= f_lo+0.4
    spectral_waves_range: tuple = (4, 48)          # 每帧叠加平面波数 n_w（上限 _MAX_WAVES）
    field_corr_range: tuple = (0.07, 0.8)          # 随机场相关长度 ell（光瞳半径单位，对数均匀），核 (1+(2πf·ell)^2)^{-p}
    bump_count_range: tuple = (1, 24)              # 局部凸起数量 n_b（上限 _MAX_BUMPS）
    bump_width_range: tuple = (0.04, 0.35)         # 局部凸起基础宽度 w_scale（光瞳半径单位，对数均匀）
    piecewise_seed_range: tuple = (2, 32)          # 分块种子数 K（上限 _MAX_SEEDS）
    piecewise_tau_range: tuple = (0.003, 0.2)      # softmax 分配温度 tau（光瞳半径单位，对数均匀：锐台阶 → 平滑过渡）

    # 离焦与相机域随机化
    defocus: float = 4.0                # 离焦相位幅值（rad），形状 2*rho^2 - 1，与旧版一致
    defocus_jitter: float = 0.15        # 离焦幅值相对抖动 ±比例（0 关闭）
    noise_std: float = 0.002
    noise_jitter: float = 0.5           # 每通道读出噪声 std 相对抖动 [1-j, 1+j]
    shot_noise: float = 0.005
    bg_max: float = 0.03
    exposure_min: float = 0.85
    exposure_max: float = 1.15
    blur_sigma_max: float = 0.35        # 通道独立高斯模糊 σ 上限（像素）
    shift: bool = True
    max_shift_px: int = 24              # 归中前最大机械漂移（像素），按每帧 99% 能量半径自适应保证不绕回
    center: bool = True
    center_thr: float = 0.05
    center_residual_px: float = 0.35    # 归中后残余亚像素偏移上限（像素）

    def __post_init__(self):
        if self.phase_mode not in ("free", "turbulence"):
            raise ValueError(f"未知 phase_mode '{self.phase_mode}'，可选 free / turbulence")
        if int(self.image_size) < 16 or float(self.extent) <= 1.05:
            raise ValueError("image_size 需 >=16 且 extent 需 >1.05（保证子孔径掩膜在相位网格内部）")
        if int(self.num_subap) < 1 or int(self.pad) < 1:
            raise ValueError("num_subap 与 pad 必须为正整数")
        if not (self.defocus > 0):
            raise ValueError("defocus 必须 >0（在焦/离焦相位多样性是符号可辨识的前提）")
        if not (0.0 <= self.defocus_jitter < 0.9):
            raise ValueError("defocus_jitter 需在 [0, 0.9) 内")

        tuple_fields = (
            "slope_rms_range", "spectral_alpha_range", "spectral_fmin_range",
            "spectral_fmax_range", "spectral_waves_range", "field_corr_range",
            "bump_count_range", "bump_width_range", "piecewise_seed_range",
            "piecewise_tau_range",
        )
        for name in tuple_fields:
            v = tuple(getattr(self, name))
            if len(v) != 2 or float(v[0]) > float(v[1]):
                raise ValueError(f"{name} 需为 (lo, hi) 且 lo <= hi，收到 {v}")
            setattr(self, name, v)

        if self.slope_rms_range[0] <= 0:
            raise ValueError("slope_rms_range 必须为正数")
        for name in ("spectral_fmin_range", "field_corr_range", "bump_width_range",
                     "piecewise_tau_range"):
            if getattr(self, name)[0] <= 0:
                raise ValueError(f"{name} 下限必须大于 0（对数均匀插值要求）")
        for name, cap, min_lo in (("spectral_waves_range", _MAX_WAVES, 1),
                                  ("bump_count_range", _MAX_BUMPS, 1),
                                  ("piecewise_seed_range", _MAX_SEEDS, 2)):
            lo, hi = getattr(self, name)
            if (float(lo) != int(round(lo)) or float(hi) != int(round(hi))
                    or not (min_lo <= int(round(lo)) <= int(round(hi)) <= cap)):
                raise ValueError(f"{name} 需为满足 {min_lo} <= lo <= hi <= {cap} 的整数范围，收到 {(lo, hi)}")
        if self.max_shift_px < 0 or self.center_residual_px < 0 or self.blur_sigma_max < 0:
            raise ValueError("max_shift_px / center_residual_px / blur_sigma_max 不能为负")
        if not (0.0 <= self.noise_jitter <= 1.0):
            raise ValueError("noise_jitter 需在 [0,1] 内")
        if self.exposure_min <= 0 or self.exposure_min > self.exposure_max:
            raise ValueError("exposure 范围不合法")
        if not self.exclude_tilt and (self.center or self.shift):
            raise ValueError("exclude_tilt=False 仅在 center=False 且 shift=False 时物理可观测；"
                             "请保持 exclude_tilt=True 或同时关闭 center 与 shift")

        user_w = dict(self.source_weights or {})
        unknown = set(user_w) - set(PHASE_SOURCE_NAMES)
        if unknown:
            raise ValueError(f"未知 source_weights 相位层 {sorted(unknown)}，可选 {list(PHASE_SOURCE_NAMES)}")
        w = ({k: float(user_w.get(k, 0.0)) for k in PHASE_SOURCE_NAMES} if user_w
             else {k: 1.0 for k in PHASE_SOURCE_NAMES})
        if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
            raise ValueError("source_weights 必须非负且总和大于 0")
        self.source_weights = w
        if self.phase_mode == "turbulence":
            self.online_train = False
        elif self.online_train is None:
            self.online_train = True
        self.online_train = bool(self.online_train)


def _lerp(lo, hi, u):
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    return lo_a + (hi_a - lo_a) * np.asarray(u, dtype=np.float64)


def _randint_lhs(u, lo, hi):
    lo_i, hi_i = int(round(lo)), int(round(hi))
    u_c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0 - 1e-12)
    return np.minimum(hi_i, lo_i + np.floor(u_c * (hi_i - lo_i + 1)).astype(np.int64))


def _largest_remainder_array(n, weights_arr):
    w = np.asarray(weights_arr, dtype=np.float64)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("采样权重必须非负且总和大于 0")
    raw = w / w.sum() * int(n)
    base = np.floor(raw).astype(np.int64)
    rem = int(n) - int(base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base), kind="stable")
        base[order[:rem]] += 1
    return base


@dataclass
class PhaseSamplePlan:
    """一次固定样本量的分层采样计划（只存参数，不存图像/相位，内存占用 MB 级）。"""

    source_ids: np.ndarray   # [N] int64，PHASE_SOURCE_NAMES 下标
    u_s: np.ndarray          # [N, PLAN_U_S_DIM] float32，层内 LHS 分层标量（第 0 列为斜率 RMS 分层变量）
    u_m: np.ndarray          # [N, m_dim] float32，层内 LHS 分层原语坐标/频率/种子参数


_GRID_NORM_CACHE = {}


def _base_norm_grid(h, w):
    """缓存的 `grid_sample(align_corners=True)` 归一化网格 `[1, H, W, 2]`（x 在前）。"""
    key = (int(h), int(w))
    g = _GRID_NORM_CACHE.get(key)
    if g is None:
        gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, w, dtype=np.float32),
                             np.linspace(-1.0, 1.0, h, dtype=np.float32), indexing="xy")
        g = torch.from_numpy(np.stack([gx, gy], axis=-1)[None]).contiguous()
        if len(_GRID_NORM_CACHE) > 16:
            _GRID_NORM_CACHE.clear()
        _GRID_NORM_CACHE[key] = g
    return g


def _grid_sample_offsets(imgs, off_x, off_y):
    """对 [B,H,W] 以归一化网格偏移做双线性重采样（zeros 边界，抽头补零语义）。"""
    import torch.nn.functional as torch_f
    x = np.ascontiguousarray(imgs, dtype=np.float32)
    b_sz, h, w = x.shape
    ox = torch.from_numpy(np.asarray(off_x, dtype=np.float32).reshape(b_sz, 1, 1)) * (2.0 / (w - 1))
    oy = torch.from_numpy(np.asarray(off_y, dtype=np.float32).reshape(b_sz, 1, 1)) * (2.0 / (h - 1))
    grid = _base_norm_grid(h, w).expand(b_sz, -1, -1, -1).clone()
    grid[..., 0].add_(ox)
    grid[..., 1].add_(oy)
    y = torch_f.grid_sample(torch.from_numpy(x)[:, None], grid, mode="bilinear",
                            padding_mode="zeros", align_corners=True)
    return y[:, 0].numpy()


def _center_psf_batch(imgs, thr_ratio=0.05):
    """`center_psf` 的批量实现：同一阈值质心公式 + 双线性亚像素平移（抽头越界补零）。"""
    x = np.asarray(imgs, dtype=np.float32)
    _, h, w = x.shape
    thr = x.max(axis=(1, 2)) * float(thr_ratio)
    wt = np.clip(x.astype(np.float64) - thr[:, None, None], 0.0, None)
    cols, rows = wt.sum(axis=1), wt.sum(axis=2)
    s = cols.sum(axis=1)
    cx = np.where(s > 1e-12, (cols * np.arange(w, dtype=np.float64)).sum(axis=1) / np.maximum(s, 1e-12),
                  (w - 1) / 2.0)
    cy = np.where(s > 1e-12, (rows * np.arange(h, dtype=np.float64)).sum(axis=1) / np.maximum(s, 1e-12),
                  (h - 1) / 2.0)
    # src = target - shift，shift = center_target - centroid -> 源采样点偏移为 centroid - center_target
    return _grid_sample_offsets(x, cx - (w - 1) / 2.0, cy - (h - 1) / 2.0)


def _bilinear_shift_batch(imgs, dys, dxs):
    """对 [B,H,W] 逐图施加亚像素平移（目标取源 (y-dy, x-dx)，越界补 0）。"""
    dys = np.asarray(dys, dtype=np.float64).reshape(-1)
    dxs = np.asarray(dxs, dtype=np.float64).reshape(-1)
    return _grid_sample_offsets(imgs, -dxs, -dys)


def _gaussian_blur_batch_torch(imgs, sigmas):
    """对 [B,H,W] 逐图做可分离高斯模糊（σ 单位像素），SciPy 一维卷积（避免小批量 conv2d 调度开销）。"""
    from scipy.ndimage import correlate1d
    x = np.asarray(imgs, dtype=np.float32)
    sig = np.asarray(sigmas, dtype=np.float32).reshape(-1)
    if float(sig.max(initial=0.0)) <= 1e-3:
        return x.copy()
    out = np.empty_like(x)
    for i, s in enumerate(sig):
        s = max(float(s), 1e-3)
        r = max(1, int(math.ceil(3.0 * s)))
        kx = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-0.5 * (kx / s) ** 2)
        k = (k / k.sum()).astype(np.float32)
        t = correlate1d(x[i], k, axis=0, mode="constant", cval=0.0)
        out[i] = correlate1d(t, k, axis=1, mode="constant", cval=0.0)
    return out


def _shift_zero(img, dy, dx):
    """整数像素平移（零填充，不绕回）。"""
    out = np.zeros_like(img)
    h, w = img.shape
    dy, dx = int(dy), int(dx)
    y_src0, y_src1 = max(0, -dy), min(h, h - dy)
    x_src0, x_src1 = max(0, -dx), min(w, w - dx)
    if y_src1 > y_src0 and x_src1 > x_src0:
        out[y_src0 + dy:y_src1 + dy, x_src0 + dx:x_src1 + dx] = img[y_src0:y_src1, x_src0:x_src1]
    return out


def _r_energy_from_map(rr_flat, inten, q=0.99):
    """用预计算的整数半径展平表计算能量包含半径（避免每次重建 mgrid/sqrt）。"""
    w = inten.ravel()
    cdf = np.cumsum(np.bincount(rr_flat, weights=w, minlength=int(rr_flat.max()) + 1))
    return int(np.searchsorted(cdf, q * float(cdf[-1])))


class GeneralPhaseSimulator:
    """自由任意相位 + PSF 对 + 子孔径斜率仿真器（任意相位函数 → 精确斜率标签 → 衍射成像）。

    内部所有相位合成都只在光瞳及子孔径梯度模板覆盖的采样点集（约数千像素）上进行，
    子孔径平均梯度用预计算矩阵 `Gx/Gy`（数学上严格等于 `np.gradient` 后孔径掩膜平均）
    计算；最终送入衍射 FFT 前再展开到完整 `[H, W]` 网格。因此任意非 Zernike 相位的标签
    都无模态截断误差，且与 PSF 输入严格来自同一个相位函数。

    确定性约定：相位合成所依赖的随机数（随机场、分块高度、背景场）由该行样本计划参数
    `(u_s, u_m)` 的哈希逐样本独立派生，因此同一计划行在任何批大小、切片顺序、`__getitem__`
    或批量取数下生成的**相位与斜率标签完全一致**（相机噪声/抖动等成像随机性另由成像 rng 控制）。
    """

    def __init__(self, cfg: HartmannSimConfig | None = None, seed=0):
        self.cfg = cfg if isinstance(cfg, HartmannSimConfig) else HartmannSimConfig(**(cfg or {}))
        cfg = self.cfg
        self.seed = int(seed)

        h = int(cfg.image_size)
        lin = np.linspace(-cfg.extent, cfg.extent, h, dtype=np.float64)
        self.X, self.Y = np.meshgrid(lin, lin, indexing="xy")
        self.rho = np.sqrt(self.X ** 2 + self.Y ** 2)
        self.theta = np.arctan2(self.Y, self.X)
        self.pupil = (self.rho <= 1.0).astype(np.float32)
        self.pupil_bool = self.rho <= 1.0
        self.px = float(lin[1] - lin[0])

        self.coords = build_circular_subap_coords(cfg.num_subap)
        self.sub_radius = 0.5 * grid_spacing_from_coords(self.coords)
        r_sub_max = float(np.linalg.norm(self.coords, axis=1).max() + self.sub_radius)
        self.compute_radius = min(1.45, r_sub_max + 3.5 * self.px + 0.01)
        self.compute_mask = self.rho <= self.compute_radius
        cp_flat = np.flatnonzero(self.compute_mask.ravel())
        self.cp_count = len(cp_flat)
        self.xp = self.X.ravel()[cp_flat]
        self.yp = self.Y.ravel()[cp_flat]
        self.rho_p = np.minimum(self.rho.ravel()[cp_flat], 1.0)
        self.theta_p = self.theta.ravel()[cp_flat]
        self.pupil_cp = self.pupil_bool.ravel()[cp_flat]

        # 子孔径圆域像素索引（与 compute_slope_labels / ZernikeSlopeBasis 完全相同的掩膜规则）
        n_sub = len(self.coords)
        self._sub_indices = []
        for cx, cy in self.coords:
            m = ((self.X - cx) ** 2 + (self.Y - cy) ** 2) <= self.sub_radius ** 2
            if m.any():
                idx = np.flatnonzero(m.ravel())
            else:
                idx = np.array([int(np.argmin((self.X - cx) ** 2 + (self.Y - cy) ** 2))])
            self._sub_indices.append(idx)

        # 独立的公共 API 复核矩阵：对完整 [H,W] 梯度做孔径平均（用于测试/外部调用）
        rows_s, cols_s, vals_s = [], [], []
        for i, idx in enumerate(self._sub_indices):
            rows_s.extend([i] * len(idx))
            cols_s.extend(idx.tolist())
            vals_s.extend([1.0 / len(idx)] * len(idx))
        self.S_csr = csr_matrix((vals_s, (rows_s, cols_s)), shape=(n_sub, h * h))

        # 紧凑点集上的精确中心差分 + 孔径平均矩阵 Gx/Gy（[N_sub, P]）
        col_of_flat = np.full(h * h, -1, dtype=np.int64)
        col_of_flat[cp_flat] = np.arange(self.cp_count)
        gx_rows, gx_cols, gx_val = [], [], []
        gy_rows, gy_cols, gy_val = [], [], []
        inv_2dx = 1.0 / (2.0 * self.px)
        for i, idx in enumerate(self._sub_indices):
            ys, xs = np.divmod(idx, h)
            assert np.all((xs > 0) & (xs < h - 1) & (ys > 0) & (ys < h - 1))
            w = 1.0 / len(idx)
            for cols_full, rows_dst, cols_dst, val_dst, sgn in (
                    (ys * h + (xs + 1), gx_rows, gx_cols, gx_val, 1.0),
                    (ys * h + (xs - 1), gx_rows, gx_cols, gx_val, -1.0),
                    ((ys + 1) * h + xs, gy_rows, gy_cols, gy_val, 1.0),
                    ((ys - 1) * h + xs, gy_rows, gy_cols, gy_val, -1.0)):
                cc = col_of_flat[cols_full]
                assert np.all(cc >= 0), "compute_mask 必须覆盖所有子孔径梯度模板像素"
                rows_dst.extend([i] * len(idx))
                cols_dst.extend(cc.tolist())
                val_dst.extend((sgn * w * inv_2dx for _ in range(len(idx))))
        self.Gx = csr_matrix((gx_val, (gx_rows, gx_cols)), shape=(n_sub, self.cp_count)).toarray()
        self.Gy = csr_matrix((gy_val, (gy_rows, gy_cols)), shape=(n_sub, self.cp_count)).toarray()

        # 下游波前指标/诊断固定使用 n_max=7 的评估基投影（K=36），仅作诊断，不约束相位与标签
        eval_modes_pts, eval_names = _zernike_modes(7, self.rho_p, self.theta_p)
        self.eval_names = eval_names
        self.names = eval_names
        self.K_eval = len(eval_names)
        G_eval = np.empty((2 * n_sub, self.K_eval), dtype=np.float64)
        G_eval[0::2] = (eval_modes_pts.astype(np.float64) @ self.Gx.T).T
        G_eval[1::2] = (eval_modes_pts.astype(np.float64) @ self.Gy.T).T
        self.G_eval = G_eval
        self.G_eval_pinv = np.linalg.pinv(G_eval)

        # rfft2 径向频率网格（单位 cycles / 光瞳半径），供各向同性随机场核滤波使用
        fy = np.fft.fftfreq(h, d=self.px).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(h, d=self.px).astype(np.float32)[None, :]
        self._fft_f = np.hypot(fy, fx).astype(np.float32)

        # 非重叠 `u_m` 列块（互不重叠，防止不同原语共享同一 LHS 列导致参数人为相关）
        self.sl_m_wave = slice(0, 3 * _MAX_WAVES)                    # 0:144
        self.sl_m_bump = slice(self.sl_m_wave.stop,
                               self.sl_m_wave.stop + 8 * _MAX_BUMPS)  # 144:336
        self.sl_m_seed = slice(self.sl_m_bump.stop,
                               self.sl_m_bump.stop + 3 * _MAX_SEEDS)  # 336:432
        self.plan_u_m_dim = self.sl_m_seed.stop

        self._defocus_shape = (2.0 * self.rho ** 2 - 1.0).astype(np.float32)
        self._bg_x = (self.X / cfg.extent).astype(np.float32)[None]
        yy_i, xx_i = np.mgrid[:h, :h]
        self._rr_int = np.sqrt((yy_i - (h - 1) / 2.0) ** 2
                               + (xx_i - (h - 1) / 2.0) ** 2).astype(np.int32).ravel()

    # ---------------- 计划与分布配比 ----------------
    def effective_source_weights(self, source_weights=None):
        if source_weights is not None:
            unknown = set(source_weights) - set(PHASE_SOURCE_NAMES)
            if unknown:
                raise ValueError(f"未知相位层 {sorted(unknown)}，可选 {list(PHASE_SOURCE_NAMES)}")
            w = np.array([max(0.0, float(source_weights.get(k, 0.0))) for k in PHASE_SOURCE_NAMES])
        else:
            w = np.array([max(0.0, float(self.cfg.source_weights[k])) for k in PHASE_SOURCE_NAMES])
        if w.sum() <= 0:
            raise ValueError("source_weights 总和必须大于 0")
        w = w / w.sum()
        return {k: float(w[i]) for i, k in enumerate(PHASE_SOURCE_NAMES)}

    def make_plan(self, n, seed_seq=None, source_weights=None):
        """构建分层采样计划：层间最大余数精确配额，每层独立的标量与参数表各自 LHS 分层。"""
        n = int(n)
        ss = seed_seq if isinstance(seed_seq, np.random.SeedSequence) else np.random.SeedSequence(seed_seq)
        rng = np.random.default_rng(ss)
        weights = self.effective_source_weights(source_weights)
        counts = _largest_remainder_array(n, [weights[k] for k in PHASE_SOURCE_NAMES])
        source_ids = np.repeat(np.arange(len(PHASE_SOURCE_NAMES), dtype=np.int64), counts)
        source_ids = source_ids[rng.permutation(n)]

        u_s = np.empty((n, PLAN_U_S_DIM), dtype=np.float32)
        u_m = np.empty((n, self.plan_u_m_dim), dtype=np.float32)
        seeds = ss.spawn(2 * len(PHASE_SOURCE_NAMES))
        for f in range(len(PHASE_SOURCE_NAMES)):
            pos = np.flatnonzero(source_ids == f)
            cnt = len(pos)
            if cnt == 0:
                continue
            us_f = qmc.LatinHypercube(d=PLAN_U_S_DIM, scramble=True,
                                      seed=np.random.default_rng(seeds[2 * f])).random(cnt)
            um_f = qmc.LatinHypercube(d=self.plan_u_m_dim, scramble=True,
                                      seed=np.random.default_rng(seeds[2 * f + 1])).random(cnt)
            u_s[pos] = us_f.astype(np.float32)
            u_m[pos] = um_f.astype(np.float32)
        return PhaseSamplePlan(source_ids=source_ids, u_s=u_s, u_m=u_m)

    # ---------------- 相位基础运算（紧凑点集） ----------------
    def _slopes_pts(self, phi_pts):
        return phi_pts @ self.Gx.T, phi_pts @ self.Gy.T

    def _remove_tilt_pts(self, phi_pts):
        """扣除活塞常数与公共倾斜平面，返回 (phi_nt, sx, sy)，其中 sx/sy 为扣 tilt 后斜率。"""
        phi = np.asarray(phi_pts, dtype=np.float64)
        sx, sy = self._slopes_pts(phi)
        if self.cfg.exclude_tilt:
            mx, my = sx.mean(axis=1), sy.mean(axis=1)
            phi = phi - mx[:, None] * self.xp[None, :] - my[:, None] * self.yp[None, :]
            sx = sx - mx[:, None]
            sy = sy - my[:, None]
        phi = phi - phi[:, self.pupil_cp].mean(axis=1, keepdims=True)
        return phi, sx, sy

    def _unit_slope_phase(self, phi_pts):
        """去 piston/tilt 并归一化为单位矢量斜率 RMS，返回 (phi_unit, 原矢量斜率 RMS)。"""
        phi, sx, sy = self._remove_tilt_pts(phi_pts)
        vrms = np.sqrt((sx * sx + sy * sy).mean(axis=1))
        phi = phi / np.maximum(vrms, 1e-12)[:, None]
        return phi, vrms

    def _row_rngs(self, u_s, u_m, tag=0):
        """由每行计划参数哈希派生独立子生成器：相位只由该行参数决定，与分批方式无关。"""
        us64 = np.ascontiguousarray(u_s, dtype=np.float64)
        um64 = np.ascontiguousarray(u_m, dtype=np.float64)
        rngs = []
        for i in range(len(us64)):
            h = hashlib.blake2b(digest_size=8)
            h.update(int(tag).to_bytes(4, "little", signed=True))
            h.update(us64[i].tobytes())
            h.update(um64[i].tobytes())
            rngs.append(np.random.default_rng(int.from_bytes(h.digest(), "little")))
        return rngs

    def _target_slope_rms(self, u_s):
        """从 `u_s[:, 0]`（全局第 0 列 LHS 变量）映射到目标矢量斜率 RMS（对数或线性均匀）。"""
        lo, hi = self.cfg.slope_rms_range
        u = u_s[:, 0].astype(np.float64)
        if self.cfg.amp_log_uniform:
            return lo * (hi / lo) ** u
        return _lerp(lo, hi, u)

    def _finalize_phi_pts(self, raw_phi_pts, target_vrms):
        """去 tilt/活塞、按目标斜率 RMS 缩放、相位 RMS 安全限幅，并输出严格同源斜率标签。"""
        phi, _, _ = self._remove_tilt_pts(raw_phi_pts)
        if target_vrms is not None:
            sx0, sy0 = self._slopes_pts(phi)
            vrms0 = np.sqrt((sx0 * sx0 + sy0 * sy0).mean(axis=1))
            phi = phi * (target_vrms / np.maximum(vrms0, 1e-9))[:, None]
            if self.cfg.max_sub_slope > 0:
                sx1, sy1 = self._slopes_pts(phi)
                msl = np.sqrt((sx1 * sx1 + sy1 * sy1).max(axis=1))
                scap = np.minimum(1.0, self.cfg.max_sub_slope / np.maximum(msl, 1e-12))
                phi = phi * scap[:, None]
            if self.cfg.max_phase_rms_waves > 0:
                prms = np.sqrt((phi[:, self.pupil_cp] ** 2).mean(axis=1)) / (2.0 * math.pi)
                cap = np.minimum(1.0, self.cfg.max_phase_rms_waves / np.maximum(prms, 1e-12))
                phi = phi * cap[:, None]

        # 标签直接取最终 float32 相位（与送入 FFT 的相位逐位一致）的精确梯度孔径平均
        phi32 = phi.astype(np.float32)
        sx = phi32.astype(np.float64) @ self.Gx.T
        sy = phi32.astype(np.float64) @ self.Gy.T
        labels = np.stack([sx, sy], axis=-1).reshape(len(phi32), -1).astype(np.float32)
        slope_rms = np.sqrt((sx * sx + sy * sy).mean(axis=1)).astype(np.float32)
        phase_rms = (np.sqrt((phi32[:, self.pupil_cp].astype(np.float64) ** 2).mean(axis=1))
                     / (2.0 * math.pi)).astype(np.float32)

        coefs = labels.astype(np.float64) @ self.G_eval_pinv.T
        proj = coefs @ self.G_eval.T
        denom = np.linalg.norm(labels, axis=1) + 1e-12
        fit_resid = np.linalg.norm(labels - proj, axis=1) / denom
        stats = dict(slope_rms=slope_rms, phase_rms_waves=phase_rms,
                     zernike_fit_resid=fit_resid.astype(np.float32))
        return phi32, labels, coefs.astype(np.float32), stats

    def slopes_from_phase(self, phi_full):
        """公开独立复核接口：由完整 [H,W] 或 [B,H,W] 相位（rad）计算子孔径斜率标签。"""
        p = np.asarray(phi_full, dtype=np.float64)
        single = p.ndim == 2
        if single:
            p = p[None]
        gy = np.gradient(p, self.px, axis=-2)
        gx = np.gradient(p, self.px, axis=-1)
        b = len(p)
        sx = self.S_csr.dot(gx.reshape(b, -1).T).T
        sy = self.S_csr.dot(gy.reshape(b, -1).T).T
        s = np.stack([sx, sy], axis=-1).reshape(b, -1).astype(np.float32)
        return s[0] if single else s

    def phase_to_full(self, phi_pts):
        """把紧凑点集相位展开为完整 `[B, H, W]` float32 相位（光瞳外补 0，衍射只依赖光瞳内值）。"""
        out = np.zeros((len(phi_pts), self.cfg.image_size, self.cfg.image_size), dtype=np.float32)
        out[:, self.compute_mask] = np.asarray(phi_pts, dtype=np.float32)
        return out

    # ---------------- 纯数学形态原语（us 从本切片第 0 列起局部编号；输出原始相位 rad） ----------------
    def _raw_spectral(self, us, um, rngs=None):
        """连续随机方向平面波叠加：方向 θ 在 [0,2π) 连续均匀，频率、初相 LHS 分层，振幅谱指数跨蓝/红谱。"""
        cfg = self.cfg
        m = len(us)
        alpha = _lerp(*cfg.spectral_alpha_range, us[:, 0])
        f_lo = _lerp(*cfg.spectral_fmin_range, us[:, 1])
        f_hi = np.maximum(_lerp(*cfg.spectral_fmax_range, us[:, 2]), f_lo + 0.4)
        n_w = _randint_lhs(us[:, 3], *cfg.spectral_waves_range)
        beta = _lerp(3.0, 8.0, us[:, 4])
        gamma_f = _lerp(0.5, 3.0, us[:, 5])

        out = np.zeros((m, self.cp_count), dtype=np.float64)
        max_w = min(_MAX_WAVES, int(round(cfg.spectral_waves_range[1])))
        for w in range(max_w):
            rows = np.flatnonzero(n_w > w)
            if len(rows) == 0:
                break
            u_f = um[rows, 3 * w].astype(np.float64)
            u_th = um[rows, 3 * w + 1].astype(np.float64)
            u_ph = um[rows, 3 * w + 2].astype(np.float64)
            fr = f_lo[rows] + (f_hi[rows] - f_lo[rows]) * (u_f ** gamma_f[rows])
            th = 2.0 * np.pi * u_th
            kx, ky = fr * np.cos(th), fr * np.sin(th)
            r_lo = fr / f_lo[rows]
            r_hi = fr / f_hi[rows]
            bandpass = np.exp(-(r_hi ** beta[rows])) * (-np.expm1(-(r_lo ** beta[rows])))
            amp = (fr ** (-alpha[rows])) * bandpass
            arg = (2.0 * np.pi * (kx[:, None] * self.xp[None, :] + ky[:, None] * self.yp[None, :])
                   + (2.0 * np.pi * u_ph)[:, None])
            out[rows] += amp[:, None] * np.cos(arg)
        return out

    def _raw_isotropic_field(self, us, rngs):
        """径向对称核 (1+(2πf·ell)^2)^{-p} 滤波的各向同性随机场：从近像素粗糙场到全光瞳平滑起伏。"""
        h = int(self.cfg.image_size)
        m = len(us)
        lo, hi = self.cfg.field_corr_range
        ell = (lo * (hi / lo) ** us[:, 0].astype(np.float64)).reshape(m, 1, 1)
        p = _lerp(1.0, 2.5, us[:, 1]).reshape(m, 1, 1)
        z = np.stack([r.standard_normal((h, h), dtype=np.float32) for r in rngs], axis=0)
        k2 = (2.0 * np.pi * self._fft_f[None] * ell) ** 2
        filt = ((1.0 + k2) ** (-p)).astype(np.float32)
        fld = sfft.irfft2(sfft.rfft2(z, axes=(-2, -1), workers=1) * filt,
                          s=(h, h), axes=(-2, -1), workers=1)
        return np.asarray(fld, dtype=np.float64)[:, self.compute_mask]

    def _raw_localized_bumps(self, us, um, rngs):
        """局部椭圆凸起/凹陷叠加（中心面积均匀、宽度跨尺度、随机朝向与轴比、高斯/紧支撑混合）。"""
        cfg = self.cfg
        m = len(us)
        n_b = _randint_lhs(us[:, 0], *cfg.bump_count_range)
        w_lo, w_hi = cfg.bump_width_range
        w_scale = w_lo * (w_hi / w_lo) ** us[:, 1].astype(np.float64)
        spread = _lerp(0.2, 1.8, us[:, 2])
        bg_ratio = np.where(us[:, 3] < 0.5, 0.0, _lerp(0.0, 0.5, us[:, 4]))

        max_b = min(_MAX_BUMPS, int(round(cfg.bump_count_range[1])))
        out = np.zeros((m, self.cp_count), dtype=np.float64)
        for j in range(max_b):
            cc = um[:, j * 8:(j + 1) * 8].astype(np.float64)
            r0 = 0.98 * np.sqrt(cc[:, 0])
            a0 = 2.0 * np.pi * cc[:, 1]
            bx, by = r0 * np.cos(a0), r0 * np.sin(a0)
            wx = np.clip(w_scale * np.exp(spread * (cc[:, 2] - 0.5)), self.px, 1.2)
            wy = np.clip(w_scale * np.exp(spread * (cc[:, 3] - 0.5)), self.px, 1.2)
            ang = 2.0 * np.pi * cc[:, 4]
            ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
            dx = self.xp[None, :] - bx[:, None]
            dy = self.yp[None, :] - by[:, None]
            xr = ca * dx + sa * dy
            yr = -sa * dx + ca * dy
            r2 = (xr / wx[:, None]) ** 2 + (yr / wy[:, None]) ** 2
            pmix = cc[:, 7:8]
            prof = pmix * np.maximum(0.0, 1.0 - r2) ** 2 + (1.0 - pmix) * np.exp(-0.5 * r2)
            mag = _lerp(0.2, 1.5, cc[:, 5] ** 2) * np.where(cc[:, 6] < 0.5, -1.0, 1.0) * (j < n_b)
            out += mag[:, None] * prof

        if np.any(bg_ratio > 0):
            out_u, _ = self._unit_slope_phase(out)
            bg_raw = self._raw_isotropic_field(us[:, 5:7], rngs)
            bg_u, _ = self._unit_slope_phase(bg_raw)
            return out_u + bg_ratio[:, None] * bg_u
        return out

    def _raw_piecewise(self, us, um, rngs):
        """随机分块相位：随机种子位置 Voronoi 图经 softmax(-d/tau) 连续插值（从锐利台阶到平滑相位）。"""
        cfg = self.cfg
        m = len(us)
        max_k = min(_MAX_SEEDS, int(round(cfg.piecewise_seed_range[1])))
        u3 = um[:, :3 * max_k].reshape(m, max_k, 3).astype(np.float64)
        k_cnt = _randint_lhs(us[:, 0], *cfg.piecewise_seed_range)
        tlo, thi = cfg.piecewise_tau_range
        tau = tlo * (thi / tlo) ** us[:, 1].astype(np.float64)
        hmode = us[:, 2]
        bg_ratio = np.where(us[:, 3] < 0.5, 0.0, _lerp(0.0, 0.35, us[:, 4]))

        rr = np.sqrt(u3[:, :, 0])
        aa = 2.0 * np.pi * u3[:, :, 1]
        sx, sy = rr * np.cos(aa), rr * np.sin(aa)                 # [m, K] 圆盘内面积均匀种子
        d = np.sqrt((self.xp[None, None, :] - sx[:, :, None]) ** 2
                    + (self.yp[None, None, :] - sy[:, :, None]) ** 2 + 1e-12)
        logits = -d / tau[:, None, None]
        inactive = np.arange(max_k)[None, :] >= k_cnt[:, None]
        logits[inactive] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)

        h_n = np.stack([np.clip(r.standard_normal(max_k), -2.5, 2.5) for r in rngs], axis=0)
        h_u = 2.0 * u3[:, :, 2] - 1.0
        h_b = np.where(u3[:, :, 2] < 0.5, -1.0, 1.0)
        hm = hmode[:, None]
        heights = np.where(hm < 0.35, h_n, np.where(hm < 0.7, h_u, h_b))
        out = (w * heights[:, :, None]).sum(axis=1)

        if np.any(bg_ratio > 0):
            out_u, _ = self._unit_slope_phase(out)
            bg_raw = self._raw_isotropic_field(us[:, 5:7], rngs)
            bg_u, _ = self._unit_slope_phase(bg_raw)
            return out_u + bg_ratio[:, None] * bg_u
        return out

    def _family_phi_pts(self, f_idx, us, um, rngs):
        """由形态层索引生成原始自由相位（us 为 `u_s[:, 1:]` 局部列切片）。"""
        name = PHASE_SOURCE_NAMES[int(f_idx)] if not isinstance(f_idx, str) else f_idx
        if name == "spectral":
            return self._raw_spectral(us, um[:, self.sl_m_wave], rngs)
        if name == "isotropic_field":
            return self._raw_isotropic_field(us, rngs)
        if name == "localized_bumps":
            return self._raw_localized_bumps(us, um[:, self.sl_m_bump], rngs)
        if name == "piecewise":
            return self._raw_piecewise(us, um[:, self.sl_m_seed], rngs)
        if name == "free_mix":
            # 子切片严格不重叠：0:12 spectral、12:24 field、24:36 bumps、36:48 piecewise、48:53 权重参数
            p_spec, _ = self._unit_slope_phase(
                self._raw_spectral(us[:, 0:12], um[:, self.sl_m_wave], rngs))
            p_fld, _ = self._unit_slope_phase(self._raw_isotropic_field(us[:, 12:24], rngs))
            p_bmp, _ = self._unit_slope_phase(
                self._raw_localized_bumps(us[:, 24:36], um[:, self.sl_m_bump], rngs))
            p_pcw, _ = self._unit_slope_phase(
                self._raw_piecewise(us[:, 36:48], um[:, self.sl_m_seed], rngs))
            comps = np.stack([p_spec, p_fld, p_bmp, p_pcw], axis=1)      # [m, 4, P]
            q = _lerp(0.5, 4.0, us[:, 52])                                # 单纯形稀疏/均匀程度指数
            wr = np.power(np.clip(us[:, 48:52].astype(np.float64), 0.0, 1.0), q[:, None])
            w = wr / np.maximum(wr.sum(axis=1, keepdims=True), 1e-12)
            return (w[:, :, None] * comps).sum(axis=1)
        raise ValueError(f"未知自由相位层 '{name}'")

    # ---------------- 成像 ----------------
    def _psf_batch(self, phi_rad):
        """单精度复场 FFT 衍射（scipy.fft 保留 complex64），像素积分后峰值归一化到 1。"""
        p = np.asarray(phi_rad, dtype=np.float32)
        field = np.empty(p.shape, dtype=np.complex64)
        field.real = np.cos(p)
        field.imag = np.sin(p)
        field *= self.pupil[None]
        h, w = field.shape[-2:]
        pad = int(self.cfg.pad)
        field = sfft.ifftshift(field, axes=(-2, -1))
        f = sfft.fftshift(sfft.fft2(field, s=(h * pad, w * pad), axes=(-2, -1), workers=1),
                          axes=(-2, -1))
        inten = np.empty(f.shape[:2] + (w * pad,), dtype=np.float32)
        tmp = np.empty_like(inten)
        np.multiply(f.real, f.real, out=inten)
        np.multiply(f.imag, f.imag, out=tmp)
        inten += tmp
        del tmp, f, field
        if pad > 1:
            m = len(p)
            inten = inten.reshape(m, h, pad, w * pad).mean(axis=2).reshape(m, h, w, pad).mean(axis=3)
        inten /= (inten.max(axis=(1, 2), keepdims=True) + 1e-12)
        return inten

    def render_images(self, phi_rad, rng=None, chunk=32, row_rngs=None):
        """由净残余相位 `[N, H, W]`（rad，已去 tilt）渲染带域随机化的 PSF 对 `[N, 2, H, W]` float32。

        在焦 / 离焦各自独立做模糊、曝光、杂光、机械漂移、噪声、质心归中与归中残差偏移，
        与实测读图后处理顺序一致；离焦相位只加在第二通道，不改变波前斜率标签。
        每帧使用独立的子随机流（`row_rngs` 或由 `rng` 依次派生），因此成像结果与分批大小无关。
        """
        cfg = self.cfg
        phi = np.asarray(phi_rad, dtype=np.float32)
        if phi.ndim == 2:
            phi = phi[None]
        n = len(phi)
        if row_rngs is None:
            base_rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            row_rngs = [np.random.default_rng(s) for s in base_rng.integers(0, 2 ** 32, size=(n, 4))]
        images = np.empty((n, 2, cfg.image_size, cfg.image_size), dtype=np.float32)
        j_def = cfg.defocus_jitter

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            b = e - s
            rr = row_rngs[s:e]
            def_b = np.array([r.uniform(cfg.defocus * (1.0 - j_def), cfg.defocus * (1.0 + j_def))
                              for r in rr], dtype=np.float32)[:, None, None]
            dph = def_b * self._defocus_shape[None]
            both_phi = np.concatenate([phi[s:e], phi[s:e] + dph], axis=0)
            both_i = self._psf_batch(both_phi)

            if cfg.blur_sigma_max > 0:
                sig_both = np.array([r.uniform(0.0, cfg.blur_sigma_max) for r in rr]
                                   + [r.uniform(0.0, cfg.blur_sigma_max) for r in rr], dtype=np.float64)
                both_i = _gaussian_blur_batch_torch(both_i, sig_both)
                both_i /= (both_i.max(axis=(1, 2), keepdims=True) + 1e-12)

            i1, i2 = both_i[:b].copy(), both_i[b:].copy()
            exp1 = np.array([r.uniform(cfg.exposure_min, cfg.exposure_max) for r in rr],
                            dtype=np.float32)[:, None, None]
            exp2 = np.array([r.uniform(cfg.exposure_min, cfg.exposure_max) for r in rr],
                            dtype=np.float32)[:, None, None]
            if cfg.bg_max > 0:
                bg1 = np.array([r.uniform(0.0, cfg.bg_max) for r in rr], dtype=np.float32)[:, None, None]
                bg2 = np.array([r.uniform(0.0, cfg.bg_max) for r in rr], dtype=np.float32)[:, None, None]
                ga1 = np.array([r.uniform(-0.3, 0.3) for r in rr], dtype=np.float32)[:, None, None]
                ga2 = np.array([r.uniform(-0.3, 0.3) for r in rr], dtype=np.float32)[:, None, None]
                i1 = i1 * exp1 + bg1 * (1.0 + ga1 * self._bg_x)
                i2 = i2 * exp2 + bg2 * (1.0 - ga2 * self._bg_x)
            else:
                i1, i2 = i1 * exp1, i2 * exp2

            pairs = np.empty((b, 2, cfg.image_size, cfg.image_size), dtype=np.float32)
            nj = cfg.noise_jitter
            for j in range(b):
                rj = rr[j]
                im1, im2 = i1[j], i2[j]
                if cfg.shift and cfg.max_shift_px > 0:
                    r1 = _r_energy_from_map(self._rr_int, im1, 0.99)
                    r2 = _r_energy_from_map(self._rr_int, im2, 0.99)
                    lim1 = max(0, min(int(cfg.max_shift_px), cfg.image_size // 2 - r1 - 3))
                    lim2 = max(0, min(int(cfg.max_shift_px), cfg.image_size // 2 - r2 - 3))
                    dy1, dx1 = rj.integers(-lim1, lim1 + 1, 2) if lim1 > 0 else (0, 0)
                    dy2, dx2 = rj.integers(-lim2, lim2 + 1, 2) if lim2 > 0 else (0, 0)
                    im1, im2 = _shift_zero(im1, int(dy1), int(dx1)), _shift_zero(im2, int(dy2), int(dx2))
                if cfg.noise_std > 0:
                    ns1 = cfg.noise_std * rj.uniform(1.0 - nj, 1.0 + nj)
                    ns2 = cfg.noise_std * rj.uniform(1.0 - nj, 1.0 + nj)
                    im1 = im1 + rj.normal(0.0, ns1, im1.shape).astype(np.float32)
                    im2 = im2 + rj.normal(0.0, ns2, im2.shape).astype(np.float32)
                if cfg.shot_noise > 0:
                    sn1 = cfg.shot_noise * np.sqrt(np.clip(im1, 0.0, None))
                    sn2 = cfg.shot_noise * np.sqrt(np.clip(im2, 0.0, None))
                    im1 = im1 + sn1 * rj.normal(size=im1.shape).astype(np.float32)
                    im2 = im2 + sn2 * rj.normal(size=im2.shape).astype(np.float32)
                pairs[j, 0] = np.clip(im1, 0.0, None)
                pairs[j, 1] = np.clip(im2, 0.0, None)

            if cfg.center:
                pairs = _center_psf_batch(pairs.reshape(2 * b, cfg.image_size, cfg.image_size),
                                          cfg.center_thr).reshape(pairs.shape)
            if cfg.center_residual_px > 0:
                flat = pairs.reshape(2 * b, cfg.image_size, cfg.image_size)
                cr = cfg.center_residual_px
                # pairs 布局为 (b, 2, H, W)，reshape 后按样本×通道交错，因此残差偏移也用 (b, 2) 对齐
                dys = np.array([[r.uniform(-cr, cr) for _ in range(2)] for r in rr]).reshape(-1)
                dxs = np.array([[r.uniform(-cr, cr) for _ in range(2)] for r in rr]).reshape(-1)
                pairs = _bilinear_shift_batch(flat, dys, dxs).reshape(pairs.shape)
            images[s:e] = pairs
        return images

    # ---------------- 批量与单帧生成 ----------------
    def _generate_chunk(self, f_idx, u_s, u_m):
        """纯函数式生成一批样本：相位、标签、图像都只由 `(f_idx, u_s, u_m)` 决定，与批大小/顺序无关。"""
        f_idx = int(f_idx)
        target_vrms = self._target_slope_rms(u_s)
        rngs = self._row_rngs(u_s, u_m, tag=int(f_idx))
        raw_phi = self._family_phi_pts(f_idx, u_s[:, 1:], u_m, rngs)
        phi_pts, labels, coefs, stats = self._finalize_phi_pts(raw_phi, target_vrms)
        phi_full = self.phase_to_full(phi_pts)
        img_rngs = self._row_rngs(u_s, u_m, tag=1000 + f_idx)
        images = self.render_images(phi_full, row_rngs=img_rngs)
        return images, labels, coefs, stats

    def generate(self, n, seed=0, source_weights=None, chunk_size=32):
        """批量生成（层内连续成批计算，结果写回全局随机位置），返回张量与每样本统计信息。"""
        if self.cfg.phase_mode != "free":
            raise ValueError("GeneralPhaseSimulator 用于自由任意相位分布；纯湍流请用 "
                             "make_simulated_dataset(..., phase_mode='turbulence')")
        n = int(n)
        if n < 1:
            raise ValueError("生成样本数 n 必须 >=1")
        plan = self.make_plan(n, np.random.SeedSequence(int(seed)), source_weights=source_weights)
        h, ns = int(self.cfg.image_size), len(self.coords)
        images = np.empty((n, 2, h, h), dtype=np.float32)
        slopes = np.empty((n, 2 * ns), dtype=np.float32)
        coefs = np.empty((n, self.K_eval), dtype=np.float32)
        all_stats = {k: np.empty(n, dtype=np.float32)
                     for k in ("slope_rms", "phase_rms_waves", "zernike_fit_resid")}
        sources = np.empty(n, dtype="U16")

        cs = max(1, int(chunk_size))
        for f_idx, sname in enumerate(PHASE_SOURCE_NAMES):
            idx_all = np.flatnonzero(plan.source_ids == f_idx)
            for st in range(0, len(idx_all), cs):
                idx = idx_all[st:st + cs]
                im, sl, cf, st_dict = self._generate_chunk(
                    f_idx, plan.u_s[idx], plan.u_m[idx])
                images[idx] = im
                slopes[idx] = sl
                coefs[idx] = cf
                sources[idx] = sname
                for k, v in st_dict.items():
                    all_stats[k][idx] = v

        w_eff = self.effective_source_weights(source_weights)
        info = dict(sources=sources, source_weights=w_eff,
                    source_counts={s: int((sources == s).sum()) for s in PHASE_SOURCE_NAMES},
                    **all_stats)
        return (torch.from_numpy(images), torch.from_numpy(slopes), torch.from_numpy(coefs), info)

    def sample_one(self, source, u_s, u_m):
        """由外部计划给定的单行参数生成单帧（供在线数据集无状态、多进程安全调用；与批量结果一致）。"""
        f_idx = PHASE_SOURCE_NAMES.index(source) if isinstance(source, str) else int(source)
        us_row = np.asarray(u_s, dtype=np.float32).reshape(1, -1)
        um_row = np.asarray(u_m, dtype=np.float32).reshape(1, -1)
        im, sl, _, _ = self._generate_chunk(f_idx, us_row, um_row)
        return im[0], sl[0]

    def simulate_phases(self, source, n=16, seed=0):
        """便捷接口：生成指定形态层的 `(phi_full [N,H,W] rad, slopes [N,2N])`，便于物理一致性与自定义实验。"""
        if self.cfg.phase_mode != "free":
            raise ValueError("simulate_phases 仅用于自由相位模式（phase_mode='free'）")
        f_idx = PHASE_SOURCE_NAMES.index(source)
        plan = self.make_plan(int(n), np.random.SeedSequence(int(seed)),
                              source_weights={source: 1.0})
        sel = plan.source_ids == f_idx
        u_s, u_m = plan.u_s[sel], plan.u_m[sel]
        rngs = self._row_rngs(u_s, u_m, tag=f_idx)
        raw = self._family_phi_pts(f_idx, u_s[:, 1:], u_m, rngs)
        phi_pts, labels, _, _ = self._finalize_phi_pts(raw, self._target_slope_rms(u_s))
        return self.phase_to_full(phi_pts), labels


class OnlineHartmannSimDataset(Dataset):
    """按 epoch 重新分层的在线自由相位 PSF→斜率仿真数据集（按需计算、不占全量图像内存）。

    - 每个 epoch 调用 `set_epoch(ep)` 后，重新生成精确层配额的源标签与各形态层独立的 LHS 参数表；
    - `__getitem__(idx)` 的斜率标签严格只依赖 `(seed, epoch, idx)` 对应的计划参数，与访问顺序、
      worker 划分、批量大小无关；同一 epoch 内不会重复同一参数点；
    - 与 `num_workers > 0` 配合时保持 DataLoader `persistent_workers=False`（本仓库 hartmann
      DataLoader 默认即如此），训练循环每轮调用 `set_epoch(ep)` 即可让 worker 看到新计划。
    """

    def __init__(self, n, cfg=None, seed=0, source_weights=None):
        self.n = int(n)
        self.seed = int(seed)
        if self.n < 1 or self.seed < 0:
            raise ValueError("n 必须 >=1 且 seed 必须非负")
        self.cfg = cfg if isinstance(cfg, HartmannSimConfig) else HartmannSimConfig(**(cfg or {}))
        if self.cfg.phase_mode != "free":
            raise ValueError("OnlineHartmannSimDataset 仅用于自由相位模式（phase_mode='free'）")
        self._source_weights_override = source_weights
        self.epoch = 0
        self._sim = GeneralPhaseSimulator(self.cfg, seed=self.seed)
        self.set_epoch(0)

    def _get_sim(self):
        if self._sim is None:
            self._sim = GeneralPhaseSimulator(self.cfg, seed=self.seed)
        return self._sim

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_sim"] = None     # spawn 进程不序列化大矩阵，worker 内首次访问时再惰性构建一次
        return d

    def __len__(self):
        return self.n

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        ss = np.random.SeedSequence([self.seed, self.epoch, 0xA0])
        plan = self._get_sim().make_plan(self.n, ss, source_weights=self._source_weights_override)
        self._plan = plan
        self.sources = np.asarray(PHASE_SOURCE_NAMES, dtype="U16")[plan.source_ids]

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0:
            idx += self.n
        if not (0 <= idx < self.n):
            raise IndexError(f"索引 {idx} 超出数据集长度 {self.n}")
        sim = self._get_sim()
        p = self._plan
        im, sl = sim.sample_one(int(p.source_ids[idx]), p.u_s[idx], p.u_m[idx])
        return torch.from_numpy(im), torch.from_numpy(sl)

    def __getitems__(self, indices):
        """PyTorch DataLoader 批量取数钩子：按形态层分组做批量矩阵乘法与批量 FFT（兼容 shuffle=True）。"""
        sim = self._get_sim()
        p = self._plan
        h = int(self.cfg.image_size)
        ns = len(sim.coords)
        b_chunk = 32
        results = []
        for st in range(0, len(indices), b_chunk):
            inds = [int(i) for i in indices[st:st + b_chunk]]
            if not inds:
                continue
            src = np.asarray([int(p.source_ids[i]) for i in inds], dtype=np.int64)
            imgs = np.empty((len(inds), 2, h, h), dtype=np.float32)
            slopes = np.empty((len(inds), 2 * ns), dtype=np.float32)
            u_s_rows = p.u_s[inds]
            u_m_rows = p.u_m[inds]
            for f_idx in np.unique(src):
                pos = np.flatnonzero(src == f_idx)
                im_g, sl_g, _, _ = sim._generate_chunk(
                    int(f_idx), u_s_rows[pos], u_m_rows[pos])
                imgs[pos] = im_g
                slopes[pos] = sl_g
            results.extend((torch.from_numpy(imgs[j]), torch.from_numpy(slopes[j]))
                           for j in range(len(inds)))
        return results


def build_hartmann_sim_config(base=None, overrides=None):
    """合并基础参数字典与覆盖字典并构造经过校验的 `HartmannSimConfig`（覆盖字典优先）。"""
    kw = dict(base or {})
    if isinstance(overrides, HartmannSimConfig):
        kw.update(asdict(overrides))
    else:
        kw.update(dict(overrides or {}))
    return HartmannSimConfig(**kw)


def make_simulated_dataset(n, image_size=256, seed=0, extent=4.8, d_over_r0=3.0,
                           defocus=4.0, noise_std=0.002, wavefront_rms_waves=0.4,
                           shift=True, center=True, center_thr=0.05, num_subap=148,
                           phase_mode="free", sim_config=None, source_weights=None,
                           chunk_size=32):
    """生成 PSF 在焦/离焦图像对与 `num_subap` 子孔径斜率仿真数据集。

    默认 `phase_mode="free"`：把相位视为光瞳上的任意二维函数，在 5 个纯数学形态层上做
    精确配额 + 层内 LHS 分层 + 斜率幅值对数均匀采样，不假设大气湍流或变形镜模型，
    标签与送入衍射的净相位严格同源。传 `phase_mode="turbulence"`（或 `sim_config` 中指定）
    时始终逐位调用旧版 `_make_turbulence_simulated_dataset`。`sim_config` 可以是
    `HartmannSimConfig`、dict（`--sim_set` 解析结果）或其字段字典，优先级高于同名函数形参默认值。

    Returns:
        images: torch float32 `[N, 2, H, W]`（在焦 + 离焦，默认已加噪与质心归中，与实测预处理一致）
        slopes: torch float32 `[N, 2*num_subap]`（`[x0, y0, ...]`，rad / 单位光瞳半径）
        coefs:  torch float32 `[N, 36]`（真值斜率最小二乘投影到 n_max=7 Zernike 基的系数，供波前评估；
                非 Zernike 相位分量真实保留在 `slopes` 标签里，不强行用 Zernike 近似标签）
        meta:   dict（自由相位含 `sources` 逐样本形态层、`slope_rms`、`phase_rms_waves`、
                `zernike_fit_resid`、`source_counts`、`source_weights`、`sim_config` 等）
    """
    legacy_direct = dict(
        image_size=image_size, extent=extent, d_over_r0=d_over_r0, defocus=defocus,
        noise_std=noise_std, wavefront_rms_waves=wavefront_rms_waves, shift=shift,
        center=center, center_thr=center_thr, num_subap=num_subap,
    )

    if isinstance(sim_config, HartmannSimConfig):
        eff_phase_mode = sim_config.phase_mode
    elif sim_config is not None:
        eff_phase_mode = sim_config.get("phase_mode", phase_mode)
    else:
        eff_phase_mode = phase_mode

    if eff_phase_mode == "turbulence":
        cfg_t = build_hartmann_sim_config(
            base=dict(legacy_direct, phase_mode="turbulence"), overrides=sim_config)
        leg_kw = {k: getattr(cfg_t, k) for k in legacy_direct}
        X, Y, C, meta = _make_turbulence_simulated_dataset(n, seed=seed, **leg_kw)
        s2 = Y.reshape(n, -1, 2).numpy().astype(np.float64)
        meta.update(phase_mode="turbulence", n_max=7, source_names=["turbulence"],
                    sources=np.array(["turbulence"] * int(n), dtype="U16"),
                    source_weights={"turbulence": 1.0},
                    source_counts={"turbulence": int(n)},
                    slope_rms=np.sqrt((s2 ** 2).sum(-1).mean(1)).astype(np.float32),
                    sim_config=asdict(cfg_t))
        return X, Y, C, meta

    if isinstance(sim_config, HartmannSimConfig):
        cfg = sim_config
    else:
        cfg = build_hartmann_sim_config(base=dict(legacy_direct, phase_mode=phase_mode),
                                        overrides=sim_config)
    if cfg.phase_mode != "free":
        raise ValueError(f"非预期 phase_mode '{cfg.phase_mode}'")

    sim = GeneralPhaseSimulator(cfg, seed=seed)
    X, Y, C, info = sim.generate(n, seed=seed, source_weights=source_weights, chunk_size=chunk_size)
    meta = dict(coords=sim.coords, sub_radius=sim.sub_radius, extent=cfg.extent,
                image_size=cfg.image_size, shift_limit=int(cfg.max_shift_px),
                noise_std=cfg.noise_std, shift=cfg.shift, center=cfg.center,
                center_thr=cfg.center_thr, num_subap=cfg.num_subap, mode_names=sim.eval_names,
                simulated=True, phase_mode=cfg.phase_mode, n_max=7,
                source_names=list(PHASE_SOURCE_NAMES), sources=info["sources"],
                source_weights=info["source_weights"], source_counts=info["source_counts"],
                slope_rms=info["slope_rms"], phase_rms_waves=info["phase_rms_waves"],
                zernike_fit_resid=info["zernike_fit_resid"], sim_config=asdict(cfg))
    return X, Y, C, meta
