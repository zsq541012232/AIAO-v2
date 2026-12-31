# -*- coding: utf-8 -*-
"""广义波前（大气湍流 / 变形镜 / 自由相位）/ PSF 对 / 哈特曼斜率标签仿真。

用途：在没有实测数据时生成训练数据，或做算法验证。
输出与实测数据格式完全一致，因此 train_pretrain.py 的 --data sim 与 --data real 走同一套代码。

    make_simulated_dataset(n) → images [N,2,256,256], slopes [N,2N_sub], coefs [N,36], meta
    默认 phase_mode="universal"：6 族相位源（turbulence / dm_modal / dm_influence / ao_mix /
    freeform / localized）族间精确配额 + 族内拉丁超立方（LHS）分层 + 斜率幅值线性/对数分层；
    phase_mode="turbulence" 为旧版纯大气湍流路径（无 sim_config 时逐位复现历史版本）。

标签严格由最终净相位（去 tilt/活塞后）的像素梯度在子孔径内平均得到，不做有限阶 Zernike 截断；
coefs 仅为真值斜率在 n<=7 Zernike 梯度基上的最小二乘投影（供既有波前指标/绘图使用）。

网络输入为**原始强度图**（不做 sqrt / log1p 等压缩），与部署端一致。
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from scipy import fft as sfft
from scipy.sparse import csr_matrix
from scipy.special import ndtri
from scipy.stats import qmc
from torch.utils.data import Dataset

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
# 广义相位仿真（湍流 + 变形镜 + 自由相位）与分布均匀采样
# ===========================================================================
PHASE_SOURCE_NAMES = (
    "turbulence",      # 大气湍流（Kolmogorov Zernike / 带限 Fourier 混合）
    "dm_modal",        # 变形镜模态响应（可控阶数带宽、增益不均、串扰、死模态/极性误差、行程削顶）
    "dm_influence",    # 变形镜离散执行器影响函数（高斯耦合、局部面形、量化、非线性、打印残差）
    "ao_mix",          # 大气 + 非理想 DM 校正 + NCPA 净残余（欠校正/过校正/反号/独立叠加）
    "freeform",        # 非湍流平滑自由相位（高斯随机场、蓝谱/带通谱、稀疏高阶 Zernike、连续正弦波）
    "localized",       # 局部高斯凹凸/抛光缺陷/像差团簇，可叠加平滑背景
)

PLAN_U_S_DIM = 64   # 每个族独立的 LHS 标量列数；第 0 列固定留给目标斜率 RMS 幅值


@dataclass
class HartmannSimConfig:
    """PSF 在焦/离焦对 → 子孔径斜率任务的通用相位仿真配置。

    相位与斜率物理约定（与实测、`ZernikeSlopeBasis`、`center_psf` 完全对齐）：
      - 相位 `phi` 单位 rad，定义在光瞳半径 = 1 的归一化坐标 `(X, Y)` 上；
      - 斜率标签是最终净相位在子孔径圆域内的平均相位梯度 `rad / 单位光瞳半径`，
        顺序 `[x0, y0, x1, y1, ...]`，直接由像素相位中心差分后做孔径平均，非 Zernike 近似；
      - 默认 `exclude_tilt=True`：先从相位中扣除最佳拟合线性倾斜平面（`mx*X + my*Y`），
        再算 PSF 与斜率。因此所有子孔径平均斜率的均值精确为 0，与质心归中/机械漂移下
        公共 tilt 不可观测的物理事实一致；
      - `slope_rms_range` 使用子孔径**矢量斜率 RMS** `sqrt(mean(sx^2 + sy^2))`（rad/单位长度）。
        作为参照，旧版纯湍流 `wavefront_rms_waves=0.4` 的该值中位数约 8.7。

    `phase_mode`：
      - `"universal"`（默认）：按 `source_weights` 混合 6 类相位源，族间最大余数精确配额、
        族内拉丁超立方（LHS）分层采样，目标斜率 RMS 线性均匀 + 对数均匀混合；
      - `"turbulence"`：仅大气湍流；`make_simulated_dataset` 在不附加 `sim_config` 时直接走
        旧版纯湍流函数（逐位兼容旧结果），在线训练时由本配置生成同分布湍流。

    `source_weights`：配置字段按相对权重覆盖默认等权 1（例如 `{"dm_influence": 3.0}` 表示
    DM 影响函数权重为其余的 3 倍）；显式传给 `make_simulated_dataset(..., source_weights=...)`
    或 `generate(..., source_weights=...)` 的字典视为完整配比（未列出的族权重为 0）。
    """

    # 几何与衍射
    image_size: int = 256
    extent: float = 4.8
    num_subap: int = 148
    d_over_r0: float = 3.0              # 兼容旧接口记录；系数法湍流强度由 wavefront_rms_waves / slope_rms 决定
    pad: int = 2                        # PSF FFT 零填充倍数（2 = 与旧版一致的像素积分抗混叠）
    modal_n_max: int = 12               # 相位合成用 Zernike 最高径向阶（评估系数仍固定投影到 n_max=7）

    # 分布与幅值
    phase_mode: str = "universal"
    source_weights: dict = field(default_factory=dict)
    slope_rms_range: tuple = (0.4, 16.0)
    log_amp_fraction: float = 0.35      # 对数均匀幅值样本比例（覆盖近零残余到最大斜率），其余线性均匀
    log_slope_rms_min: float = 0.15     # 对数均匀幅值下限（rad/单位长度）
    max_phase_rms_waves: float = 2.5    # 光瞳相位 RMS 安全上限（λ），防止极端高频纯散斑不可观测；<=0 关闭
    exclude_tilt: bool = True
    online_train: bool | None = None    # 训练集按需在线生成（每 epoch 新 LHS 计划）；None 时 universal=True

    # 离焦与相机域随机化
    defocus: float = 4.0                # 离焦相位幅值（rad），形状 2*rho^2 - 1，与旧版一致
    defocus_jitter: float = 0.15        # 离焦幅值相对抖动 ±比例（0 关闭）
    noise_std: float = 0.002
    noise_jitter: float = 0.5           # 每通道读出噪声 std 相对抖动 [1-j, 1+j]
    wavefront_rms_waves: float = 0.4    # 纯湍流模式入射非 tilt 波前 RMS（λ），与旧版一致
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

    # 湍流与自由相位频谱
    kolmogorov_alpha_range: tuple = (1.5, 2.1)     # 振幅谱指数 `(k)^(-alpha)`，Kolmogorov 标准 11/6≈1.833
    freeform_corr_range: tuple = (0.07, 0.35)      # 高斯随机场相关长度（光瞳半径单位）
    fourier_fmin_range: tuple = (0.45, 2.2)        # 带通空间频率下限（cycles / 光瞳半径）
    fourier_fmax_range: tuple = (1.2, 3.5)         # 带通空间频率上限；均限制在子孔径可分辨频带内
    localized_width_range: tuple = (0.07, 0.28)    # 局部高斯凹凸 σ 范围（光瞳半径单位）

    # 变形镜非理想特性
    dm_n_min: int = 2                             # DM 可控最低径向阶（>=2 不含 tip/tilt）
    dm_order_range: tuple = (5, 9)                # 每帧 DM 最高可控径向阶范围（整数）
    dm_gain_range: tuple = (0.75, 1.25)            # 执行器/模态增益不均
    dm_crosstalk: float = 0.06                    # 模态间串扰强度
    dm_stroke_drive_range: tuple = (0.8, 2.0)     # 驱动幅值倍数（配合限幅产生不同程度的行程饱和）
    dm_stroke_lim_range: tuple = (0.5, 1.0)       # 归一化行程限幅阈值范围
    dm_actuators_range: tuple = (6, 14)           # 2.4 光瞳宽度内的执行器格数范围 -> 间距 2.4/m ≈ 0.17~0.40
    dm_sigma_ratio_range: tuple = (0.45, 0.85)    # 高斯影响函数 σ / 执行器间距（邻接耦合强度）
    dm_quant_prob: float = 0.30                   # 触发 DAC 量化非线性的概率
    dm_quant_levels_range: tuple = (16, 128)      # 量化电平数范围
    dm_polarity_prob: float = 0.15                # 单样本出现单个模态极性反接的概率
    dm_dead_prob: float = 0.15                    # 单样本出现部分模态不可控/死模态的概率
    ncpa_ratio_range: tuple = (0.0, 0.20)         # ao_mix 中 NCPA 相对斜率权重范围

    def __post_init__(self):
        if self.phase_mode not in ("universal", "turbulence"):
            raise ValueError(f"未知 phase_mode '{self.phase_mode}'，可选 universal / turbulence")
        if int(self.image_size) < 16 or float(self.extent) <= 1.05:
            raise ValueError("image_size 需 >=16 且 extent 需 >1.05（保证子孔径掩膜在相位网格内部）")
        if int(self.num_subap) < 1 or int(self.pad) < 1:
            raise ValueError("num_subap 与 pad 必须为正整数")
        if not (2 <= int(self.modal_n_max) <= 15):
            raise ValueError("modal_n_max 需在 [2, 15] 内")
        if not (self.defocus > 0):
            raise ValueError("defocus 必须 >0（在焦/离焦相位多样性是符号可辨识的前提）")
        if not (0.0 <= self.defocus_jitter < 0.9):
            raise ValueError("defocus_jitter 需在 [0, 0.9) 内")

        tuple_fields = (
            "slope_rms_range", "kolmogorov_alpha_range", "freeform_corr_range",
            "fourier_fmin_range", "fourier_fmax_range", "localized_width_range",
            "dm_order_range", "dm_gain_range", "dm_stroke_drive_range", "dm_stroke_lim_range",
            "dm_actuators_range", "dm_sigma_ratio_range", "dm_quant_levels_range",
            "ncpa_ratio_range",
        )
        for name in tuple_fields:
            v = tuple(getattr(self, name))
            if len(v) != 2 or float(v[0]) > float(v[1]):
                raise ValueError(f"{name} 需为 (lo, hi) 且 lo <= hi，收到 {v}")
            setattr(self, name, v)

        if self.slope_rms_range[0] <= 0 or self.log_slope_rms_min <= 0:
            raise ValueError("slope_rms_range 与 log_slope_rms_min 必须为正数")
        if not (0.0 <= self.log_amp_fraction <= 1.0):
            raise ValueError("log_amp_fraction 需在 [0, 1] 内")
        if not (2 <= int(self.dm_n_min) <= 15):
            raise ValueError("dm_n_min 需在 [2, 15] 内（默认不含 piston/tip/tilt）")
        if not (2 <= int(self.dm_order_range[1]) <= int(self.modal_n_max)):
            raise ValueError("dm_order_range 上限需在 [2, modal_n_max] 内")
        if not (2 <= int(self.dm_actuators_range[0]) <= int(self.dm_actuators_range[1]) <= 16):
            raise ValueError("dm_actuators_range 需满足 2 <= lo <= hi <= 16")
        if not (0.0 <= self.dm_quant_prob <= 1.0 and 0.0 <= self.dm_polarity_prob <= 1.0
                and 0.0 <= self.dm_dead_prob <= 1.0):
            raise ValueError("dm_quant_prob / dm_polarity_prob / dm_dead_prob 需在 [0,1] 内")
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
            raise ValueError(f"未知 source_weights 相位源 {sorted(unknown)}，可选 {list(PHASE_SOURCE_NAMES)}")
        # 非空 source_weights 视为完整配比（未列出族为 0）；空字典表示六族等权
        w = ({k: float(user_w.get(k, 0.0)) for k in PHASE_SOURCE_NAMES} if user_w
             else {k: 1.0 for k in PHASE_SOURCE_NAMES})
        if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
            raise ValueError("source_weights 必须非负且总和大于 0")
        self.source_weights = w
        if self.online_train is None:
            self.online_train = (self.phase_mode == "universal")
        self.online_train = bool(self.online_train)


def _lerp(lo, hi, u):
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    return lo_a + (hi_a - lo_a) * np.asarray(u, dtype=np.float64)


def _randint_lhs(u, lo, hi):
    lo_i, hi_i = int(round(lo)), int(round(hi))
    u_c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0 - 1e-12)
    return np.minimum(hi_i, lo_i + np.floor(u_c * (hi_i - lo_i + 1)).astype(np.int64))


def _unit_rand(u, eps=1e-6):
    return np.clip(np.asarray(u, dtype=np.float64), eps, 1.0 - eps)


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
    u_s: np.ndarray          # [N, PLAN_U_S_DIM] float32，各族内 LHS 分层标量
    u_m: np.ndarray          # [N, m_dim] float32，各族内 LHS 分层模态/位置系数
    log_amp: np.ndarray      # [N] bool，本帧幅值使用对数均匀还是线性均匀映射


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


def _rotate_zernike_coefs(c, names, delta):
    """将 `phi(theta)` 旋转为 `phi(theta + delta)` 的 Zernike 系数（精确解析旋转）。"""
    out = np.array(c, dtype=np.float64, copy=True)
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    idx_of = {nm: i for i, nm in enumerate(names)}
    n_max = max(n for n, _ in names)
    for n in range(1, n_max + 1):
        for m_abs in range(n % 2 or 2, n + 1, 2):   # m 与 n 同奇偶
            i_sin, i_cos = idx_of[(n, -m_abs)], idx_of[(n, m_abs)]
            cs, sn = np.cos(m_abs * delta), np.sin(m_abs * delta)
            cc, ss = c[:, i_cos], c[:, i_sin]
            out[:, i_cos] = cc * cs + ss * sn
            out[:, i_sin] = -cc * sn + ss * cs
    return out


class GeneralPhaseSimulator:
    """广义相位 + PSF 对 + 子孔径斜率仿真器（纯相位合成 → 精确斜率标签 → 衍射成像）。

    内部所有相位合成都只在光瞳及子孔径梯度模板覆盖的采样点集（通常约 2.5k 像素）上进行，
    子孔径平均梯度用预计算稠密矩阵 `Gx/Gy`（数学上严格等于 `np.gradient` 后孔径掩膜平均）
    计算；最终送入衍射 FFT 前再展开到完整 `[H, W]` 网格。因此非 Zernike 相位标签无任何模态截断误差。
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

        # Zernike 相位基（无量纲形状；相位 rad = 2π * c_waves @ modes）
        self.modes_pts, self.names = _zernike_modes(cfg.modal_n_max, self.rho_p, self.theta_p)
        self.modes_pts = self.modes_pts.astype(np.float64)
        self.Kp = self.modes_pts.shape[0]
        self.mode_n = np.array([nm[0] for nm in self.names], dtype=np.int64)
        self.modes_pupil = self.modes_pts[:, self.pupil_cp]
        self.modes_pupil_pinv = np.linalg.pinv(self.modes_pupil, rcond=1e-6)   # [Npup, Kp]

        # 下游波前指标固定使用 n_max=7 的评估基（K=36，与既有绘图/测试口径兼容）
        eval_modes_pts, eval_names = _zernike_modes(7, self.rho_p, self.theta_p)
        self.eval_names = eval_names
        self.K_eval = len(eval_names)
        G_eval = np.empty((2 * n_sub, self.K_eval), dtype=np.float64)
        G_eval[0::2] = (eval_modes_pts.astype(np.float64) @ self.Gx.T).T
        G_eval[1::2] = (eval_modes_pts.astype(np.float64) @ self.Gy.T).T
        self.G_eval = G_eval
        self.G_eval_pinv = np.linalg.pinv(G_eval)
        n7 = np.array([nm[0] for nm in eval_names], dtype=np.float64)
        w7 = (n7 + 1.0) ** (-11.0 / 6.0)
        w7[0] = 0.0
        w7 /= np.sqrt((w7 ** 2).sum())
        w7[n7 == 1.0] = 0.0
        self._w7_legacy = w7
        self._modes7_pts = eval_modes_pts.astype(np.float64)

        # 带限 Fourier 余弦/正弦基（频率步长 0.5 cycles/光瞳半径，上限不超过子孔径 Nyquist 的 95%）
        spacing = float(grid_spacing_from_coords(self.coords))
        self.f_max_basis = min(3.55, 0.95 / (2.0 * spacing))
        g = np.arange(-8, 9, dtype=np.float64) * 0.5
        pairs = sorted([(fx, fy) for fx in g for fy in g
                        if 0.45 <= math.hypot(fx, fy) <= self.f_max_basis],
                       key=lambda t: (round(math.hypot(t[0], t[1]), 8), t[1], t[0]))
        fm = []
        ff = []
        for fx, fy in pairs:
            arg = 2.0 * math.pi * (fx * self.xp + fy * self.yp)
            fm.append(np.cos(arg))
            fm.append(np.sin(arg))
            ff.extend([math.hypot(fx, fy), math.hypot(fx, fy)])
        self.fourier_modes = np.asarray(fm, dtype=np.float64)     # [2*n_pairs, P]
        self.fourier_freq = np.asarray(ff, dtype=np.float64)
        self.n_fourier = self.fourier_modes.shape[0]

        # 非重叠 `u_m` 列块（防止嵌套子生成器共享同一 LHS 列导致参数人为相关）
        s0 = 0
        b_t = self.Kp + self.n_fourier
        self.sl_m_turb = slice(s0, s0 + b_t); s0 += b_t
        self.sl_m_z = slice(s0, s0 + self.Kp); s0 += self.Kp
        self.sl_m_act = slice(s0, s0 + 256); s0 += 256
        self.sl_m_bump = slice(s0, s0 + 192); s0 += 192
        self.plan_u_m_dim = s0

        self._defocus_shape = (2.0 * self.rho ** 2 - 1.0).astype(np.float32)
        self._bg_x = (self.X / cfg.extent).astype(np.float32)[None]
        yy_i, xx_i = np.mgrid[:h, :h]
        self._rr_int = np.sqrt((yy_i - (h - 1) / 2.0) ** 2
                               + (xx_i - (h - 1) / 2.0) ** 2).astype(np.int32).ravel()

    # ---------------- 计划与分布配比 ----------------
    def effective_source_weights(self, source_weights=None):
        if self.cfg.phase_mode == "turbulence":
            return {k: (1.0 if k == "turbulence" else 0.0) for k in PHASE_SOURCE_NAMES}
        if source_weights is not None:
            unknown = set(source_weights) - set(PHASE_SOURCE_NAMES)
            if unknown:
                raise ValueError(f"未知相位源 {sorted(unknown)}，可选 {list(PHASE_SOURCE_NAMES)}")
            w = np.array([max(0.0, float(source_weights.get(k, 0.0))) for k in PHASE_SOURCE_NAMES])
        else:
            w = np.array([max(0.0, float(self.cfg.source_weights[k])) for k in PHASE_SOURCE_NAMES])
        if w.sum() <= 0:
            raise ValueError("source_weights 总和必须大于 0")
        w = w / w.sum()
        return {k: float(w[i]) for i, k in enumerate(PHASE_SOURCE_NAMES)}

    def make_plan(self, n, seed_seq=None, source_weights=None):
        """构建分层采样计划：族间最大余数精确配额，族内标量与系数分别独立 LHS 分层。"""
        n = int(n)
        ss = seed_seq if isinstance(seed_seq, np.random.SeedSequence) else np.random.SeedSequence(seed_seq)
        rng = np.random.default_rng(ss)
        weights = self.effective_source_weights(source_weights)
        counts = _largest_remainder_array(n, [weights[k] for k in PHASE_SOURCE_NAMES])
        source_ids = np.repeat(np.arange(len(PHASE_SOURCE_NAMES), dtype=np.int64), counts)
        source_ids = source_ids[rng.permutation(n)]

        u_s = np.empty((n, PLAN_U_S_DIM), dtype=np.float32)
        u_m = np.empty((n, self.plan_u_m_dim), dtype=np.float32)
        log_amp = np.zeros(n, dtype=bool)
        seeds = ss.spawn(3 * len(PHASE_SOURCE_NAMES))
        for f in range(len(PHASE_SOURCE_NAMES)):
            pos = np.flatnonzero(source_ids == f)
            cnt = len(pos)
            if cnt == 0:
                continue
            us_f = qmc.LatinHypercube(d=PLAN_U_S_DIM, scramble=True,
                                      seed=np.random.default_rng(seeds[3 * f])).random(cnt)
            um_f = qmc.LatinHypercube(d=self.plan_u_m_dim, scramble=True,
                                      seed=np.random.default_rng(seeds[3 * f + 1])).random(cnt)
            u_s[pos] = us_f.astype(np.float32)
            u_m[pos] = um_f.astype(np.float32)

            flags = np.zeros(cnt, dtype=bool)
            k_log = int(round(self.cfg.log_amp_fraction * cnt))
            flags[:k_log] = True
            log_amp[pos] = flags[rng.permutation(cnt)]
        return PhaseSamplePlan(source_ids=source_ids, u_s=u_s, u_m=u_m, log_amp=log_amp)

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

    def _target_slope_rms(self, u_s, log_amp):
        if self.cfg.phase_mode == "turbulence":
            return None
        lo, hi = self.cfg.slope_rms_range
        u = u_s[:, 0]
        lin = _lerp(lo, hi, u)
        llo = max(1e-3, float(self.cfg.log_slope_rms_min))
        logv = llo * (hi / llo) ** u
        return np.where(log_amp, logv, lin).astype(np.float64)

    def _finalize_phi_pts(self, raw_phi_pts, target_vrms):
        """去 tilt/活塞、按目标斜率 RMS 缩放、相位 RMS 安全限幅，并输出严格同源斜率标签。"""
        phi, _, _ = self._remove_tilt_pts(raw_phi_pts)
        if target_vrms is not None:
            sx0, sy0 = self._slopes_pts(phi)
            vrms0 = np.sqrt((sx0 * sx0 + sy0 * sy0).mean(axis=1))
            phi = phi * (target_vrms / np.maximum(vrms0, 1e-9))[:, None]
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

    # ---------------- 子生成器（u_s 列均从本切片第 0 列起局部编号，且绝不读 col 全局 0） ----------------
    def _turbulence_component(self, us, um, rng):
        """Kolmogorov Zernike 与带限 Fourier 各半（由 LHS 列精确对半分层）的湍流原始相位（rad）。"""
        m = len(us)
        out = np.zeros((m, self.cp_count), dtype=np.float64)
        sel_z = us[:, 0] < 0.5
        sel_f = ~sel_z
        a_lo, a_hi = self.cfg.kolmogorov_alpha_range

        if sel_z.any():
            usz = us[sel_z]
            alpha = _lerp(a_lo, a_hi, usz[:, 1])
            n_lo = min(5, int(self.cfg.modal_n_max))
            n_top = np.clip(_randint_lhs(usz[:, 2], n_lo, self.cfg.modal_n_max), 2, self.cfg.modal_n_max)
            band = (self.mode_n[None, :] >= 2) & (self.mode_n[None, :] <= n_top[:, None])
            c_w = ndtri(_unit_rand(um[sel_z, :self.Kp])) * (self.mode_n + 1)[None, :] ** (-alpha[:, None]) * band
            out[sel_z] = 2.0 * math.pi * (c_w @ self.modes_pts)

        if sel_f.any():
            usf = us[sel_f]
            alpha = _lerp(a_lo, a_hi, usf[:, 3])
            f_cut = _lerp(max(1.2, self.f_max_basis * 0.45), self.f_max_basis, usf[:, 4])
            f = np.maximum(self.fourier_freq, 0.1)
            env = (f[None, :] ** (-alpha[:, None])
                   * (1.0 - np.exp(-(self.fourier_freq[None, :] / 0.45) ** 4))
                   * np.exp(-(self.fourier_freq[None, :] / np.maximum(f_cut[:, None], 0.3)) ** 8))
            cf = ndtri(_unit_rand(um[sel_f, self.Kp:self.Kp + self.n_fourier])) * env
            out[sel_f] = cf @ self.fourier_modes
        return out

    def _apply_modal_dm_response(self, c_waves, n_top, rng):
        """对波前系数施加非理想 DM 模态响应（增益不均、串扰、极性反接、死模态），返回实际 DM 相位系数。"""
        cfg = self.cfg
        m = len(c_waves)
        a_dm = np.zeros_like(c_waves, dtype=np.float64)
        for b in range(m):
            nt = int(min(n_top[b], cfg.modal_n_max))
            band_mask = (self.mode_n >= cfg.dm_n_min) & (self.mode_n <= nt)
            cols = np.flatnonzero(band_mask)
            kb = len(cols)
            if kb == 0:
                continue
            cross_scale = cfg.dm_crosstalk * math.sqrt(20.0 / max(kb, 1))
            R = rng.normal(0.0, cross_scale, size=(kb, kb)) if cross_scale > 0 else np.zeros((kb, kb))
            R[np.arange(kb), np.arange(kb)] = rng.uniform(cfg.dm_gain_range[0], cfg.dm_gain_range[1], size=kb)
            if rng.random() < cfg.dm_polarity_prob and kb > 0:
                j = int(rng.integers(0, kb))
                R[j, j] *= -1.0
            if rng.random() < cfg.dm_dead_prob and kb > 0:
                n_dead = max(1, int(round(0.08 * kb)))
                dead = rng.choice(kb, size=min(n_dead, kb), replace=False)
                R[:, dead] = 0.0
            a_dm[b, cols] = R @ c_waves[b, cols]
        return a_dm

    def _dm_modal_component(self, us, um_z, rng):
        """可控阶数子空间 + 非理想响应矩阵 + 模态行程饱和的 DM 原始相位（rad）。"""
        cfg = self.cfg
        m = len(us)
        is_g = us[:, 0] < 0.5
        raw = np.where(is_g[:, None], ndtri(_unit_rand(um_z)), 2.0 * um_z - 1.0)
        n_top = np.clip(_randint_lhs(us[:, 1], cfg.dm_order_range[0], cfg.dm_order_range[1]),
                        cfg.dm_n_min, cfg.modal_n_max)
        gamma = _lerp(0.5, 1.7, us[:, 2])
        band = (self.mode_n[None, :] >= cfg.dm_n_min) & (self.mode_n[None, :] <= n_top[:, None])
        c = raw * (self.mode_n + 1)[None, :] ** (-gamma[:, None]) * band
        cn = c / (np.max(np.abs(c), axis=1, keepdims=True) + 1e-12)
        drive = _lerp(cfg.dm_stroke_drive_range[0], cfg.dm_stroke_drive_range[1], us[:, 3])
        stroke = _lerp(cfg.dm_stroke_lim_range[0], cfg.dm_stroke_lim_range[1], us[:, 4])
        c_clip = np.clip(drive[:, None] * cn, -stroke[:, None], stroke[:, None])
        a_dm = self._apply_modal_dm_response(c_clip, n_top, rng)
        return 2.0 * math.pi * (a_dm @ self.modes_pts)

    def _dm_influence_component(self, us, um_act, rng):
        """离散执行器高斯影响函数面形（随机格距/旋转/偏移、空间相关/独立/棋盘打印残差、量化与饱和）。"""
        cfg = self.cfg
        m = len(us)
        out = np.zeros((m, self.cp_count), dtype=np.float64)
        for b in range(m):
            m_cells = int(_randint_lhs(us[b, 0], cfg.dm_actuators_range[0], cfg.dm_actuators_range[1]))
            pitch = 2.4 / float(m_cells)
            lim_i = int(math.ceil(1.25 / pitch))
            jj, ii = np.meshgrid(np.arange(-lim_i, lim_i + 1), np.arange(-lim_i, lim_i + 1), indexing="ij")
            ii, jj = ii.ravel(), jj.ravel()
            order = np.lexsort((ii, jj))          # 固定按格点 (j,i) 排序，使命令列与格点稳定对应
            ii, jj = ii[order], jj[order]
            ox, oy = (us[b, 2] - 0.5) * pitch, (us[b, 3] - 0.5) * pitch
            ang = 2.0 * math.pi * us[b, 1]
            ca, sa = math.cos(ang), math.sin(ang)
            x0 = ii * pitch + ox
            y0 = jj * pitch + oy
            ax = x0 * ca - y0 * sa
            ay = x0 * sa + y0 * ca
            keep = (ax * ax + ay * ay) <= 1.15 ** 2
            ax, ay = ax[keep], ay[keep]
            ii_k, jj_k = ii[keep], jj[keep]
            j_cnt = len(ax)
            if j_cnt > um_act.shape[1]:
                raise RuntimeError(f"执行器数量 {j_cnt} 超出 u_m 分配列数 {um_act.shape[1]}，请减小 dm_actuators_range")

            sig = _lerp(cfg.dm_sigma_ratio_range[0], cfg.dm_sigma_ratio_range[1], us[b, 4]) * pitch
            dx = self.xp[None, :] - ax[:, None]
            dy = self.yp[None, :] - ay[:, None]
            IF = np.exp(-0.5 * (dx * dx + dy * dy) / max(sig * sig, 1e-12))

            u = 2.0 * um_act[b, :j_cnt].astype(np.float64) - 1.0
            if us[b, 5] < 0.4:
                d2 = (ax[:, None] - ax[None, :]) ** 2 + (ay[:, None] - ay[None, :]) ** 2
                ell = _lerp(0.3, 1.5, us[b, 6]) * pitch
                u = np.exp(-0.5 * d2 / max(ell * ell, 1e-12)) @ u
                u = u / (np.max(np.abs(u)) + 1e-12)
            elif us[b, 5] >= 0.8:
                patt = 1.0 - 2.0 * ((ii_k + jj_k) % 2).astype(np.float64)
                w_pf = _lerp(0.4, 1.0, us[b, 7])
                u = w_pf * patt + (1.0 - w_pf) * u
                u = u / (np.max(np.abs(u)) + 1e-12)

            b3 = _lerp(0.0, 0.3, us[b, 8])
            u = (1.0 - b3) * u + b3 * u ** 3
            drive = _lerp(cfg.dm_stroke_drive_range[0], cfg.dm_stroke_drive_range[1], us[b, 12])
            stroke = _lerp(cfg.dm_stroke_lim_range[0], cfg.dm_stroke_lim_range[1], us[b, 9])
            u = np.clip(drive * u, -stroke, stroke)
            if us[b, 10] < cfg.dm_quant_prob:
                levels = int(_randint_lhs(us[b, 11], cfg.dm_quant_levels_range[0], cfg.dm_quant_levels_range[1]))
                levels = max(2, levels)
                un = u / max(stroke, 1e-12)
                u = (np.round((un + 1.0) * 0.5 * (levels - 1)) / (levels - 1) * 2.0 - 1.0) * stroke
            gains = rng.uniform(cfg.dm_gain_range[0], cfg.dm_gain_range[1], size=j_cnt)
            out[b] = (u * gains) @ IF
        return out

    def _ncpa_component(self, m, rng):
        """静态非共路像差 NCPA：低中阶装调残余为主（n=2..5），去 tilt 后单位斜率 RMS。"""
        mask = (self.mode_n >= 2) & (self.mode_n <= 5)
        c = rng.normal(size=(m, int(mask.sum()))) * 0.5
        phi = 2.0 * math.pi * (c @ self.modes_pts[mask])
        phi_u, _ = self._unit_slope_phase(phi)
        return phi_u

    def _family_phi_pts(self, f_idx, u_s, u_m, rng):
        name = PHASE_SOURCE_NAMES[f_idx]
        cfg = self.cfg
        m = len(u_s)

        if name == "turbulence":
            if cfg.phase_mode == "turbulence":
                # 与旧版 TurbulencePhaseScreen 完全一致的系数采样分布（n<=7，权重归一化后置零 tilt）
                a_w = rng.normal(size=(m, self.K_eval)) * self._w7_legacy[None, :] * cfg.wavefront_rms_waves
                return 2.0 * math.pi * (a_w @ self._modes7_pts)
            return self._turbulence_component(u_s[:, 1:9], u_m[:, self.sl_m_turb], rng)

        if name == "dm_modal":
            return self._dm_modal_component(u_s[:, 1:9], u_m[:, self.sl_m_z], rng)

        if name == "dm_influence":
            return self._dm_influence_component(u_s[:, 1:17], u_m[:, self.sl_m_act], rng)

        if name == "ao_mix":
            # 自己的参数列：u_s[:,1:15]（14 列，局部下标 0..13）；子组件使用互不重叠的独立列切片
            us_own = u_s[:, 1:15]
            phi_atm_raw = self._turbulence_component(u_s[:, 16:24], u_m[:, self.sl_m_turb], rng)
            phi_atm_u, _ = self._unit_slope_phase(phi_atm_raw)

            ind_branch = us_own[:, 0] >= 0.65           # 65% 闭环式校正残余，35% 独立混合
            k_corr = _lerp(-0.6, 2.2, us_own[:, 1])     # <0 反号助长，0 开环，~1 最佳校正，>1 过校正
            f_dm = _lerp(0.15, 0.85, us_own[:, 2])
            sgn = np.where(us_own[:, 3] < 0.5, -1.0, 1.0)
            w_ind = _lerp(0.0, 0.6, us_own[:, 4])
            ncpa_ratio = _lerp(cfg.ncpa_ratio_range[0], cfg.ncpa_ratio_range[1], us_own[:, 5])
            n_top_fit = np.clip(_randint_lhs(us_own[:, 6], cfg.dm_order_range[0], cfg.dm_order_range[1]),
                               cfg.dm_n_min, cfg.modal_n_max)
            indep_act = (~ind_branch) & (us_own[:, 7] >= 0.5)

            phi_dm_u = np.zeros_like(phi_atm_u)
            sel_act = np.flatnonzero(indep_act)
            if len(sel_act):
                raw_act = self._dm_influence_component(
                    u_s[sel_act][:, 32:48], u_m[sel_act][:, self.sl_m_act], rng)
                phi_dm_u[sel_act], _ = self._unit_slope_phase(raw_act)
            sel_mod = np.flatnonzero(~indep_act)
            if len(sel_mod):
                raw_mod = self._dm_modal_component(
                    u_s[sel_mod][:, 24:32], u_m[sel_mod][:, self.sl_m_z], rng)
                phi_dm_u[sel_mod], _ = self._unit_slope_phase(raw_mod)
            phi_ncpa_u = self._ncpa_component(m, rng)

            # 校正分支：把大气相位在 DM 可控子空间的最小二乘投影经非理想 DM 响应后相减，
            # k_corr=1 且理想 R 时只剩带外拟合残差；k_corr>1 反号过校正；另叠加独立 DM 偏置与 NCPA。
            c_atm_w = (phi_atm_u[:, self.pupil_cp] @ self.modes_pupil_pinv) / (2.0 * math.pi)
            band_fit = (self.mode_n[None, :] >= cfg.dm_n_min) & (self.mode_n[None, :] <= n_top_fit[:, None])
            a_dm_fit = self._apply_modal_dm_response(c_atm_w * band_fit, n_top_fit, rng)
            phi_fit = 2.0 * math.pi * (a_dm_fit @ self.modes_pts)

            phi_mix = np.empty_like(phi_atm_u)
            cr = ~ind_branch
            phi_mix[cr] = (phi_atm_u[cr] - k_corr[cr, None] * phi_fit[cr]
                           + w_ind[cr, None] * phi_dm_u[cr])
            ib = ind_branch
            phi_mix[ib] = ((1.0 - f_dm[ib])[:, None] * phi_atm_u[ib]
                           + (sgn[ib] * f_dm[ib])[:, None] * phi_dm_u[ib])
            phi_mix = phi_mix + ncpa_ratio[:, None] * phi_ncpa_u
            return phi_mix

        if name == "freeform":
            us = u_s[:, 1:]          # 局部 0.. 对应原列 1..
            sub = np.minimum(3, np.floor(us[:, 0] * 4.0).astype(np.int64))   # LHS 保证四个子型数量差 <=1
            out = np.zeros((m, self.cp_count), dtype=np.float64)
            um_t = u_m[:, self.sl_m_turb]
            um_f = um_t[:, self.Kp:self.Kp + self.n_fourier]
            f = self.fourier_freq

            s0 = np.flatnonzero(sub == 0)     # 高斯相关随机场
            if len(s0):
                sig_c = _lerp(cfg.freeform_corr_range[0], cfg.freeform_corr_range[1], us[s0, 1])
                env = np.exp(-0.5 * (2.0 * math.pi * sig_c[:, None] * f[None, :]) ** 2)
                cf = ndtri(_unit_rand(um_f[s0])) * env
                out[s0] = cf @ self.fourier_modes

            s1 = np.flatnonzero(sub == 1)     # 带通幂律谱（含蓝谱：alpha < 0 强调中高频）
            if len(s1):
                alpha = _lerp(-0.6, 1.4, us[s1, 2])
                f_lo = _lerp(cfg.fourier_fmin_range[0], cfg.fourier_fmin_range[1], us[s1, 3])
                f_hi = np.maximum(f_lo + 0.2,
                                  _lerp(cfg.fourier_fmax_range[0], cfg.fourier_fmax_range[1], us[s1, 4]))
                env = (f[None, :] ** (-alpha[:, None])
                       * (1.0 - np.exp(-(f[None, :] / f_lo[:, None]) ** 4))
                       * np.exp(-(f[None, :] / f_hi[:, None]) ** 8))
                cf = ndtri(_unit_rand(um_f[s1])) * env
                out[s1] = cf @ self.fourier_modes

            s2 = np.flatnonzero(sub == 2)     # 平坦/稀疏高阶 Zernike（随机丢模态 + 连续旋转）
            if len(s2):
                gamma = _lerp(-0.3, 1.2, us[s2, 5])
                keep = _lerp(0.15, 1.0, us[s2, 6])
                um_z = um_t[s2, :self.Kp]
                sparse = (um_z < keep[:, None]).astype(np.float64)
                band = (self.mode_n[None, :] >= 2)
                c_w = (2.0 * um_z - 1.0) * sparse * band * (self.mode_n + 1)[None, :] ** (-gamma[:, None])
                c_rot = _rotate_zernike_coefs(c_w, self.names, 2.0 * math.pi * us[s2, 7])
                out[s2] = 2.0 * math.pi * (c_rot @ self.modes_pts)

            s3 = np.flatnonzero(sub == 3)     # 连续方向/频率随机正弦波叠加（打破固定基方向偏好）
            if len(s3):
                um_b = u_m[s3][:, self.sl_m_bump]
                for j_local, row_i in enumerate(s3):
                    n_w = int(_randint_lhs(us[row_i, 8], 3, 12))
                    phi_acc = np.zeros(self.cp_count, dtype=np.float64)
                    for w_i in range(n_w):
                        cols = um_b[j_local, w_i * 12:(w_i + 1) * 12]
                        fw = _lerp(0.4, min(3.3, self.f_max_basis), cols[0])
                        ang = 2.0 * math.pi * cols[1]
                        phase0 = 2.0 * math.pi * cols[2]
                        amp = (1.0 if cols[3] >= 0.5 else -1.0) * _lerp(0.4, 1.2, cols[4])
                        kx, ky = fw * math.cos(ang), fw * math.sin(ang)
                        phi_acc += amp * np.cos(2.0 * math.pi * (kx * self.xp + ky * self.yp) + phase0)
                    out[row_i] = phi_acc
            return out

        if name == "localized":
            us = u_s[:, 1:]
            n_b = _randint_lhs(us[:, 0], 1, 12)
            is_cluster = us[:, 1] < 0.35
            rc = 0.8 * np.sqrt(us[:, 2])
            thc = 2.0 * math.pi * us[:, 3]
            cx_c, cy_c = rc * np.cos(thc), rc * np.sin(thc)
            same_sign = us[:, 4] < 0.3
            bg_ratio = _lerp(0.0, 0.5, us[:, 5])
            w_lo, w_hi = cfg.localized_width_range
            um_b = u_m[:, self.sl_m_bump]

            centers_x = np.empty((m, 12), dtype=np.float64)
            centers_y = np.empty((m, 12), dtype=np.float64)
            widths_x = np.empty((m, 12), dtype=np.float64)
            widths_y = np.empty((m, 12), dtype=np.float64)
            amps = np.zeros((m, 12), dtype=np.float64)
            for j in range(12):
                cc = um_b[:, j * 12:(j + 1) * 12]
                bx0 = 0.90 * np.sqrt(cc[:, 0]) * np.cos(2.0 * math.pi * cc[:, 1])
                by0 = 0.90 * np.sqrt(cc[:, 0]) * np.sin(2.0 * math.pi * cc[:, 1])
                bx1 = cx_c + 0.32 * np.sqrt(cc[:, 4]) * np.cos(2.0 * math.pi * cc[:, 5])
                by1 = cy_c + 0.32 * np.sqrt(cc[:, 4]) * np.sin(2.0 * math.pi * cc[:, 5])
                bx = np.where(is_cluster, bx1, bx0)
                by = np.where(is_cluster, by1, by0)
                rr = np.hypot(bx, by)
                shrink = np.minimum(1.0, 0.93 / np.maximum(rr, 1e-12))
                centers_x[:, j], centers_y[:, j] = bx * shrink, by * shrink
                widths_x[:, j] = _lerp(w_lo, w_hi, cc[:, 6])
                widths_y[:, j] = _lerp(w_lo, w_hi, cc[:, 7])
                sgn = np.where(same_sign, 1.0, np.where(cc[:, 9] < 0.5, -1.0, 1.0))
                amps[:, j] = np.where(j < n_b, sgn * _lerp(0.3, 1.2, cc[:, 10]), 0.0)

            out = np.zeros((m, self.cp_count), dtype=np.float64)
            for b in range(m):
                idx_b = np.flatnonzero(amps[b] != 0.0)
                if len(idx_b) == 0:
                    continue
                phi_b = np.zeros(self.cp_count, dtype=np.float64)
                for j in idx_b:
                    dx = self.xp - centers_x[b, j]
                    dy = self.yp - centers_y[b, j]
                    phi_b += amps[b, j] * np.exp(-0.5 * ((dx / widths_x[b, j]) ** 2
                                                        + (dy / widths_y[b, j]) ** 2))
                out[b] = phi_b

            if np.any(bg_ratio > 1e-6):
                phi_bg_raw = self._turbulence_component(u_s[:, 48:56], u_m[:, self.sl_m_turb], rng)
                phi_bg_u, _ = self._unit_slope_phase(phi_bg_raw)
                phi_loc_u, _ = self._unit_slope_phase(out)
                return phi_loc_u + bg_ratio[:, None] * phi_bg_u
            return out

        raise ValueError(f"未知相位族索引 {f_idx} ({name})")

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

    def render_images(self, phi_rad, rng, chunk=32):
        """由净残余相位 `[N, H, W]`（rad，已去 tilt）渲染带域随机化的 PSF 对 `[N, 2, H, W]` float32。

        在焦 / 离焦各自独立做模糊、曝光、杂光、机械漂移、噪声、质心归中与归中残差偏移，
        与实测读图后处理顺序一致；离焦相位只加在第二通道，不改变波前斜率标签。
        """
        cfg = self.cfg
        phi = np.asarray(phi_rad, dtype=np.float32)
        single = phi.ndim == 2
        if single:
            phi = phi[None]
        n = len(phi)
        images = np.empty((n, 2, cfg.image_size, cfg.image_size), dtype=np.float32)
        j_def = cfg.defocus_jitter

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            b = e - s
            def_b = cfg.defocus * rng.uniform(1.0 - j_def, 1.0 + j_def, size=b).astype(np.float32)
            dph = def_b[:, None, None] * self._defocus_shape[None]
            both_phi = np.concatenate([phi[s:e], phi[s:e] + dph], axis=0)
            both_i = self._psf_batch(both_phi)

            if cfg.blur_sigma_max > 0:
                sig_both = np.concatenate([rng.uniform(0.0, cfg.blur_sigma_max, size=b),
                                           rng.uniform(0.0, cfg.blur_sigma_max, size=b)])
                both_i = _gaussian_blur_batch_torch(both_i, sig_both)
                both_i /= (both_i.max(axis=(1, 2), keepdims=True) + 1e-12)

            i1, i2 = both_i[:b].copy(), both_i[b:].copy()
            exp1 = rng.uniform(cfg.exposure_min, cfg.exposure_max, size=(b, 1, 1)).astype(np.float32)
            exp2 = rng.uniform(cfg.exposure_min, cfg.exposure_max, size=(b, 1, 1)).astype(np.float32)
            if cfg.bg_max > 0:
                bg = rng.uniform(0.0, cfg.bg_max, size=(b, 1, 1)).astype(np.float32)
                ga = rng.uniform(-0.3, 0.3, size=(b, 1, 1)).astype(np.float32)
                i1 = i1 * exp1 + bg * (1.0 + ga * self._bg_x)
                i2 = i2 * exp2 + bg * (1.0 - ga * self._bg_x)
            else:
                i1, i2 = i1 * exp1, i2 * exp2

            pairs = np.empty((b, 2, cfg.image_size, cfg.image_size), dtype=np.float32)
            nj = cfg.noise_jitter
            for j in range(b):
                im1, im2 = i1[j], i2[j]
                if cfg.shift and cfg.max_shift_px > 0:
                    r1 = _r_energy_from_map(self._rr_int, im1, 0.99)
                    r2 = _r_energy_from_map(self._rr_int, im2, 0.99)
                    lim1 = max(0, min(int(cfg.max_shift_px), cfg.image_size // 2 - r1 - 3))
                    lim2 = max(0, min(int(cfg.max_shift_px), cfg.image_size // 2 - r2 - 3))
                    dy1, dx1 = rng.integers(-lim1, lim1 + 1, 2) if lim1 > 0 else (0, 0)
                    dy2, dx2 = rng.integers(-lim2, lim2 + 1, 2) if lim2 > 0 else (0, 0)
                    im1, im2 = _shift_zero(im1, int(dy1), int(dx1)), _shift_zero(im2, int(dy2), int(dx2))
                if cfg.noise_std > 0:
                    ns1 = cfg.noise_std * rng.uniform(1.0 - nj, 1.0 + nj)
                    ns2 = cfg.noise_std * rng.uniform(1.0 - nj, 1.0 + nj)
                    im1 = im1 + rng.normal(0.0, ns1, im1.shape).astype(np.float32)
                    im2 = im2 + rng.normal(0.0, ns2, im2.shape).astype(np.float32)
                if cfg.shot_noise > 0:
                    sn1 = cfg.shot_noise * np.sqrt(np.clip(im1, 0.0, None))
                    sn2 = cfg.shot_noise * np.sqrt(np.clip(im2, 0.0, None))
                    im1 = im1 + sn1 * rng.normal(size=im1.shape).astype(np.float32)
                    im2 = im2 + sn2 * rng.normal(size=im2.shape).astype(np.float32)
                pairs[j, 0] = np.clip(im1, 0.0, None)
                pairs[j, 1] = np.clip(im2, 0.0, None)

            if cfg.center:
                pairs = _center_psf_batch(pairs.reshape(2 * b, cfg.image_size, cfg.image_size),
                                          cfg.center_thr).reshape(pairs.shape)
            if cfg.center_residual_px > 0:
                flat = pairs.reshape(2 * b, cfg.image_size, cfg.image_size)
                dys = rng.uniform(-cfg.center_residual_px, cfg.center_residual_px, size=2 * b)
                dxs = rng.uniform(-cfg.center_residual_px, cfg.center_residual_px, size=2 * b)
                pairs = _bilinear_shift_batch(flat, dys, dxs).reshape(pairs.shape)
            images[s:e] = pairs
        return images

    # ---------------- 批量与单帧生成 ----------------
    def _generate_chunk(self, f_idx, u_s, u_m, log_amp, rng):
        target_vrms = self._target_slope_rms(u_s, log_amp)
        raw_phi = self._family_phi_pts(int(f_idx), u_s, u_m, rng)
        phi_pts, labels, coefs, stats = self._finalize_phi_pts(raw_phi, target_vrms)
        phi_full = self.phase_to_full(phi_pts)
        images = self.render_images(phi_full, rng)
        return images, labels, coefs, stats

    def generate(self, n, seed=0, source_weights=None, chunk_size=32):
        """批量生成（族内连续成批计算，结果写回全局随机位置），返回张量与每样本统计信息。"""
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

        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EED]))
        cs = max(1, int(chunk_size))
        for f_idx, sname in enumerate(PHASE_SOURCE_NAMES):
            idx_all = np.flatnonzero(plan.source_ids == f_idx)
            for st in range(0, len(idx_all), cs):
                idx = idx_all[st:st + cs]
                im, sl, cf, st_dict = self._generate_chunk(
                    f_idx, plan.u_s[idx], plan.u_m[idx], plan.log_amp[idx], rng)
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

    def sample_one(self, source, u_s, u_m, log_amp, rng):
        """由外部计划给定的单行参数生成单帧（供在线数据集无状态、多进程安全调用）。"""
        f_idx = PHASE_SOURCE_NAMES.index(source) if isinstance(source, str) else int(source)
        im, sl, _, _ = self._generate_chunk(
            f_idx, np.asarray(u_s, dtype=np.float32).reshape(1, -1),
            np.asarray(u_m, dtype=np.float32).reshape(1, -1),
            np.asarray([log_amp], dtype=bool), rng)
        return im[0], sl[0]

    def simulate_phases(self, source, n=16, seed=0):
        """便捷接口：生成指定族的 `(phi_full [N,H,W] rad, slopes [N,2N])`，便于物理一致性与自定义实验。"""
        if self.cfg.phase_mode == "turbulence" and source != "turbulence":
            raise ValueError("phase_mode='turbulence' 时只能采样 turbulence 相位源")
        f_idx = PHASE_SOURCE_NAMES.index(source)
        plan = self.make_plan(int(n), np.random.SeedSequence(int(seed)),
                              source_weights={source: 1.0})
        u_s = plan.u_s[plan.source_ids == f_idx]
        u_m = plan.u_m[plan.source_ids == f_idx]
        la = plan.log_amp[plan.source_ids == f_idx]
        rng = np.random.default_rng(int(seed) + 12345)
        raw = self._family_phi_pts(f_idx, u_s, u_m, rng)
        phi_pts, labels, _, _ = self._finalize_phi_pts(raw, self._target_slope_rms(u_s, la))
        return self.phase_to_full(phi_pts), labels


class OnlineHartmannSimDataset(Dataset):
    """按 epoch 重新分层的在线 PSF→斜率仿真数据集（按需计算、不占全量图像内存）。

    - 每个 epoch 调用 `set_epoch(ep)` 后，重新生成精确族配额的源标签与各相位族独立的 LHS 参数表；
    - `__getitem__(idx)` 只依赖 `(seed, epoch, idx)` 与当前 epoch 计划，与访问顺序、worker 划分无关：
      多进程 shuffle 下结果完全可复现，且同一 epoch 内不会重复同一参数点；
    - 与 `num_workers > 0` 配合时保持 DataLoader `persistent_workers=False`（本仓库 hartmann
      DataLoader 默认即如此），训练循环每轮调用 `set_epoch(ep)` 即可让 worker 看到新计划。
    """

    def __init__(self, n, cfg=None, seed=0, source_weights=None):
        self.n = int(n)
        self.seed = int(seed)
        if self.n < 1 or self.seed < 0:
            raise ValueError("n 必须 >=1 且 seed 必须非负")
        self.cfg = cfg if isinstance(cfg, HartmannSimConfig) else HartmannSimConfig(**(cfg or {}))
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
        self._seeds = np.random.default_rng(ss.spawn(1)[0]).integers(
            0, 2 ** 31 - 1, size=(self.n, 2), dtype=np.int64)
        self._batch_counter = 0
        self.sources = np.asarray(PHASE_SOURCE_NAMES, dtype="U16")[plan.source_ids]

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0:
            idx += self.n
        if not (0 <= idx < self.n):
            raise IndexError(f"索引 {idx} 超出数据集长度 {self.n}")
        sim = self._get_sim()
        p = self._plan
        rng = np.random.default_rng([int(self._seeds[idx, 0]), int(self._seeds[idx, 1])])
        im, sl = sim.sample_one(int(p.source_ids[idx]), p.u_s[idx], p.u_m[idx], p.log_amp[idx], rng)
        return torch.from_numpy(im), torch.from_numpy(sl)

    def __getitems__(self, indices):
        """PyTorch DataLoader 批量取数钩子：按相位族分组做批量矩阵乘法与批量 FFT（兼容 shuffle=True）。"""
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
            # 批次噪声流种子由 (seed, epoch, 本 epoch 内批序号) 决定；同一 epoch 重跑顺序一致时可复现
            rng = np.random.default_rng([int(self.seed), self.epoch, self._batch_counter])
            self._batch_counter += 1
            imgs = np.empty((len(inds), 2, h, h), dtype=np.float32)
            slopes = np.empty((len(inds), 2 * ns), dtype=np.float32)
            u_s_rows = p.u_s[inds]
            u_m_rows = p.u_m[inds]
            la_rows = p.log_amp[inds]
            for f_idx in np.unique(src):
                pos = np.flatnonzero(src == f_idx)
                im_g, sl_g, _, _ = sim._generate_chunk(
                    int(f_idx), u_s_rows[pos], u_m_rows[pos], la_rows[pos], rng)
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
                           phase_mode="universal", sim_config=None, source_weights=None,
                           chunk_size=32):
    """生成 PSF 在焦/离焦图像对与 148 子孔径斜率仿真数据集。

    默认 `phase_mode="universal"`：生成覆盖大气湍流、变形镜模态响应、变形镜离散执行器面形、
    大气+DM+NCPA 混合残余、非湍流自由相位与局部凹凸缺陷的六族分层均匀样本，标签与净相位严格同源。
    传 `phase_mode="turbulence"` 且不传 `sim_config` / `source_weights` 时，逐位返回旧版纯 Kolmogorov
    湍流结果。`sim_config` 可以是 `HartmannSimConfig`、dict（`--sim_set` 解析结果）或其字段字典，
    其优先级高于同名函数形参默认值。

    Returns:
        images: torch float32 `[N, 2, H, W]`（在焦 + 离焦，默认已加噪与质心归中，与实测预处理一致）
        slopes: torch float32 `[N, 2*num_subap]`（`[x0, y0, ...]`，rad / 单位光瞳半径）
        coefs:  torch float32 `[N, 36]`（真值斜率最小二乘投影到 n_max=7 Zernike 基的系数，供波前评估；
                非 Zernike 相位分量真实保留在 `slopes` 标签里，不强行用 Zernike 近似标签）
        meta:   dict（含 `sources` 逐样本相位族、`slope_rms`、`phase_rms_waves`、`zernike_fit_resid`、
                `source_counts`、`source_weights`、`sim_config` 等）
    """
    legacy_direct = dict(
        image_size=image_size, extent=extent, d_over_r0=d_over_r0, defocus=defocus,
        noise_std=noise_std, wavefront_rms_waves=wavefront_rms_waves, shift=shift,
        center=center, center_thr=center_thr, num_subap=num_subap,
    )

    # 纯湍流且无额外覆盖：保留旧函数逐位兼容路径
    if isinstance(sim_config, HartmannSimConfig):
        eff_phase_mode = sim_config.phase_mode
    elif sim_config is not None:
        eff_phase_mode = sim_config.get("phase_mode", phase_mode)
    else:
        eff_phase_mode = phase_mode

    if eff_phase_mode == "turbulence" and sim_config is None and source_weights is None:
        X, Y, C, meta = _make_turbulence_simulated_dataset(n, seed=seed, **legacy_direct)
        s2 = Y.reshape(n, -1, 2).numpy().astype(np.float64)
        meta.update(phase_mode="turbulence", n_max=7, source_names=list(PHASE_SOURCE_NAMES),
                    sources=np.array(["turbulence"] * int(n), dtype="U16"),
                    source_weights={k: (1.0 if k == "turbulence" else 0.0) for k in PHASE_SOURCE_NAMES},
                    source_counts={k: (int(n) if k == "turbulence" else 0) for k in PHASE_SOURCE_NAMES},
                    slope_rms=np.sqrt((s2 ** 2).sum(-1).mean(1)).astype(np.float32),
                    sim_config=dict(legacy_direct, phase_mode="turbulence"))
        return X, Y, C, meta

    if isinstance(sim_config, HartmannSimConfig):
        cfg = sim_config
    else:
        # sim_config 显式覆盖优先于函数默认形参
        cfg = build_hartmann_sim_config(base=dict(legacy_direct, phase_mode=phase_mode),
                                        overrides=sim_config)

    sim = GeneralPhaseSimulator(cfg, seed=seed)
    X, Y, C, info = sim.generate(n, seed=seed, source_weights=source_weights, chunk_size=chunk_size)
    meta = dict(coords=sim.coords, sub_radius=sim.sub_radius, extent=cfg.extent,
                image_size=cfg.image_size, shift_limit=int(cfg.max_shift_px),
                noise_std=cfg.noise_std, shift=cfg.shift, center=cfg.center,
                center_thr=cfg.center_thr, num_subap=cfg.num_subap, mode_names=sim.eval_names,
                simulated=True, phase_mode=cfg.phase_mode, n_max=7, modal_n_max=cfg.modal_n_max,
                source_names=list(PHASE_SOURCE_NAMES), sources=info["sources"],
                source_weights=info["source_weights"], source_counts=info["source_counts"],
                slope_rms=info["slope_rms"], phase_rms_waves=info["phase_rms_waves"],
                zernike_fit_resid=info["zernike_fit_resid"], sim_config=asdict(cfg))
    return X, Y, C, meta
