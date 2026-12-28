# -*- coding: utf-8 -*-
"""强闪烁下的哈特曼整幅图仿真（成对数据）。

每个样本输出一对图像：

    input   含闪烁 / 缺失 / 噪声的哈特曼图
            = 光瞳面接收场 E = A·exp(iφ) 经微透镜阵列聚焦到探测器的强度
              + 散射光串扰（相邻子孔径的散射光落进本格）+ 泊松散粒噪声
              + 读出噪声 + 背景 + 饱和截断；光通量极弱的子孔径即「缺失」
    target  仅相位、完整、光通量理想的哈特曼图
            = 同一相位 φ、均匀振幅（无闪烁）、无噪声、所有子孔径光通量相同

物理链路（全部在光瞳面像素网格上，单位：像素）：

    1. 湍流：Kolmogorov / von Karman 相位屏（FFT 法），分 n_slab 层
    2. 闪烁：分步光传播（BPM），每层「加相位屏 → 自由空间传播 Δz」
       传播后同时得到振幅起伏 A（闪烁、暗区）与相位 φ
    3. 成像：每个子孔径（cell_px×cell_px）的子场做 FFT → 焦平面光斑，
       按探测器像素采样（1 像素 = 1/(cell_px·spot_fwhm_px) 周/像素）后
       放回整幅图对应位置（不做裁剪，散射光自然落到相邻格 → 串扰）
    4. 探测器：散粒噪声 + 读出噪声 + 背景 + 满阱截断

标定关系（保证几何与物理自洽）：
    波长           λ_px = cell_px / (d/λ)
    衍射极限光斑   FWHM_px = (f/d)·(d/λ) / cell_px
    光斑位移       δ_px = W · FWHM_px（W = 子孔径口径上的倾斜，单位：波长）
    Rytov 方差     σ_R² = 0.6287 · (r_F / r0)^{5/3}，r_F = sqrt(λ·z)
    闪烁光斑尺度   强闪烁下接收场相干长度 ρ0 ≈ 0.47·r0（与子孔径可比时，子孔径光通量起伏剧烈）

子孔径几何与 models/hartmann_geometry.build_subap_pixel_layout 一致。

用法（统计 + 抽样可视化）：
    python -m datasets.shack_sim --n 64 --seed 0 --stats results/shack_sim_stats.json
"""
import argparse
import json
import math
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy import fft as sfft

from models.hartmann_geometry import (build_subap_pixel_layout,
                                      cell_centroids_np,
                                      resolve_outer_radius)


# ===========================================================================
# 配置
# ===========================================================================
@dataclass
class ShackSimConfig:
    """仿真参数。范围型参数为 (下限, 上限)，每个样本在范围内均匀（对数）采样。"""

    # ---- 几何 ----
    image_size: int = 256
    cell_px: int = 16
    num_subap: int = 148
    outer_radius: float = 0.90

    # ---- 湍流 / 闪烁 ----
    d_over_lambda: float = 150.0          # 微透镜口径 / 波长
    d_over_r0: tuple = (0.5, 1.2)         # 子孔径口径 / Fried 长度
    fresnel_px: tuple = (20.0, 45.0)      # 全程 Fresnel 尺度 sqrt(λz)（像素）
    n_slab: int = 3                       # 分步传播层数
    outer_scale_px: float = 256.0         # von Karman 外尺度（像素）
    pad: float = 2.5                      # 传播网格 = image_size * pad

    # ---- 探测器 ----
    # 焦平面采样倍率参数：FFT 网格 M = round(cell_px*spot_fwhm_px)，1 探测器像素 = 1 个频谱 bin
    # （bin 宽 = 1/M 周/瞳像素）；衍射极限光斑像素宽度 ≈ 0.886*spot_fwhm_px（含离散像素计数与模糊）。
    # 约束：M >= cell_px 且 (M - cell_px) 为偶数。默认 3.0 对应零倾斜半高像素宽约 4 px。
    spot_fwhm_px: float = 3.0
    sigma_blur_px: float = 0.6            # 探测器 / 残差像差附加高斯模糊（像素）
    peak_e: float = 600.0                 # 标称光斑峰值（光电子）
    full_well_e: float = 1000.0           # 满阱（光电子）→ 读数 1.0
    read_noise_e: tuple = (4.0, 15.0)     # 读出噪声（光电子 RMS）
    background_e: float = 3.0             # 背景（光电子 / 像素）
    flux_jitter: tuple = (0.6, 1.0)       # 整幅图曝光抖动（输入与目标同乘）

    # ---- 缺失 ----
    missing_thresh: float = 0.08          # 格内光通量比低于该值记为缺失
    missing_snr: float = 5.0              # 光斑峰值信噪比低于该值记为缺失
    dropout_prob: float = 0.02            # 额外随机死格概率（灰尘 / 坏透镜）
    max_disp_px: float = 6.0              # 目标光斑位移上限（超出则重采样）
    max_tries: int = 8

    def __post_init__(self):
        for k in ("d_over_r0", "fresnel_px", "read_noise_e", "flux_jitter"):
            v = getattr(self, k)
            if isinstance(v, list):
                setattr(self, k, tuple(v))
        self.outer_radius = resolve_outer_radius(self.num_subap, self.outer_radius)
        if abs(self.cell_px * self.spot_fwhm_px - round(self.cell_px * self.spot_fwhm_px)) > 1e-6:
            raise ValueError("cell_px * spot_fwhm_px 必须为整数（探测器像素采样）")
        m = int(round(self.cell_px * self.spot_fwhm_px))
        if (m - self.cell_px) % 2 != 0 or m < self.cell_px:
            raise ValueError("cell_px * spot_fwhm_px 必须 ≥ cell_px 且与 cell_px 同奇偶")


# ===========================================================================
# 预计算常量（按配置缓存，DataLoader worker 内复用）
# ===========================================================================
class _SubapOptics:
    """子孔径几何 + 焦平面成像算子（不分配 BPM 传播网格，可单独用于标定 / 指标换算）。"""

    def __init__(self, cell_px=16, spot_fwhm_px=3.0, sigma_blur_px=0.6,
                 num_subap=148, image_size=256, outer_radius=0.90):
        self.layout = build_subap_pixel_layout(num_subap, cell_px,
                                               image_size, outer_radius)
        L = self.layout
        self.cell_px = int(cell_px)
        self.image_size = int(image_size)
        self.spot_fwhm_px = float(spot_fwhm_px)
        self.sigma_blur_px = float(sigma_blur_px)
        self.M = int(round(cell_px * spot_fwhm_px))              # 子孔径 FFT 尺寸
        self.o = (self.M - cell_px) // 2                         # 子场在 FFT 网格中的偏移

        y0, x0 = np.zeros(num_subap, np.int64), np.zeros(num_subap, np.int64)
        tmap = L["token_index_map"]
        rows, cols = np.where(tmap >= 0)
        y0[tmap[rows, cols]] = rows * cell_px
        x0[tmap[rows, cols]] = cols * cell_px
        self.y0, self.x0 = y0, x0
        self.cx = self.x0 + cell_px // 2                         # 格子中心（像素边界坐标）
        self.cy = self.y0 + cell_px // 2

        # 探测器像素孔径 / 残差像差：焦平面（探测器平面）上的高斯模糊传递函数
        f = np.fft.fftfreq(self.M)
        fx, fy = np.meshgrid(f, f, indexing="xy")
        self.blur_tf = np.exp(-2.0 * (math.pi * sigma_blur_px) ** 2
                              * (fx ** 2 + fy ** 2)).astype(np.float32)

        # 频谱半 bin 移位：fftshift(fft2) 的零频在整数索引 M//2，而偶数宽度格子的
        # 边界中心位于相邻两像素正中间（对应数组索引 M//2 - 0.5）。
        # 乘 exp(-i*pi*(kx+ky)/M) 使频谱向低索引方向移动半格，零频恰好落在 M//2 - 0.5，
        # 配合 place 的 cy - M//2 放置与 _cell_centroids 的 ar = arange(c)+0.5-c/2，
        # 使零倾斜光斑的格内质心严格为 (0, 0)。
        # （旧版符号写反成 +1j，会让无像差光斑整体偏移约 (+0.95, +0.95) px。）
        k = np.arange(self.M)
        self.half_bin = np.exp(-1j * math.pi * (k[:, None] + k[None, :]) / self.M).astype(np.complex64)

    # -- 子孔径 → 焦平面强度（未归一化，Σ = 子场能量） --
    def cell_spectra(self, patches):
        """patches [K, cell_px, cell_px] → 焦平面强度 [K, M, M]（已含探测器模糊）。

        1 个探测器像素 = 1 个频谱 bin（bin 间距 = 1/M 周/像素 = 1/(cell_px·FWHM_px)）。
        """
        c = self.cell_px
        patches = np.asarray(patches, dtype=np.complex64)
        buf = np.zeros((len(patches), self.M, self.M), np.complex64)
        buf[:, self.o:self.o + c, self.o:self.o + c] = patches
        S = sfft.fft2(buf * self.half_bin[None])
        S = np.fft.fftshift(S, axes=(-2, -1))
        I = (S.real ** 2 + S.imag ** 2) * (1.0 / self.M ** 2)
        if self.sigma_blur_px > 0:
            I = sfft.ifft2(sfft.fft2(I) * self.blur_tf[None]).real
        return np.clip(I, 0.0, None).astype(np.float32)

    def center_cell(self, specs):
        """取焦平面强度块的中心 cell_px×cell_px（= 该子孔径自己的格子）。"""
        c = self.cell_px
        return specs[:, self.o:self.o + c, self.o:self.o + c]

    def gather_cells(self, field):
        c = self.cell_px
        ar = np.arange(c)
        return field[self.y0[:, None, None] + ar[None, :, None],
                     self.x0[:, None, None] + ar[None, None, :]]

    def place(self, img, specs):
        """把每个子孔径的强度块放到整幅图对应位置。

        specs 为 [K, M, M]（整块，含散射光，可落入相邻格 → 串扰）
        或 [K, cell_px, cell_px]（仅本格，无串扰）。
        """
        m = specs.shape[-1]
        h = m // 2
        H, W = img.shape
        for k in range(len(specs)):
            y0, x0 = self.cy[k] - h, self.cx[k] - h
            ya, xa = max(y0, 0), max(x0, 0)
            yb, xb = min(y0 + m, H), min(x0 + m, W)
            img[ya:yb, xa:xb] += specs[k][ya - y0:yb - y0, xa - x0:xb - x0]
        return img

    def measure_cog_gain(self):
        """用平面波标定「子孔径相位梯度 (rad/px) → 格内 COG 位移 (px)」增益。

        与仿真目标图完全相同的成像链（FFT → 取本格 → 格内能量归一 → 放置 → 格内 COG），
        因此把目标图/恢复图的 COG 位移除以该增益即回到相位梯度口径，消除窗口截断偏差。
        """
        c = self.cell_px
        ar = np.arange(c, dtype=np.float64) + 0.5 - c / 2.0
        Y, X = np.meshgrid(ar, ar, indexing="ij")
        gs = np.array([0.04, 0.08, 0.12, 0.18, -0.04, -0.08, -0.12, -0.18])
        g_samples, d_samples = [], []
        for g in gs:
            for axis in (0, 1):
                # axis=0 -> 沿 x 方向倾斜测 dx；axis=1 -> 沿 y 方向倾斜测 dy
                ph = g * (X if axis == 0 else Y)
                spec = self.center_cell(self.cell_spectra(np.exp(1j * ph)[None]))
                spec = spec * (c * c / np.maximum(spec.sum((1, 2)), 1e-12))[:, None, None]
                img = self.place(np.zeros((self.image_size, self.image_size), np.float32), spec)
                cen, _ = cell_centroids_np(img, self.layout)
                g_samples.append(g)
                d_samples.append(cen[0, axis])
        g_arr = np.asarray(g_samples, dtype=np.float64)
        d_arr = np.asarray(d_samples, dtype=np.float64)
        return float(np.sum(g_arr * d_arr) / np.sum(g_arr ** 2))

    def cog_centroid(self, img):
        return cell_centroids_np(img, self.layout)[0]


class _SimContext(_SubapOptics):
    def __init__(self, cfg):
        self.cfg = cfg
        super().__init__(cfg.cell_px, cfg.spot_fwhm_px, cfg.sigma_blur_px,
                         cfg.num_subap, cfg.image_size, cfg.outer_radius)
        L = self.layout
        self.lambda_px = cfg.cell_px / cfg.d_over_lambda
        self.diameter_px = 2.0 * L["pupil_radius_px"]
        self.disp_per_grad = self.measure_cog_gain()
        # 质心位移 (px) → ZernikeSlopeBasis 斜率单位 (rad / 归一化光瞳半径)
        self.slope_per_px = float(L["pupil_radius_px"] / self.disp_per_grad)

        # 传播网格
        self.n = int(round(cfg.image_size * cfg.pad))
        self.off = (self.n - cfg.image_size) // 2
        f = np.fft.fftfreq(self.n)
        fx, fy = np.meshgrid(f, f, indexing="xy")
        self.f2 = (fx ** 2 + fy ** 2).astype(np.float32)
        f0 = 1.0 / cfg.outer_scale_px
        fr = np.fft.rfftfreq(self.n)
        frx, fry = np.meshgrid(fr, f, indexing="xy")
        # sqrt(PSD)：PSD(f) = 0.023 · r0^(-5/3) · (f² + f0²)^(-11/6)
        self.screen_amp = (np.sqrt(0.023) * (frx ** 2 + fry ** 2 + f0 ** 2)
                           ** (-11.0 / 12.0)).astype(np.float32)

        yy, xx = np.mgrid[:self.n, :self.n]
        c = self.n / 2.0
        self.pupil = (np.hypot(xx + 0.5 - c, yy + 0.5 - c)
                      <= L["pupil_radius_px"]).astype(np.float32)

        # 标称（无像差）光斑峰值 → 标称子孔径光通量（光电子）
        ref = self.cell_spectra(np.ones((cfg.cell_px, cfg.cell_px), np.complex64)[None])[0]
        self.peak_ref = float(ref.max())                           # 均匀振幅子场的焦平面峰值
        self.f0_e = cfg.peak_e * (cfg.cell_px ** 2) / self.peak_ref  # 标称子孔径光通量


_CTX_CACHE = {}
_OPTICS_CACHE = {}


def get_context(cfg):
    key = json.dumps(asdict(cfg), sort_keys=True)
    if key not in _CTX_CACHE:
        _CTX_CACHE[key] = _SimContext(cfg)
    return _CTX_CACHE[key]


def get_optics(cell_px=16, spot_fwhm_px=3.0, sigma_blur_px=0.6,
               num_subap=148, image_size=256, outer_radius=0.90):
    """获取轻量子孔径成像对象（含标定好的 COG 增益 slope_per_px），用于真实数据与指标。"""
    key = (int(cell_px), float(spot_fwhm_px), float(sigma_blur_px),
           int(num_subap), int(image_size), float(outer_radius))
    if key not in _OPTICS_CACHE:
        opt = _SubapOptics(*key[:3], *key[3:])
        opt.disp_per_grad = opt.measure_cog_gain()
        opt.slope_per_px = float(opt.layout["pupil_radius_px"] / opt.disp_per_grad)
        _OPTICS_CACHE[key] = opt
    return _OPTICS_CACHE[key]


# ===========================================================================
# 单样本仿真
# ===========================================================================
def _log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _cell_centroids(img, ctx):
    """各子孔径区域内的强度质心（相对格子中心，像素）。"""
    return cell_centroids_np(img, ctx.layout)


def phase_slope_labels(patches, pupil_radius_px):
    """由子孔径复场估计子孔径平均相位梯度，返回 [N, 2] (gx, gy)。

    用相邻像素相位差的均值估计梯度（angle(z_{i+1} * conj(z_i))，单步限制在 [-π, π]，
    对相位 2π 缠绕不敏感），单位由 rad/px 乘以光瞳半径像素数换算为
    ZernikeSlopeBasis 的斜率单位（rad / 归一化光瞳半径）。
    """
    p = np.asarray(patches, dtype=np.complex64)
    dph_x = np.angle(p[:, :, 1:] * np.conj(p[:, :, :-1]))
    dph_y = np.angle(p[:, 1:, :] * np.conj(p[:, :-1, :]))
    gx = dph_x.mean(axis=(1, 2))
    gy = dph_y.mean(axis=(1, 2))
    return (np.stack([gx, gy], axis=-1) * float(pupil_radius_px)).astype(np.float32)


def _propagate_field(rng, cfg, ctx):
    """BPM 分步光传播，返回中心裁剪后的接收复场 E [H,W] 与传播参数 dict。"""
    c = cfg.cell_px
    n = ctx.n
    d_over_r0 = _log_uniform(rng, *cfg.d_over_r0)
    fresnel = _log_uniform(rng, *cfg.fresnel_px)
    r0 = c / d_over_r0                                      # 子孔径口径 / r0
    z = fresnel ** 2 / ctx.lambda_px
    dz = z / cfg.n_slab
    r0_slab = r0 * cfg.n_slab ** 0.6
    sigma_r2 = 0.6287 * (fresnel / r0) ** (5.0 / 3.0)

    # ---- 分步光传播：加相位屏 → 自由空间传播 Δz ----
    H = np.exp(-1j * math.pi * ctx.lambda_px * dz * ctx.f2).astype(np.complex64)
    E = ctx.pupil.astype(np.complex64)
    amp = r0_slab ** (-5.0 / 6.0)
    for _ in range(cfg.n_slab):
        xi = (rng.standard_normal(ctx.screen_amp.shape)
              + 1j * rng.standard_normal(ctx.screen_amp.shape)) / math.sqrt(2.0)
        # 离散 PSD 求和需乘 Δf² = 1/n²，故幅度系数为 n（irfft2 自身已含 1/n²）
        phi = amp * n * sfft.irfft2(ctx.screen_amp * xi.astype(np.complex64), s=(n, n))
        E = E * np.exp(1j * phi.astype(np.float32))
        E = sfft.ifft2(sfft.fft2(E) * H)
    E = E[ctx.off:ctx.off + cfg.image_size, ctx.off:ctx.off + cfg.image_size]
    E = E.astype(np.complex64)
    info = dict(d_over_r0=d_over_r0, pupil_over_r0=ctx.diameter_px / r0,
                fresnel_px=fresnel, r0_px=r0, z_px=z, sigma_r2=sigma_r2,
                external_phase=False)
    return E, info


def _render_field_sample(E, rng, cfg, ctx, attempt, prop_info):
    """由接收复场 E [H,W]（image_size 网格）生成哈特曼输入/目标图与标签（不重采样随机数顺序）。"""
    c = cfg.cell_px
    R_px = ctx.layout["pupil_radius_px"]
    E = np.asarray(E, dtype=np.complex64)
    # ---- 接收场 → 输入图（整块放置，散射光落入相邻格）----
    # 死格 dropout 是探测器/透镜缺陷，只作用于输入；目标相位取未置零的原始场
    # patches_all 的相位，否则死格在目标图里会被错误地变成「零倾斜光斑」。
    patches_all = ctx.gather_cells(E)
    slope = phase_slope_labels(patches_all, R_px)
    if cfg.dropout_prob > 0:
        dropped = rng.random(len(patches_all)) < cfg.dropout_prob
        patches_in = patches_all * (~dropped)[:, None, None]
    else:
        dropped = np.zeros(len(patches_all), bool)
        patches_in = patches_all
    spec_in = ctx.cell_spectra(patches_in)

    # ---- 仅相位目标图：只保留本格，格内光通量严格等于标称值 ----
    phase_only = np.exp(1j * np.angle(patches_all)).astype(np.complex64)
    spec_tgt = ctx.center_cell(ctx.cell_spectra(phase_only))
    spec_tgt = spec_tgt * (float(c * c)
                           / np.maximum(spec_tgt.sum((1, 2)), 1e-12))[:, None, None]

    g = rng.uniform(*cfg.flux_jitter)
    gain = g * ctx.f0_e / float(c * c)
    tgt = ctx.place(np.zeros((cfg.image_size, cfg.image_size), np.float32), spec_tgt)
    tgt *= gain / cfg.full_well_e
    centroid, _ = _cell_centroids(tgt, ctx)
    disp = np.hypot(centroid[:, 0], centroid[:, 1])
    # 同时约束由真实相位梯度换算的位移，避免格内窗口截断掩盖真实大斜率
    disp_grad = np.hypot(slope[:, 0], slope[:, 1]) / R_px * ctx.disp_per_grad
    max_d = float(max(disp.max(), disp_grad.max()))
    finite_ok = bool(np.isfinite(tgt).all() and np.isfinite(max_d))

    # ---- 探测器噪声 ----
    clean = ctx.place(np.zeros((cfg.image_size, cfg.image_size), np.float32), spec_in)
    clean *= gain
    read_e = rng.uniform(*cfg.read_noise_e)
    noisy = rng.poisson(clean + cfg.background_e).astype(np.float32)
    noisy += rng.normal(0.0, read_e, noisy.shape).astype(np.float32)
    sat = float((noisy >= cfg.full_well_e).mean())
    img = np.clip(noisy / cfg.full_well_e, 0.0, 1.0).astype(np.float32)

    # ---- 统计：格内光通量、光斑峰值信噪比、缺失判定 ----
    noise_sigma = math.sqrt(cfg.background_e + read_e ** 2) / cfg.full_well_e
    _, clean_flux = _cell_centroids(clean / cfg.full_well_e, ctx)
    flux = clean_flux / (g * ctx.f0_e / cfg.full_well_e)      # 相对标称
    peak_snr = ctx.gather_cells(img).max((1, 2)) / noise_sigma
    missing = dropped | (flux < cfg.missing_thresh) | (peak_snr < cfg.missing_snr)

    # ---- 基线重心法（扣噪声底）----
    floor = (cfg.background_e + 3.0 * read_e) / cfg.full_well_e
    cog_input, _ = _cell_centroids(np.clip(img - floor, 0.0, None), ctx)

    inten = np.abs(E) ** 2
    pm = ctx.pupil[ctx.off:ctx.off + cfg.image_size,
                   ctx.off:ctx.off + cfg.image_size] > 0
    ii = inten[pm]
    stats = dict(
        **prop_info,
        sigma_i2=float(ii.var() / (ii.mean() ** 2 + 1e-12)),
        flux_mean=float(flux.mean()), flux_std=float(flux.std()),
        flux_min=float(flux.min()), flux_max=float(flux.max()),
        flux_p05=float(np.percentile(flux, 5)),
        flux_p95=float(np.percentile(flux, 95)),
        peak_snr_median=float(np.median(peak_snr)),
        peak_snr_p10=float(np.percentile(peak_snr, 10)),
        n_missing=int(missing.sum()), n_dropped=int(dropped.sum()),
        max_disp_px=float(disp.max()), max_grad_disp_px=float(disp_grad.max()),
        rms_disp_px=float(np.sqrt((disp ** 2).mean())),
        saturated_frac=sat, exposure=float(g), read_noise_e=float(read_e),
        tries=attempt + 1, disp_relaxed=False,
    )
    sample = dict(input=img, target=tgt.astype(np.float32),
                  flux=flux.astype(np.float32), missing=missing,
                  centroid=centroid, cog_input=cog_input, slope=slope,
                  stats=stats)
    return sample, max_d, finite_ok




def _simulate_once(rng, cfg, ctx, attempt):
    """BPM 传播一帧湍流场并渲染成哈特曼样本。"""
    E, info = _propagate_field(rng, cfg, ctx)
    return _render_field_sample(E, rng, cfg, ctx, attempt, info)


def simulate_from_phase(phi, extent=4.8, seed=0, cfg=None, amplitude=None):
    """由给定外部相位屏生成一对哈特曼去噪补全样本（用于与其他波前链路严格同源对比）。

    Args:
        phi:       [P, P] 相位分布（单位 rad），定义在归一化光瞳坐标 x, y ∈ [-extent, extent]
                   的均匀方形网格上（光瞳半径 = 1.0，与 `TurbulencePhaseScreen` 的 `X/Y` 一致）。
        extent:    `phi` 网格覆盖的视场半宽（光瞳半径归一化为 1）。
        seed:      探测器噪声、dropout 与曝光抖动的随机种子。
        cfg:       `ShackSimConfig`；None 时用默认配置。
        amplitude: 可选 [P, P] 振幅分布（与 `phi` 同网格）；None 表示均匀振幅纯相位屏。

    Returns:
        与 `simulate_sample` 同结构的 dict（`input/target/slope/missing/cog_input/...`），
        其中 `slope` 由截入各子孔径的局部复场差分相位梯度计算，单位为 rad / 归一化光瞳半径。
    """
    from scipy.ndimage import map_coordinates

    cfg = cfg or ShackSimConfig()
    ctx = get_context(cfg)
    rng = np.random.default_rng(int(seed))
    phi = np.asarray(phi, dtype=np.float64)
    P = phi.shape[0]

    H_img = cfg.image_size
    c_img = ctx.n / 2.0
    yy, xx = np.mgrid[0:H_img, 0:H_img]
    # 与 _propagate_field 中心裁剪一致：大网格像素索引 = ctx.off + idx + 0.5 对应坐标 (idx_grid + 0.5 - c)
    xx_px = (ctx.off + xx + 0.5) - c_img
    yy_px = (ctx.off + yy + 0.5) - c_img
    R_px = ctx.layout["pupil_radius_px"]
    u_x, u_y = xx_px / R_px, yy_px / R_px

    # 归一化坐标 u ∈ [-extent, extent] 映射到 phi 像素坐标（linspace(-extent, extent, P)）
    gx = (u_x + extent) * (P - 1.0) / (2.0 * extent)
    gy = (u_y + extent) * (P - 1.0) / (2.0 * extent)
    phi_interp = map_coordinates(phi, [gy, gx], order=1, mode="nearest")
    pm = ctx.pupil[ctx.off:ctx.off + H_img, ctx.off:ctx.off + H_img]
    if amplitude is not None:
        amp_interp = map_coordinates(np.asarray(amplitude, dtype=np.float64), [gy, gx],
                                     order=1, mode="nearest")
        amp_interp = amp_interp * pm
    else:
        amp_interp = pm.astype(np.float64)
    E = (amp_interp * np.exp(1j * phi_interp)).astype(np.complex64)
    info = dict(d_over_r0=0.0, pupil_over_r0=0.0, fresnel_px=0.0, r0_px=0.0,
                z_px=0.0, sigma_r2=0.0, external_phase=True)
    sample, max_d, _ = _render_field_sample(E, rng, cfg, ctx, 0, info)
    sample["stats"]["max_total_disp_px"] = float(max_d)
    return sample


def simulate_sample(seed, cfg=None):
    """生成一个样本。

    Returns:
        dict:
            input      [H, W] float32  含闪烁 / 缺失 / 噪声的哈特曼图，读数 ∈ [0, 1]
            target     [H, W] float32  仅相位、完整、光通量理想的哈特曼图
            flux       [N]    float32  输入各子孔径格内光通量比（相对标称，无噪声）
            missing    [N]    bool     缺失子孔径（光斑淹没在噪声里 / 光通量过低 / 死格）
            centroid   [N, 2] float32  目标光斑质心（相对格子中心，像素）
            cog_input  [N, 2] float32  直接对输入图做重心法的质心（基线）
            slope      [N, 2] float32  子孔径平均相位梯度 (gx, gy)，单位 rad / 归一化光瞳半径
            stats      dict           湍流与缺失统计

    位移上限：优先返回 ``max_disp_px`` 以内的样本；连续 ``max_tries`` 次都超限时返回
    位移最小的一帧并标记 ``stats['disp_relaxed']=True``，避免批量生成缓存或训练时崩溃。
    """
    cfg = cfg or ShackSimConfig()
    ctx = get_context(cfg)
    rng = np.random.default_rng(int(seed))

    best = None
    n_try = max(1, int(cfg.max_tries))
    for attempt in range(n_try):
        sample, max_d, finite_ok = _simulate_once(rng, cfg, ctx, attempt)
        if not finite_ok:
            continue
        sample["stats"]["tries"] = attempt + 1
        if max_d <= cfg.max_disp_px:
            return sample
        if best is None or max_d < best[0]:
            best = (max_d, sample)

    if best is not None:
        s = best[1]
        s["stats"]["disp_relaxed"] = True
        s["stats"]["tries"] = n_try
        return s
    # 理论上仅在全部尝试都数值异常（NaN/Inf）时到达；重播固定 seed 做无位移兜底
    raise RuntimeError(f"seed={seed}: 仿真连续 {n_try} 次出现非有限数值，请检查湍流/曝光参数")


# ===========================================================================
# 统计汇总
# ===========================================================================
def summarize_stats(stats_list):
    """把逐样本统计汇总成数据集级统计。"""
    keys = [k for k in stats_list[0] if isinstance(stats_list[0][k], (int, float))]
    out = {"n_samples": len(stats_list)}
    for k in keys:
        v = np.asarray([s[k] for s in stats_list], dtype=np.float64)
        out[k] = dict(mean=float(v.mean()), std=float(v.std()),
                      min=float(v.min()), p05=float(np.percentile(v, 5)),
                      p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)),
                      max=float(v.max()))
    return out


def _worker(args):
    seed, cfg = args
    return simulate_sample(seed, cfg)["stats"]


def _worker_sample(args):
    seed, cfg = args
    s = simulate_sample(seed, cfg)
    return s["input"], s["target"], s["stats"]


def main():
    import multiprocessing as mp

    p = argparse.ArgumentParser(description="强闪烁哈特曼仿真：统计与抽样")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="并行进程数，0 = 自动")
    p.add_argument("--stats", type=str, default=None, help="统计 JSON 输出路径")
    p.add_argument("--save_dir", type=str, default=None, help="抽样图输出目录")
    p.add_argument("--n_save", type=int, default=4)
    args = p.parse_args()

    cfg = ShackSimConfig()
    jobs = [(args.seed * 1_000_003 + i, cfg) for i in range(args.n)]
    workers = args.workers or min(os.cpu_count() or 1, 8)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        with mp.Pool(workers) as pool:
            outs = pool.map(_worker_sample, jobs[:args.n_save])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for i, (img, tgt, st) in enumerate(outs):
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            ax[0].imshow(img, cmap="gray", vmin=0, vmax=0.6)
            ax[0].set_title("input (scintillation / missing / noise)")
            ax[1].imshow(tgt, cmap="gray", vmin=0, vmax=0.6)
            ax[1].set_title("target (phase-only, complete)")
            ax[2].imshow(np.clip(img - tgt, -0.3, 0.3), cmap="RdBu_r")
            ax[2].set_title("input - target")
            for a in ax:
                a.axis("off")
            plt.suptitle(f"d/r0={st['d_over_r0']:.2f}  r_F={st['fresnel_px']:.2f}px  "
                         f"sigma_R2={st['sigma_r2']:.2f}  sigma_I2={st['sigma_i2']:.2f}  "
                         f"missing={st['n_missing']}/148")
            plt.tight_layout()
            plt.savefig(os.path.join(args.save_dir, f"sample_{i}.png"), dpi=150)
            plt.close()
        print(f">>> 抽样图已保存至 {args.save_dir}")
        jobs = jobs[args.n_save:]
        with mp.Pool(workers) as pool:
            stats_list = pool.map(_worker, jobs) if jobs else []
        stats_list = [o[2] for o in outs] + stats_list
    else:
        with mp.Pool(workers) as pool:
            stats_list = pool.map(_worker, jobs)

    summary = summarize_stats(stats_list)
    txt = json.dumps(summary, indent=2, ensure_ascii=False)
    print(txt)
    if args.stats:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats)), exist_ok=True)
        with open(args.stats, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print(f">>> 统计已保存: {args.stats}")


if __name__ == "__main__":
    main()
