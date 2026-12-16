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
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import fft as sfft

from models.hartmann_geometry import build_subap_pixel_layout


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
    spot_fwhm_px: float = 3.0             # 衍射极限光斑 FWHM（像素）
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
        if abs(self.cell_px * self.spot_fwhm_px - round(self.cell_px * self.spot_fwhm_px)) > 1e-6:
            raise ValueError("cell_px * spot_fwhm_px 必须为整数（探测器像素采样）")
        m = int(round(self.cell_px * self.spot_fwhm_px))
        if (m - self.cell_px) % 2 != 0 or m < self.cell_px:
            raise ValueError("cell_px * spot_fwhm_px 必须 ≥ cell_px 且与 cell_px 同奇偶")


# ===========================================================================
# 预计算常量（按配置缓存，DataLoader worker 内复用）
# ===========================================================================
class _SimContext:
    def __init__(self, cfg):
        self.cfg = cfg
        self.layout = build_subap_pixel_layout(cfg.num_subap, cfg.cell_px,
                                               cfg.image_size, cfg.outer_radius)
        L = self.layout
        self.M = int(round(cfg.cell_px * cfg.spot_fwhm_px))      # 子孔径 FFT 尺寸
        self.o = (self.M - cfg.cell_px) // 2                     # 子场在 FFT 网格中的偏移
        self.lambda_px = cfg.cell_px / cfg.d_over_lambda
        self.diameter_px = 2.0 * L["pupil_radius_px"]

        # 有效子孔径的像素位置
        rows, cols = np.where(L["token_index_map"] >= 0)
        order = L["token_index_map"][rows, cols]
        inv = np.argsort(order)
        self.y0 = (rows[inv] * cfg.cell_px).astype(np.int64)
        self.x0 = (cols[inv] * cfg.cell_px).astype(np.int64)
        self.cx = self.x0 + cfg.cell_px // 2                     # 格子中心（像素边界坐标）
        self.cy = self.y0 + cfg.cell_px // 2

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

        # 探测器像素孔径 / 残差像差：焦平面（探测器平面）上的高斯模糊传递函数
        f = np.fft.fftfreq(self.M)
        fx, fy = np.meshgrid(f, f, indexing="xy")
        self.blur_tf = np.exp(-2.0 * (math.pi * cfg.sigma_blur_px) ** 2
                              * (fx ** 2 + fy ** 2)).astype(np.float32)

        # 半像素移位：让零频落在两个像素之间（格子中心 = 像素边界），无位移光斑质心恰为 0
        k = np.arange(self.M)
        self.half_bin = np.exp(1j * math.pi * (k[:, None] + k[None, :]) / self.M).astype(np.complex64)

        # 标称（无像差）光斑峰值 → 标称子孔径光通量（光电子）
        ref = self.cell_spectra(np.ones((cfg.cell_px, cfg.cell_px), np.complex64)[None])[0]
        self.peak_ref = float(ref.max())                           # 均匀振幅子场的焦平面峰值
        self.f0_e = cfg.peak_e * (cfg.cell_px ** 2) / self.peak_ref  # 标称子孔径光通量

    # -- 子孔径 → 焦平面强度（未归一化，Σ = 子场能量） --
    def cell_spectra(self, patches):
        """patches [K, cell_px, cell_px] → 焦平面强度 [K, M, M]（已含探测器模糊）。

        1 个探测器像素 = 1 个频谱 bin（bin 间距 = 1/M 周/像素 = 1/(cell_px·FWHM_px)）。
        """
        c = self.cfg.cell_px
        buf = np.zeros((len(patches), self.M, self.M), np.complex64)
        buf[:, self.o:self.o + c, self.o:self.o + c] = patches
        S = sfft.fft2(buf * self.half_bin[None])
        S = np.fft.fftshift(S, axes=(-2, -1))
        I = (S.real ** 2 + S.imag ** 2) * (1.0 / self.M ** 2)
        if self.cfg.sigma_blur_px > 0:
            I = sfft.ifft2(sfft.fft2(I) * self.blur_tf[None]).real
        return np.clip(I, 0.0, None).astype(np.float32)

    def center_cell(self, specs):
        """取焦平面强度块的中心 cell_px×cell_px（= 该子孔径自己的格子）。"""
        c = self.cfg.cell_px
        return specs[:, self.o:self.o + c, self.o:self.o + c]

    def gather_cells(self, field):
        c = self.cfg.cell_px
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


_CTX_CACHE = {}


def get_context(cfg):
    key = tuple(sorted(asdict(cfg).items()))
    if key not in _CTX_CACHE:
        _CTX_CACHE[key] = _SimContext(cfg)
    return _CTX_CACHE[key]


# ===========================================================================
# 单样本仿真
# ===========================================================================
def _log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _cell_centroids(img, ctx):
    """各子孔径区域内的强度质心（相对格子中心，像素）。"""
    c = ctx.cfg.cell_px
    ar = np.arange(c) + 0.5 - c / 2.0
    cells = ctx.gather_cells(img.astype(np.float32))             # [K, c, c]
    tot = cells.sum((1, 2))
    cx = (cells.sum(1) * ar[None]).sum(1) / np.maximum(tot, 1e-12)
    cy = (cells.sum(2) * ar[None]).sum(1) / np.maximum(tot, 1e-12)
    return np.stack([cx, cy], 1).astype(np.float32), tot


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
            stats      dict           湍流与缺失统计
    """
    cfg = cfg or ShackSimConfig()
    ctx = get_context(cfg)
    rng = np.random.default_rng(int(seed))
    c = cfg.cell_px
    n = ctx.n

    for attempt in range(cfg.max_tries):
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

        # ---- 接收场 → 输入图（整块放置，散射光落入相邻格）----
        patches = ctx.gather_cells(E)
        if cfg.dropout_prob > 0:
            dropped = rng.random(len(patches)) < cfg.dropout_prob
            patches = patches * (~dropped)[:, None, None]
        else:
            dropped = np.zeros(len(patches), bool)
        spec_in = ctx.cell_spectra(patches)

        # ---- 仅相位目标图：只保留本格，格内光通量严格等于标称值 ----
        spec_tgt = ctx.center_cell(
            ctx.cell_spectra(np.exp(1j * np.angle(patches)).astype(np.complex64)))
        spec_tgt = spec_tgt * (float(c * c)
                               / np.maximum(spec_tgt.sum((1, 2)), 1e-12))[:, None, None]

        g = rng.uniform(*cfg.flux_jitter)
        gain = g * ctx.f0_e / float(c * c)
        tgt = ctx.place(np.zeros((cfg.image_size, cfg.image_size), np.float32), spec_tgt)
        tgt *= gain / cfg.full_well_e
        centroid, tgt_flux = _cell_centroids(tgt, ctx)
        disp = np.hypot(centroid[:, 0], centroid[:, 1])
        if not (disp.max() <= cfg.max_disp_px and np.isfinite(tgt).all()):
            continue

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
            d_over_r0=d_over_r0, pupil_over_r0=ctx.diameter_px / r0,
            fresnel_px=fresnel, r0_px=r0, z_px=z, sigma_r2=sigma_r2,
            sigma_i2=float(ii.var() / (ii.mean() ** 2 + 1e-12)),
            flux_mean=float(flux.mean()), flux_std=float(flux.std()),
            flux_min=float(flux.min()), flux_max=float(flux.max()),
            flux_p05=float(np.percentile(flux, 5)),
            flux_p95=float(np.percentile(flux, 95)),
            peak_snr_median=float(np.median(peak_snr)),
            peak_snr_p10=float(np.percentile(peak_snr, 10)),
            n_missing=int(missing.sum()), n_dropped=int(dropped.sum()),
            max_disp_px=float(disp.max()),
            rms_disp_px=float(np.sqrt((disp ** 2).mean())),
            saturated_frac=sat, exposure=float(g), read_noise_e=float(read_e),
            tries=attempt + 1,
        )
        return dict(input=img, target=tgt.astype(np.float32),
                    flux=flux.astype(np.float32), missing=missing,
                    centroid=centroid, cog_input=cog_input, stats=stats)

    raise RuntimeError(f"seed={seed}: 连续 {cfg.max_tries} 次采样都超出位移约束")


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
