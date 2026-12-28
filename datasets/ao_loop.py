# -*- coding: utf-8 -*-
"""PSF→斜率任务的 AO 闭环校正过程仿真器（用于仿真预训练与微调抗遗忘回放）。

物理链路（所有相位/波前系数内部统一用「波长 λ 的倍数 waves」表示）：

    入射残余波前系数  r = a_atm - a_dm + a_ncpa          [B, K]（waves）
    物理残余相位      φ_res = 2π * Σ_k r_k Z_k            [B, H, W]（rad）

  - `a_atm`：随时间 AR(1) 演化的湍流像差（默认剔除 piston 与 tip/tilt，与部署端光斑
    质心归中消除整体平移的物理口径一致）；
  - `a_dm`：变形镜（DM）实际施加的补偿相位，由内部积分指令 `d_cmd` 经非理想响应矩阵
    `R_dm`（模态增益不均、模态间串扰、可选极性反接误差）映射后，再过**单模态行程限幅**
    与**总 RMS 行程限幅**（饱和削顶），积分器内部带防 windup 缩放；
  - `a_ncpa`：非共路静态像差（NCPA）/ 装调偏置。

斜率监督标签始终取**真实残余波前** `r` 的子孔径平均相位梯度：
    slopes = r @ G.T  （与 `compute_slope_labels` 完全等价，`[x0, y0, x1, y1, ...]`）
网络输入则完全由同一个 `φ_res` 经衍射 FFT 生成在焦 / 离焦 PSF 对（物理自洽：
模型看到的是「残余像差 + DM 作用后」的光斑，学习输出「此刻真实的子孔径斜率」）。

闭环状态类别 `regimes`（每帧一个标签，用于配比采样与分状态评估）：
    static      静态未闭环 / 含随机 DM 非平面基底相位的畸变帧
    converging  收敛过程中的部分校正态（低/中增益积分控制）
    overshoot   过校正与振荡态（预置过校正 DM 形状、超调增益，残余符号可反转）
    diverging   发散过程中的未饱和增长态（高增益失稳或负增益反极性控制）
    saturated   DM 行程饱和削顶态（积分 windup 下镜面相位被限幅截断）
    transient   闭环中途突发 DM 指令跳变 / 扰动后的瞬态帧

相机成像域随机化（缩小仿真与真实设备差距）：离焦量抖动、两通道独立 Gaussian 离焦/MTF 模糊、
曝光增益变化、背景杂光与缓变梯度、读出噪声与光子散粒噪声、质心归中后的残余偏移。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from models.hartmann_geometry import build_circular_subap_coords, grid_spacing_from_coords

from .hartmann import center_psf
from .simulate import TurbulencePhaseScreen, _r_energy


REGIME_NAMES = ("static", "converging", "overshoot", "diverging", "saturated", "transient")

REGIME_LABEL_ZH = {
    "static": "静态/含DM基底",
    "converging": "收敛过程",
    "overshoot": "过校正振荡",
    "diverging": "发散未饱和",
    "saturated": "DM行程饱和",
    "transient": "突发跳变瞬态",
}


@dataclass
class AOClosedLoopConfig:
    """闭环 AO 仿真与域随机化参数（所有波长量单位均为 λ，相位量单位 rad）。"""

    # 几何与衍射
    image_size: int = 256
    extent: float = 4.8
    n_max: int = 7
    num_subap: int = 148
    defocus: float = 4.0
    defocus_jitter: float = 0.12
    wavefront_rms_waves: float = 0.4

    # DM 非理想特性与行程限制（waves）
    dm_n_min: int = 2
    dm_n_max: int = 6
    dm_include_tilt: bool = False
    dm_gain_min: float = 0.85
    dm_gain_max: float = 1.18
    dm_crosstalk: float = 0.04
    stroke_per_mode: float = 0.30          # 单模态 DM 相位幅值上限（0 关闭）
    stroke_total_rms: float = 0.90         # DM 相位总模态 L2 范数上限（0 关闭）
    dm_init_rms: float = 0.25              # 静态样本随机 DM 基底相位的总 L2 范数
    dm_windup_rms: float = 2.50            # 积分器内部指令范数上限（防无限 windup）

    # 大气演化与 NCPA
    atm_correlation: tuple = (0.80, 0.98)   # 每步 AR(1) 相关系数范围
    ncpa_rms_waves: float = 0.03           # 非共路静态像差总 L2 范数

    # 闭环策略参数（决定数据轨迹动力学）
    steps_per_episode: int = 10
    g_conv: tuple = (0.25, 0.70)
    g_over: tuple = (1.0, 1.85)
    g_div: tuple = (2.0, 3.6)
    div_neg_gain_prob: float = 0.25         # 发散策略中负增益（极性反接）比例
    dm_polarity_error_prob: float = 0.12    # 单模态增益反接概率（DM 标定错误的典型来源）
    loop_sens_noise: float = 0.10           # 驱动轨迹的内部模拟传感器相对噪声（标签本身无噪声）
    transient_amp: float = 0.40             # 突发 DM 指令跳变的总 L2 幅值（waves）

    # 默认训练配比（可在 `regime_weights` 局部覆盖）
    regime_weights: dict = field(default_factory=lambda: {
        "static": 0.15, "converging": 0.30, "overshoot": 0.20,
        "diverging": 0.15, "saturated": 0.10, "transient": 0.10,
    })

    # 相机成像域随机化
    noise_std: float = 0.004                # 平均读出噪声标准差（相对峰值 1）
    shot_noise: float = 0.012               # 散粒噪声系数
    bg_max: float = 0.04                    # 最大背景杂光强度（占峰值比例）
    exposure_min: float = 0.85              # 峰值归一化后的曝光增益下限
    exposure_max: float = 1.15
    blur_sigma_max: float = 0.45            # 单通道额外高斯模糊最大 σ（像素）
    shift: bool = True                      # 归中前的随机整体漂移
    center: bool = True                     # 与部署端一致的质心归中
    center_thr: float = 0.05
    center_residual_px: float = 0.5         # 归中后的残余亚像素偏移上限

    def __post_init__(self):
        w = {
            "static": 0.15, "converging": 0.30, "overshoot": 0.20,
            "diverging": 0.15, "saturated": 0.10, "transient": 0.10,
        }
        w.update(dict(self.regime_weights or {}))
        unknown = set(w) - set(REGIME_NAMES)
        if unknown:
            raise ValueError(f"未知闭环状态类别: {sorted(unknown)}，可选 {list(REGIME_NAMES)}")
        self.regime_weights = w
        self.atm_correlation = tuple(self.atm_correlation)
        self.g_conv = tuple(self.g_conv)
        self.g_over = tuple(self.g_over)
        self.g_div = tuple(self.g_div)
        if self.g_over == (0.95, 1.70):
            self.g_over = (1.0, 1.85)


# ---------------------------------------------------------------------------
# 可微/矢量化成像与几何辅助
# ---------------------------------------------------------------------------
def _bilinear_shift2d(img, dy, dx):
    """亚像素平移（目标 (y,x) 取源 (y-dy, x-dx)），越界补 0。与 `center_psf` 同约定。"""
    h, w = img.shape
    yy = np.arange(h, dtype=np.float64) - float(dy)
    xx = np.arange(w, dtype=np.float64) - float(dx)
    y0 = np.floor(yy).astype(np.int64)
    x0 = np.floor(xx).astype(np.int64)
    ay = (yy - y0).astype(np.float32)
    ax = (xx - x0).astype(np.float32)
    out = np.zeros_like(img, dtype=np.float32)
    for y_off, wy in ((0, 1.0 - ay), (1, ay)):
        yi = np.clip(y0 + y_off, 0, h - 1)
        y_ok = ((y0 + y_off) >= 0) & ((y0 + y_off) < h)
        for x_off, wx in ((0, 1.0 - ax), (1, ax)):
            xi = np.clip(x0 + x_off, 0, w - 1)
            x_ok = ((x0 + x_off) >= 0) & ((x0 + x_off) < w)
            tap = img[yi[:, None], xi[None, :]]
            wt = wy[:, None] * wx[None, :]
            out += np.where(y_ok[:, None] & x_ok[None, :], tap * wt, 0.0)
    return out.astype(np.float32)


def _batch_psf(phi_rad, pupil, extra_phase=None, pad=2, chunk=32):
    """矢量化计算残余相位对应的 PSF（峰值归一化到 1，使用 torch 多线程 FFT）。

    Args:
        phi_rad:      [B, H, W] 相位（rad）
        pupil:        [H, W] float32 光瞳掩膜
        extra_phase:  None 或 [B, H, W]（或 [H, W]）附加相位（离焦）
    Returns:
        numpy float32 [B, H, W] 强度图
    """
    phi_rad = np.asarray(phi_rad, dtype=np.float32)
    b, h, w = phi_rad.shape
    out = np.empty((b, h, w), dtype=np.float32)
    pupil_t = torch.from_numpy(pupil.astype(np.float32))[None]
    for s in range(0, b, chunk):
        p = torch.from_numpy(phi_rad[s:s + chunk])
        if extra_phase is not None:
            ep = torch.from_numpy(np.asarray(extra_phase, dtype=np.float32))
            p = p + (ep[None] if ep.ndim == 2 else ep[s:s + chunk])
        field = pupil_t * torch.exp(1j * p)
        f = torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(field, dim=(-2, -1)), s=(h * pad, w * pad)),
            dim=(-2, -1))
        inten = f.real ** 2 + f.imag ** 2
        if pad > 1:
            n_b = p.shape[0]
            inten = inten.reshape(n_b, h, pad, w, pad).mean(dim=(2, 4))
        inten = inten / (inten.amax(dim=(1, 2), keepdim=True) + 1e-12)
        out[s:s + chunk] = inten.numpy().astype(np.float32)
    return out


def _apply_gaussian_blur_batch(img_batch, sigma_batch, max_kernel_sigma=None):
    """对强度批次逐样本施加高斯模糊（σ 单位像素，可为 0），用分组可分离卷积实现。"""
    import torch.nn.functional as F
    b, h, w = img_batch.shape
    sigma = np.asarray(sigma_batch, dtype=np.float32).reshape(-1)
    ksig = float(sigma.max()) if max_kernel_sigma is None else max(float(sigma.max()), float(max_kernel_sigma))
    rad = max(1, int(math.ceil(3.0 * max(ksig, 1e-3))))
    x = torch.from_numpy(np.ascontiguousarray(img_batch, dtype=np.float32))[None]  # [1, B, H, W]
    coords = torch.arange(-rad, rad + 1, dtype=torch.float32)[None, :]   # [1, L]
    sig_t = torch.from_numpy(np.maximum(sigma, 1e-6))[:, None]           # [B, 1]
    kern = torch.exp(-0.5 * (coords / sig_t) ** 2)
    kern = kern / kern.sum(dim=1, keepdim=True)                          # [B, L]
    kx = kern[:, None, None, :].expand(b, 1, 1, 2 * rad + 1).contiguous()
    ky = kern[:, None, :, None].expand(b, 1, 2 * rad + 1, 1).contiguous()
    y = F.conv2d(x, kx, padding=(0, rad), groups=b)
    y = F.conv2d(y, ky, padding=(rad, 0), groups=b)
    return torch.clamp(y, min=0.0)[0].numpy().astype(np.float32)


def _largest_remainder_counts(n, weights):
    """按权重把整数 n 拆成各项非负整数，保证总和恰好等于 n。"""
    keys = list(weights.keys())
    vals = np.asarray([max(0.0, float(weights[k])) for k in keys], dtype=np.float64)
    if vals.sum() <= 0:
        raise ValueError("regime_weights 总和必须大于 0")
    raw = vals / vals.sum() * int(n)
    base = np.floor(raw).astype(np.int64)
    rem = int(n) - int(base.sum())
    order = np.argsort(-(raw - base))
    for i in range(rem):
        base[order[i]] += 1
    return {k: int(v) for k, v in zip(keys, base)}


class AOLoopSimulator:
    """闭环 AO + DM 相位仿真器（可重复生成训练池、回放池与闭环压力测试集）。"""

    def __init__(self, cfg: AOClosedLoopConfig | None = None, seed=0):
        self.cfg = cfg or AOClosedLoopConfig()
        cfg = self.cfg
        self.tp = TurbulencePhaseScreen(
            image_size=cfg.image_size, extent=cfg.extent, n_max=cfg.n_max,
            wavefront_rms_waves=cfg.wavefront_rms_waves, seed=seed)
        self.coords = build_circular_subap_coords(cfg.num_subap)
        self.sub_radius = 0.5 * grid_spacing_from_coords(self.coords)
        # 局部导入避免与 metrics.wavefront（其内部 import datasets.simulate）产生包级循环依赖
        from metrics.wavefront import ZernikeSlopeBasis
        self.basis = ZernikeSlopeBasis(
            self.coords, n_max=cfg.n_max, image_size=cfg.image_size,
            extent=cfg.extent, sub_radius=self.sub_radius)
        self.K = self.basis.G.shape[1]
        self.mode_n = self.basis.mode_n
        self.names = self.basis.names
        self.modes = self.basis.modes_grid().reshape(self.K, -1).astype(np.float32)
        self.modes_hw = self.basis.modes_grid()
        self.pupil = self.tp.pupil.astype(np.float32)
        rho2 = np.minimum(self.tp.rho, 1.0) ** 2
        self._defocus_shape = (2.0 * rho2 - 1.0).astype(np.float32)
        self.pupil_mask_nontilt = ~np.isin(self.mode_n, (0, 1))

        # 可控 DM 模态与重构器（只把可控模态反馈进 DM，防止高阶不可控模态噪声放大）
        ctrl = (self.mode_n >= cfg.dm_n_min) & (self.mode_n <= cfg.dm_n_max)
        if not cfg.dm_include_tilt:
            ctrl &= (self.mode_n != 1)
        self.ctrl_mask = ctrl
        self.ctrl_cols = np.flatnonzero(ctrl).astype(np.int64)
        self.R_recon, _ = self.basis.modal_reconstructor(ctrl)   # [N_ctrl, 2N]

        # 噪声/平移余量（与 simulate.py 同思路）
        rng = np.random.default_rng(seed + 999)
        probes = []
        for _ in range(3):
            a = self._sample_atm(1, rng)[0]
            phi = self._phase_rad_from_coefs(a)
            probes.append(max(
                _r_energy(_batch_psf(phi[None], self.pupil)[0]),
                _r_energy(_batch_psf(phi[None], self.pupil, cfg.defocus * self._defocus_shape)[0])))
        self.shift_lim = max(1, int(cfg.image_size // 2 - max(probes) * 1.05 - 3))

    # ---- 相位与系数基本换算 ----
    def _phase_rad_from_coefs(self, coefs):
        c = np.asarray(coefs, dtype=np.float64)
        h = self.cfg.image_size
        return (2.0 * math.pi * (c @ self.modes)).reshape(c.shape[:-1] + (h, h)).astype(np.float32)

    def coefs_to_slopes(self, coefs_waves):
        """[B, K] 波前系数（λ）→ [B, 2N] 子孔径平均斜率（rad/单位长度）。"""
        c = np.asarray(coefs_waves, dtype=np.float64).copy()
        c[:, self.mode_n == 0] = 0.0
        return self.basis.slopes_from_coefs(c).astype(np.float32)

    def _sample_atm(self, n, rng):
        """采样 Kolmogorov 权重分布的大气像差（waves，不含 piston/tilt）。"""
        z = rng.normal(size=(n, self.K))
        a = z * self.tp._w[None, :].astype(np.float64) * self.cfg.wavefront_rms_waves
        a[:, self.mode_n == 0] = 0.0
        a[:, self.mode_n == 1] = 0.0
        return a

    def _sample_ncpa(self, n, rng):
        if self.cfg.ncpa_rms_waves <= 0:
            return np.zeros((n, self.K), dtype=np.float64)
        z = rng.normal(size=(n, self.K)) * self.pupil_mask_nontilt[None, :]
        norm = np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
        return z / norm * self.cfg.ncpa_rms_waves

    def _sample_dm_matrix(self, n, rng, polarity_error_prob=None):
        """非理想 DM 响应矩阵 [B, K, K]：dm[m] = Σ_k R[b,m,k] d_cmd[k]。"""
        cfg = self.cfg
        if polarity_error_prob is None:
            polarity_error_prob = cfg.dm_polarity_error_prob
        R = np.zeros((n, self.K, self.K), dtype=np.float64)
        gains = rng.uniform(cfg.dm_gain_min, cfg.dm_gain_max, size=(n, self.K))
        # 串扰项（标准差 = dm_crosstalk）
        cross = rng.normal(0.0, cfg.dm_crosstalk, size=(n, self.K, self.K))
        cross *= self.ctrl_mask[None, :, None] * self.ctrl_mask[None, None, :]
        # 对角占优，去掉对角串扰后加增益
        idx = np.arange(self.K)
        cross[:, idx, idx] = 0.0
        R[:] = cross
        R[:, idx, idx] = np.where(self.ctrl_mask[None, :], gains, 0.0)
        # 少量单模态极性反接（DM 标定错误 → 该模态越控越发散）
        if polarity_error_prob > 0:
            for b in range(n):
                if rng.random() < polarity_error_prob:
                    c = int(self.ctrl_cols[rng.integers(0, len(self.ctrl_cols))])
                    R[b, c, c] *= -1.0
        return R

    def apply_dm(self, d_cmd, R_dm):
        """积分指令 → 实际镜面补偿相位（响应矩阵 + 行程限幅）。

        Returns:
            a_dm: [B, K] 实际施加到波前上的补偿相位系数（waves），残余里以 `a_atm - a_dm` 相减
            saturated: [B] bool 本帧是否发生行程限幅（削顶）
        """
        cfg = self.cfg
        a = np.einsum("bmk,bk->bm", R_dm, d_cmd)
        a *= self.ctrl_mask[None, :]
        sat = np.zeros(len(d_cmd), dtype=bool)
        if cfg.stroke_per_mode > 0:
            clipped = np.clip(a, -cfg.stroke_per_mode, cfg.stroke_per_mode)
            sat |= np.any(np.abs(clipped - a) > 1e-9, axis=1)
            a = clipped
        if cfg.stroke_total_rms > 0:
            norm = np.linalg.norm(a, axis=1)
            scale = np.minimum(1.0, cfg.stroke_total_rms / (norm + 1e-12))
            sat |= (scale < 1.0 - 1e-9)
            a = a * scale[:, None]
        return a, sat

    # ---- 单策略并行闭环轨迹生成 ----
    def run_episode_pool(self, policy, n_episodes, rng, steps=None):
        """并行仿真 `n_episodes` 条闭环轨迹，返回逐步帧记录列表（每条记录为一帧数组切片）。"""
        cfg = self.cfg
        steps = int(steps or cfg.steps_per_episode)
        a_atm0 = self._sample_atm(n_episodes, rng)
        a_atm = a_atm0.copy()
        ncpa = self._sample_ncpa(n_episodes, rng)
        pol_err = 0.0 if policy == "static" else cfg.dm_polarity_error_prob
        R_dm = self._sample_dm_matrix(n_episodes, rng, pol_err)
        d_cmd = np.zeros((n_episodes, self.K), dtype=np.float64)

        if policy == "static":
            # 一半镜面平（d=0），一半带随机非平面 DM 基底相位
            has_base = (rng.random(n_episodes) < 0.5).astype(np.float64)
            d0 = rng.normal(size=(n_episodes, self.K)) * self.ctrl_mask[None, :]
            d0 = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-12) * cfg.dm_init_rms
            d_cmd = d0 * has_base[:, None]
            corr_ar = np.ones(n_episodes)
            gain = np.zeros(n_episodes)
        elif policy == "converging":
            gain = rng.uniform(cfg.g_conv[0], cfg.g_conv[1], size=n_episodes)
            corr_ar = rng.uniform(cfg.atm_correlation[0], cfg.atm_correlation[1], size=n_episodes)
        elif policy == "overshoot":
            # 50% 预置已经施加过头的 DM 校正（残余部分反号），其余从部分校正开始 + 超调增益
            pre = rng.uniform(0.6, 2.3, size=(n_episodes, 1)) * (rng.random((n_episodes, 1)) < 0.60)
            d_cmd = a_atm * self.ctrl_mask[None, :] * pre
            gain = rng.uniform(cfg.g_over[0], cfg.g_over[1], size=n_episodes)
            corr_ar = rng.uniform(max(cfg.atm_correlation[0], 0.85), cfg.atm_correlation[1], size=n_episodes)
        elif policy == "div_sat":
            # 高增益失稳 + 25% 概率整体增益反接；同时产出 diverging 与 saturated 帧
            gain = rng.uniform(cfg.g_div[0], cfg.g_div[1], size=n_episodes)
            neg = rng.random(n_episodes) < cfg.div_neg_gain_prob
            gain = np.where(neg, -rng.uniform(0.5, 1.4, size=n_episodes), gain)
            corr_ar = rng.uniform(max(cfg.atm_correlation[0], 0.85), cfg.atm_correlation[1], size=n_episodes)
        elif policy == "transient":
            gain = rng.uniform(cfg.g_conv[0], cfg.g_conv[1], size=n_episodes)
            corr_ar = rng.uniform(cfg.atm_correlation[0], cfg.atm_correlation[1], size=n_episodes)
            # 每条轨迹在不同随机步注入突发跳变（时间多样性），持续 2 帧瞬态
            lo = max(1, steps // 4)
            hi = max(lo + 1, steps - 2)
            inject_t_b = rng.integers(lo, hi + 1, size=n_episodes)
            mode_sel = (rng.random((n_episodes, self.K)) < 0.35) * self.ctrl_mask[None, :]
            glitch = rng.normal(size=(n_episodes, self.K)) * mode_sel
            glitch = glitch / (np.linalg.norm(glitch, axis=1, keepdims=True) + 1e-12) * cfg.transient_amp
        else:
            raise ValueError(f"未知轨迹策略 '{policy}'")

        records = []
        for t in range(steps):
            if policy == "transient":
                fire = (t == inject_t_b)
                if fire.any():
                    d_cmd[fire] = d_cmd[fire] + glitch[fire]
            a_dm, sat = self.apply_dm(d_cmd, R_dm)
            r = a_atm - a_dm + ncpa
            r[:, self.mode_n == 0] = 0.0
            r[:, self.mode_n == 1] = 0.0

            if policy == "static":
                tags = np.array(["static"] * n_episodes)
            elif policy == "converging":
                tags = np.array(["converging"] * n_episodes)
            elif policy == "overshoot":
                tags = np.array(["overshoot"] * n_episodes)
            elif policy == "div_sat":
                tags = np.where(sat, "saturated", "diverging")
            else:  # transient
                is_tr = (t >= inject_t_b) & (t <= inject_t_b + 1)
                tags = np.where(is_tr, "transient", "converging")

            for i in range(n_episodes):
                records.append({
                    "coefs": r[i].copy(),
                    "dm_coefs": a_dm[i].copy(),
                    "regime": str(tags[i]),
                    "rms": float(np.sqrt(np.sum(r[i] ** 2))),
                    "saturated": bool(sat[i]),
                    "step": t,
                })

            if policy == "static":
                continue

            # 轨迹内部模拟传感器：可控模态残差 + 噪声（训练标签始终用上面的精确 r）
            r_ctrl_true = r[:, self.ctrl_cols]
            scale = np.sqrt(np.mean(r_ctrl_true ** 2, axis=1, keepdims=True)) + 1e-6
            u_ctrl = r_ctrl_true + rng.normal(0.0, cfg.loop_sens_noise * scale) * scale
            du = np.zeros_like(d_cmd)
            du[:, self.ctrl_cols] = u_ctrl
            g_t = gain[:, None] * rng.uniform(0.85, 1.15, size=(n_episodes, 1))
            d_cmd = d_cmd + g_t * du

            # 积分器防 windup 缩放（不无限增长，但仍允许饱和）
            n_d = np.linalg.norm(d_cmd, axis=1, keepdims=True)
            w_scale = np.minimum(1.0, cfg.dm_windup_rms / (n_d + 1e-12))
            d_cmd = d_cmd * w_scale

            # 大气 AR(1) 演化
            innov = self._sample_atm(n_episodes, rng)
            a_atm = corr_ar[:, None] * a_atm + np.sqrt(np.clip(1.0 - corr_ar ** 2, 0, 1))[:, None] * innov
            a_atm[:, self.mode_n == 0] = 0.0
            a_atm[:, self.mode_n == 1] = 0.0

        return records

    # ---- 成像域随机化 ----
    def render_images(self, coefs_waves, rng):
        """由残余波前系数（waves）渲染带相机域随机化的 PSF 对 [B, 2, H, W] float32。"""
        cfg = self.cfg
        coefs = np.asarray(coefs_waves, dtype=np.float64)
        n = len(coefs)
        phi = self._phase_rad_from_coefs(coefs)                       # [B, H, W] rad
        lin = np.linspace(-cfg.extent, cfg.extent, cfg.image_size, dtype=np.float32)
        Xn, _ = np.meshgrid(lin / max(cfg.extent, 1e-6), lin / max(cfg.extent, 1e-6), indexing="xy")
        grad_x = Xn[None].astype(np.float32)

        images = np.empty((n, 2, cfg.image_size, cfg.image_size), dtype=np.float32)
        chunk = 32
        for s in range(0, n, chunk):
            b = min(chunk, n - s)
            def_b = cfg.defocus * rng.uniform(1.0 - cfg.defocus_jitter, 1.0 + cfg.defocus_jitter, size=b)
            dph = def_b[:, None, None] * self._defocus_shape[None]
            both_phi = np.concatenate([phi[s:s + b], phi[s:s + b] + dph], axis=0)
            both_i = _batch_psf(both_phi, self.pupil, None)
            sig1 = rng.uniform(0.0, cfg.blur_sigma_max, size=b)
            sig2 = rng.uniform(0.0, cfg.blur_sigma_max, size=b)
            sig_both = np.concatenate([sig1, sig2])
            both_i = _apply_gaussian_blur_batch(both_i, sig_both)
            # 模糊后峰值略有下降，重新归一到峰值 1 再做曝光与杂光
            both_i /= (both_i.max(axis=(1, 2), keepdims=True) + 1e-12)
            i1, i2 = both_i[:b], both_i[b:]

            exp1 = rng.uniform(cfg.exposure_min, cfg.exposure_max, size=b)[:, None, None]
            exp2 = rng.uniform(cfg.exposure_min, cfg.exposure_max, size=b)[:, None, None]
            bg = rng.uniform(0.0, cfg.bg_max, size=b)[:, None, None]
            grad_amp = rng.uniform(-0.3, 0.3, size=b)[:, None, None]
            i1 = i1 * exp1 + bg * (1.0 + grad_amp * grad_x[:b])
            i2 = i2 * exp2 + bg * (1.0 - grad_amp * grad_x[:b])

            lim = self.shift_lim
            for j in range(b):
                im1, im2 = i1[j], i2[j]
                if cfg.shift:
                    dy1, dx1 = rng.integers(-lim, lim + 1, 2)
                    dy2, dx2 = rng.integers(-lim, lim + 1, 2)
                    im1 = np.roll(np.roll(im1, int(dy1), axis=0), int(dx1), axis=1)
                    im2 = np.roll(np.roll(im2, int(dy2), axis=0), int(dx2), axis=1)
                ns1 = cfg.noise_std * rng.uniform(0.5, 1.5)
                ns2 = cfg.noise_std * rng.uniform(0.5, 1.5)
                im1 = im1 + rng.normal(0.0, ns1, im1.shape).astype(np.float32)
                im2 = im2 + rng.normal(0.0, ns2, im2.shape).astype(np.float32)
                if cfg.shot_noise > 0:
                    im1 = im1 + cfg.shot_noise * np.sqrt(np.clip(im1, 0, None)) * rng.normal(size=im1.shape).astype(np.float32)
                    im2 = im2 + cfg.shot_noise * np.sqrt(np.clip(im2, 0, None)) * rng.normal(size=im2.shape).astype(np.float32)
                im1, im2 = np.clip(im1, 0, None).astype(np.float32), np.clip(im2, 0, None).astype(np.float32)
                if cfg.center:
                    im1 = center_psf(im1, cfg.center_thr)
                    im2 = center_psf(im2, cfg.center_thr)
                if cfg.center_residual_px > 0:
                    dy_r, dx_r = rng.uniform(-cfg.center_residual_px, cfg.center_residual_px, size=2)
                    im1 = _bilinear_shift2d(im1, dy_r, dx_r)
                    im2 = _bilinear_shift2d(im2, -dy_r * 0.5, dx_r * 0.8)
                images[s + j, 0], images[s + j, 1] = im1, im2
        return images

    def generate_dataset(self, n, seed=0, regime_weights=None):
        """按指定状态配比生成闭环仿真数据集。

        Returns:
            images:  torch float32 [N, 2, H, W]
            slopes:  torch float32 [N, 2*num_subap]
            coefs:   numpy float32 [N, K]（非 piston/tilt 的真值残余波前 Zernike 系数）
            regimes: numpy object/str [N]（每帧所属闭环状态名）
        """
        cfg = self.cfg
        if regime_weights is None:
            weights = dict(cfg.regime_weights)
        else:
            # 显式传给 generate_dataset 的权重表视为完整配比：未列出的状态权重为 0
            weights = {r: float(regime_weights.get(r, 0.0)) for r in REGIME_NAMES}
        counts = _largest_remainder_counts(n, weights)
        rng = np.random.default_rng(seed)

        # 策略 → 池化函数（多跑一些轨迹后按帧标签收集，再按目标数量采样）
        pool_map = {k: [] for k in REGIME_NAMES if counts.get(k, 0) > 0}
        batch_ep = 64
        max_rounds = 40
        for _round in range(max_rounds):
            need = {k: v for k, v in pool_map.items()
                    if len(v) < max(32, counts[k] * 1.3)}
            if not need:
                break
            for policy, targets in (("static", ("static",)),
                                    ("converging", ("converging",)),
                                    ("overshoot", ("overshoot",)),
                                    ("div_sat", ("diverging", "saturated")),
                                    ("transient", ("transient",))):
                active = [t for t in targets if t in need]
                if not active:
                    continue
                recs = self.run_episode_pool(policy, batch_ep, rng)
                for r in recs:
                    if r["regime"] in need:
                        pool_map[r["regime"]].append(r["coefs"])
        # 极端参数下若某池仍为空则报错提示
        for k in pool_map:
            if not pool_map[k]:
                raise RuntimeError(f"状态 '{k}' 未能生成任何样本，请检查对应增益/行程限幅参数设置")

        all_c, all_r = [], []
        for k, cnt in counts.items():
            if cnt <= 0:
                continue
            pool = np.asarray(pool_map[k], dtype=np.float64)
            replace = len(pool) < cnt
            idx = rng.choice(len(pool), size=cnt, replace=replace)
            all_c.append(pool[idx])
            all_r.extend([k] * cnt)
        coefs = np.concatenate(all_c, axis=0)
        regimes = np.asarray(all_r)
        perm = rng.permutation(len(coefs))
        coefs, regimes = coefs[perm], regimes[perm]

        images = self.render_images(coefs, rng)
        slopes = self.coefs_to_slopes(coefs)
        return (torch.from_numpy(images), torch.from_numpy(slopes),
                coefs.astype(np.float32), regimes)


class AOLoopTorchDataset(Dataset):
    """与 `HartmannSimDataset` 相同 `(image, slope)` 契约，另存 `regimes` 供分状态分析。"""

    def __init__(self, images, slopes, regimes=None):
        self.images = images
        self.slopes = slopes
        self.regimes = (np.asarray(regimes) if regimes is not None
                        else np.array(["sim"] * len(images)))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.slopes[idx]


def export_synthetic_real_zernike_dataset(out_dir, n=200, seed=1234, cfg_overrides=None,
                                          z_with_piston=False, z_unit="wave", bit_depth=8):
    """生成模拟「真实设备静态采集」的磁盘数据（用于无硬件时端到端验证与演示）。

    特点（模拟真实系统与理想仿真的域差）：
      - 只含未闭环/静态畸变与轻微随机 DM 残余相位，不含闭环发散轨迹（正是用户描述的痛点）；
      - 标签只写 `ZerCof{idx}.txt`（泽尼克系数），**不写 HSSlop 斜率**；
      - 成像域参数与默认训练仿真有意拉开差距：离焦量偏移 12%、更大高斯模糊（相机 PSF）、
        更强读出噪声、背景杂光与非零 NCPA、归中残余偏移；
      - 图像按 `bit_depth`（8 → 0..255，16 → 0..65535）量化存为 PNG，对应缩放除数
        `img_scale=255`（8-bit）或 `img_scale=65535`（16-bit）。

    同时把完整导出参数写入 `<out_dir>/export_info.json`，供迁移微调复用目录时恢复一致的
    `img_scale`、`z_unit`、`z_piston` 口径。重新导出会清理目录内旧的 IFimg/DFimg/ZerCof 文件，
    避免旧样本残留混入索引扫描。

    Returns:
        dict: 含 data_dir、样本数、缩放除数 img_scale、单位与 piston 配置信息
    """
    overrides = {
        "noise_std": 0.010,
        "bg_max": 0.06,
        "blur_sigma_max": 1.3,
        "ncpa_rms_waves": 0.06,
        "center_residual_px": 1.2,
        "exposure_min": 0.70,
        "exposure_max": 1.05,
    }
    overrides.update(cfg_overrides or {})
    base_cfg = AOClosedLoopConfig(**overrides)
    # 实际相机离焦量与标称值偏差 12%（若用户未显式指定 defocus）
    if not cfg_overrides or "defocus" not in cfg_overrides:
        base_cfg.defocus = base_cfg.defocus * 1.12
    # 关闭整体平移（静态采集已对准视场中心附近，仅留质心归中残差），不模拟闭环动态
    sim = AOLoopSimulator(base_cfg, seed=seed)
    rng = np.random.default_rng(seed + 5000)

    import os
    os.makedirs(out_dir, exist_ok=True)
    a_static = sim._sample_atm(n, rng)
    # 静态采集还包含少量固定 DM 基底相位（镜面并非严格平面）
    d_base = rng.normal(size=(n, sim.K)) * sim.ctrl_mask[None, :]
    d_base = d_base / (np.linalg.norm(d_base, axis=1, keepdims=True) + 1e-12) * 0.10
    a_true = a_static + d_base
    a_true[:, sim.mode_n == 0] = 0.0
    a_true[:, sim.mode_n == 1] = 0.0

    images = sim.render_images(a_true, rng)
    scale = 65535.0 if int(bit_depth) == 16 else 255.0
    unit_factor = 1.0 if z_unit == "wave" else (2.0 * math.pi if z_unit == "rad" else None)
    if unit_factor is None:
        raise ValueError("z_unit 仅支持 'wave' 或 'rad'")

    # 清理旧的同名前缀文件，防止减小 n 重导出时残留旧索引样本
    import glob as _glob
    for pat in ("IFimg*.png", "DFimg*.png", "IFimg*.jpg", "DFimg*.jpg", "ZerCof*.txt"):
        for old_p in _glob.glob(os.path.join(out_dir, pat)):
            os.remove(old_p)

    # 文件里保存：默认去掉 piston（35 个非 piston 系数，与仓库 zernike 数据集一致）
    non_piston_idx = np.flatnonzero(sim.mode_n != 0)
    for i in range(n):
        for ch, prefix in enumerate(("IFimg", "DFimg")):
            raw = np.asarray(images[i, ch], dtype=np.float32)
            if int(bit_depth) == 16:
                # 16-bit 相机保持线性读数：用 img_scale=65535 还原
                q = np.round(np.clip(raw, 0.0, 1.0) * 65535.0).astype(np.uint16)
                Image.fromarray(q).save(os.path.join(out_dir, f"{prefix}{i}.png"))
            else:
                q = np.round(np.clip(raw, 0.0, 1.0) * 255.0).astype(np.uint8)
                Image.fromarray(q, mode="L").save(os.path.join(out_dir, f"{prefix}{i}.png"))
        if z_with_piston:
            vals = a_true[i] * unit_factor
        else:
            vals = a_true[i, non_piston_idx] * unit_factor
        with open(os.path.join(out_dir, f"ZerCof{i}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(f"{v:.8f}" for v in vals) + "\n")

    info = dict(
        data_dir=os.path.abspath(out_dir), num_samples=int(n),
        image_size=int(base_cfg.image_size), img_scale=scale,
        z_piston="with" if z_with_piston else "without",
        z_unit=z_unit, bit_depth=int(bit_depth),
        num_zernike_values=int(len(vals)), n_max=sim.cfg.n_max, K=sim.K,
        note="合成「真实设备」替身数据：仅静态畸变 + ZerCof 标签 + 成像域差，用于端到端验证迁移模块。",
    )
    import json as _json
    with open(os.path.join(out_dir, "export_info.json"), "w", encoding="utf-8") as f:
        _json.dump(info, f, indent=2, ensure_ascii=False)
    return info
