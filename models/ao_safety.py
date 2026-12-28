# -*- coding: utf-8 -*-
"""PSF→斜率模型在 AO 闭环中的安全迁移、抗遗忘与在环评估工具。

本模块只做三件事：
1. `RelativeL2SP`：以预训练权重为锚点的相对参数漂移正则（L2-SP），配合闭环仿真回放
   防止纯真实数据微调时灾难性遗忘发散/饱和/过校正状态；
2. `ClosedLoopSafetyGuard`：部署端主机控制侧的**指令限幅保护器**（位于网络输出之后、
   DM 驱动之前，不改变网络 ONNX/TensorRT 图），限制单步 DM 模态增量与总增量范数，
   并对非有限输出执行「保持上一拍安全指令（增量置 0）」；
3. `run_closed_loop_rollout`：把训练好的网络真正放进闭环回路当波前传感器，用**渲染出的
   PSF 对 → 网络斜率 → Zernike 可控模态重构 → DM 指令更新**完整迭代，量化残余波前收敛率、
   发散率、DM 行程饱和率与方向一致性，直接回答「模型会不会把变形镜越调越坏」。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch

def _infer_batches(model, inputs, device, batch_size=8):
    """内部批量前向工具（避免底层 models 包反向依赖顶层脚本）。"""
    arr = np.asarray(inputs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None]
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(arr), max(int(batch_size), 1)):
            x = torch.from_numpy(arr[s:s + max(int(batch_size), 1)]).float().to(device)
            outs.append(model(x).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


class RelativeL2SP:
    """相对 L2-SP 正则：sum((θ-θ0)^2) / (sum(θ0^2) + eps)。

    无量纲、不随网络通道宽度改变量级（典型微调漂移在 0.001~0.1 区间），
    与 MSE 斜率损失（量级 1~20）搭配时系数容易设定（如 1~50）。
    """

    def __init__(self, model: torch.nn.Module, eps=1e-12):
        self.eps = float(eps)
        self.anchor = {k: p.detach().clone()
                       for k, p in model.named_parameters() if p.is_floating_point()}
        self.anchor_sq = float(sum(v.pow(2).sum().item() for v in self.anchor.values())) + self.eps

    def penalty(self, model: torch.nn.Module):
        loss = None
        for k, p in model.named_parameters():
            if k in self.anchor and p.requires_grad:
                term = (p - self.anchor[k].to(p.device)).pow(2).sum()
                loss = term if loss is None else loss + term
        if loss is None:
            return torch.tensor(0.0)
        return loss / self.anchor_sq


def set_encoder_frozen(model: torch.nn.Module, freeze=True):
    """冻结/解冻 HartmannFFNet 的编码器部分（stem/d1/d2/d3），保留解码器与输出头可训练。"""
    names = ("stem", "d1", "d2", "d3")
    cnt = 0
    for name in names:
        sub = getattr(model, name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = not freeze
                cnt += 1
    return cnt


@dataclass
class SafetyGuardConfig:
    """闭环指令限幅保护参数（waves，即 DM 模态相位增量的波长单位）。"""

    max_step_per_mode: float = 0.08    # 单步单模态指令增量绝对值上限（0 关闭）
    max_step_total_rms: float = 0.20   # 单步模态增量总 L2 范数上限（0 关闭）
    max_slope_norm: float = 0.0        # 可选：单子孔径预测斜率矢量幅值 (sqrt(sx²+sy²)) 上限（0 关闭）

    def to_dict(self):
        return asdict(self)


class ClosedLoopSafetyGuard:
    """主机侧安全限幅器（纯 numpy，可直接移植到 C++ 控制回路，不进 ONNX）。"""

    def __init__(self, cfg: SafetyGuardConfig | None = None):
        self.cfg = cfg or SafetyGuardConfig()

    def limit_slopes(self, slopes):
        """限制网络预测斜率 [B, 2N]（或 [2N]）中每个子孔径 (sx, sy) 的矢量幅值。

        非有限样本整行置 0；当 max_slope_norm > 0 时，把幅值超过上限的子孔径斜率矢量
        等比缩放到上限（保持方向不变），避免异常大图斑/噪声引起的斜率尖峰直接驱动 DM。
        返回 (限幅后斜率, stats dict)。
        """
        s = np.array(slopes, dtype=np.float64, copy=True)
        single = (s.ndim == 1)
        s2 = s.reshape(1, -1) if single else s
        if s2.shape[1] % 2 != 0:
            raise ValueError(f"斜率向量长度必须为偶数 2N，收到 {s2.shape[1]}")
        n_sub = s2.shape[1] // 2
        bad = ~np.isfinite(s2).all(axis=1)
        if bad.any():
            s2[bad] = 0.0
        n_clip_slope = 0
        lim = float(self.cfg.max_slope_norm or 0.0)
        if lim > 0:
            s3 = s2.reshape(-1, n_sub, 2)
            nrm = np.linalg.norm(s3, axis=-1)
            scale = np.minimum(1.0, lim / (nrm + 1e-12))
            n_clip_slope = int((scale < 1.0 - 1e-12).any(axis=1).sum())
            s2 = (s3 * scale[:, :, None]).reshape(-1, 2 * n_sub)
        stats = dict(n_rejected=int(bad.sum()), n_clip_slope=n_clip_slope)
        return (s2[0] if single else s2), stats

    def limit_increment(self, du_cmd):
        """输入控制器提议的 DM 模态增量 [B, N_ctrl]（已含回路增益 g），输出安全增量与统计。"""
        du = np.array(du_cmd, dtype=np.float64, copy=True)
        single = (du.ndim == 1)
        du2 = du.reshape(1, -1) if single else du

        bad = ~np.isfinite(du2).all(axis=1)
        if bad.any():
            du2[bad] = 0.0

        cfg = self.cfg
        n_clip_mode = 0
        if cfg.max_step_per_mode > 0:
            lim = cfg.max_step_per_mode
            clipped = np.clip(du2, -lim, lim)
            n_clip_mode = int(np.any(np.abs(clipped - du2) > 1e-12, axis=1).sum())
            du2 = clipped

        n_clip_tot = 0
        if cfg.max_step_total_rms > 0:
            nrm = np.linalg.norm(du2, axis=1)
            scale = np.minimum(1.0, cfg.max_step_total_rms / (nrm + 1e-12))
            n_clip_tot = int((scale < 1.0 - 1e-12).sum())
            du2 = du2 * scale[:, None]

        stats = dict(n_rejected=int(bad.sum()), n_clip_mode=n_clip_mode, n_clip_total=n_clip_tot)
        return (du2[0] if single else du2), stats


def run_closed_loop_rollout(model, sim, n_episodes=48, steps=16, gains=(0.4, 0.7, 1.2),
                            device="cpu", use_guard=False, guard=None, batch_size=64,
                            seed=2026, atm_corr=None, dm_init_rms=0.0,
                            polarity_error_prob=0.0):
    """在环闭环 rollout 基准：网络真实参与「看图 → 预测斜率 → 驱动 DM」闭环。

    物理迭代（模态系数单位 waves）：
        残余波前      r_t = a_atm,t - a_dm(d_t) + ncpa
        PSF 对观测    I_t = RenderPSF(r_t)          （含域随机化噪声/模糊/离焦抖动/归中）
        网络预测斜率  s_t = model(I_t)
        可控模态重构  û_c = R_recon · s_t          （只对 DM 可控模态列求解最小二乘）
        积分控制律    d_{t+1} = d_t + g · û_c       （可选 guard 限幅后更新）
        大气演化      a_atm,t+1 = ρ a_atm,t + sqrt(1-ρ²) a_innov

    Args:
        gains:       控制器积分增益列表（<1 通常收敛，接近/大于 1 超调，过大则振荡发散）
        use_guard:   是否启用 `ClosedLoopSafetyGuard` 限幅（对比「裸输出 vs 加保护」）
        atm_corr:    大气每步 AR(1) 相关系数；None 用仿真配置均值；1.0 表示静态大气纯校正测试
        polarity_error_prob: 闭环测试中 DM 单模态增益反接概率（默认 0，纯考验模型估计误差）

    Returns:
        dict: `{gain: {"metrics": {...}, "rms_curve_mean": [...], "rms_curve_p10": [...],
                      "rms_curve_p90": [...], "steps": [...]}}`
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    model.to(device)
    out = {}
    R_cols = sim.ctrl_cols
    # 说明：û_c = pred_slopes @ R_recon.T；真实可控投影 û_true_c = s_true @ R_recon.T（s_true = r @ G.T）

    for gi, g in enumerate(gains):
        rng = np.random.default_rng(int(seed) + 1009 * gi)
        corr = float(np.mean(sim.cfg.atm_correlation)) if atm_corr is None else float(atm_corr)
        g = float(g)
        a_atm = sim._sample_atm(n_episodes, rng)
        ncpa = sim._sample_ncpa(n_episodes, rng)
        R_dm = sim._sample_dm_matrix(n_episodes, rng, polarity_error_prob=polarity_error_prob)

        d_cmd = np.zeros((n_episodes, sim.K), dtype=np.float64)
        if dm_init_rms > 0:
            d0 = rng.normal(size=(n_episodes, sim.K)) * sim.ctrl_mask[None, :]
            d_cmd = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-12) * dm_init_rms

        curves = np.zeros((n_episodes, steps + 1), dtype=np.float64)
        cos_sum, cos_cnt = 0.0, 0
        sat_any = np.zeros(n_episodes, dtype=bool)
        guard_rej = 0
        guard_clip_slope = 0
        if use_guard and guard is None:
            guard = ClosedLoopSafetyGuard()

        for t in range(steps + 1):
            a_dm, sat = sim.apply_dm(d_cmd, R_dm)
            sat_any |= sat
            r = a_atm - a_dm + ncpa
            r[:, sim.mode_n == 0] = 0.0
            r[:, sim.mode_n == 1] = 0.0
            rms_t = np.sqrt(np.sum(r ** 2, axis=1))
            curves[:, t] = rms_t

            if t == steps:
                break

            images = sim.render_images(r, rng)
            pred = _infer_batches(model, images, device, batch_size=batch_size)   # [B, 2N]
            if use_guard and guard is not None and guard.cfg.max_slope_norm > 0:
                pred, st_s = guard.limit_slopes(pred)
                guard_clip_slope += st_s["n_clip_slope"]
            u_hat_c = (pred @ sim.R_recon.T).astype(np.float64)               # [B, N_ctrl]

            # 方向一致性：预测可控模态向量与真实残余可控投影的余弦
            u_true_c = ((r @ sim.basis.G.T) @ sim.R_recon.T).astype(np.float64)
            num = (u_hat_c * u_true_c).sum(axis=1)
            den = np.linalg.norm(u_hat_c, axis=1) * np.linalg.norm(u_true_c, axis=1) + 1e-12
            valid = np.isfinite(num)
            cos_sum += float((num[valid] / den[valid]).sum())
            cos_cnt += int(valid.sum())

            du_c = g * u_hat_c
            if use_guard:
                du_c, st = guard.limit_increment(du_c)
                guard_rej += st["n_rejected"]
            else:
                du_c = np.where(np.isfinite(du_c), du_c, 0.0)

            d_cmd[:, R_cols] = d_cmd[:, R_cols] + du_c
            # 积分器防 windup（与仿真器同物理边界）
            n_d = np.linalg.norm(d_cmd, axis=1, keepdims=True)
            w_scale = np.minimum(1.0, sim.cfg.dm_windup_rms / (n_d + 1e-12))
            d_cmd = d_cmd * w_scale

            if corr < 1.0:
                innov = sim._sample_atm(n_episodes, rng)
                a_atm = corr * a_atm + math.sqrt(max(1.0 - corr * corr, 0.0)) * innov
                a_atm[:, sim.mode_n == 0] = 0.0
                a_atm[:, sim.mode_n == 1] = 0.0

        rms0 = np.maximum(curves[:, 0], 1e-8)
        final = curves[:, -1]
        peak_ratio = (curves / rms0[:, None]).max(axis=1)
        metrics = dict(
            gain=g,
            rms_init=float(curves[:, 0].mean()),
            rms_final=float(final.mean()),
            closure_ratio_mean=float((final / rms0).mean()),
            converged_rate=float((final < 0.5 * rms0).mean()),
            diverged_rate=float(((final > 1.2 * rms0) | (peak_ratio > 2.0)).mean()),
            peak_ratio_p95=float(np.percentile(peak_ratio, 95)),
            stroke_sat_rate=float(sat_any.mean()),
            dir_cos_mean=float(cos_sum / max(cos_cnt, 1)),
            guard_reject_count=int(guard_rej),
            guard_slope_clip_count=int(guard_clip_slope),
        )
        out[str(g)] = dict(
            metrics=metrics,
            rms_curve_mean=curves.mean(axis=0).tolist(),
            rms_curve_p10=np.percentile(curves, 10, axis=0).tolist(),
            rms_curve_p90=np.percentile(curves, 90, axis=0).tolist(),
            steps=list(range(steps + 1)),
        )
    return out
