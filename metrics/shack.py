# -*- coding: utf-8 -*-
"""哈特曼子孔径阵列去噪与补全（shack）任务的评估指标。

有真值（仿真 / 落盘 / 成对实测）指标：
  - 质心 RMSE（像素，相对目标图格内 COG）：全体 / 缺失子孔径 / 未缺失子孔径，及输入直接 COG 基线
  - 光通量：相对误差、格间变异系数 flux_cv（目标图各格光通量严格一致，故理想 flux_cv = 0）
  - 图像质量：PSNR（满阱 1.0 为满量程）与 SSIM
  - 波前残差 RMS（波长 λ，去除 piston）：把恢复图格内 COG 换算成斜率后用
    ZernikeSlopeBasis 最小二乘重建 Zernike 模态系数，与参考波前系数相减；
    同时给出「不校正」（零校正斜率）与「输入图直接 COG」两个基线。

无真值（真实原始帧推理）统计：
  - 输入/输出格内光通量变异系数 flux_cv（闪烁引起的强弱不均是否被拉平）
  - 低光通量格恢复比例（输入格内光通量低于全图中位数 0.25 倍的格子中，输出恢复到输出中位
    光通量一半以上的比例；阈值考虑相邻格散射串扰抬底）——无需真值即可量化补全效果
  - 光斑质心相对格子中心的位移 RMS 变化
"""
import numpy as np
from scipy.ndimage import uniform_filter

from models.hartmann_geometry import (build_circular_subap_coords,
                                      build_subap_pixel_layout, subap_cell_slices)
from .wavefront import ZernikeSlopeBasis


def _to_maps(x):
    """统一成 float64 [B, H, W]（接受 [H,W] / [B,H,W] / [B,1,H,W] / torch.Tensor）。"""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 4:
        if a.shape[1] != 1:
            raise ValueError(f"期望单通道图 [B,1,H,W]，收到 {a.shape}")
        a = a[:, 0]
    elif a.ndim == 2:
        a = a[None]
    if a.ndim != 3:
        raise ValueError(f"期望 2D/3D/4D 单通道图，收到 shape={a.shape}")
    return a


def ssim_2d(pred, target, data_range=1.0):
    """经典 SSIM（7×7 均值窗口，C1=(0.01L)², C2=(0.03L)²），输入 [B, H, W]，返回 [B]。"""
    p, t = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_p = uniform_filter(p, size=(1, 7, 7))
    mu_t = uniform_filter(t, size=(1, 7, 7))
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sig_p2 = np.maximum(uniform_filter(p * p, size=(1, 7, 7)) - mu_p2, 0.0)
    sig_t2 = np.maximum(uniform_filter(t * t, size=(1, 7, 7)) - mu_t2, 0.0)
    sig_pt = uniform_filter(p * t, size=(1, 7, 7)) - mu_pt
    num = (2 * mu_pt + c1) * (2 * sig_pt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sig_p2 + sig_t2 + c2)
    return np.mean(num / np.maximum(den, 1e-30), axis=(1, 2))


class ShackGeometry:
    """子孔径像素布局、格内 COG、质心-斜率换算与波前重建矩阵的复用封装。"""

    def __init__(self, num_subap=148, cell_px=16, image_size=256, outer_radius=0.90,
                 slope_per_px=None, spot_fwhm_px=3.0, sigma_blur_px=0.6, n_max=7):
        self.num_subap = int(num_subap)
        self.cell_px = int(cell_px)
        self.image_size = int(image_size)
        self.outer_radius = float(outer_radius)
        self.layout = build_subap_pixel_layout(num_subap, cell_px, image_size, outer_radius)
        self.y0, self.x0, self.ar, self.flat_idx = subap_cell_slices(self.layout)
        self.coords = build_circular_subap_coords(num_subap, outer_radius)
        if slope_per_px is None:
            from datasets.shack_sim import get_optics
            opt = get_optics(cell_px, spot_fwhm_px, sigma_blur_px, num_subap,
                             image_size, outer_radius)
            slope_per_px = opt.slope_per_px
        self.slope_per_px = float(slope_per_px)
        self.n_max = int(n_max)
        self._basis = None

    @property
    def basis(self):
        if self._basis is None:
            self._basis = ZernikeSlopeBasis(self.coords, n_max=self.n_max,
                                            image_size=self.image_size, extent=4.8)
        return self._basis

    def border_floor(self, img):
        """光瞳外背景估计 + 3σ（与仿真基线 COG 扣底口径一致），返回 [B, H, W] 阈值图。"""
        a = _to_maps(img)
        B, H, W = a.shape
        yy, xx = np.mgrid[:H, :W]
        m = np.hypot(xx + 0.5 - W / 2.0, yy + 0.5 - H / 2.0) > self.layout["pupil_radius_px"] * 1.08
        out = np.empty_like(a)
        for i in range(B):
            v = a[i][m] if m.any() else a[i].reshape(-1)
            bg = float(np.median(v))
            sig = 1.4826 * float(np.median(np.abs(v - bg)))
            out[i].fill(bg + 3.0 * max(sig, 1e-6))
        return out

    def centroids(self, img, subtract_floor=False):
        """计算各有效格内 COG 质心 (dx, dy)（像素）与格内强度和，返回 [B,N,2] 与 [B,N]。"""
        a = _to_maps(img)
        if subtract_floor:
            a = np.clip(a - self.border_floor(a), 0.0, None)
        B = a.shape[0]
        # cells 维度为 [B, N, y, x]
        cells = a.reshape(B, -1)[:, self.flat_idx.reshape(-1)].reshape(
            B, self.num_subap, self.cell_px, self.cell_px)
        tot = cells.sum(axis=(2, 3))
        gx1d = cells.sum(axis=2)    # [B, N, c_x]（对 y 求和 -> 每列强度）
        gy1d = cells.sum(axis=3)    # [B, N, c_y]（对 x 求和 -> 每行强度）
        cx = (gx1d * self.ar[None, None]).sum(axis=2) / np.maximum(tot, 1e-12)
        cy = (gy1d * self.ar[None, None]).sum(axis=2) / np.maximum(tot, 1e-12)
        return np.stack([cx, cy], axis=-1).astype(np.float64), tot.astype(np.float64)

    def cog_to_slopes(self, cen):
        """格内质心偏移 [B, N, 2]（像素）→ 斜率 [B, 2N]（rad / 归一化光瞳半径）。"""
        c = np.asarray(cen, dtype=np.float64)
        return (c * self.slope_per_px).reshape(c.shape[0], -1)

    def wavefront_rms_waves(self, slopes_flat, ref_slopes_flat):
        """把估计斜率与参考斜率经同一最小二乘尺投影到 Zernike 模态，求非 piston 残差 RMS（λ）。

        返回逐样本数组 [B]。piston（n=0）梯度不可观测，剔除。
        """
        s = np.asarray(slopes_flat, np.float64).reshape(-1, 2 * self.num_subap)
        r = np.asarray(ref_slopes_flat, np.float64).reshape(-1, 2 * self.num_subap)
        Gp = self.basis.G_pinv                       # [K, 2N]，piston 行恒为 0
        a_s = s @ Gp.T
        a_r = r @ Gp.T
        keep = self.basis.mode_n > 0
        diff = (a_s - a_r)[:, keep]
        return np.sqrt((diff ** 2).sum(axis=1))


def _nanmean_or_nan(v):
    v = np.asarray(v, dtype=np.float64)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def shack_batch_stats(pred, target, geom, missing=None, cog_input=None,
                      input_img=None, slope_true=None):
    """计算逐样本指标，返回 dict[str, np.ndarray[B]]（供 CSV / 绘图与汇总复用）。"""
    p, t = _to_maps(pred), _to_maps(target)
    B, N = p.shape[0], geom.num_subap
    flat_p = p.reshape(B, -1)[:, geom.flat_idx.reshape(-1)].reshape(B, N, geom.cell_px, geom.cell_px)
    flat_t = t.reshape(B, -1)[:, geom.flat_idx.reshape(-1)].reshape(B, N, geom.cell_px, geom.cell_px)

    cp, fp = geom.centroids(p)
    ct, ft = geom.centroids(t)
    err2 = ((cp - ct) ** 2).sum(axis=-1)            # [B, N] (dx²+dy²)，单位 px²

    if missing is not None:
        if hasattr(missing, "detach"):
            missing = missing.detach().cpu().numpy()
        m = np.asarray(missing).reshape(B, N) > 0.5
    else:
        m = np.zeros((B, N), dtype=bool)

    with np.errstate(invalid="ignore"):
        per = {}
        per["psnr"] = -10.0 * np.log10(np.maximum(np.mean((p - t) ** 2, axis=(1, 2)), 1e-12))
        # 格内 PSNR：每个样本在各有效格像素上的均方误差
        mse_cell = np.mean((flat_p - flat_t) ** 2, axis=(1, 2, 3))
        per["psnr_cell"] = -10.0 * np.log10(np.maximum(mse_cell, 1e-12))
        per["ssim"] = ssim_2d(p, t, data_range=1.0)
        per["cent_rmse"] = np.sqrt(err2.mean(axis=1))
        n_miss = m.sum(axis=1)
        n_ok = (~m).sum(axis=1)
        per["cent_rmse_miss"] = np.where(
            n_miss > 0, np.divide((err2 * m).sum(axis=1), np.maximum(n_miss, 1)) ** 0.5, np.nan)
        per["cent_rmse_ok"] = np.where(
            n_ok > 0, np.divide((err2 * (~m)).sum(axis=1), np.maximum(n_ok, 1)) ** 0.5, np.nan)

        # 光通量：相对误差与格间均匀度（CV）
        ft_s = np.maximum(ft, 1e-12)
        per["flux_rel"] = np.mean(np.abs(fp - ft) / (ft + 0.05), axis=1)
        per["flux_cv"] = fp.std(axis=1) / np.maximum(fp.mean(axis=1), 1e-12)
        per["missing_frac"] = m.mean(axis=1)

        # 输入直接 COG 基线
        if cog_input is not None:
            ci = np.asarray(cog_input.detach().cpu().numpy() if hasattr(cog_input, "detach") else cog_input,
                            dtype=np.float64).reshape(B, N, 2)
        elif input_img is not None:
            ci, _ = geom.centroids(input_img, subtract_floor=True)
        else:
            ci = None
        if ci is not None:
            err2_in = ((ci - ct) ** 2).sum(axis=-1)
            per["cog_in_cent_rmse"] = np.sqrt(err2_in.mean(axis=1))
            per["cog_in_cent_rmse_miss"] = np.where(
                n_miss > 0, np.divide((err2_in * m).sum(axis=1), np.maximum(n_miss, 1)) ** 0.5, np.nan)
            per["cog_in_cent_rmse_ok"] = np.where(
                n_ok > 0, np.divide((err2_in * (~m)).sum(axis=1), np.maximum(n_ok, 1)) ** 0.5, np.nan)

        # 斜率与波前残差（λ）：主指标对「目标参考图 COG 斜率」比较（完美复原目标 -> 残差严格 0），
        # 同时给出相对「相位梯度物理真值 slope」的绝对波前残差（若提供了 slope_true）。
        s_pred = geom.cog_to_slopes(cp)
        s_cog_in = geom.cog_to_slopes(ci) if ci is not None else None
        st_ref = geom.cog_to_slopes(ct)

        per["slope_rel"] = np.linalg.norm(s_pred - st_ref, axis=1) / (np.linalg.norm(st_ref, axis=1) + 1e-12)
        per["slope_cos"] = (np.sum(s_pred * st_ref, axis=1)
                            / (np.linalg.norm(s_pred, axis=1) * np.linalg.norm(st_ref, axis=1) + 1e-12))
        per["wave_res"] = geom.wavefront_rms_waves(s_pred, st_ref)
        per["wave_zero"] = geom.wavefront_rms_waves(np.zeros_like(st_ref), st_ref)
        if s_cog_in is not None:
            per["wave_cog_in"] = geom.wavefront_rms_waves(s_cog_in, st_ref)

        if slope_true is not None:
            st_phys = np.asarray(slope_true.detach().cpu().numpy() if hasattr(slope_true, "detach")
                                 else slope_true, dtype=np.float64).reshape(B, -1)
            per["wave_phys_res"] = geom.wavefront_rms_waves(s_pred, st_phys)
            per["wave_phys_zero"] = geom.wavefront_rms_waves(np.zeros_like(st_phys), st_phys)
            if s_cog_in is not None:
                per["wave_phys_cog_in"] = geom.wavefront_rms_waves(s_cog_in, st_phys)
    return per


def summarize_shack_stats(per):
    """把逐样本指标数组汇总为均值标量 dict（过滤 NaN）。"""
    out = {}
    for k, v in per.items():
        out[k] = _nanmean_or_nan(v)
    if "cog_in_cent_rmse" in out and np.isfinite(out.get("cog_in_cent_rmse", np.nan)):
        out["cent_rmse_vs_cog_ratio"] = out["cent_rmse"] / max(out["cog_in_cent_rmse"], 1e-12)
    if np.isfinite(out.get("wave_cog_in", np.nan)) and np.isfinite(out.get("wave_res", np.nan)):
        out["wave_improve_vs_cog_pct"] = 100.0 * (1.0 - out["wave_res"] / max(out["wave_cog_in"], 1e-12))
    if np.isfinite(out.get("wave_zero", np.nan)) and np.isfinite(out.get("wave_res", np.nan)):
        out["wave_improve_vs_zero_pct"] = 100.0 * (1.0 - out["wave_res"] / max(out["wave_zero"], 1e-12))
    return out


def shack_metrics(pred, target, geom=None, **kw):
    """一步计算汇总指标（给外部脚本调用的便捷接口），默认返回标量 dict。"""
    if geom is None:
        geom = ShackGeometry()
    return summarize_shack_stats(shack_batch_stats(pred, target, geom, **kw))


def shack_unlabeled_stats(input_img, pred_img, geom, low_flux_thresh=0.25):
    """真实无标签帧的恢复统计（逐样本数组 dict）。

    相邻子孔径的散射串扰会把暗格的格内光通量抬高到全图中位数的 ~0.2–0.4 倍，因此默认用
    ``low_flux_thresh=0.25``（而非仿真 clean 光通量判据的 0.08）判定输入上的低光通量格。
    """
    a, p = _to_maps(input_img), _to_maps(pred_img)
    B = p.shape[0]
    _, fp_in = geom.centroids(a)
    cen_out, fp_out = geom.centroids(p)
    cen_in, _ = geom.centroids(a, subtract_floor=True)
    ref_in = np.median(fp_in, axis=1, keepdims=True)
    ref_out = np.median(fp_out, axis=1, keepdims=True)
    low_mask = fp_in < low_flux_thresh * np.maximum(ref_in, 1e-12)
    n_low = low_mask.sum(axis=1)
    recovered = (fp_out >= 0.5 * np.maximum(ref_out, 1e-12)) & low_mask
    H, W = a.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    margin = np.hypot(xx + 0.5 - W / 2.0, yy + 0.5 - H / 2.0) > geom.layout["pupil_radius_px"] * 1.08
    bg_sig = []
    for i in range(B):
        v = a[i][margin] if margin.any() else a[i].reshape(-1)
        bg_sig.append(1.4826 * float(np.median(np.abs(v - np.median(v)))))
    return dict(
        flux_cv_in=fp_in.std(axis=1) / np.maximum(fp_in.mean(axis=1), 1e-12),
        flux_cv_out=fp_out.std(axis=1) / np.maximum(fp_out.mean(axis=1), 1e-12),
        low_flux_frac=low_mask.mean(axis=1),
        filled_low_flux_frac=np.where(n_low > 0, recovered.sum(axis=1) / np.maximum(n_low, 1), np.nan),
        disp_rms_in=np.sqrt((cen_in ** 2).sum(axis=-1).mean(axis=1)),
        disp_rms_out=np.sqrt((cen_out ** 2).sum(axis=-1).mean(axis=1)),
        input_bg_mad_sigma=np.asarray(bg_sig),
    )
