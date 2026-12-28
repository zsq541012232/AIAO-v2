# -*- coding: utf-8 -*-
"""损失函数集合。"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hartmann_geometry import build_subap_pixel_layout, subap_cell_slices


class SlopeLoss(nn.Module):
    """哈特曼斜率损失：MSE + 逐子孔径余弦项。

    输入为展平的 [B, 296]，内部 reshape 回 [B, 148, 2] 计算余弦，
    鼓励每个子孔径的斜率方向正确（而不仅是幅度接近）。

    Args:
        num_subap: 子孔径数量（默认 148）
        cos_w:     余弦项权重（默认 0.05）
    """

    def __init__(self, num_subap=148, cos_w=0.05):
        super().__init__()
        self.num_subap = num_subap
        self.cos_w = cos_w

    def forward(self, pred, target):
        reg = nn.functional.mse_loss(pred, target)
        p = pred.view(-1, self.num_subap, 2)
        t = target.view(-1, self.num_subap, 2)
        cos = nn.functional.cosine_similarity(p, t, dim=-1, eps=1e-8)
        return reg + self.cos_w * (1.0 - cos.mean())


def slope_loss_per_sample(pred, target, num_subap=148, cos_w=0.05, rel_w=0.0):
    """逐样本斜率损失（未跨 batch 求均值）：MSE + 余弦项 + 可选相对 L2 项。

    当 `rel_w=0` 时对 batch 取平均后与 `SlopeLoss` 完全一致。
    `rel_w * ||s-t||²/(||t||²+eps)` 为逐样本相对误差平方，防止大斜率（如行程饱和）样本
    在全局 MSE 中淹没小残余（如部分校正收敛态）的梯度，对小残余方向/相对精度更友好。
    """
    reg = ((pred - target) ** 2).mean(dim=-1)
    p = pred.view(-1, num_subap, 2)
    t = target.view(-1, num_subap, 2)
    cos = F.cosine_similarity(p, t, dim=-1, eps=1e-8)
    out = reg + float(cos_w) * (1.0 - cos.mean(dim=-1))
    if rel_w:
        t2 = (t ** 2).mean(dim=(-2, -1))
        out = out + float(rel_w) * (reg / (t2 + 1e-4))
    return out


class WeightedSlopeLoss(nn.Module):
    """支持逐样本权重（或默认等权）的斜率损失，`rel_w=0, modal_w=0` 时公式与 `SlopeLoss` 对齐。

    额外可选 `modal_w` 可控模态一致性损失：
        L_modal_i = mean_c((u_hat - u_true)^2) / (mean_c(u_true^2) + eps)
        其中 u = slopes @ R_recon^T（R_recon: [N_ctrl, 2N]，只对 DM 可控 Zernike 模态重构）。
    闭环控制律只对可控模态斜率子空间做积分反馈。该可选线性重构损失用于额外约束
    可控模态空间中的预测偏差；默认 `modal_w=0` 关闭（消融中对闭环收敛改善不显著），
    需要增强模态子空间一致性时可自行调大。

    Args:
        recon_matrix: 可控模态最小二乘重构矩阵 [N_ctrl, 2N]（`ZernikeSlopeBasis.modal_reconstructor` 的输出）。
    """

    def __init__(self, num_subap=148, cos_w=0.05, rel_w=0.0, modal_w=0.0, recon_matrix=None):
        super().__init__()
        self.num_subap = int(num_subap)
        self.cos_w = float(cos_w)
        self.rel_w = float(rel_w)
        self.modal_w = float(modal_w)
        if recon_matrix is not None:
            R = torch.as_tensor(np.asarray(recon_matrix), dtype=torch.float32)
            if R.ndim != 2 or R.shape[1] != 2 * self.num_subap:
                raise ValueError(f"recon_matrix 应为 [N_ctrl, {2*self.num_subap}]，实际 {tuple(R.shape)}")
        else:
            R = torch.empty(0, 2 * self.num_subap, dtype=torch.float32)
        self.register_buffer("recon_matrix", R, persistent=False)

    def forward(self, pred, target, sample_weight=None):
        per = slope_loss_per_sample(pred, target, self.num_subap, self.cos_w, self.rel_w)
        if self.modal_w != 0.0 and self.recon_matrix.numel() > 0:
            # recon_matrix 是 buffer：始终按 pred 的设备与精度取值，兼容 criterion 未 .to(device)
            # 或 criterion 在 GPU 而评估张量在 CPU 的跨设备调用
            R = self.recon_matrix.to(device=pred.device, dtype=pred.dtype)
            uh = pred @ R.t()
            ut = target @ R.t()
            mse_u = ((uh - ut) ** 2).mean(dim=-1)
            ref_u2 = (ut ** 2).mean(dim=-1)
            per_modal = mse_u / (ref_u2 + 1e-4)
            per = per + self.modal_w * per_modal
        if sample_weight is None:
            return per.mean()
        w = sample_weight.to(device=pred.device, dtype=pred.dtype).reshape(-1)
        return (per * w).sum() / w.sum().clamp(min=1e-8)


class ShackRestoreLoss(nn.Module):
    """哈特曼子孔径阵列去噪与补全损失（像素 + 光通量 + 可微质心）。

    三项损失直接对应「光斑亮度准 + 光通量均匀 + 光斑位置准」：

      1. 像素 Charbonnier 损失：L_pix = sqrt(dI² + eps²) - eps，
         全分辨率项与 2×2 平均池化半分辨率项加权（半分辨率项对暗缺失格的大尺度结构更平滑）。
      2. 子孔径光通量损失：各有效格强度和的相对 L1，|F_p - F_t| / (F_t + flux_eps)，
         促使输出各子孔径光通量均匀恢复到参考水平。
      3. 子孔径质心损失：各有效格强度加权质心 (cx, cy) 与目标质心的二维欧氏 Charbonnier
         距离（单位像素，可微），直接约束下游重心法斜率精度。

    缺失子孔径加权：若传入 ``missing`` [B, N]（1 = 缺失），每个子孔径的权重为
    ``1 + missing_boost * missing`` 并逐样本归一化到均值 1（缺失比例变化不引起 loss
    整体尺度漂移）；``missing=None`` 时所有子孔径等权。

    每次 forward 后可通过 ``self.last_components`` 读取未加权的分项数值用于日志记录。
    """

    def __init__(self, num_subap=148, cell_px=16, image_size=256, outer_radius=0.90,
                 w_pixel=1.0, w_half=0.5, w_flux=0.5, w_centroid=0.2,
                 missing_boost=1.0, charb_eps=1e-3, flux_eps=0.05,
                 centroid_beta=0.2, centroid_flux_eps=0.05):
        super().__init__()
        layout = build_subap_pixel_layout(num_subap, cell_px, image_size, outer_radius)
        _, _, ar, flat_idx = subap_cell_slices(layout)
        self.num_subap, self.cell_px, self.image_size = int(num_subap), int(cell_px), int(image_size)
        self.w_pixel, self.w_half, self.w_flux, self.w_centroid = (
            float(w_pixel), float(w_half), float(w_flux), float(w_centroid))
        self.missing_boost = float(missing_boost)
        self.charb_eps, self.flux_eps = float(charb_eps), float(flux_eps)
        self.centroid_beta = float(centroid_beta)
        self.centroid_flux_eps = float(centroid_flux_eps)

        # 全分辨率格子像素索引 [N * c * c] 与质心相对坐标核 [1, 1, c, c]
        c2d_x = np.tile(ar[None, :], (cell_px, 1))
        c2d_y = np.tile(ar[:, None], (1, cell_px))
        self.register_buffer("flat_idx", torch.from_numpy(flat_idx.reshape(-1)).long(), persistent=False)
        self.register_buffer("rel_x", torch.from_numpy(c2d_x.astype("float32"))[None, None], persistent=False)
        self.register_buffer("rel_y", torch.from_numpy(c2d_y.astype("float32"))[None, None], persistent=False)

        # 半分辨率格子（每个像素是原图 2×2 均值）
        ch = cell_px // 2
        layout_h = dict(layout, image_size=image_size // 2, cell_px=ch,
                        token_index_map=layout["token_index_map"])
        _, _, _, flat_h = subap_cell_slices(layout_h)
        self.register_buffer("flat_idx_h", torch.from_numpy(flat_h.reshape(-1)).long(), persistent=False)
        self.last_components = {}

    def _cells(self, img, flat_idx, cell_side):
        b = img.shape[0]
        flat = img.reshape(b, -1)
        return flat.index_select(1, flat_idx).reshape(b, self.num_subap, cell_side, cell_side)

    def forward(self, pred, target, missing=None):
        c = self.cell_px
        pc = self._cells(pred, self.flat_idx, c)
        tc = self._cells(target, self.flat_idx, c)

        if missing is not None:
            m = missing.reshape(pred.shape[0], -1).to(device=pred.device, dtype=pred.dtype)
            w = 1.0 + self.missing_boost * m
            w = w / w.mean(dim=1, keepdim=True).clamp(min=1e-6)
        else:
            w = torch.ones_like(pc[:, :, 0, 0])
        wsum = w.sum(dim=1).clamp(min=1e-6)

        def wmean(per_cell):
            return (per_cell * w).sum(dim=1).div(wsum).mean()

        # 1) 像素 Charbonnier（全分辨率 + 半分辨率）
        pix_full_map = torch.sqrt((pc - tc) ** 2 + self.charb_eps ** 2) - self.charb_eps
        pix_full = wmean(pix_full_map.mean(dim=(2, 3)))
        if self.w_half != 0 and self.w_pixel != 0:
            pred_h = F.avg_pool2d(pred, kernel_size=2, stride=2)
            tgt_h = F.avg_pool2d(target, kernel_size=2, stride=2)
            ch = c // 2
            phc = self._cells(pred_h, self.flat_idx_h, ch)
            thc = self._cells(tgt_h, self.flat_idx_h, ch)
            pix_half_map = torch.sqrt((phc - thc) ** 2 + self.charb_eps ** 2) - self.charb_eps
            pix_half = wmean(pix_half_map.mean(dim=(2, 3)))
        else:
            pix_half = torch.zeros_like(pix_full)
        loss_pixel = self.w_pixel * (pix_full + self.w_half * pix_half)

        # 2) 子孔径光通量损失（相对 L1）
        fp = pc.sum(dim=(2, 3))
        ft = tc.sum(dim=(2, 3))
        loss_flux = self.w_flux * wmean(torch.abs(fp - ft) / (ft + self.flux_eps))

        # 3) 子孔径质心损失（可微 COG，欧氏 Charbonnier，单位 px）
        denom = (fp + self.centroid_flux_eps).clamp(min=self.centroid_flux_eps)
        cx_p = (pc * self.rel_x).sum(dim=(2, 3)) / denom
        cy_p = (pc * self.rel_y).sum(dim=(2, 3)) / denom
        ft_safe = (ft.detach() + self.centroid_flux_eps).clamp(min=self.centroid_flux_eps)
        cx_t = (tc * self.rel_x).sum(dim=(2, 3)) / ft_safe
        cy_t = (tc * self.rel_y).sum(dim=(2, 3)) / ft_safe
        cent_dist = torch.sqrt((cx_p - cx_t) ** 2 + (cy_p - cy_t) ** 2 + self.centroid_beta ** 2) - self.centroid_beta
        loss_cent = self.w_centroid * wmean(cent_dist)

        total = loss_pixel + loss_flux + loss_cent
        self.last_components = {
            "pixel": float(loss_pixel.detach()),
            "flux": float(loss_flux.detach()),
            "centroid": float(loss_cent.detach()),
        }
        return total
