# -*- coding: utf-8 -*-
"""损失函数集合。"""
import torch.nn as nn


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
