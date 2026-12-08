# -*- coding: utf-8 -*-
"""损失函数集合。"""
import torch
import torch.nn as nn


class SignMarginLoss(nn.Module):
    """符号一致性 + margin hinge 惩罚。

    当 pred * target < margin 时给予强惩罚，防止模型把输出缩到 0。
    """

    def __init__(self, mse_weight=1.0, margin=0.05, sign_penalty=8.0):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")
        self.mse_weight = mse_weight
        self.margin = margin
        self.sign_penalty = sign_penalty

    def forward(self, pred, target):
        base_mse = self.mse(pred, target)
        prod = pred * target
        sign_loss = torch.relu(self.margin - prod) * self.sign_penalty
        return torch.mean(self.mse_weight * base_mse + sign_loss)


class SignMarginShrinkLoss(nn.Module):
    """符号一致性 + 符号错误时强制缩小幅度。

    模型"知道"如果要错，就宁愿输出接近 0 的弱预测，而不是大数值错号。
    """

    def __init__(self, mse_weight=1.0, margin=0.05, sign_penalty=8.0, shrink_weight=3.0):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")
        self.mse_weight = mse_weight
        self.margin = margin
        self.sign_penalty = sign_penalty
        self.shrink_weight = shrink_weight

    def forward(self, pred, target):
        base_mse = self.mse(pred, target)
        prod = pred * target
        sign_loss = torch.relu(self.margin - prod) * self.sign_penalty
        shrink_loss = self.shrink_weight * torch.relu(-prod) * torch.abs(pred)
        return torch.mean(self.mse_weight * base_mse + sign_loss + shrink_loss)


class ConsistentUnderCorrectLoss(nn.Module):
    """方向一致 + 不过矫正。

    安全区域（仅 MSE）：
        x > 0 且 0 ≤ y ≤ x；或 x < 0 且 x ≤ y ≤ 0
    其他区域（符号相反，或同符号但过矫正 |y| > |x|）额外强惩罚。
    避免"矫过头"，梯度平滑（全 relu 实现）。
    """

    def __init__(self, mse_weight=1.0, margin=0.00, sign_penalty=8.0, over_weight=3.0):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")
        self.mse_weight = mse_weight
        self.margin = margin
        self.sign_penalty = sign_penalty
        self.over_weight = over_weight

    def forward(self, pred, target):
        base_mse = self.mse(pred, target)
        prod = pred * target
        sign_loss = torch.relu(self.margin - prod) * self.sign_penalty
        over_loss = self.over_weight * torch.relu(torch.abs(pred) - torch.abs(target))
        return torch.mean(self.mse_weight * base_mse + sign_loss + over_loss)


class SignWeightedMSELoss(nn.Module):
    """符号相反时给予额外惩罚权重的 MSE。"""

    def __init__(self, penalty_weight=2.0):
        super().__init__()
        self.penalty_weight = penalty_weight
        self.mse = nn.MSELoss(reduction="none")

    def forward(self, pred, target):
        base_loss = self.mse(pred, target)
        sign_match = torch.sign(pred) * torch.sign(target)
        weight = torch.where(sign_match < 0, self.penalty_weight, 1.0)
        return torch.mean(base_loss * weight)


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
