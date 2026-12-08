# -*- coding: utf-8 -*-
"""HartmannFFNet：PSF 图像对 → 148 个哈特曼子孔径斜率。

    输入  [B, 2, H, W]   在焦 / 离焦 PSF 图像对
    输出  [B, 296]       148 个子孔径 (x, y) 斜率，按 [x0,y0,x1,y1,...] 展平

设计约束（与部署端 AO-model-inference-api 对齐）：
  - **网络内部不做任何预处理**：输入即原始图像张量，推理端零预处理
  - **一次前向**：无循环、无迭代展开、无优化器、无后处理，不经过 Zernike
  - **输出二维 [B, 296]**：TensorRT engine 的 output binding 是 [1, L]
  - 零参数输出层：`grid_sample` 的 148 个坐标是 register_buffer，不参与训练

结构：
    PSF 对 → stem → Down1/2/3 → bridge → Up2/1/0（U-Net skip）
           → 三尺度 2 通道梯度场相加 → × 圆形光瞳掩膜
           → grid_sample(148 点) → flatten → [B, 296]
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, DownRes, ResBlock, Up
from .hartmann_geometry import build_circular_subap_coords


class HartmannFFNet(nn.Module):
    """纯前馈 PSF → 哈特曼斜率网络。

    Args:
        num_subap:    子孔径数量（默认 148）
        in_channels:  输入通道数（默认 2：在焦 + 离焦）
        base_ch:      基础通道数（默认 24，约 2.72 M 参数）
        field_size:   梯度场空间分辨率（默认 64）
        subap_coords: 外部指定子孔径坐标 [N,2]；None 时用标准井字网格裁圆
    """

    def __init__(self, num_subap=148, in_channels=2, base_ch=24,
                 field_size=64, subap_coords=None):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.num_subap = num_subap
        self.in_channels = in_channels
        self.field_size = field_size
        self.out_dim = num_subap * 2

        coords = (torch.from_numpy(build_circular_subap_coords(num_subap))
                  if subap_coords is None
                  else torch.as_tensor(np.asarray(subap_coords), dtype=torch.float32))
        self.register_buffer("coords", coords)

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, 7, s=2),
            nn.MaxPool2d(2),
            ResBlock(c1),
        )
        self.d1, self.d2, self.d3 = DownRes(c1, c2), DownRes(c2, c3), DownRes(c3, c4)
        self.bridge = nn.Sequential(ResBlock(c4), ResBlock(c4))
        self.u2, self.u1, self.u0 = Up(c4, c3, c3), Up(c3, c2, c2), Up(c2, c1, c1)

        # 三个尺度各出一个 2 通道梯度场，上采样后相加
        self.h2 = nn.Conv2d(c3, 2, 1)
        self.h1 = nn.Conv2d(c2, 2, 1)
        self.h0 = nn.Sequential(ConvBNAct(c1, c1), nn.Conv2d(c1, 2, 1))
        for m in (self.h2, self.h1, self.h0):
            last = m if isinstance(m, nn.Conv2d) else m[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

        lin = torch.linspace(-1.0, 1.0, field_size)
        X, Y = torch.meshgrid(lin, lin, indexing="xy")
        self.register_buffer(
            "pupil", ((X ** 2 + Y ** 2) <= 0.98 ** 2).float()[None, None])

    def forward(self, x):
        """x: [B, 2, H, W] 原始 PSF 对（无预处理）→ [B, 296]

        注意：此处不做输入形状校验（Python 级 if 会在 ONNX 导出时产生 If 节点）。
        需要校验请调用 check_input()。
        """
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        b = self.bridge(s3)
        d2 = self.u2(b, s2)
        d1 = self.u1(d2, s1)
        d0 = self.u0(d1, s0)

        # 三尺度梯度场相加：h0 管细节，h1 / h2 管大尺度结构
        # 用固定 scale_factor=2 保持 ONNX 图静态
        f = self.h0(d0)
        f = f + F.interpolate(self.h1(d1), scale_factor=2.0, mode="bilinear",
                              align_corners=False)
        f = f + F.interpolate(self.h2(d2), scale_factor=4.0, mode="bilinear",
                              align_corners=False)
        if self.field_size != d0.shape[-1]:
            # 仅在梯度场分辨率与 field_size 不一致时插值（默认 256 输入下不会触发）
            f = F.interpolate(f, size=self.field_size, mode="bilinear",
                              align_corners=False)
        f = f * self.pupil.to(f.dtype)

        B = f.size(0)
        grid = self.coords.view(1, self.num_subap, 1, 2).expand(B, -1, -1, -1)
        s = F.grid_sample(f, grid, mode="bilinear", align_corners=True,
                          padding_mode="border")          # [B,2,N,1]
        s = s.squeeze(-1).transpose(1, 2)                  # [B,N,2]
        return s.reshape(B, self.out_dim)                  # [B, 296]

    def check_input(self, x):
        """校验输入形状（供训练 / 测试脚本调用，不在 forward 内以免污染 ONNX 图）。"""
        if x.dim() != 4 or x.size(1) != self.in_channels:
            raise ValueError(
                f"输入应为 [B,{self.in_channels},H,W]，实际 {tuple(x.shape)}")
        return x

    def forward_subap(self, x):
        """同 forward，但返回 [B, 148, 2]（评估 / 可视化用）。"""
        return self.forward(x).view(-1, self.num_subap, 2)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
