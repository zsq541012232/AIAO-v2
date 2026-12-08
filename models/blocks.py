# -*- coding: utf-8 -*-
"""通用网络基础模块：注意力、卷积块、下采样 / 上采样。

从原 model.py 抽出，供 zernike.py / hartmann.py 共用。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """卷积块注意力模块（通道注意力 + 空间注意力）。"""

    def __init__(self, gate_channels, reduction_ratio=16):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, gate_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(gate_channels // reduction_ratio, gate_channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = x * self.ca(x)
        avg_out = torch.mean(out, dim=1, keepdim=True)
        max_out, _ = torch.max(out, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        return out * self.sa(spatial)


class ConvBNAct(nn.Module):
    """Conv → BatchNorm → ReLU。"""

    def __init__(self, cin, cout, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    """两层 3×3 残差块（BN-ReLU-Conv ×2 + shortcut）。"""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class DoubleConv(nn.Module):
    """(conv → BN → ReLU) × 2，U-Net 标准单元。"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """MaxPool 下采样 + DoubleConv。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class DownRes(nn.Module):
    """步长 2 卷积下采样 + 残差块（HartmannFFNet 用，比 MaxPool 保信息）。"""

    def __init__(self, cin, cout):
        super().__init__()
        self.down = ConvBNAct(cin, cout, 3, s=2)
        self.res = ResBlock(cout)

    def forward(self, x):
        return self.res(self.down(x))


class Up(nn.Module):
    """双线性上采样 ×2 → concat skip → 1×1 降维 → 残差块。

    用固定 scale_factor=2（而非动态 size），使 ONNX 图完全静态、无 If 节点。
    """

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.reduce = nn.Conv2d(cin + cskip, cout, 1, bias=False)
        self.res = ResBlock(cout)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.res(self.reduce(torch.cat([x, skip], dim=1)))
