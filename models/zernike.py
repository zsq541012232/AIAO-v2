# -*- coding: utf-8 -*-
"""Zernike 系数预测模型：PSF 图像 → 35 阶 Zernike 系数。

保留两条路线：
  - ZernikeNet   : ResNet34 + CBAM
  - ZernikeUNet  : U-Net 编码器 + 多尺度全局池化融合 + CBAM

已删除（历史遗留、仓库中无实现或不再维护）：
  ZernikeViT / ZernikeEffNet / ZernikeSiamese* / ZernikeMamba* / ZernikeDualCrossNet
"""
import os

import torch
import torch.nn as nn
from torchvision import models

from .blocks import CBAM, DoubleConv, Down


class ZernikeNet(nn.Module):
    """ResNet34 骨干 + 每层 CBAM 注意力 → 全局池化 → FC 回归。"""

    def __init__(self, num_outputs, in_channels=3, weight_path=None):
        super().__init__()
        resnet = models.resnet34(weights=None)
        if weight_path and os.path.exists(weight_path):
            try:
                resnet.load_state_dict(torch.load(weight_path, weights_only=False))
                print(f"    Successfully loaded ResNet34 weights from {weight_path}")
            except Exception as e:
                print(f"    Error loading weights: {e}. Training from scratch.")
        else:
            print(f"    Weight file not found at {weight_path}. Random init.")

        if in_channels != 3:
            resnet.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            nn.init.kaiming_normal_(resnet.conv1.weight, mode="fan_out", nonlinearity="relu")
            print(f"    Adjusted conv1 for {in_channels} input channels.")

        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, CBAM(64),
            resnet.layer2, CBAM(128),
            resnet.layer3, CBAM(256),
            resnet.layer4, CBAM(512),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_outputs)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


class ZernikeUNet(nn.Module):
    """U-Net 编码器 + 多尺度特征融合 + CBAM。

    像差模式同时含局部高频与全局低频结构，多尺度池化能同时提取两者。
    """

    def __init__(self, num_outputs=35, in_channels=2, base_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        self.cbam1 = CBAM(base_channels)
        self.cbam2 = CBAM(base_channels * 2)
        self.cbam3 = CBAM(base_channels * 4)
        self.cbam4 = CBAM(base_channels * 8)
        self.cbam5 = CBAM(base_channels * 16)

        self.bottleneck = DoubleConv(base_channels * 16, base_channels * 16)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        total_feat_dim = base_channels * (1 + 2 + 4 + 8 + 16)
        self.fc = nn.Sequential(
            nn.Linear(total_feat_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_outputs),
        )

    def forward(self, x):
        x1 = self.cbam1(self.inc(x))
        x2 = self.cbam2(self.down1(x1))
        x3 = self.cbam3(self.down2(x2))
        x4 = self.cbam4(self.down3(x3))
        x5 = self.cbam5(self.down4(x4))
        x5 = self.bottleneck(x5)

        feats = torch.cat([self.avgpool(t).flatten(1) for t in (x1, x2, x3, x4, x5)], dim=1)
        return self.fc(feats)
