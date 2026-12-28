# -*- coding: utf-8 -*-
"""ShackRestoreNet：哈特曼整幅图 → 干净、完整、仅相位的哈特曼整幅图。

    输入  [B, 1, H, W]   含闪烁 / 缺失 / 噪声的哈特曼图（原始读数 / 满阱，∈ [0, 1]）
    输出  [B, 1, H, W]   去噪 + 补全缺失子孔径 + 光通量归一后的图

结构（像素编解码 + 子孔径维度全局注意力）：

    输入掩膜   乘固定有效子孔径掩膜（光瞳外置 0）        [B, 1, H, W]
    像素编码   conv / ResBlock / DownRes ×3                [B, C, H, W] → [B, 4C, H/8, H/8]
    子孔径化   每个 cell_px×cell_px 格子压成 1 个 token      [B, D, G, G]（G = H / cell_px）
    全局注意力 Transformer ×depth：所有子孔径两两注意力，
               带二维相对位置偏置 + 无效格（光瞳外 / 边距）屏蔽
    像素解码   ConvTranspose + U-Net skip ×3 → 残差 + ReLU → 乘掩膜  [B, 1, H, W]

为什么用子孔径维度的全局注意力：光斑位移场是相位梯度场（无旋、空间连续），
缺失子孔径的位移只能由周围子孔径的相位连续性推出，需要跨子孔径的非局部信息。

输出掩膜约束：目标图只在 N 个有效子孔径格内有能量（无串扰），因此前向末端乘固定
``cell_mask_full``，保证网络在物理无效格上严格输出 0，下游 COG 不受伪影干扰。

部署约束（与 deploy/ 对齐）：全图静态 shape，Python 循环在导出时完全展开为静态图，
无 ONNX If / Loop / Shape 动态算子；网络内部不做强度缩放等预处理；
注意力用显式 matmul + softmax（不依赖 SDPA 算子）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, DownRes, ResBlock, Up
from .hartmann_geometry import build_subap_pixel_layout


class SubapAttention(nn.Module):
    """子孔径维度的多头自注意力（二维相对位置偏置 + 无效格屏蔽）。"""

    def __init__(self, dim, heads, grid, key_bias):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # 二维相对位置偏置表 [heads, 2G-1, 2G-1]，按 (dy, dx) 索引
        self.rel = nn.Parameter(torch.zeros(heads, 2 * grid - 1, 2 * grid - 1))
        c = torch.arange(grid)
        dy = c[:, None] - c[None, :] + grid - 1
        dx = c[:, None] - c[None, :] + grid - 1
        idx = (dy[:, None, :, None] * (2 * grid - 1) + dx[None, :, None, :])
        self.register_buffer("rel_idx", idx.reshape(grid * grid, grid * grid))
        # 无效格（光瞳外 / 边距）不参与作为 key
        self.register_buffer("key_bias", key_bias)

    def forward(self, x):
        """x: [B, N, C] → [B, N, C]"""
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                          # [B, h, N, dh]
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.dh ** -0.5)
        bias = self.rel.flatten(1)[:, self.rel_idx]                # [h, N, N]
        attn = attn + bias.unsqueeze(0) + self.key_bias
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer 块。"""

    def __init__(self, dim, heads, grid, key_bias, mlp_ratio=2):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = SubapAttention(dim, heads, grid, key_bias)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ShackRestoreNet(nn.Module):
    """哈特曼整幅图恢复网络。

    Args:
        num_subap:   有效子孔径数（默认 148）
        cell_px:     每个子孔径格子的像素边长（默认 16）
        image_size:  图像边长（默认 256，须能被 cell_px 整除）
        outer_radius: 最外圈子孔径中心所在半径（光瞳半径归一化为 1.0，默认 0.90）
        in_channels: 输入通道数（默认 1）
        base_ch:     像素编解码基础通道（默认 32）
        dim:         子孔径 token 维度（默认 128）
        depth:       Transformer 层数（默认 6）
        heads:       注意力头数（默认 4）
        use_cell_mask: 是否在输入/输出乘固定有效子孔径掩膜并加输入残差跳连（默认 True）
    """

    def __init__(self, num_subap=148, cell_px=16, image_size=256, in_channels=1,
                 base_ch=32, dim=128, depth=6, heads=4, use_cell_mask=True, outer_radius=0.90):
        super().__init__()
        if cell_px % 8 != 0:
            raise ValueError("cell_px 必须能被 8 整除（token 化需下采样 8 倍）")
        layout = build_subap_pixel_layout(num_subap, cell_px, image_size, outer_radius)
        grid = image_size // cell_px
        self.num_subap, self.cell_px, self.image_size = num_subap, cell_px, image_size
        self.outer_radius = float(layout["outer_radius"])
        self.in_channels = in_channels
        self.grid = grid
        self.base_ch, self.dim, self.depth, self.heads = base_ch, dim, depth, heads
        self.use_cell_mask = bool(use_cell_mask)

        valid = torch.from_numpy(layout["token_index_map"] >= 0).reshape(-1)
        self.register_buffer("valid_mask", valid.float()[None, None, None, :])
        # 像素级有效子孔径掩膜 [1, 1, H, W]（buffer 不进 state_dict，由几何确定性重建）
        tmap = layout["token_index_map"] >= 0
        cell_full = np.repeat(np.repeat(tmap, cell_px, axis=0), cell_px, axis=1)
        self.register_buffer("cell_mask_full",
                             torch.from_numpy(cell_full.astype(np.float32))[None, None],
                             persistent=False)
        # 无效格（光瞳外 / 边距）不作为 key：softmax 前加一个大的负偏置（FP16 范围内有限值）
        key_bias = (~valid).float()[None, None, None, :] * -1e4

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc0 = nn.Sequential(ConvBNAct(in_channels, c1, 3), ResBlock(c1))
        self.enc1 = DownRes(c1, c2)
        self.enc2 = DownRes(c2, c3)
        self.enc3 = DownRes(c3, c3)
        self.embed = nn.Conv2d(c3, dim, cell_px // 8, cell_px // 8)
        self.pos = nn.Parameter(torch.zeros(1, dim, grid, grid))
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, grid, key_bias) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

        self.unembed = nn.ConvTranspose2d(dim, c3, cell_px // 8, cell_px // 8)
        self.up2 = Up(c3, c3, c3)
        self.up1 = Up(c3, c2, c2)
        self.up0 = Up(c2, c1, c1)
        self.head = nn.Sequential(ConvBNAct(c1, c1, 3), nn.Conv2d(c1, 1, 1))
        nn.init.normal_(self.pos, std=0.02)
        # 残差学习零初始化：初始输出 = 掩膜后的输入，稳定早期训练
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def model_config(self):
        """返回重建本模型所需的构造参数（写入 checkpoint 供测试/导出自动复原）。"""
        return dict(num_subap=self.num_subap, cell_px=self.cell_px,
                    image_size=self.image_size, outer_radius=self.outer_radius,
                    in_channels=self.in_channels,
                    base_ch=self.base_ch, dim=self.dim, depth=self.depth,
                    heads=self.heads, use_cell_mask=self.use_cell_mask)

    def forward(self, x):
        """x: [B, 1, H, W] → [B, 1, H, W]（非负强度，光瞳外严格为 0）"""
        xm = x * self.cell_mask_full if self.use_cell_mask else x
        s0 = self.enc0(xm)                      # [B, c1, H, W]
        s1 = self.enc1(s0)                      # [B, c2, H/2, H/2]
        s2 = self.enc2(s1)                      # [B, c3, H/4, H/4]
        s3 = self.enc3(s2)                      # [B, c3, H/8, H/8]

        t = self.embed(s3) + self.pos           # [B, D, G, G]
        D = self.dim
        t = t.flatten(2).transpose(1, 2)        # [B, G*G, D]
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).transpose(1, 2).reshape(-1, D, self.grid, self.grid)

        d = self.unembed(t)                     # [B, c3, H/8, H/8]
        d = self.up2(d, s2)
        d = self.up1(d, s1)
        d = self.up0(d, s0)
        delta = self.head(d)
        if self.use_cell_mask and self.in_channels == 1:
            out = F.relu(xm + delta) * self.cell_mask_full
        else:
            out = F.relu(delta)
        return out

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
