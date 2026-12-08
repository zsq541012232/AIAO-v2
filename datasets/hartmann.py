# -*- coding: utf-8 -*-
"""哈特曼数据集：PSF 图像对 + 148×2 子孔径斜率标签。

数据目录约定（与 Zernike 数据集风格一致）：
    <data_dir>/
        imgIF{idx}.jpg        在焦 PSF
        imgPoDF{idx}.jpg      离焦 PSF
        Slope{idx}.csv        斜率标签，支持三种布局（自动识别）：
                              - 148 行 × 2 列
                              - 2 行 × 148 列
                              - 296 个值单行 / 单列（展平，顺序 [x0,y0,x1,y1,...]）

标签顺序必须与 models.hartmann_geometry.build_circular_subap_coords(148) 一致，
否则预测与标签无法对齐。

图像读出后只做一次线性缩放 `x = raw / img_scale`（默认 255），**不做 log1p 等
压缩变换**，与部署端 `deploy/tensorrt_infer.cpp` 的 `NORMALIZE_DIVISOR` 保持一致。
仿真数据（datasets/simulate.py）峰值归一化到 1.0，值域同在 [0, 1]，
因此仿真与实测可以混用训练。`img_scale=0` 表示不缩放（直接用原始读数）。
"""
import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from models.hartmann_geometry import build_circular_subap_coords

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def _find_image(data_dir, prefix, idx):
    for ext in IMG_EXTS:
        p = os.path.join(data_dir, f"{prefix}{idx}{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"找不到 {prefix}{idx}.* 于 {data_dir}")


def _read_gray_float(path, img_scale=255.0):
    """读灰度图 → float32 [H, W]，值域 raw / img_scale（不做压缩变换）。"""
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if img_scale:
        a = a / np.float32(img_scale)
    return a


def load_slope_labels(filepath, num_subap=148):
    """读取斜率标签，返回展平的 [num_subap*2]，顺序 [x0,y0,x1,y1,...]。"""
    arr = pd.read_csv(filepath, header=None).values.astype(np.float32)
    arr = arr[~np.isnan(arr)]
    n = num_subap * 2
    if arr.size != n:
        raise ValueError(f"{filepath}: 期望 {n} 个斜率值，实际 {arr.size}")
    if arr.shape == (num_subap, 2):
        return arr.reshape(-1)
    if arr.shape == (2, num_subap):
        return arr.T.reshape(-1)
    return arr.reshape(-1)


def get_indices_from_dir(data_dir):
    files = glob.glob(os.path.join(data_dir, "Slope*.csv"))
    return [int(os.path.basename(f).replace("Slope", "").replace(".csv", ""))
            for f in files]


def split_dataset(data_dir, test_size=0.1, val_size=0.1):
    """按样本索引切分训练 / 验证 / 测试集（固定随机种子）。"""
    indices = get_indices_from_dir(data_dir)
    print(f">>> 找到 {len(indices)} 个斜率标签样本")
    if not indices:
        raise FileNotFoundError(f"{data_dir} 下没有 Slope*.csv")
    train_idx, temp_idx = train_test_split(
        indices, test_size=(test_size + val_size), random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    print(f"    Split sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    return train_idx, val_idx, test_idx


class HartmannDataset(Dataset):
    """实测哈特曼数据集。

    Args:
        data_dir:    数据目录
        indices:     样本索引列表
        prefixes:    图像前缀，顺序即通道顺序（默认在焦 + 离焦）
        num_subap:   子孔径数量（默认 148）
        image_size:  若不为 None，则 resize 到该尺寸
        img_scale:   读数缩放系数（默认 255，使值域落在 [0,1] 与仿真一致；
                     传 0 表示不缩放）。必须与部署端 NORMALIZE_DIVISOR 相同。
    """

    def __init__(self, data_dir, indices, prefixes=("imgIF", "imgPoDF"),
                 num_subap=148, image_size=None, img_scale=255.0):
        self.data_dir = data_dir
        self.indices = list(indices)
        self.prefixes = list(prefixes)
        self.num_subap = num_subap
        self.image_size = image_size
        self.img_scale = img_scale

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        file_idx = self.indices[idx]
        chans = []
        for prefix in self.prefixes:
            img = _read_gray_float(_find_image(self.data_dir, prefix, file_idx),
                                   self.img_scale)
            if self.image_size is not None and img.shape[0] != self.image_size:
                from PIL import Image as _I
                img = np.asarray(
                    _I.fromarray(img).resize((self.image_size, self.image_size),
                                             _I.BILINEAR), dtype=np.float32)
            chans.append(img)
        img_tensor = torch.from_numpy(np.stack(chans, axis=0))     # [C, H, W]

        slopes = load_slope_labels(
            os.path.join(self.data_dir, f"Slope{file_idx}.csv"), self.num_subap)
        return img_tensor, torch.from_numpy(slopes)                 # [296]


class HartmannSimDataset(Dataset):
    """把仿真生成的张量包装成 Dataset，便于与实测数据共用 DataLoader。

    Args:
        images: [N, 2, H, W] 原始强度图
        slopes: [N, 296]     展平斜率标签
    """

    def __init__(self, images, slopes):
        assert len(images) == len(slopes)
        self.images = images
        self.slopes = slopes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.slopes[idx]
