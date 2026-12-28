# -*- coding: utf-8 -*-
"""Zernike 数据集：PSF 图像 + 35 阶 Zernike 系数。

数据目录约定：
    <data_dir>/
        IFimg{idx}.{jpg,png,...}  在焦 PSF（支持 jpg/jpeg/png/tif/tiff/bmp）
        DFimg{idx}.{jpg,png,...}  离焦 PSF
        ZerCof{idx}.txt           35 个系数，每行一个
"""
import glob
import os

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from .hartmann import _find_image


class Log1pTransform:
    """代替 Lambda(lambda x: torch.log1p(x))，支持多进程。"""

    def __call__(self, x):
        return torch.log1p(x)

    def __repr__(self):
        return "Log1pTransform()"


def get_indices_from_dir(data_dir):
    files = glob.glob(os.path.join(data_dir, "ZerCof*.txt"))
    return [int(os.path.basename(f).replace("ZerCof", "").replace(".txt", ""))
            for f in files]


def split_dataset(data_dir, test_size=0.1, val_size=0.1):
    """按样本索引切分训练 / 验证 / 测试集（固定随机种子）。"""
    print(">>> [Step 1] Scanning directory for label files...")
    indices = get_indices_from_dir(data_dir)
    print(f"    Found {len(indices)} samples in total.")
    if not indices:
        raise FileNotFoundError(f"{data_dir} 下没有 ZerCof*.txt")
    train_idx, temp_idx = train_test_split(
        indices, test_size=(test_size + val_size), random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    print(f"    Split sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    return train_idx, val_idx, test_idx


def load_zernike_coeffs(filepath, num_modes=35):
    """读取 txt 标签：每行一个系数。"""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return np.asarray([float(ln) for ln in lines][:num_modes], dtype=np.float32)


def _build_transform(use_log_preprocess):
    tl = [transforms.ToTensor()]
    if use_log_preprocess:
        tl.append(Log1pTransform())
    return transforms.Compose(tl)


def _read_gray(path):
    """读灰度图：uint8 返回 uint8（ToTensor 自动除以 255）；16-bit PNG 保留动态范围映射到 [0,1]。"""
    with Image.open(path) as im:
        arr = np.asarray(im)
        if arr.ndim != 2:
            return np.array(im.convert("L"))
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return np.array(Image.fromarray(arr).convert("L"))


class ZernikeDataset(Dataset):
    """多前缀通道数据集（prefixes 决定通道数与顺序）。"""

    def __init__(self, data_dir, indices, prefixes=("IFimg", "DFimg"), num_modes=35,
                 use_log_preprocess=True):
        self.data_dir = data_dir
        self.indices = list(indices)
        self.prefixes = list(prefixes)
        self.num_modes = num_modes
        self.use_log_preprocess = use_log_preprocess
        self.transform = _build_transform(use_log_preprocess)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        file_idx = self.indices[idx]
        imgs = []
        for prefix in self.prefixes:
            path = _find_image(self.data_dir, prefix, file_idx)
            imgs.append(_read_gray(path))

        stacked = np.stack(imgs, axis=-1)
        img_tensor = self.transform(stacked)
        coeffs = load_zernike_coeffs(
            os.path.join(self.data_dir, f"ZerCof{file_idx}.txt"), self.num_modes)
        return img_tensor, torch.FloatTensor(coeffs)

