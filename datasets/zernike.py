# -*- coding: utf-8 -*-
"""Zernike 数据集：PSF 图像 + 35 阶 Zernike 系数。

数据目录约定：
    <data_dir>/
        imgIF{idx}.jpg        在焦 PSF
        imgPoDF{idx}.jpg      正离焦 PSF
        imgNeDF{idx}.jpg      负离焦 PSF（可选）
        Zernike{idx}.csv      35 个系数，每行一个
"""
import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


class Log1pTransform:
    """代替 Lambda(lambda x: torch.log1p(x))，支持多进程。"""

    def __call__(self, x):
        return torch.log1p(x)

    def __repr__(self):
        return "Log1pTransform()"


def get_indices_from_dir(data_dir):
    csv_files = glob.glob(os.path.join(data_dir, "Zernike*.csv"))
    return [int(os.path.basename(f).replace("Zernike", "").replace(".csv", ""))
            for f in csv_files]


def split_dataset(data_dir, test_size=0.1, val_size=0.1):
    """按样本索引切分训练 / 验证 / 测试集（固定随机种子）。"""
    print(">>> [Step 1] Scanning directory for CSV files...")
    indices = get_indices_from_dir(data_dir)
    print(f"    Found {len(indices)} samples in total.")
    if not indices:
        raise FileNotFoundError(f"{data_dir} 下没有 Zernike*.csv")
    train_idx, temp_idx = train_test_split(
        indices, test_size=(test_size + val_size), random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    print(f"    Split sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    return train_idx, val_idx, test_idx


def load_zernike_coeffs(filepath, num_modes=35):
    df = pd.read_csv(filepath, header=None)
    return df.values.flatten()[:num_modes]


def _build_transform(use_log_preprocess):
    tl = [transforms.ToTensor()]
    if use_log_preprocess:
        tl.append(Log1pTransform())
    return transforms.Compose(tl)


def _read_gray(path):
    return np.array(Image.open(path).convert("L"))


class ZernikeDataset(Dataset):
    """多前缀通道数据集（prefixes 决定通道数与顺序）。"""

    def __init__(self, data_dir, indices, prefixes=("imgIF",), num_modes=35,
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
            path = os.path.join(self.data_dir, f"{prefix}{file_idx}.jpg")
            if not os.path.exists(path) and prefix.lower() == "imgnedf":
                path = os.path.join(self.data_dir, f"imgNedf{file_idx}.jpg")
            imgs.append(_read_gray(path))

        stacked = np.stack(imgs, axis=-1)
        img_tensor = self.transform(stacked)
        coeffs = load_zernike_coeffs(
            os.path.join(self.data_dir, f"Zernike{file_idx}.csv"), self.num_modes)
        return img_tensor, torch.FloatTensor(coeffs)


class ZernikeDatasetFixed3Channel(Dataset):
    """固定 3 通道：imgIF + imgPoDF（或全 0）+ imgNeDF（或全 0）。"""

    def __init__(self, data_dir, indices, input_types=("imgIF",), num_modes=35,
                 use_log_preprocess=True):
        self.data_dir = data_dir
        self.indices = list(indices)
        self.input_types = list(input_types)
        self.num_modes = num_modes
        self.use_log_preprocess = use_log_preprocess
        self.transform = _build_transform(use_log_preprocess)

    def __len__(self):
        return len(self.indices)

    def _load_optional(self, name, file_idx, ref):
        if name not in self.input_types and name.lower() not in [t.lower() for t in self.input_types]:
            return np.zeros_like(ref)
        path = os.path.join(self.data_dir, f"{name}{file_idx}.jpg")
        if not os.path.exists(path):
            alt = os.path.join(self.data_dir, f"{name.capitalize()}{file_idx}.jpg")
            if os.path.exists(alt):
                path = alt
            else:
                return np.zeros_like(ref)
        return _read_gray(path)

    def __getitem__(self, idx):
        file_idx = self.indices[idx]
        img_if = _read_gray(os.path.join(self.data_dir, f"imgIF{file_idx}.jpg"))
        imgs = [img_if,
                self._load_optional("imgPoDF", file_idx, img_if),
                self._load_optional("imgNeDF", file_idx, img_if)]
        img_tensor = self.transform(np.stack(imgs, axis=-1))
        coeffs = load_zernike_coeffs(
            os.path.join(self.data_dir, f"Zernike{file_idx}.csv"), self.num_modes)
        return img_tensor, torch.FloatTensor(coeffs)
