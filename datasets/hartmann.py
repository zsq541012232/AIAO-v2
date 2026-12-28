# -*- coding: utf-8 -*-
"""哈特曼数据集：PSF 图像对 + 148×2 子孔径斜率标签。

数据目录约定（与 Zernike 数据集风格一致）：
    <data_dir>/
        IFimg{idx}.jpg        在焦 PSF
        DFimg{idx}.jpg        离焦 PSF
        HSSlop{idx}.txt       斜率标签，每行一个数，共 148×2 行，
                              顺序 [x0, y0, x1, y1, ...]

标签顺序必须与 models.hartmann_geometry.build_circular_subap_coords(148) 一致，
否则预测与标签无法对齐。

图像读出后只做一次线性缩放 `x = raw / img_scale`（默认 255），**不做 log1p 等
压缩变换**，与部署端 `deploy/tensorrt_infer.cpp` 的 `NORMALIZE_DIVISOR` 保持一致。
仿真数据（datasets/simulate.py）峰值归一化到 1.0，值域同在 [0, 1]，
因此仿真与实测可以混用训练。`img_scale=0` 表示不缩放（直接用原始读数）。

实测数据默认开启**光斑质心归中**（`center_psf`）：先求阈值化强度加权质心，再把整幅图
亚像素平移到图像中心。目的是消除每天不同的光斑位置漂移——网络输出头是位置锚定的
（固定圆形光瞳掩膜 + `grid_sample` 固定 148 点），几十像素的漂移属于采样点与真实子孔径
错配，靠数据增强学不出不变性。部署端 `deploy/tensorrt_infer.cpp` 的 `preprocess()` 必须
使用同一套算法与阈值（`NORMALIZE_CENTER` / `CENTER_THR_RATIO`），否则训练与推理的输入
分布不一致。标签中的 tilt 已闭环时，归中不损失任何信息。
"""
import glob
import os

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def _find_image(data_dir, prefix, idx):
    for ext in IMG_EXTS:
        p = os.path.join(data_dir, f"{prefix}{idx}{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"找不到 {prefix}{idx}.* 于 {data_dir}")


def _read_gray_float(path, img_scale=255.0):
    """读灰度图 → float32 [H, W]，值域 raw / img_scale（不做压缩变换，保留原始位深）。

    16-bit PNG 必须保留 uint16 原始读数再除以 `img_scale`（如 65535），
    不能先 `convert("L")`（会把 >255 的亮部直接截断成 255）。
    """
    from .shack import read_gray_scaled
    scale = img_scale if img_scale is not None else 255.0
    out, _ = read_gray_scaled(path, img_scale=scale, clip=False)
    return out


def centroid_xy(img, thr_ratio=0.05):
    """阈值化强度加权质心，返回像素坐标 (cx, cy)。

    阈值取 `thr_ratio * max`，低于阈值的像素权重为 0，避免噪声与背景把质心拉偏。
    行、列分别求和，省掉整图逐元素乘法。

    Args:
        img:       [H, W] float32 强度图
        thr_ratio: 阈值比例（默认 0.05，须与部署端 CENTER_THR_RATIO 一致）
    """
    h, w = img.shape
    thr = float(img.max()) * thr_ratio
    wt = np.clip(img - thr, 0.0, None)
    cols, rows = wt.sum(0), wt.sum(1)
    s = float(cols.sum())
    if s <= 1e-12:
        return (w - 1) / 2.0, (h - 1) / 2.0          # 全图低于阈值：视为已居中
    cx = float((cols * np.arange(w, dtype=np.float64)).sum() / s)
    cy = float((rows * np.arange(h, dtype=np.float64)).sum() / s)
    return cx, cy


def _bilinear_tap(img, y, x, wy, wx):
    """双线性四抽头之一：越界抽头贡献 0（等价 BORDER_CONSTANT / borderValue=0）。"""
    h, w = img.shape
    ok = ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]
    v = img[np.clip(y, 0, h - 1)][:, np.clip(x, 0, w - 1)]
    return np.where(ok, v * (wy[:, None] * wx[None, :]), 0.0)


def center_psf(img, thr_ratio=0.05):
    """把光斑质心平移到图像中心，返回 [H, W] float32。

    目标中心取 ((W-1)/2, (H-1)/2)，与网络 `grid_sample(align_corners=True)` 的坐标 0
    对应同一像素。位移为亚像素双线性重采样：目标像素 (x, y) 取源坐标 (x-dx, y-dy)，
    越界抽头按 0 处理，因此被推出画面的源像素直接丢弃、腾出的区域填 0。

    与部署端 `deploy/tensorrt_infer.cpp` 的实现逐式对应（同一阈值、同一中心约定、
    同一双线性公式与边界规则），不要单方面修改其中一侧。
    """
    h, w = img.shape
    cx, cy = centroid_xy(img, thr_ratio)
    dx, dy = (w - 1) / 2.0 - cx, (h - 1) / 2.0 - cy
    sx = np.arange(w, dtype=np.float64) - dx
    sy = np.arange(h, dtype=np.float64) - dy
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    ax = (sx - x0).astype(np.float32)
    ay = (sy - y0).astype(np.float32)
    out = (_bilinear_tap(img, y0,     x0,     1 - ay, 1 - ax)
           + _bilinear_tap(img, y0,     x0 + 1, 1 - ay, ax)
           + _bilinear_tap(img, y0 + 1, x0,     ay,     1 - ax)
           + _bilinear_tap(img, y0 + 1, x0 + 1, ay,     ax))
    return out.astype(np.float32)


def load_slope_labels(filepath, num_subap=148):
    """读取 txt 标签：每行一个斜率值，返回 [num_subap*2]，顺序 [x0,y0,x1,y1,...]。"""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    arr = np.asarray([float(ln) for ln in lines], dtype=np.float32)
    n = num_subap * 2
    if arr.size != n:
        raise ValueError(f"{filepath}: 期望 {n} 个斜率值，实际 {arr.size}")
    return arr


def get_indices_from_dir(data_dir):
    files = glob.glob(os.path.join(data_dir, "HSSlop*.txt"))
    return [int(os.path.basename(f).replace("HSSlop", "").replace(".txt", ""))
            for f in files]


def load_zernike_vector_full(filepath):
    """读取 txt 中全部非空行系数（不做 `[:num_modes]` 截断，避免误删最后一个高阶模态）。"""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return np.asarray([float(ln) for ln in lines], dtype=np.float64)


def _image_exists(data_dir, prefix, idx):
    return any(os.path.exists(os.path.join(data_dir, f"{prefix}{idx}{ext}"))
               for ext in IMG_EXTS)


def find_labeled_hartmann_indices(data_dir, prefixes=("IFimg", "DFimg"), label_mode="auto"):
    """扫描目录中可用于 PSF→斜率训练的真实样本索引。

    标签支持 `HSSlop{idx}.txt`（直接斜率）或 `ZerCof{idx}.txt`（Zernike 系数换算斜率）。
    label_mode: "auto"（有斜率优先斜率，否则用 ZerCof）/ "slope" / "zernike"。
    """
    if label_mode not in ("auto", "slope", "zernike"):
        raise ValueError(f"未知 label_mode '{label_mode}'，可选 auto / slope / zernike")
    cand = set()
    if label_mode in ("auto", "slope"):
        cand |= set(get_indices_from_dir(data_dir))
    if label_mode in ("auto", "zernike"):
        cand |= {int(os.path.basename(p).replace("ZerCof", "").replace(".txt", ""))
                 for p in glob.glob(os.path.join(data_dir, "ZerCof*.txt"))}
    out = []
    for idx in sorted(cand):
        hs = os.path.exists(os.path.join(data_dir, f"HSSlop{idx}.txt"))
        zc = os.path.exists(os.path.join(data_dir, f"ZerCof{idx}.txt"))
        has_lab = (hs or zc) if label_mode == "auto" else (hs if label_mode == "slope" else zc)
        if has_lab and all(_image_exists(data_dir, p, idx) for p in prefixes):
            out.append(idx)
    return out


def split_real_label_indices(data_dir, prefixes=("IFimg", "DFimg"), label_mode="auto",
                             test_size=0.15, val_size=0.15, seed=42, num_modes_basis=36):
    """按真实标签文件索引切分互不重叠的 train/val/test（小数据集也保证三者非空）。"""
    indices = find_labeled_hartmann_indices(data_dir, prefixes, label_mode)
    n = len(indices)
    if n < 3:
        raise FileNotFoundError(
            f"{data_dir} 下可用于 PSF→斜率的真实样本不足 3 个（找到 {n} 个；"
            f"需 IFimg/DFimg 图像 + HSSlop*.txt 或 ZerCof*.txt 标签）")
    perm = np.random.default_rng(seed).permutation(n).tolist()
    nv = max(1, int(round(n * val_size))) if val_size and val_size > 0 else 0
    nt = max(1, int(round(n * test_size))) if test_size and test_size > 0 else 0
    if nv + nt >= n:
        nv = max(1, min(nv, n - 2))
        nt = max(1, min(nt, n - 1 - nv))
    tr = [indices[i] for i in perm[nt + nv:]]
    va = [indices[i] for i in perm[:nv]]
    te = [indices[i] for i in perm[nv:nv + nt]]
    return tr, va, te


class ZernikeLabeledSlopeDataset(Dataset):
    """PSF→斜率任务的真实微调数据集：支持 `ZerCof` 系数或 `HSSlop` 斜率标签。

    `ZerCof` 换算流程：
        vals → 乘单位系数（wave: 1；rad: 1/(2π)）→ 乘 `z_scale`（例如把 μm 换算成 waves）
        → 放到基矩阵系数向量的对应位置（`z_piston` 决定首元素是否对应基中的 piston）
        → 去掉 piston（恒不产生斜率）并按 `exclude_tilt` 去掉 tip/tilt（默认去掉：
          与输入端 `center_psf` 归中消除整体倾斜可观测性一致，避免标签含不可观测公共斜率）
        → `slopes = c @ basis.G.T`（精确子孔径平均相位梯度）。

    Args:
        basis: 已构建好的 `ZernikeSlopeBasis`（`len(basis.coords)` 必须等于 num_subap）
        z_piston: "auto"（文件长度 == 基模态数 K 则含 piston；否则按不含 piston 从索引 1 对齐）/
                  "with"（首元素为 piston，从索引 0 放）/ "without"（从索引 1 放）
        z_unit:   "wave"（系数单位 λ，与仿真一致）或 "rad"（系数为相位弧度，除以 2π 转 waves）
        z_scale:  额外线性比例系数（在换算为 waves 之后再乘）
    """

    def __init__(self, data_dir, indices, basis, prefixes=("IFimg", "DFimg"),
                 num_subap=148, image_size=None, img_scale=255.0, center=True,
                 center_thr=0.05, label_mode="auto", z_unit="wave", z_scale=1.0,
                 z_piston="auto", exclude_tilt=True):
        import math
        if num_subap != len(basis.coords):
            raise ValueError(f"num_subap={num_subap} 与 basis 子孔径数 {len(basis.coords)} 不一致")
        if z_unit not in ("wave", "rad"):
            raise ValueError(f"z_unit 仅支持 'wave' 或 'rad'，收到 {z_unit}")
        if z_piston not in ("auto", "with", "without"):
            raise ValueError(f"z_piston 仅支持 auto / with / without，收到 {z_piston}")

        self.data_dir = data_dir
        self.indices = list(indices)
        self.prefixes = list(prefixes)
        self.num_subap = int(num_subap)
        self.image_size = image_size
        self.img_scale = img_scale
        self.center = center
        self.center_thr = center_thr
        self.label_mode = label_mode

        K = basis.G.shape[1]
        unit_factor = 1.0 if z_unit == "wave" else (1.0 / (2.0 * math.pi))
        n = len(self.indices)
        self.slopes_all = np.zeros((n, 2 * num_subap), dtype=np.float32)
        self.coefs = np.zeros((n, K), dtype=np.float32)
        self.label_kinds = []

        for i, file_idx in enumerate(self.indices):
            hs_path = os.path.join(data_dir, f"HSSlop{file_idx}.txt")
            zc_path = os.path.join(data_dir, f"ZerCof{file_idx}.txt")
            use_slope = (label_mode == "slope") or (label_mode == "auto" and os.path.exists(hs_path))
            if use_slope:
                if not os.path.exists(hs_path):
                    raise FileNotFoundError(f"缺少斜率标签: {hs_path}")
                s = load_slope_labels(hs_path, num_subap).astype(np.float64)
                if exclude_tilt:
                    # 公共 tilt 在每个子孔径上对应同一常数斜率向量，减去子孔径均值即精确剔除；
                    # 与输入端 center_psf 归中消除整体倾斜可观测性一致
                    s2 = s.reshape(num_subap, 2)
                    s2 = s2 - s2.mean(axis=0, keepdims=True)
                    s = s2.reshape(-1)
                self.slopes_all[i] = s
                self.coefs[i] = basis.coefs_from_slopes(s).astype(np.float32)
                self.label_kinds.append("slope")
            else:
                if not os.path.exists(zc_path):
                    raise FileNotFoundError(f"缺少 Zernike 标签: {zc_path}")
                vals = load_zernike_vector_full(zc_path)
                m = len(vals)
                if z_piston == "with":
                    off = 0
                elif z_piston == "without":
                    off = 1
                else:
                    off = 0 if m == K else 1
                if off + m > K:
                    raise ValueError(
                        f"{zc_path}: 文件有 {m} 个系数、起始索引 {off}，超出当前 Zernike 基模态总数 K={K}。"
                        f"请增大 --z_nmax（使 (n_max+1)(n_max+2)/2 >= {off+m}）或检查 --z_piston 设置。")
                c = np.zeros(K, dtype=np.float64)
                c[off:off + m] = vals * unit_factor * float(z_scale)
                c[basis.mode_n == 0] = 0.0
                if exclude_tilt:
                    c[basis.mode_n == 1] = 0.0
                self.coefs[i] = c.astype(np.float32)
                self.slopes_all[i] = basis.slopes_from_coefs(c).astype(np.float32)
                self.label_kinds.append("zernike")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        file_idx = self.indices[idx]
        chans = []
        for prefix in self.prefixes:
            img = _read_gray_float(_find_image(self.data_dir, prefix, file_idx),
                                   self.img_scale)
            if self.image_size is not None and img.shape[0] != self.image_size:
                img = np.asarray(
                    Image.fromarray(img).resize((self.image_size, self.image_size),
                                                Image.BILINEAR), dtype=np.float32)
            if self.center:
                img = center_psf(img, self.center_thr)
            chans.append(img)
        img_tensor = torch.from_numpy(np.stack(chans, axis=0))
        return img_tensor, torch.from_numpy(self.slopes_all[idx])


def split_dataset(data_dir, test_size=0.1, val_size=0.1):
    """按样本索引切分训练 / 验证 / 测试集（固定随机种子）。"""
    indices = get_indices_from_dir(data_dir)
    print(f">>> 找到 {len(indices)} 个斜率标签样本")
    if not indices:
        raise FileNotFoundError(f"{data_dir} 下没有 HSSlop*.txt")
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
        center:      是否做光斑质心归中（默认 True）。必须与部署端
                     NORMALIZE_CENTER 相同。
        center_thr:  归中阈值比例（默认 0.05）。必须与部署端 CENTER_THR_RATIO 相同。
    """

    def __init__(self, data_dir, indices, prefixes=("IFimg", "DFimg"),
                 num_subap=148, image_size=None, img_scale=255.0,
                 center=True, center_thr=0.05):
        self.data_dir = data_dir
        self.indices = list(indices)
        self.prefixes = list(prefixes)
        self.num_subap = num_subap
        self.image_size = image_size
        self.img_scale = img_scale
        self.center = center
        self.center_thr = center_thr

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
            if self.center:
                # 在 resize 之后的最终像素网格上归中，与部署端的处理顺序一致；
                # 每个通道（在焦 / 离焦）各自独立归中
                img = center_psf(img, self.center_thr)
            chans.append(img)
        img_tensor = torch.from_numpy(np.stack(chans, axis=0))     # [C, H, W]

        slopes = load_slope_labels(
            os.path.join(self.data_dir, f"HSSlop{file_idx}.txt"), self.num_subap)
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
