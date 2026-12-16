# -*- coding: utf-8 -*-
"""哈特曼整幅图恢复任务的数据集。

三种来源：
    ShackSimDataset     在线强闪烁仿真（按索引确定随机种子，可复现）
    ShackCachedDataset  预先落盘的仿真数据（uint16 输入 / float16 目标，memmap 读取）
    ShackRealDataset    真实哈特曼原始帧（无目标，用于推理 / 统计 / 后续微调）

每个样本是一个 dict：
    input     [1, H, W] float32  含闪烁 / 缺失 / 噪声的哈特曼图，读数 ∈ [0, 1]
    target    [1, H, W] float32  仅相位、完整、光通量理想的哈特曼图（真实数据无此项）
    flux      [N]       float32  输入各子孔径格内光通量比（相对标称）
    missing   [N]       float32  缺失标记（1 = 缺失）
    centroid  [N, 2]    float32  目标光斑质心（相对格子中心，像素）
    cog_input [N, 2]    float32  直接对输入做重心法的质心（基线）

落盘：
    python -m datasets.shack --cache_dir data/shack_train --n 20000 --seed 0
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .shack_sim import ShackSimConfig, simulate_sample, summarize_stats

IMG_EXTS = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
_CACHE_FILES = ("input.npy", "target.npy", "aux.npz", "meta.json")


def _to_sample(s):
    return dict(
        input=torch.from_numpy(s["input"])[None],
        target=torch.from_numpy(s["target"])[None],
        flux=torch.from_numpy(s["flux"]),
        missing=torch.from_numpy(s["missing"].astype(np.float32)),
        centroid=torch.from_numpy(s["centroid"]),
        cog_input=torch.from_numpy(s["cog_input"]),
    )


class ShackSimDataset(Dataset):
    """在线仿真数据集。

    Args:
        n:     样本数
        seed:  数据集种子；第 i 个样本的仿真种子 = seed * 1_000_003 + i
        cfg:   ShackSimConfig；None 时用默认配置
    """

    def __init__(self, n, seed=0, cfg=None):
        self.n = int(n)
        self.seed = int(seed)
        self.cfg = cfg or ShackSimConfig()

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return _to_sample(simulate_sample(self.seed * 1_000_003 + idx, self.cfg))


class ShackCachedDataset(Dataset):
    """读取 generate_cache 落盘的数据（memmap，不占内存）。"""

    def __init__(self, cache_dir):
        for f in _CACHE_FILES:
            if not os.path.exists(os.path.join(cache_dir, f)):
                raise FileNotFoundError(f"{cache_dir} 缺少 {f}，请先运行 "
                                        f"`python -m datasets.shack --cache_dir {cache_dir}`")
        self.cache_dir = cache_dir
        self.x = np.load(os.path.join(cache_dir, "input.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(cache_dir, "target.npy"), mmap_mode="r")
        aux = np.load(os.path.join(cache_dir, "aux.npz"))
        self.aux = {k: aux[k] for k in aux.files}
        with open(os.path.join(cache_dir, "meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return dict(
            input=torch.from_numpy(np.asarray(self.x[idx], dtype=np.float32) / 65535.0)[None],
            target=torch.from_numpy(np.asarray(self.y[idx], dtype=np.float32))[None],
            flux=torch.from_numpy(self.aux["flux"][idx]),
            missing=torch.from_numpy(self.aux["missing"][idx].astype(np.float32)),
            centroid=torch.from_numpy(self.aux["centroid"][idx]),
            cog_input=torch.from_numpy(self.aux["cog_input"][idx]),
        )


class ShackRealDataset(Dataset):
    """真实哈特曼原始帧（无目标）。

    目录内所有 IMG_EXTS 图片按文件名排序读取，只做一次线性缩放
    ``x = raw / img_scale``（8-bit 填 255，16-bit 填 65535），不做压缩变换。

    Args:
        data_dir:   图片目录
        img_scale:  读数缩放系数（0 表示不缩放）
        image_size: 不为 None 时双线性 resize 到该尺寸
    """

    def __init__(self, data_dir, img_scale=65535.0, image_size=None):
        self.files = sorted(f for f in glob.glob(os.path.join(data_dir, "*"))
                            if f.lower().endswith(IMG_EXTS))
        if not self.files:
            raise FileNotFoundError(f"{data_dir} 下没有哈特曼图像（{IMG_EXTS}）")
        self.img_scale = img_scale
        self.image_size = image_size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image
        a = np.asarray(Image.open(self.files[idx]).convert("I;16" if self.files[idx].lower()
                                                           .endswith((".tif", ".tiff", ".png"))
                                                           else "L"), dtype=np.float32)
        if self.image_size is not None and a.shape[:2] != (self.image_size, self.image_size):
            a = np.asarray(Image.fromarray(a).resize((self.image_size, self.image_size),
                                                     Image.BILINEAR), dtype=np.float32)
        if self.img_scale:
            a = a / np.float32(self.img_scale)
        return dict(input=torch.from_numpy(np.ascontiguousarray(a))[None])


# ===========================================================================
# 落盘
# ===========================================================================
def _cache_worker(args):
    seed, cfg = args
    s = simulate_sample(seed, cfg)
    return (np.round(s["input"] * 65535.0).astype(np.uint16),
            s["target"].astype(np.float16), s["flux"], s["missing"],
            s["centroid"], s["cog_input"], s["stats"])


def generate_cache(cache_dir, n, seed=0, cfg=None, workers=0, chunk=64):
    """生成仿真数据并落盘，同时写出湍流 / 缺失统计。"""
    import multiprocessing as mp
    from dataclasses import asdict

    cfg = cfg or ShackSimConfig()
    os.makedirs(cache_dir, exist_ok=True)
    H = cfg.image_size
    x = np.lib.format.open_memmap(os.path.join(cache_dir, "input.npy"), mode="w+",
                                  dtype=np.uint16, shape=(n, H, H))
    y = np.lib.format.open_memmap(os.path.join(cache_dir, "target.npy"), mode="w+",
                                  dtype=np.float16, shape=(n, H, H))
    aux = {k: np.zeros((n,) + s, np.float32) for k, s in
           (("flux", (cfg.num_subap,)), ("missing", (cfg.num_subap,)),
            ("centroid", (cfg.num_subap, 2)), ("cog_input", (cfg.num_subap, 2)))}
    jobs = [(seed * 1_000_003 + i, cfg) for i in range(n)]
    workers = workers or min(os.cpu_count() or 1, 16)
    stats_list = []
    with mp.Pool(workers) as pool:
        for i, out in enumerate(pool.imap(_cache_worker, jobs, chunksize=chunk)):
            x[i], y[i] = out[0], out[1]
            for k, v in zip(("flux", "missing", "centroid", "cog_input"), out[2:6]):
                aux[k][i] = v
            stats_list.append(out[6])
            if (i + 1) % max(1, n // 20) == 0:
                print(f"    {i + 1}/{n}")
    x.flush(), y.flush()
    np.savez(os.path.join(cache_dir, "aux.npz"), **aux)
    summary = summarize_stats(stats_list)
    with open(os.path.join(cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, n=n, config=asdict(cfg), stats=summary,
                       per_sample=[{k: float(v) for k, v in s.items()} for s in stats_list]),
                  f, ensure_ascii=False)
    print(f">>> 已落盘 {n} 个样本至 {cache_dir}")
    print(f"    平均缺失 {summary['n_missing']['mean']:.1f}/{cfg.num_subap} 子孔径，"
          f"σ_I² 均值 {summary['sigma_i2']['mean']:.2f}")
    return cache_dir


def main():
    p = argparse.ArgumentParser(description="生成强闪烁哈特曼仿真数据并落盘")
    p.add_argument("--cache_dir", type=str, required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    generate_cache(args.cache_dir, args.n, args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
