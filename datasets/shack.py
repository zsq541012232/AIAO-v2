# -*- coding: utf-8 -*-
"""哈特曼整幅图去噪与补全（shack）任务的数据集与噪声标定工具。

三种训练数据来源 + 一种纯推理来源：
    ShackSimDataset        在线强闪烁成对仿真（按索引确定随机种子，可复现）
    ShackCachedDataset     预先落盘的成对仿真数据（uint16 输入 / float16 目标，memmap）
    ShackPairedRealDataset 成对实测数据（输入原始帧目录 + 干净参考帧目录，按文件名主干配对）
    ShackRealDataset       真实哈特曼原始帧（无目标，用于推理 / 统计 / 噪声标定）

成对样本每个元素是一个 dict（全部为可堆叠的张量，另附文件名 ``name``）：
    input     [1, H, W] float32  含闪烁 / 缺失 / 噪声的哈特曼图，读数 ∈ [0, 1]
    target    [1, H, W] float32  仅相位、完整、光通量理想的哈特曼图
    flux      [N]       float32  输入各子孔径格内光通量比（相对标称/参考）
    missing   [N]       float32  缺失标记（1 = 缺失）
    centroid  [N, 2]    float32  目标光斑质心（相对格子中心，像素）
    cog_input [N, 2]    float32  直接对输入做重心法的质心（基线）
    slope     [N, 2]    float32  子孔径斜率参考 (gx, gy)，单位 rad / 归一化光瞳半径

落盘与统计：
    python -m datasets.shack --cache_dir data/shack_train --n 20000 --seed 0
    python -m datasets.shack --calibrate_dir data/shack_real --calibrate_out calib.json
"""
import argparse
import glob
import json
import math
import os
import re
import warnings

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from models.hartmann_geometry import (build_subap_pixel_layout,
                                      cell_centroids_np, extract_cells_np,
                                      resolve_outer_radius)
from .shack_sim import ShackSimConfig, get_optics, simulate_sample, summarize_stats

IMG_EXTS = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
_CACHE_FILES = ("input.npy", "target.npy", "aux.npz", "meta.json")
CACHE_VERSION = 2       # v2：修复 half_bin 零点偏移、死格目标相位清零，并记录 slope


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _native_scale(im, arr):
    """根据图像原始模式 / dtype 判断满阱读数（8-bit→255，16-bit→65535）。"""
    mode = im.mode
    if mode in ("L", "P", "1") or arr.dtype == np.uint8:
        return 255.0
    if mode.startswith("I;16") or mode == "I" or arr.dtype in (np.uint16, np.int32, np.int64):
        return 65535.0
    return 1.0          # float 模式默认已是归一化浮点


def read_gray_scaled(path, img_scale="auto", image_size=None, clip=True):
    """无损读取灰度图并缩放到网络输入域，返回 (float32 [H,W], 使用的 scale)。

    - 不调用 ``convert("L")`` / ``convert("I;16")``：保留原始位深（8-bit 不会被当成 16-bit
      放大，16-bit 不会被截断成 8-bit 亮部全饱和在 255）。
    - ``img_scale``: 数值表示除以该值（``0`` 表示不缩放且不裁剪）；``"auto"`` 或 ``None``
      按位深自动取 255（8-bit）或 65535（16-bit）。
    - resize 在 float32 缓冲上进行，不损失 16-bit 精度。
    """
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("1", "L", "I", "F") or mode.startswith("I;16") or mode == "P":
            arr = np.asarray(im)
        else:       # RGB / RGBA 等意外输入：转灰度浮点
            arr = np.asarray(im.convert("F"))
            if arr.ndim == 3:
                arr = arr[..., 0]
        native = _native_scale(im, arr)

    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"{path}: 期望二维灰度图，实际 shape={a.shape}")
    a = np.maximum(a, 0.0)
    if image_size is not None and a.shape != (image_size, image_size):
        a = np.asarray(
            Image.fromarray(a, mode="F").resize((image_size, image_size), Image.BILINEAR),
            dtype=np.float32)

    if img_scale == 0:
        return np.ascontiguousarray(a, dtype=np.float32), 1.0
    scale = float(native) if img_scale in (None, "auto") else float(img_scale)
    out = a / np.float32(scale)
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32), scale


def estimate_background_floor_np(img, layout):
    """在圆形光瞳以外的像素上估计背景 + 3σ 噪声底（用于基线 COG 扣底）。"""
    H, W = img.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(xx + 0.5 - W / 2.0, yy + 0.5 - H / 2.0)
    m = r > float(layout["pupil_radius_px"]) * 1.08
    vals = img[..., m] if m.any() else img.reshape(-1)
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    bg = float(np.median(vals))
    mad = float(np.median(np.abs(vals - bg)))
    sigma = 1.4826 * mad
    return bg + 3.0 * max(sigma, 1e-6)


def _aux_from_arrays(x, y, layout, missing_thresh=0.08, slope_per_px=1.0,
                     name=""):
    """由成对 (input, target) 图像计算辅助标签（与仿真字段同名同口径）。"""
    centroid, tgt_flux = cell_centroids_np(y, layout)
    in_flux = extract_cells_np(x, layout).sum(axis=(-2, -1)).astype(np.float32)
    ref_flux = float(np.median(tgt_flux)) if tgt_flux.size else 0.0
    flux = in_flux / max(ref_flux, 1e-12)
    floor = estimate_background_floor_np(x, layout)
    cog_input, _ = cell_centroids_np(np.clip(x - floor, 0.0, None), layout)
    missing = flux < float(missing_thresh)
    slope = centroid * np.float32(slope_per_px)
    return dict(
        input=torch.from_numpy(np.asarray(x, np.float32))[None],
        target=torch.from_numpy(np.asarray(y, np.float32))[None],
        flux=torch.from_numpy(np.asarray(flux, np.float32)),
        missing=torch.from_numpy(missing.astype(np.float32)),
        centroid=torch.from_numpy(np.asarray(centroid, np.float32)),
        cog_input=torch.from_numpy(np.asarray(cog_input, np.float32)),
        slope=torch.from_numpy(np.asarray(slope, np.float32)),
        name=name,
    )


def _to_sample(s):
    return dict(
        input=torch.from_numpy(s["input"])[None],
        target=torch.from_numpy(s["target"])[None],
        flux=torch.from_numpy(s["flux"]),
        missing=torch.from_numpy(s["missing"].astype(np.float32)),
        centroid=torch.from_numpy(s["centroid"]),
        cog_input=torch.from_numpy(s["cog_input"]),
        slope=torch.from_numpy(s["slope"]),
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
        ver = int(self.meta.get("version", 1))
        if ver < CACHE_VERSION:
            warnings.warn(
                f"{cache_dir} 是旧版缓存（version={ver}）：旧版存在光斑零点偏移约 "
                "(+0.95, +0.95) px、死格目标相位被清零的问题，建议重新生成缓存。",
                UserWarning, stacklevel=2)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        slope = self.aux.get("slope")
        if slope is None:
            cfg_d = self.meta.get("config", {})
            opt = get_optics(cfg_d.get("cell_px", 16), cfg_d.get("spot_fwhm_px", 3.0),
                             cfg_d.get("sigma_blur_px", 0.6), cfg_d.get("num_subap", 148),
                             cfg_d.get("image_size", 256), cfg_d.get("outer_radius", 0.90))
            slope_i = self.aux["centroid"][idx] * np.float32(opt.slope_per_px)
        else:
            slope_i = slope[idx]
        return dict(
            input=torch.from_numpy(np.asarray(self.x[idx], dtype=np.float32) / 65535.0)[None],
            target=torch.from_numpy(np.asarray(self.y[idx], dtype=np.float32))[None],
            flux=torch.from_numpy(np.asarray(self.aux["flux"][idx], dtype=np.float32)),
            missing=torch.from_numpy(np.asarray(self.aux["missing"][idx], dtype=np.float32)),
            centroid=torch.from_numpy(np.asarray(self.aux["centroid"][idx], dtype=np.float32)),
            cog_input=torch.from_numpy(np.asarray(self.aux["cog_input"][idx], dtype=np.float32)),
            slope=torch.from_numpy(np.asarray(slope_i, dtype=np.float32)),
        )


class ShackRealDataset(Dataset):
    """真实哈特曼原始帧（无目标，用于推理 / 统计 / 噪声标定）。

    按原始位深做线性缩放：默认 ``img_scale="auto"``（8-bit 除以 255，16-bit 除以 65535），
    网络内部不做任何预处理。可选裁剪到 [0, 1] 与仿真输入域对齐。

    Args:
        data_dir:   图片目录
        img_scale:  "auto" / None（按位深自动）或数值（0 表示不缩放）
        image_size: 不为 None 时双线性 resize 到该尺寸（float32 精度）
        clip:       缩放后是否裁剪到 [0, 1]（默认 True，与仿真一致）
    """

    def __init__(self, data_dir, img_scale="auto", image_size=None, clip=True):
        self.files = sorted(f for f in glob.glob(os.path.join(data_dir, "*"))
                            if f.lower().endswith(IMG_EXTS))
        if not self.files:
            raise FileNotFoundError(f"{data_dir} 下没有哈特曼图像（{IMG_EXTS}）")
        self.img_scale = img_scale
        self.image_size = image_size
        self.clip = clip

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        a, _ = read_gray_scaled(path, self.img_scale, self.image_size, self.clip)
        return dict(input=torch.from_numpy(a)[None],
                    name=os.path.basename(path))


class ShackPairedRealDataset(Dataset):
    """成对真实数据：原始含噪/缺失帧（data_dir） + 干净参考帧（target_dir）。

    按文件名主干（不含扩展名）配对，支持两侧扩展名不同（如 ``001.png`` 与 ``001.tif``）。
    辅助标签（flux / missing / centroid / cog_input / slope）从参考帧与输入帧实时计算，
    供有监督微调、损失缺失加权与评估使用。
    """

    def __init__(self, data_dir, target_dir, img_scale="auto", target_scale="auto",
                 image_size=None, cell_px=16, num_subap=148, outer_radius=0.90,
                 missing_thresh=0.08, spot_fwhm_px=3.0, sigma_blur_px=0.6, clip=True):
        in_files = {os.path.splitext(os.path.basename(p))[0]: p
                    for p in glob.glob(os.path.join(data_dir, "*"))
                    if p.lower().endswith(IMG_EXTS)}
        tg_files = {os.path.splitext(os.path.basename(p))[0]: p
                    for p in glob.glob(os.path.join(target_dir, "*"))
                    if p.lower().endswith(IMG_EXTS)}
        stems = sorted(set(in_files) & set(tg_files), key=_natural_key)
        if not stems:
            raise FileNotFoundError(
                f"{data_dir} 与 {target_dir} 之间没有同名（同主干）图像对；"
                f"两侧文件数分别为 {len(in_files)} / {len(tg_files)}")
        self.pairs = [(in_files[s], tg_files[s]) for s in stems]
        self.stems = stems
        self.img_scale = img_scale
        self.target_scale = target_scale
        self.image_size = image_size
        self.cell_px = int(cell_px)
        self.num_subap = int(num_subap)
        self.outer_radius = float(resolve_outer_radius(num_subap, outer_radius))
        self.missing_thresh = float(missing_thresh)
        self.spot_fwhm_px = float(spot_fwhm_px)
        self.sigma_blur_px = float(sigma_blur_px)
        self.clip = clip

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        in_path, tg_path = self.pairs[idx]
        x, _ = read_gray_scaled(in_path, self.img_scale, self.image_size, self.clip)
        y, _ = read_gray_scaled(tg_path, self.target_scale, self.image_size, self.clip)
        H, W = x.shape
        layout = build_subap_pixel_layout(self.num_subap, self.cell_px, H, self.outer_radius)
        opt = get_optics(self.cell_px, self.spot_fwhm_px, self.sigma_blur_px,
                         self.num_subap, H, self.outer_radius)
        return _aux_from_arrays(x, y, layout, self.missing_thresh,
                                opt.slope_per_px, name=self.stems[idx])


# ===========================================================================
# 真实数据噪声标定接口
# ===========================================================================
def _estimate_spot_fwhm(img, layout):
    """在明亮格内估计衍射主瓣 FWHM（半高全宽，像素），取各格中位数。"""
    cells = extract_cells_np(img, layout).astype(np.float64)      # [N, c, c]
    N, c, _ = cells.shape
    fwhms = []
    for k in range(N):
        cell = cells[k]
        pk = float(cell.max())
        if pk <= 0:
            continue
        # 找峰值所在行列剖面，沿 x / y 方向统计 > pk/2 的像素宽度（线性插值）
        iy, ix = np.unravel_index(int(np.argmax(cell)), cell.shape)
        row, col = cell[iy, :], cell[:, ix]
        rx = float((row > 0.5 * pk).sum())
        ry = float((col > 0.5 * pk).sum())
        fwhms.append(0.5 * (rx + ry))
    return float(np.median(fwhms)) if fwhms else None


def calibrate_real_shack(data_dir, full_well=None, cell_px=16, num_subap=148,
                         outer_radius=0.90, max_frames=200):
    """从真实哈特曼原始帧估计背景、读出噪声、饱和与光斑尺度，给出仿真参数建议。

    返回 JSON 可序列化 dict：
      bit_depth / suggested_img_scale / background_mean / read_noise_sigma（原始读数单位）、
      saturated_frac_mean / spot_fwhm_px_est / n_frames，以及可直接传给
      ShackSimConfig 的建议参数 ``suggested_shack_sim_config``。
    """
    files = sorted(f for f in glob.glob(os.path.join(data_dir, "*"))
                   if f.lower().endswith(IMG_EXTS))[:max(2, int(max_frames))]
    if not files:
        raise FileNotFoundError(f"{data_dir} 下没有图像（{IMG_EXTS}）")

    raws, scales = [], []
    for p in files:
        with Image.open(p) as im:
            arr = np.asarray(im)
            ns = _native_scale(im, arr)
        raws.append(np.asarray(arr, dtype=np.float64))
        scales.append(ns)
    native_scales = np.asarray(scales, dtype=np.float64)
    fw = float(full_well) if full_well else float(np.median(native_scales))
    bg_list, sp_sigma_list, sat_list, fwhm_list = [], [], [], []
    t_vars = []
    layout = None
    for a in raws:
        h, w = a.shape
        layout = build_subap_pixel_layout(num_subap, cell_px, h, outer_radius)
        yy, xx = np.mgrid[:h, :w]
        margin = np.hypot(xx + 0.5 - w / 2.0, yy + 0.5 - h / 2.0) > layout["pupil_radius_px"] * 1.08
        mvals = a[margin] if margin.any() else a.reshape(-1)
        bg = float(np.median(mvals))
        sigma_sp = 1.4826 * float(np.median(np.abs(mvals - bg)))
        bg_list.append(bg)
        sp_sigma_list.append(sigma_sp)
        sat_list.append(float((a >= 0.995 * max(fw, 1.0)).mean()))
        fwhm_est = _estimate_spot_fwhm(np.clip((a - bg) / fw, 0, 1), layout)
        if fwhm_est is not None:
            fwhm_list.append(fwhm_est)

    # 相邻帧差分估计时域读出噪声：帧差在光瞳外背景上的方差 / 2（扣除每帧整体漂移）
    for i in range(len(raws) - 1):
        a0, a1 = raws[i], raws[i + 1]
        if a0.shape != a1.shape:
            continue
        h, w = a0.shape
        yy, xx = np.mgrid[:h, :w]
        margin = np.hypot(xx + 0.5 - w / 2.0, yy + 0.5 - h / 2.0) > layout["pupil_radius_px"] * 1.08
        d = (a1 - a0)[margin if margin.any() else slice(None)].reshape(-1)
        d = d - d.mean()
        t_vars.append(float(np.mean(d ** 2)) * 0.5)

    bg_raw = float(np.mean(bg_list))
    sigma_sp_raw = float(np.median(sp_sigma_list))
    sigma_t_raw = float(math.sqrt(max(float(np.median(t_vars)), 0.0))) if t_vars else None
    read_raw = sigma_t_raw if sigma_t_raw is not None and sigma_t_raw > 0 else sigma_sp_raw
    fwhm_est = float(np.median(fwhm_list)) if fwhm_list else None

    suggested = {
        "background_e": round(bg_raw / fw * 65535.0, 4),
        "read_noise_e": [round(max(read_raw / fw * 0.85 * 65535.0, 0.5), 3),
                         round(max(read_raw / fw * 1.15 * 65535.0, 1.0), 3)],
        "full_well_e": 65535.0,
        "peak_e": round(0.6 * 65535.0, 1),      # 保持标称光斑峰值 ≈ 0.6 * full_well
        "image_size": int(layout["image_size"]),
        "cell_px": int(cell_px),
        "num_subap": int(layout["num_subap"]),
        "outer_radius": float(layout["outer_radius"]),
    }
    if fwhm_est is not None and fwhm_est >= 1.0:
        # ShackSimConfig.spot_fwhm_px 决定 FFT 网格 M = round(cell_px*spot_fwhm_px)，
        # 要求 M >= cell_px 且 (M - cell_px) 为偶数；spot_fwhm_px 本身不是像素 FWHM。
        # 这里枚举所有合法 M，用与实测完全相同的 _estimate_spot_fwhm 口径仿真测宽，
        # 选出仿真 FWHM 最接近实测 fwhm_est 的合法 spot_fwhm_px。
        from datasets.shack_sim import get_optics
        best_m, best_err = None, float("inf")
        h_l, w_l = layout["image_size"], layout["image_size"]
        for m_cand in range(cell_px, 4 * cell_px + 1, 2):
            fwhm_param = m_cand / float(cell_px)
            try:
                opt_c = get_optics(cell_px, fwhm_param, 0.6, num_subap,
                                   layout["image_size"], outer_radius)
            except ValueError:
                continue
            spec = opt_c.center_cell(
                opt_c.cell_spectra(np.ones((1, cell_px, cell_px), np.complex64)))[0]
            # 铺满整幅图有效格，走同一 _estimate_spot_fwhm 流程
            sim_img = np.zeros((h_l, w_l), np.float64)
            lay_c = build_subap_pixel_layout(num_subap, cell_px, h_l, outer_radius)
            y0s, x0s = np.nonzero(lay_c["token_index_map"] >= 0)
            for yy0, xx0 in zip(y0s, x0s):
                sim_img[yy0 * cell_px:(yy0 + 1) * cell_px,
                        xx0 * cell_px:(xx0 + 1) * cell_px] = spec
            sim_f = _estimate_spot_fwhm(sim_img, lay_c)
            if sim_f is None:
                continue
            err = abs(sim_f - fwhm_est)
            if err < best_err:
                best_err, best_m = err, m_cand
        if best_m is not None:
            suggested["spot_fwhm_px"] = round(best_m / float(cell_px), 6)

    result = dict(
        n_frames=len(raws),
        data_dir=os.path.abspath(data_dir),
        native_scale_median=float(np.median(native_scales)),
        assumed_full_well=fw,
        suggested_img_scale=fw,
        background_mean_raw=bg_raw,
        background_mad_sigma_raw=sigma_sp_raw,
        temporal_read_sigma_raw=sigma_t_raw,
        background_mean_norm=bg_raw / fw,
        read_noise_sigma_norm=read_raw / fw,
        saturated_frac_mean=float(np.mean(sat_list)),
        spot_fwhm_px_est=fwhm_est,
        suggested_shack_sim_config=suggested,
        notes=[
            "read_noise_e 单位换算到 full_well_e=65535 的标定：数值 = 原始读数噪声 / assumed_full_well * 65535。",
            "temporal_read_sigma_raw 由相邻帧差分估计（要求帧间光斑基本不动）；时空噪声接近说明帧间无漂移。",
            "cell_px 与光瞳在图中的半径请按真实微透镜阵列节距核对；ShackSimConfig 的 peak_e 假设满阱读数为 full_well_e。",
        ],
    )
    return result


# ===========================================================================
# 落盘
# ===========================================================================
def _cache_worker(args):
    seed, cfg = args
    s = simulate_sample(seed, cfg)
    return (np.round(s["input"] * 65535.0).astype(np.uint16),
            s["target"].astype(np.float16), s["flux"], s["missing"],
            s["centroid"], s["cog_input"], s["slope"], s["stats"])


def generate_cache(cache_dir, n, seed=0, cfg=None, workers=0, chunk=64):
    """生成仿真数据并落盘，同时写出湍流 / 缺失统计与 COG 标定增益。"""
    import multiprocessing as mp
    from dataclasses import asdict

    cfg = cfg or ShackSimConfig()
    n = int(n)
    if n <= 0:
        raise ValueError("n 必须为正整数")
    os.makedirs(cache_dir, exist_ok=True)
    H = cfg.image_size
    x = np.lib.format.open_memmap(os.path.join(cache_dir, "input.npy"), mode="w+",
                                  dtype=np.uint16, shape=(n, H, H))
    y = np.lib.format.open_memmap(os.path.join(cache_dir, "target.npy"), mode="w+",
                                  dtype=np.float16, shape=(n, H, H))
    aux = {k: np.zeros((n,) + s, np.float32) for k, s in
           (("flux", (cfg.num_subap,)), ("missing", (cfg.num_subap,)),
            ("centroid", (cfg.num_subap, 2)), ("cog_input", (cfg.num_subap, 2)),
            ("slope", (cfg.num_subap, 2)))}
    jobs = [(seed * 1_000_003 + i, cfg) for i in range(n)]
    workers = workers or min(os.cpu_count() or 1, 16)
    stats_list = []
    with mp.Pool(workers) as pool:
        for i, out in enumerate(pool.imap(_cache_worker, jobs, chunksize=chunk)):
            x[i], y[i] = out[0], out[1]
            for k, v in zip(("flux", "missing", "centroid", "cog_input", "slope"), out[2:7]):
                aux[k][i] = v
            stats_list.append(out[7])
            if (i + 1) % max(1, n // 20) == 0:
                print(f"    {i + 1}/{n}", flush=True)
    x.flush(), y.flush()
    np.savez(os.path.join(cache_dir, "aux.npz"), **aux)
    summary = summarize_stats(stats_list)
    opt = get_optics(cfg.cell_px, cfg.spot_fwhm_px, cfg.sigma_blur_px,
                     cfg.num_subap, cfg.image_size, cfg.outer_radius)
    with open(os.path.join(cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=CACHE_VERSION, seed=seed, n=n, config=asdict(cfg),
                       cog_gain=dict(disp_per_grad=opt.disp_per_grad,
                                     slope_per_px=opt.slope_per_px),
                       stats=summary,
                       per_sample=[{k: float(v) for k, v in s.items()}
                                   for s in stats_list]),
                  f, ensure_ascii=False)
    print(f">>> 已落盘 {n} 个样本至 {cache_dir} (version={CACHE_VERSION})")
    print(f"    平均缺失 {summary['n_missing']['mean']:.1f}/{cfg.num_subap} 子孔径，"
          f"σ_I² 均值 {summary['sigma_i2']['mean']:.2f}")
    return cache_dir


def _parse_kv(s, fields):
    if "=" not in s:
        raise ValueError(f"--set 参数需形如 key=value，收到: {s}")
    k, v = s.split("=", 1)
    if k not in fields:
        raise ValueError(f"未知 ShackSimConfig 参数: {k}")
    try:
        val = json.loads(v)
    except json.JSONDecodeError:
        val = v
    default = getattr(ShackSimConfig(), k)
    if isinstance(default, tuple) and isinstance(val, list):
        val = tuple(val)
    return k, val


def main():
    from dataclasses import fields
    p = argparse.ArgumentParser(description="强闪烁哈特曼仿真缓存生成 / 真实数据噪声标定")
    p.add_argument("--cache_dir", type=str, default=None)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--set", action="append", default=[],
                   help="覆盖 ShackSimConfig 字段，如 --set d_over_r0='[0.8,1.6]'（可重复）")
    p.add_argument("--calibrate_dir", type=str, default=None,
                   help="真实哈特曼原始图目录：只做噪声/尺度标定并打印 JSON")
    p.add_argument("--calibrate_out", type=str, default=None, help="标定 JSON 保存路径")
    p.add_argument("--full_well", type=float, default=None, help="标定用的相机满阱读数")
    p.add_argument("--cell_px", type=int, default=16, help="标定用：微透镜格子像素边长")
    p.add_argument("--num_subap", type=int, default=148, help="标定用：有效子孔径数")
    args = p.parse_args()

    if args.calibrate_dir:
        res = calibrate_real_shack(args.calibrate_dir, full_well=args.full_well,
                                   cell_px=args.cell_px, num_subap=args.num_subap)
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        print(txt)
        if args.calibrate_out:
            with open(args.calibrate_out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
            print(f">>> 标定结果已保存: {args.calibrate_out}")
        return

    if not args.cache_dir:
        p.error("请指定 --cache_dir（生成仿真缓存）或 --calibrate_dir（真实数据标定）")
    field_names = {f.name for f in fields(ShackSimConfig)}
    cfg_kw = dict(_parse_kv(kv, field_names) for kv in args.set)
    cfg = ShackSimConfig(**cfg_kw)
    generate_cache(args.cache_dir, args.n, args.seed, cfg=cfg, workers=args.workers)


if __name__ == "__main__":
    main()
