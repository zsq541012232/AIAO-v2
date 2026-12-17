# -*- coding: utf-8 -*-
"""数据集包。

推荐用法：
    from datasets import build_dataloaders
    train_loader, val_loader, test_loader, meta = build_dataloaders(task="hartmann", ...)
"""
from .hartmann import (HartmannDataset, HartmannSimDataset, center_psf,
                       centroid_xy, get_indices_from_dir,
                       load_slope_labels, split_dataset as split_hartmann_dataset)
from .shack import ShackCachedDataset, ShackRealDataset, ShackSimDataset
from .shack_sim import ShackSimConfig, simulate_sample
from .simulate import (TurbulencePhaseScreen, compute_slope_labels,
                       make_simulated_dataset)
from .zernike import (Log1pTransform, ZernikeDataset,
                      get_indices_from_dir as get_zernike_indices,
                      load_zernike_coeffs, split_dataset as split_zernike_dataset)


def build_dataloaders(task, data="real", data_dir=None, batch_size=32,
                      num_workers=4, seed=0, **kwargs):
    """按任务与数据来源构建 DataLoader。

    Args:
        task:        "hartmann" | "zernike" | "shack"
        data:        "real"（读 data_dir）| "sim"（在线仿真）| "cache"（落盘仿真，仅 shack）
        data_dir:    实测数据目录 / shack 落盘目录
        batch_size:  批大小
        num_workers: DataLoader 进程数
        seed:        仿真随机种子
        kwargs:      透传给数据集 / 仿真函数

    Returns:
        train_loader, val_loader, test_loader, meta
    """
    import torch
    from torch.utils.data import DataLoader, Subset

    from models.hartmann_geometry import build_subap_pixel_layout

    if task == "hartmann":
        if data == "sim":
            n_train = kwargs.pop("n_train", 1000)
            n_val = kwargs.pop("n_val", 120)
            n_test = kwargs.pop("n_test", 120)
            sim_kw = {k: v for k, v in kwargs.items()
                      if k in ("image_size", "extent", "d_over_r0", "defocus",
                               "noise_std", "wavefront_rms_waves", "shift",
                               "center", "center_thr", "num_subap")}
            Xtr, Ytr, _, meta = make_simulated_dataset(n_train, seed=seed, **sim_kw)
            Xva, Yva, coefs_va, _ = make_simulated_dataset(n_val, seed=seed + 77, **sim_kw)
            Xte, Yte, coefs_te, _ = make_simulated_dataset(n_test, seed=seed + 99, **sim_kw)
            # 真值 Zernike 系数仅用于评估（网络前向不经过 Zernike）
            meta["coefs_val"] = coefs_va
            meta["coefs_test"] = coefs_te
            sets = [HartmannSimDataset(Xtr, Ytr),
                    HartmannSimDataset(Xva, Yva),
                    HartmannSimDataset(Xte, Yte)]
        else:
            if not data_dir:
                raise ValueError("data='real' 需要提供 data_dir")
            num_subap = kwargs.get("num_subap", 148)
            prefixes = kwargs.get("prefixes", ("IFimg", "DFimg"))
            image_size = kwargs.get("image_size")
            img_scale = kwargs.get("img_scale", 255.0)
            center = kwargs.get("center", True)
            center_thr = kwargs.get("center_thr", 0.05)
            tr, va, te = split_hartmann_dataset(data_dir)
            def mk(idx):
                return HartmannDataset(data_dir, idx, prefixes, num_subap,
                                        image_size, img_scale, center, center_thr)
            sets = [mk(tr), mk(va), mk(te)]
            meta = dict(num_subap=num_subap, prefixes=prefixes,
                        img_scale=img_scale, center=center,
                        center_thr=center_thr, simulated=False)
    elif task == "zernike":
        if not data_dir:
            raise ValueError("zernike 任务需要提供 data_dir")
        num_modes = kwargs.get("num_modes", 35)
        prefixes = kwargs.get("prefixes", ("IFimg", "DFimg"))
        use_log = kwargs.get("use_log_preprocess", True)
        tr, va, te = split_zernike_dataset(data_dir)
        def mk(idx):
            return ZernikeDataset(data_dir, idx, prefixes=prefixes,
                                  num_modes=num_modes, use_log_preprocess=use_log)
        sets = [mk(tr), mk(va), mk(te)]
        meta = dict(num_modes=num_modes, prefixes=prefixes, simulated=False)
    elif task == "shack":
        # 哈特曼整幅图恢复：输入图 → 干净完整图
        from dataclasses import fields

        from .shack import ShackCachedDataset, ShackRealDataset, ShackSimDataset
        from .shack_sim import ShackSimConfig

        image_size = kwargs.get("image_size", 256)
        if data == "real":
            if not data_dir:
                raise ValueError("data='real' 需要提供 data_dir")
            ds = ShackRealDataset(data_dir, kwargs.get("img_scale", 65535.0), image_size)
            loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=True)] * 3
            return (*loaders, dict(num_subap=kwargs.get("num_subap", 148),
                                   cell_px=kwargs.get("cell_px", 16),
                                   image_size=image_size, simulated=False))
        if data == "cache":
            if not data_dir:
                raise ValueError("data='cache' 需要提供 data_dir（落盘目录）")
            ds = ShackCachedDataset(data_dir)
            n_val = kwargs.get("n_val") or max(1, len(ds) // 10)
            idx = list(range(len(ds)))

            def _open(d):
                sub = ShackCachedDataset(d)
                return Subset(sub, range(len(sub)))

            # 同一落盘目录：末尾 n_val 个样本作验证 / 测试；也可用 val_dir / test_dir 单独指定
            sets = [Subset(ds, idx[:-n_val]),
                    _open(kwargs["val_dir"]) if kwargs.get("val_dir") else Subset(ds, idx[-n_val:]),
                    _open(kwargs["test_dir"]) if kwargs.get("test_dir") else Subset(ds, idx[-n_val:])]
        else:
            n_train = kwargs.pop("n_train", 1000)
            n_val = kwargs.pop("n_val", 120)
            n_test = kwargs.pop("n_test", 120)
            names = {f.name for f in fields(ShackSimConfig)}
            cfg = ShackSimConfig(**{k: v for k, v in kwargs.items() if k in names})
            # train / val / test 用不同种子，互不重叠
            sets = [ShackSimDataset(n_train, seed, cfg),
                    ShackSimDataset(n_val, seed + 77, cfg),
                    ShackSimDataset(n_test, seed + 99, cfg)]
        layout = build_subap_pixel_layout(kwargs.get("num_subap", 148),
                                         kwargs.get("cell_px", 16), image_size)
        meta = dict(num_subap=layout["num_subap"], cell_px=layout["cell_px"],
                    image_size=image_size, simulated=True, layout=layout)
        loaders = [
            DataLoader(sets[0], batch_size=batch_size, shuffle=True,
                       num_workers=num_workers, pin_memory=True, drop_last=False),
            DataLoader(sets[1], batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=True),
            DataLoader(sets[2], batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=True),
        ]
        return (*loaders, meta)
    else:
        raise ValueError(f"未知任务 '{task}'，可选: hartmann | zernike | shack")

    loaders = [
        DataLoader(sets[0], batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True, drop_last=False),
        DataLoader(sets[1], batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
        DataLoader(sets[2], batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    ]
    return (*loaders, meta)


__all__ = [
    "HartmannDataset", "HartmannSimDataset", "load_slope_labels",
    "center_psf", "centroid_xy",
    "ZernikeDataset", "Log1pTransform",
    "load_zernike_coeffs", "split_zernike_dataset", "split_hartmann_dataset",
    "TurbulencePhaseScreen", "make_simulated_dataset", "compute_slope_labels",
    "ShackSimDataset", "ShackCachedDataset", "ShackRealDataset",
    "ShackSimConfig", "simulate_sample",
    "build_dataloaders",
]
