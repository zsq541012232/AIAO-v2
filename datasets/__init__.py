# -*- coding: utf-8 -*-
"""数据集包。

推荐用法：
    from datasets import build_dataloaders
    train_loader, val_loader, test_loader, meta = build_dataloaders(task="hartmann", ...)

向后兼容：`from datasets import ZernikeDataset, split_dataset` 等旧写法仍可用。
"""
from .hartmann import (HartmannDataset, HartmannSimDataset, get_indices_from_dir,
                       load_slope_labels, split_dataset as split_hartmann_dataset)
from .simulate import (TurbulencePhaseScreen, compute_slope_labels,
                       make_simulated_dataset)
from .zernike import (Log1pTransform, ZernikeDataset,
                      ZernikeDatasetFixed3Channel, get_indices_from_dir as get_zernike_indices,
                      load_zernike_coeffs, split_dataset as split_zernike_dataset)


def build_dataloaders(task, data="real", data_dir=None, batch_size=32,
                      num_workers=4, seed=0, **kwargs):
    """按任务与数据来源构建 DataLoader。

    Args:
        task:        "hartmann" | "zernike"
        data:        "real"（读 data_dir）| "sim"（仿真生成，仅 hartmann 支持）
        data_dir:    实测数据目录
        batch_size:  批大小
        num_workers: DataLoader 进程数
        seed:        仿真随机种子
        kwargs:      透传给数据集 / 仿真函数

    Returns:
        train_loader, val_loader, test_loader, meta
    """
    import torch
    from torch.utils.data import DataLoader

    if task == "hartmann":
        if data == "sim":
            n_train = kwargs.pop("n_train", 1000)
            n_val = kwargs.pop("n_val", 120)
            n_test = kwargs.pop("n_test", 120)
            sim_kw = {k: v for k, v in kwargs.items()
                      if k in ("image_size", "extent", "d_over_r0", "defocus",
                               "noise_std", "wavefront_rms_waves", "shift",
                               "num_subap")}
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
            prefixes = kwargs.get("prefixes", ("imgIF", "imgPoDF"))
            image_size = kwargs.get("image_size")
            img_scale = kwargs.get("img_scale", 255.0)
            tr, va, te = split_hartmann_dataset(data_dir)
            def mk(idx):
                return HartmannDataset(data_dir, idx, prefixes, num_subap,
                                        image_size, img_scale)
            sets = [mk(tr), mk(va), mk(te)]
            meta = dict(num_subap=num_subap, prefixes=prefixes,
                        img_scale=img_scale, simulated=False)
    elif task == "zernike":
        if not data_dir:
            raise ValueError("zernike 任务需要提供 data_dir")
        num_modes = kwargs.get("num_modes", 35)
        prefixes = kwargs.get("prefixes", ("imgIF", "imgPoDF"))
        use_log = kwargs.get("use_log_preprocess", True)
        fixed3 = kwargs.get("use_fixed_3channel", False)
        tr, va, te = split_zernike_dataset(data_dir)
        cls = ZernikeDatasetFixed3Channel if fixed3 else ZernikeDataset
        def mk(idx):
            if fixed3:
                return cls(data_dir, idx, input_types=prefixes,
                           num_modes=num_modes, use_log_preprocess=use_log)
            return cls(data_dir, idx, prefixes=prefixes,
                       num_modes=num_modes, use_log_preprocess=use_log)
        sets = [mk(tr), mk(va), mk(te)]
        meta = dict(num_modes=num_modes, prefixes=prefixes, simulated=False)
    else:
        raise ValueError(f"未知任务 '{task}'，可选: hartmann | zernike")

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
    "ZernikeDataset", "ZernikeDatasetFixed3Channel", "Log1pTransform",
    "load_zernike_coeffs", "split_zernike_dataset", "split_hartmann_dataset",
    "TurbulencePhaseScreen", "make_simulated_dataset", "compute_slope_labels",
    "build_dataloaders",
]
