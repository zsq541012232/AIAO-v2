# -*- coding: utf-8 -*-
"""数据集包。

推荐用法：
    from datasets import build_dataloaders
    train_loader, val_loader, test_loader, meta = build_dataloaders(task="hartmann", ...)
"""
import importlib

from .hartmann import (HartmannDataset, HartmannSimDataset, ZernikeLabeledSlopeDataset,
                       center_psf, centroid_xy, find_labeled_hartmann_indices,
                       get_indices_from_dir as get_indices_from_dir, load_slope_labels,
                       load_zernike_vector_full,
                       split_dataset as split_hartmann_dataset,
                       split_real_label_indices)
from .simulate import (GeneralPhaseSimulator, HartmannSimConfig,
                       OnlineHartmannSimDataset, PHASE_SOURCE_NAMES,
                       TurbulencePhaseScreen, build_hartmann_sim_config,
                       compute_slope_labels, make_simulated_dataset)
from .zernike import (Log1pTransform, ZernikeDataset,
                      get_indices_from_dir as get_zernike_indices,
                      load_zernike_coeffs, split_dataset as split_zernike_dataset)

from .ao_loop import (AOClosedLoopConfig, AOLoopSimulator, AOLoopTorchDataset,
                      REGIME_LABEL_ZH, REGIME_NAMES,
                      export_synthetic_real_zernike_dataset)
# 向后兼容别名
AOLoopConfig = AOClosedLoopConfig

# 惰性加载 shack / shack_sim：避免 `python -m datasets.shack` 时因子模块已在包初始化中导入
# 而触发 runpy 的 RuntimeWarning；对 `from datasets import ShackSimDataset` 等导入方式透明。
_SHACK_LAZY = {
    "ShackCachedDataset": ".shack",
    "ShackPairedRealDataset": ".shack",
    "ShackRealDataset": ".shack",
    "ShackSimDataset": ".shack",
    "calibrate_real_shack": ".shack",
    "generate_cache": ".shack",
    "read_gray_scaled": ".shack",
    "ShackSimConfig": ".shack_sim",
    "get_optics": ".shack_sim",
    "simulate_sample": ".shack_sim",
    "simulate_from_phase": ".shack_sim",
}


def __getattr__(name):
    mod_name = _SHACK_LAZY.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_SHACK_LAZY.keys()))


def build_dataloaders(task, data="real", data_dir=None, batch_size=32,
                      num_workers=4, seed=0, **kwargs):
    """按任务与数据来源构建 DataLoader。

    Args:
        task:        "hartmann" | "zernike" | "shack"
        data:        "real"（读 data_dir）| "sim"（在线仿真）| "cache"（落盘仿真，仅 shack）；
                     shack 任务下若提供 target_dir，则 data='real' 走成对实测微调
        data_dir:    实测数据目录 / shack 落盘目录
        batch_size:  批大小
        num_workers: DataLoader 进程数
        seed:        仿真随机种子
        kwargs:      透传给数据集 / 仿真函数

    Returns:
        train_loader, val_loader, test_loader, meta
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset

    from models.hartmann_geometry import build_subap_pixel_layout

    if task == "hartmann":
        if data == "sim":
            from dataclasses import asdict
            n_train = kwargs.pop("n_train", 1000)
            n_val = kwargs.pop("n_val", 120)
            n_test = kwargs.pop("n_test", 120)
            eval_only = bool(kwargs.pop("eval_only", False))
            sim_override = kwargs.pop("sim_config", None)
            source_weights = kwargs.pop("source_weights", None)
            legacy_keys = ("image_size", "extent", "d_over_r0", "defocus", "noise_std",
                           "wavefront_rms_waves", "shift", "center", "center_thr",
                           "num_subap", "phase_mode")
            base_kw = {k: kwargs[k] for k in legacy_keys
                       if k in kwargs and kwargs[k] is not None}
            cfg = build_hartmann_sim_config(base=base_kw, overrides=sim_override)
            # 结构参数与模型/部署输入保持一致（不被 sim_config 中的同名字段意外改乱）
            if "image_size" in kwargs and kwargs["image_size"] is not None:
                cfg.image_size = int(kwargs["image_size"])
            if "num_subap" in kwargs and kwargs["num_subap"] is not None:
                cfg.num_subap = int(kwargs["num_subap"])

            # 纯湍流模式直接走旧版固定集生成函数（无 sim_config 透传），保证与历史版本逐位一致；
            # universal 模式验证/测试固定预生成（同种子同配置，选优指标跨 epoch 可比）。
            def _make_fixed(n, s):
                if cfg.phase_mode == "turbulence" and source_weights is None:
                    leg_kw = dict(
                        image_size=cfg.image_size, extent=cfg.extent, d_over_r0=cfg.d_over_r0,
                        defocus=cfg.defocus, noise_std=cfg.noise_std,
                        wavefront_rms_waves=cfg.wavefront_rms_waves, shift=cfg.shift,
                        center=cfg.center, center_thr=cfg.center_thr, num_subap=cfg.num_subap,
                        phase_mode="turbulence")
                    return make_simulated_dataset(n, seed=s, **leg_kw)
                return make_simulated_dataset(
                    n, seed=s, sim_config=cfg, source_weights=source_weights)

            Xte, Yte, coefs_te, meta_te = _make_fixed(n_test, seed + 99)
            meta = dict(meta_te)
            meta["coefs_test"] = coefs_te
            meta["sources_test"] = meta_te["sources"] if cfg.phase_mode != "turbulence" else None
            meta["slope_rms_test"] = meta_te["slope_rms"]
            meta["sim_config"] = asdict(cfg)
            meta["phase_mode"] = cfg.phase_mode
            meta["train_online"] = bool(cfg.online_train and not eval_only)
            meta["train_source_weights"] = meta_te["source_weights"]
            meta["source_names"] = list(PHASE_SOURCE_NAMES)

            if eval_only:
                te_ds = HartmannSimDataset(Xte, Yte)
                te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False,
                                       num_workers=num_workers, pin_memory=True, drop_last=False)
                return te_loader, te_loader, te_loader, meta

            Xva, Yva, coefs_va, meta_va = _make_fixed(n_val, seed + 77)
            meta["coefs_val"] = coefs_va
            meta["sources_val"] = meta_va["sources"] if cfg.phase_mode != "turbulence" else None
            meta["slope_rms_val"] = meta_va["slope_rms"]

            if cfg.online_train:
                ds_tr = OnlineHartmannSimDataset(
                    n_train, cfg=cfg, seed=seed, source_weights=source_weights)
            else:
                Xtr, Ytr, _, meta_tr = _make_fixed(n_train, seed)
                ds_tr = HartmannSimDataset(Xtr, Ytr)
                meta["train_source_counts"] = meta_tr["source_counts"]
            sets = [ds_tr, HartmannSimDataset(Xva, Yva), HartmannSimDataset(Xte, Yte)]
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
        # 哈特曼子孔径阵列去噪与补全：输入整幅图 → 干净完整的整幅图
        from dataclasses import fields

        from .shack import (ShackCachedDataset, ShackPairedRealDataset,
                            ShackRealDataset, ShackSimDataset)
        from .shack_sim import ShackSimConfig, get_optics

        def _mk_loader(ds, shuffle=False):
            g = torch.Generator()
            g.manual_seed(seed)
            return DataLoader(
                ds, batch_size=batch_size, shuffle=shuffle,
                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                drop_last=False, generator=g if shuffle else None,
                persistent_workers=(num_workers > 0))

        def _split_indices(n_total, n_val=None, n_test=None, n_train=None):
            """生成互不相交的 train / val / test 下标，保证三者均非空。"""
            if n_total < 3:
                raise ValueError(f"样本总数 {n_total} 过少，无法切出非空 train/val/test（至少需 3 个）")
            nv = max(1, int(n_val)) if n_val is not None else max(1, int(round(n_total * 0.1)))
            nt = max(1, int(n_test)) if n_test is not None else max(1, int(round(n_total * 0.1)))
            if n_train is not None:
                ntr = int(n_train)
                if ntr < 1 or n_total - ntr < 2:
                    raise ValueError(f"n_train={ntr} 不合法：总数 {n_total}，train 需 ≥1 且给 val/test 至少各留 1")
                if ntr + nv + nt > n_total:
                    rem = n_total - ntr
                    nv = max(1, min(nv, rem - 1))
                    nt = max(1, rem - nv)
            else:
                ntr = n_total - nv - nt
                if ntr < 1:     # n_val / n_test 指定过大时回退到各 10%
                    nv = max(1, n_total // 10)
                    nt = max(1, n_total // 10)
                    ntr = n_total - nv - nt
            perm = np.random.default_rng(seed).permutation(n_total).tolist()
            # 从同一随机排列中连续切片，天然互不重叠
            return perm[:ntr], perm[ntr:ntr + nv], perm[ntr + nv:ntr + nv + nt]

        # -- 无标签真实图推理 --
        if data == "real" and not kwargs.get("target_dir"):
            if not data_dir:
                raise ValueError("data='real' 需要提供 data_dir")
            image_size = kwargs.get("image_size", 256)
            img_scale = kwargs.get("img_scale", "auto")
            if img_scale == 0:
                pass
            elif img_scale is not None and not isinstance(img_scale, (int, float)):
                img_scale = str(img_scale)
            ds = ShackRealDataset(data_dir, img_scale=img_scale,
                                  image_size=image_size,
                                  clip=kwargs.get("clip", True))
            loader = _mk_loader(ds, shuffle=False)
            meta = dict(num_subap=kwargs.get("num_subap", 148),
                        cell_px=kwargs.get("cell_px", 16),
                        image_size=image_size or 256,
                        outer_radius=kwargs.get("outer_radius", 0.90),
                        img_scale=img_scale, simulated=False, has_target=False,
                        unlabeled=True)
            return loader, loader, loader, meta

        def _valid_saved_sp(saved_sp):
            return bool(saved_sp and all(saved_sp.get(k) is not None
                                         for k in ("train", "val", "test")))

        def _disk_splits(n_total, n_val, n_test, n_train, val_dir, test_dir,
                         make_val, make_test, saved_sp):
            """磁盘型数据切分：支持 saved_sp 复现、外部 val_dir/test_dir（可只给一个）或自动切分。"""
            has_val, has_test = bool(val_dir), bool(test_dir)
            if _valid_saved_sp(saved_sp) and not has_val and not has_test:
                # 复现历史切分：过滤越界下标并保证各子集非空
                sets = []
                clean_idx = []
                for arr in (list(saved_sp[k]) for k in ("train", "val", "test")):
                    sub = [i for i in arr if 0 <= i < n_total]
                    if not sub:
                        raise ValueError("复现 split_indices 在当前数据集内为空，请检查数据目录或 --seed")
                    clean_idx.append(sub)
                    sets.append(Subset_full(full_ds_ref, sub))
                return sets, tuple(clean_idx)
            if has_val or has_test:
                tr_i = va_i = te_i = None
                perm = np.random.default_rng(seed).permutation(n_total).tolist()
                if has_val and has_test:
                    va_set, te_set = make_val(), make_test()
                elif has_test:      # 仅给 test_dir：从 data_dir 中留出 ~10% 做 val
                    nv = max(1, min(n_total - 1, int(n_val) if n_val else max(1, int(round(0.1 * n_total)))))
                    va_i, tr_i = perm[:nv], perm[nv:]
                    va_set = Subset_full(full_ds_ref, va_i)
                    te_set = make_test()
                else:               # 仅给 val_dir：从 data_dir 中留出 ~10% 做 test
                    nt = max(1, min(n_total - 1, int(n_test) if n_test else max(1, int(round(0.1 * n_total)))))
                    te_i, tr_i = perm[:nt], perm[nt:]
                    te_set = Subset_full(full_ds_ref, te_i)
                    va_set = make_val()
                return [Subset_full(full_ds_ref, tr_i) if tr_i is not None else full_ds_ref,
                        va_set, te_set], (tr_i, va_i, te_i)
            tr_i, va_i, te_i = _split_indices(n_total, n_val, n_test, n_train)
            return ([Subset_full(full_ds_ref, tr_i), Subset_full(full_ds_ref, va_i),
                     Subset_full(full_ds_ref, te_i)], (tr_i, va_i, te_i))

        # -- 成对实测微调 / 评估 --
        if data == "real":
            target_dir = kwargs["target_dir"]
            image_size = kwargs.get("image_size", 256)
            cell_px = kwargs.get("cell_px", 16)
            num_subap = kwargs.get("num_subap", 148)
            outer_radius = kwargs.get("outer_radius", 0.90)
            pair_kw = dict(img_scale=kwargs.get("img_scale", "auto"),
                           target_scale=kwargs.get("target_scale", "auto"),
                           image_size=image_size, cell_px=cell_px,
                           num_subap=num_subap, outer_radius=outer_radius,
                           missing_thresh=kwargs.get("missing_thresh", 0.08),
                           spot_fwhm_px=kwargs.get("spot_fwhm_px", 3.0),
                           sigma_blur_px=kwargs.get("sigma_blur_px", 0.6),
                           clip=kwargs.get("clip", True))
            full_ds_ref = ShackPairedRealDataset(data_dir, target_dir, **pair_kw)
            Subset_full = Subset
            va_kw = dict(pair_kw, img_scale=kwargs.get("val_img_scale", pair_kw["img_scale"]))
            sets, (tr_idx, va_idx, te_idx) = _disk_splits(
                len(full_ds_ref), kwargs.get("n_val"), kwargs.get("n_test"), kwargs.get("n_train"),
                kwargs.get("val_dir"), kwargs.get("test_dir"),
                lambda: ShackPairedRealDataset(kwargs["val_dir"], kwargs.get("val_target_dir") or target_dir, **va_kw),
                lambda: ShackPairedRealDataset(kwargs["test_dir"], kwargs.get("test_target_dir") or target_dir, **pair_kw),
                kwargs.get("split_indices"))
            layout = build_subap_pixel_layout(num_subap, cell_px,
                                              image_size or 256, outer_radius)
            opt = get_optics(cell_px, kwargs.get("spot_fwhm_px", 3.0),
                             kwargs.get("sigma_blur_px", 0.6), num_subap,
                             image_size or 256, outer_radius)
            meta = dict(num_subap=layout["num_subap"], cell_px=cell_px,
                        image_size=image_size or 256, outer_radius=float(layout["outer_radius"]),
                        img_scale=kwargs.get("img_scale", "auto"),
                        slope_per_px=opt.slope_per_px, simulated=False,
                        has_target=True, paired=True, layout=layout,
                        split_indices=(dict(train=tr_idx, val=va_idx, test=te_idx)
                                       if tr_idx is not None and va_idx is not None and te_idx is not None
                                       else None))
            return _mk_loader(sets[0], True), _mk_loader(sets[1]), _mk_loader(sets[2]), meta

        # -- 落盘仿真缓存 --
        if data == "cache":
            if not data_dir:
                raise ValueError("data='cache' 需要提供 data_dir（落盘目录）")
            ds = ShackCachedDataset(data_dir)
            cfg_d = ds.meta.get("config", {})
            cell_px = cfg_d.get("cell_px", kwargs.get("cell_px", 16))
            num_subap = cfg_d.get("num_subap", kwargs.get("num_subap", 148))
            image_size = cfg_d.get("image_size", kwargs.get("image_size", 256))
            outer_radius = cfg_d.get("outer_radius", kwargs.get("outer_radius", 0.90))
            full_ds_ref = ds
            Subset_full = Subset
            sets, (tr_i, va_i, te_i) = _disk_splits(
                len(ds), kwargs.get("n_val"), kwargs.get("n_test"), kwargs.get("n_train"),
                kwargs.get("val_dir"), kwargs.get("test_dir"),
                lambda: ShackCachedDataset(kwargs["val_dir"]),
                lambda: ShackCachedDataset(kwargs["test_dir"]),
                kwargs.get("split_indices"))
            split_info = (dict(train=tr_i, val=va_i, test=te_i)
                          if tr_i is not None and va_i is not None and te_i is not None else None)
            opt = get_optics(cell_px, cfg_d.get("spot_fwhm_px", 3.0),
                             cfg_d.get("sigma_blur_px", 0.6), num_subap,
                             image_size, outer_radius)
            layout = build_subap_pixel_layout(num_subap, cell_px, image_size, outer_radius)
            meta = dict(num_subap=layout["num_subap"], cell_px=cell_px,
                        image_size=image_size, outer_radius=float(layout["outer_radius"]),
                        slope_per_px=opt.slope_per_px, simulated=True,
                        has_target=True, layout=layout, split_indices=split_info,
                        sim_config=cfg_d)
            return _mk_loader(sets[0], True), _mk_loader(sets[1]), _mk_loader(sets[2]), meta

        if data != "sim":
            raise ValueError(f"shack 任务未知数据来源 '{data}'，可选 sim | cache | real")

        # -- 在线仿真 --
        n_train = kwargs.pop("n_train", 1000)
        n_val = kwargs.pop("n_val", 120)
        n_test = kwargs.pop("n_test", 120)
        sim_override = kwargs.pop("sim_config", None)
        names = {f.name for f in fields(ShackSimConfig)}
        tuple_keys = {k for k in names
                      if isinstance(getattr(ShackSimConfig(), k), tuple)}
        cfg_kw = {}
        if sim_override:
            cfg_kw.update({k: tuple(v) if k in tuple_keys and isinstance(v, list) else v
                           for k, v in sim_override.items() if k in names})
        for k, v in kwargs.items():
            if k in names and v is not None:
                cfg_kw[k] = tuple(v) if k in tuple_keys and isinstance(v, list) else v
        cfg_kw.setdefault("image_size", kwargs.get("image_size", 256))
        cfg_kw.setdefault("cell_px", kwargs.get("cell_px", 16))
        cfg_kw.setdefault("num_subap", kwargs.get("num_subap", 148))
        cfg_kw.setdefault("outer_radius", kwargs.get("outer_radius", 0.90))
        cfg = ShackSimConfig(**cfg_kw)
        image_size, cell_px = cfg.image_size, cfg.cell_px
        outer_radius = cfg.outer_radius
        sets = [ShackSimDataset(n_train, seed, cfg),
                ShackSimDataset(n_val, seed + 77, cfg),
                ShackSimDataset(n_test, seed + 99, cfg)]
        from dataclasses import asdict
        opt = get_optics(cell_px, cfg.spot_fwhm_px, cfg.sigma_blur_px,
                         cfg.num_subap, image_size, outer_radius)
        layout = build_subap_pixel_layout(cfg.num_subap, cell_px, image_size, outer_radius)
        meta = dict(num_subap=layout["num_subap"], cell_px=cell_px,
                    image_size=image_size, outer_radius=float(layout["outer_radius"]),
                    slope_per_px=opt.slope_per_px, spot_fwhm_px=cfg.spot_fwhm_px,
                    simulated=True, has_target=True, layout=layout,
                    sim_config=asdict(cfg))
        return _mk_loader(sets[0], True), _mk_loader(sets[1]), _mk_loader(sets[2]), meta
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
    "HartmannDataset", "HartmannSimDataset", "ZernikeLabeledSlopeDataset",
    "find_labeled_hartmann_indices", "split_real_label_indices", "load_zernike_vector_full",
    "get_indices_from_dir", "get_zernike_indices", "simulate_from_phase",
    "AOLoopSimulator", "AOLoopConfig", "AOLoopTorchDataset", "AOClosedLoopConfig",
    "REGIME_NAMES", "REGIME_LABEL_ZH", "export_synthetic_real_zernike_dataset",
    "load_slope_labels",
    "center_psf", "centroid_xy",
    "ZernikeDataset", "Log1pTransform",
    "load_zernike_coeffs", "split_zernike_dataset", "split_hartmann_dataset",
    "TurbulencePhaseScreen", "make_simulated_dataset", "compute_slope_labels",
    "HartmannSimConfig", "GeneralPhaseSimulator", "OnlineHartmannSimDataset",
    "PHASE_SOURCE_NAMES", "build_hartmann_sim_config",
    "ShackSimDataset", "ShackCachedDataset", "ShackRealDataset",
    "ShackPairedRealDataset", "ShackSimConfig", "simulate_sample", "get_optics",
    "calibrate_real_shack", "generate_cache", "read_gray_scaled",
    "build_dataloaders",
]
