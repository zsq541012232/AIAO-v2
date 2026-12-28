# -*- coding: utf-8 -*-
"""Checkpoint 读写与「按 checkpoint 精确重建模型」的统一实现。

合并了原 `test.py`（build_model_from_ckpt）、`analyze_shack.py`（load_shack_model）与
`analyze_hartmann.py` 中三份重复的网络结构参数恢复逻辑。
"""
from __future__ import annotations

import os

import torch

from models import build_model


def load_checkpoint(path, device="cpu"):
    """加载 .pth，统一返回 (ckpt, state_dict, model_config, saved_args, meta) 五元组。"""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"找不到权重文件: {path}")
    ck = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ck, dict):
        ck = {"state_dict": ck}
    sd = ck["state_dict"] if "state_dict" in ck else ck
    mcfg = dict(ck.get("model_config") or {})
    sa = dict(ck.get("args") or {}) if isinstance(ck.get("args"), dict) else {}
    meta = dict(ck.get("meta") or {}) if isinstance(ck.get("meta"), dict) else {}
    return ck, sd, mcfg, sa, meta


def save_checkpoint(path, model, model_name, model_config, args_dict, meta,
                    select_metric, best_value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(dict(
        state_dict=model.state_dict(), model_name=model_name, model_config=dict(model_config),
        select_metric=select_metric, best_value=float(best_value), args=dict(args_dict), meta=meta,
    ), path)


def infer_task_from_name(model_name, default=None):
    if not model_name:
        return default
    if model_name == "shack":
        return "shack"
    if model_name == "hartmann":
        return "hartmann"
    if model_name.startswith("zernike"):
        return "zernike"
    return default


def infer_model_config(task, model_name=None, ckpt=None, overrides=None):
    """按优先级「显式 overrides > ckpt.model_config > ckpt.args > 默认值」还原网络结构参数。

    Returns:
        (model_name, model_config)
    """
    ckpt = ckpt if isinstance(ckpt, dict) else {}
    mcfg = dict(ckpt.get("model_config") or {})
    sa = dict(ckpt.get("args") or {}) if isinstance(ckpt.get("args"), dict) else {}
    ov = {k: v for k, v in (overrides or {}).items() if v is not None}

    model_name = (model_name or ckpt.get("model_name") or sa.get("model")
                  or mcfg.get("arch") or None)
    if model_name is None:
        model_name = {"shack": "shack", "hartmann": "hartmann"}.get(task, "zernike_unet")

    def pick(key, default, mcfg_key=None):
        # 同时接受 CLI 参数名（如 num_modes）与模型构造参数名（如 num_outputs）作为 overrides 键
        keys = list(dict.fromkeys(k for k in (key, mcfg_key) if k))
        ov_vals = [ov[k] for k in keys if k in ov and ov[k] is not None]
        if ov_vals:
            if any(v != ov_vals[0] for v in ov_vals[1:]):
                raise ValueError("overrides 中存在冲突键值: " +
                                 ", ".join(f"{k}={ov[k]}" for k in keys if k in ov))
            return ov_vals[0]
        mk = mcfg_key or key
        if mcfg.get(mk) is not None:
            return mcfg[mk]
        if mcfg_key and mcfg.get(key) is not None:
            return mcfg[key]
        for k in keys:
            if sa.get(k) is not None:
                return sa[k]
        return default

    prefixes = ov.get("prefixes") or sa.get("prefixes") or "IFimg,DFimg"
    if isinstance(prefixes, str):
        in_ch_default = len([p for p in prefixes.split(",") if p])
    else:
        in_ch_default = len(prefixes)

    if model_name == "shack" or task == "shack":
        model_name = "shack"
        use_mask = mcfg.get("use_cell_mask", not sa.get("no_cell_mask", False))
        if "use_cell_mask" in ov:
            use_mask = bool(ov["use_cell_mask"])
        cfg = dict(
            num_subap=int(pick("num_subap", 148)),
            cell_px=int(pick("cell_px", 16)),
            image_size=int(pick("image_size", 256)),
            outer_radius=float(pick("outer_radius", 0.90)),
            in_channels=int(pick("in_channels", int(mcfg.get("in_channels") or 1))),
            base_ch=int(pick("base_ch", 32)),
            dim=int(pick("dim", 128)),
            depth=int(pick("depth", 6)),
            heads=int(pick("heads", 4)),
            use_cell_mask=bool(use_mask),
        )
    elif model_name == "hartmann":
        cfg = dict(
            num_subap=int(pick("num_subap", 148)),
            base_ch=int(pick("base_ch", 24)),
            in_channels=int(mcfg.get("in_channels") or pick("in_channels", in_ch_default)),
        )
    elif model_name == "zernike_resnet":
        cfg = dict(
            num_outputs=int(pick("num_modes", 35, mcfg_key="num_outputs")),
            in_channels=int(pick("in_channels", int(mcfg.get("in_channels") or in_ch_default))),
            weight_path=None,
        )
    else:
        cfg = dict(
            num_outputs=int(pick("num_modes", 35, mcfg_key="num_outputs")),
            in_channels=int(pick("in_channels", int(mcfg.get("in_channels") or in_ch_default))),
            base_channels=int(pick("base_channels", 64)),
        )
    return model_name, cfg


def build_model_from_ckpt(ckpt, task=None, model_name=None, overrides=None):
    """根据 checkpoint 字典重建未加载权重的模型，返回 (net, model_name, model_cfg, task)。"""
    ckpt = ckpt if isinstance(ckpt, dict) else {}
    sa = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    task = task or sa.get("task") or infer_task_from_name(
        model_name or ckpt.get("model_name"), default="hartmann")
    model_name, cfg = infer_model_config(task, model_name=model_name, ckpt=ckpt, overrides=overrides)
    return build_model(model_name, **cfg), model_name, cfg, task


def load_model_from_checkpoint(path, device="cpu", task=None, model_name=None, overrides=None,
                               strict=True):
    """加载权重并精确恢复结构，返回 (model, info_dict)。"""
    ck, sd, mcfg, sa, meta = load_checkpoint(path, device="cpu")
    net, resolved_name, cfg, resolved_task = build_model_from_ckpt(
        ck, task=task, model_name=model_name, overrides=overrides)
    net.load_state_dict(sd, strict=strict)
    net.to(device).eval()
    info = dict(ckpt=ck, state_dict=sd, model_config=mcfg, saved_args=sa, meta=meta,
                model_name=resolved_name, cfg=cfg, task=resolved_task,
                weights_path=os.path.abspath(path))
    return net, info
