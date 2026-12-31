# -*- coding: utf-8 -*-
"""训练 / 测试 / 分析共用的运行时小工具（参数解析、batch 解包、批量推理、序列化）。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch


def parse_kv_overrides(pairs, allowed=None):
    """把重复的 `key=value` 参数解析为 dict（值优先按 JSON 解析，失败保留字符串）。"""
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"覆盖参数需要 key=value 格式，收到: {item}")
        k, v = item.split("=", 1)
        k = k.strip()
        if allowed is not None and k not in allowed:
            raise ValueError(f"未知参数 '{k}'，可选字段: {sorted(allowed)}")
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        out[k] = val
    return out


def parse_shack_sim_overrides(pairs):
    """解析 --sim_set，并校验字段属于 ShackSimConfig、自动把 list 还原为 tuple。"""
    from dataclasses import fields
    from datasets.shack_sim import ShackSimConfig
    names = {f.name for f in fields(ShackSimConfig)}
    defaults = ShackSimConfig()
    raw = parse_kv_overrides(pairs, allowed=names)
    out = {}
    for k, val in raw.items():
        if isinstance(getattr(defaults, k), tuple) and isinstance(val, list):
            val = tuple(val)
        out[k] = val
    return out


def parse_hartmann_sim_overrides(pairs):
    """解析 PSF→斜率 `--sim_set`，校验字段属于 HartmannSimConfig 并把 list 还原为 tuple。"""
    from dataclasses import fields
    from datasets.simulate import HartmannSimConfig
    names = {f.name for f in fields(HartmannSimConfig)}
    defaults = HartmannSimConfig()
    raw = parse_kv_overrides(pairs, allowed=names)
    out = {}
    for k, val in raw.items():
        if isinstance(getattr(defaults, k), tuple) and isinstance(val, list):
            val = tuple(val)
        out[k] = val
    return out


def parse_img_scale(val, default="auto"):
    """解析 --img_scale（auto / none 或数值）。"""
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("auto", "none"):
        return "auto"
    return float(val)


def explicit_cli(flag, argv=None):
    """判断某个命令行 flag 是否被用户显式传入（支持 --flag value 与 --flag=value）。"""
    argv = sys.argv[1:] if argv is None else argv
    return flag in argv or any(a.startswith(flag + "=") for a in argv)


def resolve_device(spec="auto"):
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def seed_everything(seed):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))


def unpack_batch(batch, device):
    """兼容 tuple（hartmann/zernike）与 dict（shack）两种 batch，返回 (imgs, targets, extra)。"""
    if isinstance(batch, dict):
        imgs = batch["input"].to(device, non_blocking=True)
        targets = batch.get("target")
        if targets is not None and torch.is_tensor(targets):
            targets = targets.to(device, non_blocking=True)
        else:
            targets = None
        extra = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items() if k not in ("input", "target")}
        return imgs, targets, extra
    imgs, targets = batch
    return imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True), {}


@torch.no_grad()
def infer_batches(model, inputs, device, batch_size=8):
    """对 numpy 输入分批做无梯度前向，返回拼接后的 numpy 输出。"""
    arr = np.asarray(inputs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None]
    was_training = model.training
    model.eval()
    outs = []
    for s in range(0, len(arr), max(int(batch_size), 1)):
        x = torch.from_numpy(arr[s:s + max(int(batch_size), 1)]).float().to(device)
        outs.append(model(x).detach().cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(outs, axis=0)


def pick_representatives(pool, selectors, num_show=3):
    """按多个 `(名称, score_fn, mode)` 选择器挑选互不重复的代表样本。"""
    pool = list(pool)
    if not pool or num_show <= 0:
        return []
    chosen = []

    def _add(item):
        if item is not None and all(item is not c for c in chosen) and len(chosen) < num_show:
            chosen.append(item)
            return True
        return False

    for _name, fn, mode in selectors:
        if len(chosen) >= num_show:
            break
        vals = np.asarray([float(fn(p)) for p in pool], dtype=np.float64)
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        valid_items = [p for p, ok in zip(pool, finite) if ok]
        valid_vals = vals[finite]
        if mode == "min":
            idx = int(np.argmin(valid_vals))
            _add(valid_items[idx])
        elif mode == "max":
            idx = int(np.argmax(valid_vals))
            _add(valid_items[idx])
        elif mode == "median":
            med = float(np.median(valid_vals))
            idx = int(np.argmin(np.abs(valid_vals - med)))
            _add(valid_items[idx])
        else:
            raise ValueError(f"未知选择器模式: {mode}（应为 min / median / max）")

    for item in pool:
        if len(chosen) >= num_show:
            break
        _add(item)
    return chosen[:num_show]


def to_jsonable(obj):
    """递归转 numpy 为原生 Python 类型，并把 NaN/Inf 变为 None（保证严格 JSON）。"""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def save_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
