# -*- coding: utf-8 -*-
"""分析脚本共用的工程辅助模块（不含任何特定任务的物理模型或指标）。

被 `analyze_shack.py`（哈特曼图像复原）与 `analyze_hartmann.py`（PSF → 斜率反演）共同引用，
只负责读 checkpoint、批量推理、参数解析、代表样本去重挑选与 JSON 序列化，
保证两个任务的独立分析脚本不互相复制工程样板代码，也不引入对方任务的依赖。
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


def parse_kv_overrides(pairs, allowed=None):
    """把命令行重复的 `key=value` 字符串解析为 dict（值优先按 JSON 解析，失败则保留字符串）。

    Args:
        pairs:   `["key=value", ...]` 列表
        allowed: 可选允许字段集合/元组；若给定，遇到未知字段直接报错提示
    Returns:
        dict
    """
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


def parse_img_scale(val, default="auto"):
    """解析 --img_scale（auto / none 或数值字符串）。"""
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("auto", "none"):
        return "auto"
    return float(val)


def load_checkpoint(path, device="cpu"):
    """加载 .pth checkpoint，统一返回五元组。

    Returns:
        ckpt:       原始 dict（若不是 dict 则包装为 {"state_dict": ckpt}）
        state_dict: 模型权重 state_dict
        model_cfg:  ckpt['model_config'] 或 {}
        saved_args: ckpt['args'] 或 {}
        meta:       ckpt['meta'] 或 {}
    """
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"找不到权重文件: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ck, dict):
        ck = {"state_dict": ck}
    sd = ck["state_dict"] if "state_dict" in ck else ck
    mcfg = dict(ck.get("model_config") or {})
    sa = dict(ck.get("args") or {}) if isinstance(ck.get("args"), dict) else {}
    meta = dict(ck.get("meta") or {}) if isinstance(ck.get("meta"), dict) else {}
    return ck, sd, mcfg, sa, meta


@torch.no_grad()
def infer_batches(model, inputs, device, batch_size=8):
    """对 numpy 批量输入做无梯度前向推理，返回拼接后的 numpy 输出。

    `inputs` 支持 [N, H, W]（自动补单通道 [N, 1, H, W]）或 [N, C, H, W]。
    """
    arr = np.asarray(inputs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None]
    model.eval()
    outs = []
    for s in range(0, len(arr), max(int(batch_size), 1)):
        x = torch.from_numpy(arr[s:s + max(int(batch_size), 1)]).float().to(device)
        outs.append(model(x).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def pick_representatives(pool, selectors, num_show=3):
    """按多个目标选择器挑选互不重复的代表样本（按对象身份去重，支持 dict 含 numpy 数组）。

    Args:
        pool:      候选对象列表（通常为 dict）
        selectors: `[(选择器名, score_fn, mode), ...]`，其中 `mode` 为：
                   - `"median"`：挑选 score 最接近候选池中位数者（典型样本）
                   - `"min"`：挑选 score 最小者
                   - `"max"`：挑选 score 最大者
        num_show:  最终保留的最大样本数
    Returns:
        选中的对象列表（保持选择器优先级顺序）
    """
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

    # 兜底补齐（按原顺序找未入选的项）
    for item in pool:
        if len(chosen) >= num_show:
            break
        _add(item)
    return chosen[:num_show]


def to_jsonable(obj):
    """递归转换 numpy 类型为原生 Python 类型，并把 NaN/Inf 变为 None（保证严格 JSON）。"""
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
    """保存严格 JSON（UTF-8，2 空格缩进，NaN -> null）。"""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
