# -*- coding: utf-8 -*-
"""训练循环公共组件：统一解包、有监督评估、最优 checkpoint 跟踪与训练曲线绘制。

预训练（常规 / AO 闭环）与迁移微调（通用 / 抗遗忘）共用本模块，避免各写一套
epoch 循环、CSV 落盘与 best 权重恢复逻辑。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from common import save_checkpoint, unpack_batch
from models import ShackRestoreLoss
from metrics import (ShackGeometry, mode_breakdown, shack_batch_stats,
                     sign_error_ratio, slope_metrics, summarize_shack_stats,
                     wavefront_rms)


def clean_meta(meta, max_arr=100000):
    """把 dataloader meta 转为可安全写入 checkpoint 的纯 Python 结构（剔除大系数表）。"""
    if meta is None or isinstance(meta, (str, int, float, bool)):
        return meta
    if isinstance(meta, np.ndarray):
        return meta.tolist() if meta.size <= max_arr else None
    if torch.is_tensor(meta):
        return meta.tolist() if meta.numel() <= max_arr else None
    if isinstance(meta, dict):
        out = {}
        for k, v in meta.items():
            if k in ("coefs_val", "coefs_test"):
                continue
            val = clean_meta(v, max_arr)
            if val is not None:
                out[str(k)] = val
        return out
    if isinstance(meta, (list, tuple)):
        vals = [clean_meta(v, max_arr) for v in meta]
        return [v for v in vals if v is not None]
    return None


def compute_supervised_loss(criterion, out, targets, extra):
    if isinstance(criterion, ShackRestoreLoss):
        return criterion(out, targets, missing=extra.get("missing"))
    return criterion(out, targets)


@torch.no_grad()
def evaluate_loader(net, loader, criterion, device, task, basis=None, coefs=None, groups=None):
    """在验证/测试 DataLoader 上评估，返回 (指标 dict, 预测 numpy, 真值 numpy)。

    `groups`（可选）：逐样本分组标签（如仿真相位族 `sources_val`），提供时额外输出
    `rel_<group>` / `cos_<group>` 与跨组最差值 `worst_src_rel`。
    """
    net.eval()
    tot, nb = 0.0, 0
    comp_tot = {}
    preds, trues = [], []
    shack_batches = []
    geom = getattr(criterion, "shack_geom", None)
    if task == "shack" and geom is None:
        geom = ShackGeometry()

    for batch in loader:
        imgs, targets, extra = unpack_batch(batch, device)
        if targets is None:
            raise ValueError("验证/测试 DataLoader 没有 target（真实无标签推理请用 test.py）")
        out = net(imgs)
        loss = compute_supervised_loss(criterion, out, targets, extra)
        if isinstance(criterion, ShackRestoreLoss):
            for k, v in criterion.last_components.items():
                comp_tot[k] = comp_tot.get(k, 0.0) + v * imgs.size(0)
        bs = imgs.size(0)
        tot += float(loss.item()) * bs
        nb += bs
        preds.append(out.cpu().numpy())
        trues.append(targets.cpu().numpy())
        if task == "shack":
            def _np(v):
                return v.cpu().numpy() if torch.is_tensor(v) else v
            shack_batches.append((_np(out), _np(targets), _np(extra.get("missing")),
                                  _np(extra.get("cog_input")), _np(extra.get("slope"))))

    res = dict(loss=tot / max(nb, 1))
    for k, v in comp_tot.items():
        res[f"loss_{k}"] = v / max(nb, 1)
    P = np.concatenate(preds, 0)
    T = np.concatenate(trues, 0)
    if task == "hartmann":
        rel, cos = slope_metrics(P, T)
        res.update(rel=rel, cos=cos)
        if groups is not None and len(groups) == len(T):
            g_arr = np.asarray(groups)
            src_rels = []
            for g in sorted(set(g_arr.tolist())):
                m = g_arr == g
                if m.any():
                    r_g, c_g = slope_metrics(P[m], T[m])
                    key = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(g))
                    res[f"rel_{key}"] = r_g
                    res[f"cos_{key}"] = c_g
                    src_rels.append(r_g)
            if src_rels:
                res["worst_src_rel"] = float(max(src_rels))
        if basis is not None and coefs is not None and len(coefs) == len(P):
            total, per = wavefront_rms(P, coefs, basis)
            bd = mode_breakdown(per, basis.mode_n)
            res.update(wave=total, **{f"wave_{k}": v for k, v in bd.items() if k != "total"})
    elif task == "shack":
        per_all = {}
        for p_i, t_i, m_i, ci_i, st_i in shack_batches:
            b_res = shack_batch_stats(p_i, t_i, geom, missing=m_i, cog_input=ci_i, slope_true=st_i)
            for k, arr in b_res.items():
                per_all.setdefault(k, []).append(np.asarray(arr, dtype=np.float64))
        res.update(summarize_shack_stats({k: np.concatenate(v, 0) for k, v in per_all.items()}))
    else:
        res.update(sign_err=sign_error_ratio(P, T))
    return res, P, T


class CheckpointTracker:
    """统一管理 history CSV、按最小化指标保存最优权重、训练后恢复最优权重。"""

    def __init__(self, ckpt_path, csv_path, select_metric, model_name, model_config, args_dict):
        self.ckpt_path = ckpt_path
        self.csv_path = csv_path
        self.select_metric = select_metric
        self.model_name = model_name
        self.model_config = dict(model_config)
        self.args_dict = dict(args_dict)
        self.history = []
        self.best = float("inf")
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)

    def record(self, row, metric_value, model, meta, epoch_note=""):
        """追加一行日志并落盘；若 metric_value 有限且更优则保存 checkpoint。返回是否刷新最优。"""
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(self.csv_path, index=False)
        cur = float(metric_value)
        if not np.isfinite(cur):
            print(f"    警告：{self.select_metric}={cur} 非有限值，跳过保存 checkpoint", flush=True)
            return False
        improved = cur < self.best
        if improved:
            self.best = cur
            save_checkpoint(self.ckpt_path, model, self.model_name, self.model_config,
                            self.args_dict, meta, self.select_metric, self.best)
        print(f"    {epoch_note}  (best {self.select_metric}={self.best:.4f})", flush=True)
        return improved

    def load_best(self, model, device, verbose=True):
        from common import load_checkpoint
        if not os.path.isfile(self.ckpt_path):
            raise RuntimeError(
                f"训练未产生可用的最优权重文件（{self.ckpt_path}），"
                f"可能所有 epoch 的 {self.select_metric} 均为非有限值，请检查学习率与数据")
        _, sd, _, _, _ = load_checkpoint(self.ckpt_path, device="cpu")
        model.load_state_dict(sd)
        model.eval()
        if verbose:
            print(f">>> 已加载最优验证权重: {self.ckpt_path} "
                  f"(best {self.select_metric}={self.best:.4f})")
        return model


def plot_history(history, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history)
    keys = [k for k in ("train_loss", "val_loss", "val_cent_rmse", "val_cent_rmse_miss",
                        "val_flux_rel", "val_psnr", "val_wave_res", "val_rel", "val_cos",
                        "val_wave", "val_sign_err", "lr") if k in df.columns]
    if "val_rel" not in keys and "val_loss" not in keys:
        keys = [c for c in df.columns if c.startswith("val_")][:6] + (["lr"] if "lr" in df.columns else [])
    n = max(len(keys), 1)
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4 * nrow), squeeze=False)
    for ax, k in zip(axes.flatten(), keys):
        ax.plot(df["epoch"], df[k], lw=2)
        ax.set_title(k)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":")
    for ax in axes.flatten()[len(keys):]:
        ax.axis("off")
    plt.suptitle(title, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    训练曲线: {path}")


def make_adamw_onecycle(model_or_params, lr, weight_decay, steps_per_epoch, epochs, pct_start=0.1):
    params = model_or_params.parameters() if hasattr(model_or_params, "parameters") else model_or_params
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=max(int(steps_per_epoch), 1),
        epochs=max(int(epochs), 1), pct_start=pct_start)
    return optimizer, scheduler
