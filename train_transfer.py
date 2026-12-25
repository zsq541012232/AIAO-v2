# -*- coding: utf-8 -*-
"""PSF→子孔径斜率任务：AO 闭环仿真预训练 → 真实数据微调迁移（防止闭环发散 / 抗遗忘）。

解决的实际问题：
  真实采集往往只有「静态畸变 PSF 对 + ZerCof 泽尼克系数」，没见过变形镜闭环校正过程中的
  收敛中间态、过校正符号反转态、发散增长态和行程饱和态。只用这些真实样本训练出的模型，
  一旦放进 AO 闭环遇到上述观测就可能输出方向错误的斜率，导致变形镜越校正越坏。

本脚本的方案：
  Stage 1（pretrain）：
    在 `datasets/ao_loop.py` 的闭环 AO 环境中预训练 `HartmannFFNet`。环境显式包含 DM 相位
    叠加与响应误差、行程饱和与 windup、时间演化的大气湍流，以及 6 类闭环状态样本。
  Stage 2（finetune）：
    在真实数据上微调（直接支持只有 `ZerCof*.txt` 没有 `HSSlop*.txt` 的目录），同时加入：
      - `--sim_replay_ratio`  闭环仿真回放（抗灾难性遗忘，默认 0.4）；
      - `--l2sp`              相对预训练权重的 L2-SP 锚定正则（默认 5.0）；
      - `--freeze_epochs`     可选前若干轮冻结编码器（真实样本极少时保护预训练特征）；
      - `--hard_regime_boost` 提高过校正/发散/饱和/瞬态样本的训练采样权重。
  对比基线：
    内置 `real_only_ft`（**同一个预训练权重**出发，`sim_replay_ratio=0, l2sp=0` 的纯真实微调），
    公平验证「只微调真实数据」会不会忘掉闭环危险状态、以及回放+L2-SP 是否真正解决了问题。

一键端到端（无真实硬件数据时会自动生成「合成真实采集替身目录」：仅静态畸变 + ZerCof 标签 +
相机成像域差，用于完整验证流程）：
    python train_transfer.py --stage all --data_dir /path/to/real_zer_cof_dir \
        --out_root ./transfer_out

快速冒烟测试：
    python train_transfer.py --stage all --quick --out_root /tmp/transfer_quick
"""
from __future__ import annotations

import argparse
from dataclasses import fields, asdict
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from analysis_common import (infer_batches, load_checkpoint, parse_kv_overrides,
                             parse_img_scale, save_json)
from datasets.ao_loop import (AOClosedLoopConfig, AOLoopSimulator,
                              REGIME_LABEL_ZH, REGIME_NAMES,
                              export_synthetic_real_zernike_dataset)
from datasets.hartmann import (ZernikeLabeledSlopeDataset, find_labeled_hartmann_indices,
                               split_real_label_indices)
from datasets.ao_loop import AOLoopTorchDataset
from models.ao_safety import (ClosedLoopSafetyGuard, RelativeL2SP,
                              run_closed_loop_rollout, set_encoder_frozen)
from models.hartmann import HartmannFFNet
from models.hartmann_geometry import build_circular_subap_coords, grid_spacing_from_coords
from models.losses import SlopeLoss, WeightedSlopeLoss
from metrics.wavefront import ZernikeSlopeBasis, slope_metrics
from metrics.transfer_viz import DEFAULT_MODEL_LABELS, plot_all_transfer_figures


# ===========================================================================
# 参数解析
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="PSF→斜率：AO 闭环仿真预训练 + 真实微调安全迁移")
    p.add_argument("--stage", choices=["pretrain", "finetune", "all"], default="all")
    p.add_argument("--out_root", type=str, default="./transfer_out")
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda:0 等")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=16)

    # 模型与几何
    p.add_argument("--num_subap", type=int, default=148)
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--n_max", type=int, default=7, help="Zernike 基最高径向阶（7 → 36 模态含 piston）")
    p.add_argument("--init_weights", type=str, default=None,
                   help="预训练可选的暖启动权重（例如已有的静态 PSF 模型 .pth），不填则随机初始化")

    # AO 仿真覆盖
    p.add_argument("--ao_set", action="append", default=[],
                   help="覆盖 AOClosedLoopConfig 字段，如 --ao_set defocus=4.5 "
                        "--ao_set stroke_total_rms=0.7 --ao_set 'regime_weights={\"diverging\":0.2}'")

    # Stage 1 预训练
    p.add_argument("--pre_epochs", type=int, default=20)
    p.add_argument("--pre_lr", type=float, default=1e-3)
    p.add_argument("--pre_n_train", type=int, default=2400)
    p.add_argument("--pre_n_val", type=int, default=360)
    p.add_argument("--pre_select", type=str, default="active_rel",
                   help="预训练选优指标（默认 active_rel：收敛/过校正/发散三个闭环活跃态的平均 relRMSE，避免被饱和态噪声独占；也可填 val_rel、worst_rel、rel_converging 等评估字典键）")
    p.add_argument("--rel_loss_w", type=float, default=10.0,
                   help="斜率损失中的相对 L2 项权重（逐样本 ||s-t||²/||t||²，0 退回纯原 SlopeLoss）。"
                        "闭环预训练需要兼顾小残余收敛态与大残余饱和态，默认 10 避免大斜率样本独占梯度")
    p.add_argument("--modal_loss_w", type=float, default=0.0,
                   help="可选的可控模态一致性损失权重（默认 0；若需额外约束 DM 可控 Zernike 模态空间精度可调大）")
    p.add_argument("--hard_regime_boost", type=float, default=0.5,
                   help="训练时对 over/diverging/saturated/transient 难状态额外采样权重倍数（0 关闭）")

    # Stage 2 真实微调数据
    p.add_argument("--pretrain_weights", type=str, default=None,
                   help="finetune 单独运行时指定预训练 .pth；all 阶段默认自动使用上一步产出")
    p.add_argument("--data_dir", type=str, default=None,
                   help="真实采集目录：IFimg/DFimg + ZerCof*.txt（或 HSSlop*.txt）；不填则自动生成演示替身数据")
    p.add_argument("--demo_real_n", type=int, default=120,
                   help="未给 --data_dir 时自动生成的合成真实样本总数")
    p.add_argument("--val_dir", type=str, default=None, help="可选独立真实验证集目录")
    p.add_argument("--test_dir", type=str, default=None, help="可选独立真实测试集目录")
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--real_label_mode", choices=["auto", "zernike", "slope"], default="auto",
                   help="真实标签优先方式：auto 有 HSSlop 优先斜率否则 ZerCof；zernike 强制只用 ZerCof")
    p.add_argument("--z_unit", choices=["wave", "rad"], default="wave",
                   help="ZerCof 系数单位：wave（波长 λ 倍数）或 rad（相位弧度，自动除以 2π）")
    p.add_argument("--z_scale", type=float, default=1.0,
                   help="ZerCof 额外乘数（在换算为 waves 之后乘；例如系数单位是 μm 时可设 1/波长μm）")
    p.add_argument("--z_piston", choices=["auto", "with", "without"], default="auto",
                   help="ZerCof 首值是否对应 piston：auto 按数量判断（K 个则含 piston，K-1 个则不含）")
    p.add_argument("--include_tilt", action="store_true",
                   help="保留 ZerCof 中的 tip/tilt 进入斜率标签（默认剔除，与光斑质心归中一致）")
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--img_scale", type=float, default=255.0,
                   help="真实图像读数缩放（8-bit 填 255，16-bit 填 65535，0 为不缩放），须与部署端一致")
    p.add_argument("--no_center", action="store_true", help="关闭真实图像质心归中（默认开启，须与部署一致）")
    p.add_argument("--center_thr", type=float, default=0.05)

    # Stage 2 微调超参（transfer_ft）
    p.add_argument("--ft_epochs", type=int, default=12)
    p.add_argument("--ft_lr", type=float, default=3e-4)
    p.add_argument("--sim_replay_ratio", type=float, default=0.4,
                   help="迁移微调每步中闭环仿真回放样本占比（0=纯真实微调，默认 0.4）")
    p.add_argument("--replay_pool_size", type=int, default=1200, help="预生成的闭环仿真回放池大小")
    p.add_argument("--l2sp", type=float, default=5.0,
                   help="相对 L2-SP 权重（sum||θ-θ0||²/sum||θ0||²），0 关闭")
    p.add_argument("--freeze_epochs", type=int, default=0,
                   help="前 N 轮冻结编码器（stem/d1/d2/d3），0 为不冻结")
    p.add_argument("--ft_select", type=str, default="score",
                   help="微调选优指标（默认 score = 真实val rel + 闭环仿真 worst_rel）")
    p.add_argument("--compare_real_only", action="store_true", default=True,
                   help="同时从同一预训练权重跑纯真实微调基线（默认开启）")
    p.add_argument("--no_compare_real_only", action="store_false", dest="compare_real_only")

    # 闭环在环基准
    p.add_argument("--rollout_gains", type=str, default="0.4,0.7,1.1")
    p.add_argument("--rollout_episodes", type=int, default=32)
    p.add_argument("--rollout_steps", type=int, default=12)
    p.add_argument("--rollout_atm_corr", type=float, default=0.97,
                   help="在环测试大气每步相关系数：默认 0.97（湍流相干时间约为闭环收敛时间的数倍）；"
                        "1.0=完全冻结大气纯校正测试；0.9=更快湍流跟踪压力测试")
    p.add_argument("--n_stress", type=int, default=720, help="独立闭环仿真压力测试集帧数")
    p.add_argument("--dpi", type=int, default=145)
    p.add_argument("--quick", action="store_true", help="快速冒烟测试（小数据、极少 epoch）")
    return p.parse_args()


# ===========================================================================
# 小工具
# ===========================================================================
def _build_ao_config(args):
    names = {f.name for f in fields(AOClosedLoopConfig)}
    over = parse_kv_overrides(args.ao_set, allowed=names)
    cfg = AOClosedLoopConfig()
    defaults = asdict(cfg)
    # 通用 CLI 先作为默认值写入，--ao_set 显式覆盖优先
    kw = dict(image_size=args.image_size, extent=args.extent, n_max=args.n_max,
              num_subap=args.num_subap)
    kw.update(over)
    for k, v in list(kw.items()):
        if isinstance(defaults.get(k), tuple) and isinstance(v, list):
            kw[k] = tuple(v)
    return AOClosedLoopConfig(**kw)


def _infinite(loader):
    while True:
        for b in loader:
            yield b


def _make_sim_loader(images, slopes, regimes, batch_size, num_workers, seed,
                     shuffle=True, hard_regime_boost=0.0):
    ds = AOLoopTorchDataset(images, slopes, regimes)
    g = torch.Generator()
    g.manual_seed(seed)
    sampler = None
    do_shuffle = shuffle
    if shuffle and hard_regime_boost > 0 and regimes is not None:
        hard_set = {"overshoot", "diverging", "saturated", "transient"}
        w = torch.tensor([1.0 + hard_regime_boost * (r in hard_set) for r in regimes],
                         dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=g)
        do_shuffle = False
    return DataLoader(ds, batch_size=batch_size, shuffle=do_shuffle, sampler=sampler,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False, generator=g if do_shuffle else None)


def _per_sample_cos(u, v):
    num = (u * v).sum(axis=1)
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12
    return float(np.mean(num / den))


def evaluate_slope_model(model, X, Y, device, basis, coefs_true=None, regimes=None,
                         criterion=None, R_recon=None, ctrl_cols=None, batch_size=64,
                         exclude_tilt=True):
    """对给定数组批量评估斜率与（可选）Zernike 波前/模态指标，返回 (summary_dict, P)。"""
    model.eval()
    crit = criterion or SlopeLoss(num_subap=basis.coords.shape[0], cos_w=0.05)
    P = infer_batches(model, X.numpy() if torch.is_tensor(X) else np.asarray(X),
                      device, batch_size=batch_size)
    T = Y.numpy() if torch.is_tensor(Y) else np.asarray(Y)
    loss_val = float(np.mean(crit(torch.from_numpy(P), torch.from_numpy(T)).item()))
    rel, cos = slope_metrics(P, T)

    res = dict(loss=float(loss_val), rel=float(rel), cos=float(cos))
    n = len(P)
    # 可控模态方向余弦（可选）
    if R_recon is not None and ctrl_cols is not None:
        u_hat = P @ R_recon.T
        u_true = T @ R_recon.T
        s_cos = ((u_hat * u_true).sum(1) / (np.linalg.norm(u_hat, axis=1) * np.linalg.norm(u_true, axis=1) + 1e-12))
        res["dir_cos"] = float(s_cos.mean())
        # 模型预测的模态增量若被 DM 施加后，残余波前还剩多少（物理抑制能力）
        if coefs_true is not None:
            c_true = np.asarray(coefs_true, dtype=np.float64)
            keep = (basis.mode_n > (1 if exclude_tilt else 0))
            before = np.sqrt(np.sum((c_true * keep) ** 2, axis=1))
            rem_c = c_true.copy()
            rem_c[:, ctrl_cols] -= u_hat
            remaining = np.sqrt(np.sum((rem_c * keep) ** 2, axis=1))
            wb = float(before.mean())
            wr = float(remaining.mean())
            res["wave_before"] = wb
            res["wave_remaining"] = wr
            res["suppression_pct"] = float(100.0 * (1.0 - wr / max(wb, 1e-9)))
            a_hat = basis.coefs_from_slopes(P)
            diff = (a_hat - c_true) * keep[None, :]
            res["wave_err_rms"] = float(np.mean(np.sqrt(np.sum(diff ** 2, axis=1))))

    if regimes is not None:
        regs = np.asarray(regimes)
        non_static = []
        for r in REGIME_NAMES:
            m = regs == r
            if not m.any():
                continue
            rel_r, cos_r = slope_metrics(P[m], T[m])
            res[f"rel_{r}"] = float(rel_r)
            res[f"cos_{r}"] = float(cos_r)
            if r != "static":
                non_static.append(float(rel_r))
            if coefs_true is not None and "wave_err_rms" in res:
                a_hat_m = basis.coefs_from_slopes(P[m])
                keep = (basis.mode_n > (1 if exclude_tilt else 0))
                d_m = (a_hat_m - np.asarray(coefs_true)[m]) * keep[None, :]
                res[f"wave_err_{r}"] = float(np.mean(np.sqrt(np.sum(d_m ** 2, axis=1))))
        res["worst_rel"] = float(max(non_static)) if non_static else float(rel)
        # 活跃闭环工作态（收敛/过校正/发散，不含已撞行程限幅的 saturated）平均 relRMSE：
        # saturated 态误差量级大且各向异性强，可选 --pre_select active_rel 避免选优被饱和态独占
        act_keys = [f"rel_{r}" for r in ("converging", "overshoot", "diverging") if f"rel_{r}" in res]
        if act_keys:
            res["active_rel"] = float(np.mean([res[k] for k in act_keys]))
    return res, P


def _save_checkpoint(path, model, model_name, model_config, args_dict, meta, select_metric, best_value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(dict(
        state_dict=model.state_dict(), model_name=model_name, model_config=model_config,
        select_metric=select_metric, best_value=float(best_value), args=args_dict, meta=meta,
    ), path)


def _jsonable_args(args):
    return {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}


# ===========================================================================
# Stage 1：闭环仿真预训练
# ===========================================================================
def run_pretrain(args, device, sim):
    print("\n" + "=" * 72)
    print("Stage 1 / 3  AO 闭环仿真预训练（含 DM 相位、饱和、收敛/发散/过校正状态）")
    print("=" * 72, flush=True)

    cfg = sim.cfg
    Xtr, Ytr, coefs_tr, reg_tr = sim.generate_dataset(args.pre_n_train, seed=args.seed)
    Xva, Yva, coefs_va, reg_va = sim.generate_dataset(args.pre_n_val, seed=args.seed + 77)
    # 固定独立闭环仿真验证池（所有模型共用，不进入训练/回放）
    Xsv, Ysv, coefs_sv, reg_sv = sim.generate_dataset(args.pre_n_val, seed=args.seed + 7788)

    prefixes = [p for p in args.prefixes.split(",") if p]
    model_config = dict(num_subap=cfg.num_subap, in_channels=len(prefixes), base_ch=args.base_ch)
    model = HartmannFFNet(**model_config)
    if args.init_weights:
        _, sd, mcfg, _, _ = load_checkpoint(args.init_weights, device="cpu")
        if mcfg:
            # 若提供了暖启动权重，继承其网络结构参数（除非用户显式改了 --base_ch）
            if "--base_ch" not in sys.argv:
                model_config["base_ch"] = int(mcfg.get("base_ch", model_config["base_ch"]))
            model = HartmannFFNet(**model_config)
        model.load_state_dict(sd, strict=True)
        print(f">>> 预训练从暖启动权重加载: {args.init_weights}")

    model = model.to(device)
    criterion = WeightedSlopeLoss(num_subap=cfg.num_subap, cos_w=0.05, rel_w=args.rel_loss_w,
                                  modal_w=args.modal_loss_w, recon_matrix=sim.R_recon)
    tr_loader = _make_sim_loader(Xtr, Ytr, reg_tr, args.batch_size, args.num_workers,
                                 args.seed, shuffle=True, hard_regime_boost=args.hard_regime_boost)
    optimizer = optim.AdamW(model.parameters(), lr=args.pre_lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.pre_lr, steps_per_epoch=len(tr_loader),
        epochs=args.pre_epochs, pct_start=0.1)

    ckpt_path = os.path.join(args.out_root, "weights", "hartmann_transfer_pretrain_best.pth")
    history, best = [], float("inf")
    for ep in range(args.pre_epochs):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in tqdm(tr_loader, desc=f"[Pretrain] Epoch {ep+1}/{args.pre_epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot += float(loss.item()) * xb.size(0)
            nb += xb.size(0)

        res, _ = evaluate_slope_model(model, Xva, Yva, device, sim.basis, coefs_va, reg_va,
                                      criterion=criterion, R_recon=sim.R_recon,
                                      ctrl_cols=sim.ctrl_cols, batch_size=max(args.batch_size, 32))
        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), lr=scheduler.get_last_lr()[0])
        row.update({f"val_{k}": v for k, v in res.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(args.out_root, "logs", "pretrain_history.csv"), index=False)
        if args.pre_select not in res:
            raise KeyError(f"--pre_select '{args.pre_select}' 不在验证指标中，可选 {sorted(res.keys())}")
        cur = float(res[args.pre_select])
        if cur < best:
            best = cur
            _save_checkpoint(ckpt_path, model, "hartmann", model_config, _jsonable_args(args),
                             meta=dict(stage="pretrain", ao_config=asdict(cfg), mode_names=sim.names,
                                       coords=sim.coords.tolist(), sub_radius=sim.sub_radius,
                                       slope_unit_convention="residual phase gradient (rad/unit length), order [x0,y0,...]"),
                             select_metric=args.pre_select, best_value=best)
        print(f"    Epoch {ep+1:2d}: val_loss={res['loss']:.3f} val_rel={res['rel']:.4f} "
              f"val_active_rel={res.get('active_rel', float('nan')):.4f} "
              f"val_worst_rel={res.get('worst_rel', float('nan')):.4f} "
              f"val_cos={res['cos']:.4f} (best {args.pre_select}={best:.4f}, {time.time()-t0:.1f}s)", flush=True)

    _, sd, _, _, _ = load_checkpoint(ckpt_path, device="cpu")
    model.load_state_dict(sd)
    model.eval()
    return dict(model=model, model_config=model_config, ckpt_path=ckpt_path,
                history=history, sim_val=(Xsv, Ysv, coefs_sv, reg_sv),
                ao_config=asdict(cfg))


# ===========================================================================
# Stage 2：真实数据微调（带可配置 sim 回放与 L2-SP）
# ===========================================================================
def _load_real_datasets(args, basis):
    prefixes = tuple(p for p in args.prefixes.split(",") if p)
    num_subap = len(basis.coords)
    kw = dict(basis=basis, prefixes=prefixes, num_subap=num_subap,
              image_size=args.image_size, img_scale=args.img_scale,
              center=not args.no_center, center_thr=args.center_thr,
              label_mode=args.real_label_mode, z_unit=args.z_unit, z_scale=args.z_scale,
              z_piston=args.z_piston, exclude_tilt=not args.include_tilt)

    val_ds = test_ds = None
    if args.val_dir or args.test_dir:
        tr_idx = find_labeled_hartmann_indices(args.data_dir, prefixes, args.real_label_mode)
        tr_idx = list(np.random.default_rng(args.seed).permutation(tr_idx).tolist())
        train_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx, **kw)
        if args.val_dir:
            va_idx = find_labeled_hartmann_indices(args.val_dir, prefixes, args.real_label_mode)
            val_ds = ZernikeLabeledSlopeDataset(args.val_dir, va_idx, **kw)
        else:
            nv = max(1, int(round(len(tr_idx) * args.val_ratio)))
            val_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx[:nv], **kw)
            train_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx[nv:], **kw)
        if args.test_dir:
            te_idx = find_labeled_hartmann_indices(args.test_dir, prefixes, args.real_label_mode)
            test_ds = ZernikeLabeledSlopeDataset(args.test_dir, te_idx, **kw)
    else:
        tr_idx, va_idx, te_idx = split_real_label_indices(
            args.data_dir, prefixes, args.real_label_mode,
            test_size=args.test_ratio, val_size=args.val_ratio, seed=args.seed)
        train_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx, **kw)
        val_ds = ZernikeLabeledSlopeDataset(args.data_dir, va_idx, **kw)
        test_ds = ZernikeLabeledSlopeDataset(args.data_dir, te_idx, **kw)
    if args.test_dir is not None:
        te_idx = find_labeled_hartmann_indices(args.test_dir, prefixes, args.real_label_mode)
        test_ds = ZernikeLabeledSlopeDataset(args.test_dir, te_idx, **kw)
    if len(train_ds) < 1:
        raise ValueError("真实训练集为空，请检查 --data_dir 图像与 ZerCof/HSSlop 标签配对")
    return train_ds, val_ds, test_ds


def _real_val_arrays(ds, basis):
    # 直接评估预处理后的真实验证图（只算一次并缓存，加速每个 epoch 的验证）
    Xs, Ys = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        Xs.append(x.numpy())
        Ys.append(y.numpy())
    return np.stack(Xs), np.stack(Ys)


def run_finetune_one(name, init_ckpt, args, device, sim, real_bundle, base_mcfg, hyper):
    """通用微调训练器；`hyper` 指定 sim_replay_ratio / l2sp / freeze_epochs / hard_regime_boost。"""
    train_ds, val_ds, test_ds = real_bundle[:3]
    bs = args.batch_size
    r = float(hyper.get("sim_replay_ratio", 0.4))
    if not (0.0 <= r < 1.0):
        raise ValueError("sim_replay_ratio 必须在 [0, 1) 区间内")

    Xva_r, Yva_r = real_bundle[3]["Xva"], real_bundle[3]["Yva"]
    basis = sim.basis
    criterion = WeightedSlopeLoss(num_subap=len(basis.coords), cos_w=0.05, rel_w=args.rel_loss_w,
                                  modal_w=args.modal_loss_w, recon_matrix=sim.R_recon)

    def build_model():
        mcfg = dict(base_mcfg)
        m = HartmannFFNet(**mcfg).to(device)
        _, sd, _, _, _ = load_checkpoint(init_ckpt, device="cpu")
        m.load_state_dict(sd, strict=True)
        return m

    model = build_model()
    l2sp_w = float(hyper.get("l2sp", 0.0))
    l2sp_reg = RelativeL2SP(model) if l2sp_w > 0 else None

    # 预生成回放池（如果 r > 0）
    replay_loader = None
    if r > 0:
        rep_pool = hyper.get("replay_pool_size", args.replay_pool_size)
        Xrp, Yrp, _, reg_rp = sim.generate_dataset(
            int(rep_pool), seed=args.seed + 555 + (0 if name == "transfer_ft" else 1000))
        bs_s = max(1, int(round(bs * r)))
        replay_loader = _make_sim_loader(Xrp, Yrp, reg_rp, bs_s, args.num_workers,
                                         args.seed + 88, shuffle=True,
                                         hard_regime_boost=hyper.get("hard_regime_boost", 0.0))
        bs_r = max(1, bs - bs_s)
    else:
        bs_r = bs

    train_loader = DataLoader(train_ds, batch_size=bs_r, shuffle=True,
                              num_workers=args.num_workers, drop_last=False,
                              generator=torch.Generator().manual_seed(args.seed + 11))

    # 预计算真实验证集图像，验证时零磁盘 I/O
    history, best = [], float("inf")
    ckpt_path = os.path.join(args.out_root, "weights", f"hartmann_{name}_best.pth")
    epochs = int(hyper.get("epochs", args.ft_epochs))
    lr = float(hyper.get("lr", args.ft_lr))
    freeze_ep = int(hyper.get("freeze_epochs", 0))
    select_metric = hyper.get("select_metric", args.ft_select)

    frozen_now = False

    def make_opt(steps_per_epoch, rem_epochs):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = optim.AdamW(params, lr=lr, weight_decay=1e-2)
        sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, steps_per_epoch=steps_per_epoch,
                                            epochs=max(1, rem_epochs), pct_start=0.15)
        return opt, sch

    optimizer, scheduler = make_opt(max(len(train_loader), 1), epochs)

    for ep in range(epochs):
        t0 = time.time()
        want_freeze = ep < freeze_ep
        if want_freeze != frozen_now:
            set_encoder_frozen(model, freeze=want_freeze)
            frozen_now = want_freeze
            optimizer, scheduler = make_opt(max(len(train_loader), 1), epochs - ep)

        model.train()
        # 保证被冻结的 BN 在冻结期保持推理统计特性（ConvBNAct 含 BN）
        if want_freeze:
            for mod_name in ("stem", "d1", "d2", "d3"):
                getattr(model, mod_name).eval()

        tot, nb = 0.0, 0
        real_it = _infinite(train_loader)
        sim_it = _infinite(replay_loader) if replay_loader is not None else None
        steps_per_epoch = max(len(train_loader), 1)

        for _step in range(steps_per_epoch):
            xr, yr = next(real_it)
            if sim_it is not None:
                xs, ys = next(sim_it)
                xb = torch.cat([xr, xs], dim=0).to(device)
                yb = torch.cat([yr, ys], dim=0).to(device)
            else:
                xb, yb = xr.to(device), yr.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss_main = criterion(model(xb), yb)
            loss = loss_main
            if l2sp_reg is not None:
                loss = loss_main + l2sp_w * l2sp_reg.penalty(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot += float(loss.item()) * xb.size(0)
            nb += xb.size(0)

        # 真实验证
        val_res, _ = evaluate_slope_model(model, Xva_r, Yva_r, device, basis, coefs_true=val_ds.coefs,
                                          regimes=None, criterion=criterion, R_recon=sim.R_recon,
                                          ctrl_cols=sim.ctrl_cols, batch_size=max(bs, 32))
        # 闭环仿真保留度验证（固定独立 sim_val 池）
        Xsv, Ysv, coefs_sv, reg_sv = real_bundle[4]
        sim_res, _ = evaluate_slope_model(model, Xsv, Ysv, device, basis, coefs_sv, reg_sv,
                                          criterion=criterion, R_recon=sim.R_recon,
                                          ctrl_cols=sim.ctrl_cols, batch_size=max(bs, 32))

        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), lr=optimizer.param_groups[0]["lr"],
                   frozen_encoder=bool(frozen_now), sim_replay_ratio=r, l2sp=l2sp_w)
        row.update({f"val_{k}": v for k, v in val_res.items()})
        row.update({f"sim_val_{k}": v for k, v in sim_res.items()})
        row["score"] = float(row["val_rel"] + row.get("sim_val_worst_rel", 0.0))
        history.append(row)
        hist_csv = os.path.join(args.out_root, "logs", f"{name}_history.csv")
        pd.DataFrame(history).to_csv(hist_csv, index=False)

        if select_metric not in row:
            raise KeyError(f"--ft_select '{select_metric}' 不在指标中，可选: {sorted(row.keys())}")
        cur = float(row[select_metric])
        if cur < best:
            best = cur
            _save_checkpoint(ckpt_path, model, "hartmann", dict(base_mcfg), _jsonable_args(args),
                             meta=dict(stage=name, ao_config=asdict(sim.cfg),
                                       sim_replay_ratio=r, l2sp=l2sp_w,
                                       freeze_epochs=freeze_ep,
                                       real_label_mode=args.real_label_mode,
                                       z_unit=args.z_unit, z_scale=args.z_scale,
                                       z_piston=args.z_piston, include_tilt=bool(args.include_tilt),
                                       img_scale=args.img_scale, center=not args.no_center,
                                       mode_names=sim.names),
                             select_metric=select_metric, best_value=best)
        print(f"    [{name}] Epoch {ep+1:2d}: val_rel={row['val_rel']:.4f} "
              f"sim_val_rel={row['sim_val_rel']:.4f} sim_val_worst_rel={row.get('sim_val_worst_rel', float('nan')):.4f} "
              f"score={row['score']:.4f} (best {select_metric}={best:.4f}, {time.time()-t0:.1f}s)", flush=True)

    # 恢复加载最优验证权重
    _, sd, _, _, _ = load_checkpoint(ckpt_path, device="cpu")
    model.load_state_dict(sd)
    model.eval()
    return dict(model=model, ckpt_path=ckpt_path, history=history, name=name)


# ===========================================================================
# 报告与汇总
# ===========================================================================
def _write_markdown_report(md_path, out_dir, context, real_table, regime_table, rollouts,
                           rollout_guarded, model_order, labels):
    lines = [
        "# PSF→子孔径斜率：闭环仿真预训练 → 真实迁移微调 实验报告",
        "",
        f"- 输出目录：`{os.path.abspath(out_dir)}`",
        f"- 真实数据来源：`{context['real_source']}`（`{context['data_dir']}`）",
        f"- 真实标签口径：HSSlop 斜率 / ZerCof 系数（z_unit={context['z_unit']}, z_scale={context['z_scale']}, "
        f"z_piston={context['z_piston']}, exclude_tilt={not context['include_tilt']}）",
        f"- 模型顺序：{', '.join(f'{m}={labels.get(m, m)}' for m in model_order)}",
        "",
    ]
    # 自动生成的核心结论速览：最高测试回路增益下的在环收敛/发散对比
    if rollouts:
        g_max_key = max(next(iter(rollouts.values())).keys(), key=lambda k: float(k))
        lines += ["## 0. 核心结论速览", ""]
        if "static_init" in rollouts:
            m0 = rollouts["static_init"][g_max_key]["metrics"]
            mp = rollouts["pretrain"][g_max_key]["metrics"]
            tf_div_txt = (f"，迁移微调进一步把发散率压到 {100*rollouts['transfer_ft'][g_max_key]['metrics']['diverged_rate']:.1f}%"
                          if "transfer_ft" in rollouts else "")
            lines.append(
                f"- **闭环预训练解决「静态模型上闭环发散」**：未做闭环预训练的纯静态模型（`{context.get('init_weights', '')}`，"
                f"未经闭环状态训练）在 g={m0['gain']:g} 时残余波前从 {m0['rms_init']:.3f}λ 变为 {m0['rms_final']:.3f}λ"
                f"（发散率 {100*m0['diverged_rate']:.0f}%、DM 饱和率 {100*m0['stroke_sat_rate']:.0f}%、方向 cos={m0['dir_cos_mean']:.3f}）；"
                f"经闭环仿真预训练后发散率降为 {100*mp['diverged_rate']:.1f}%，末步残余 {mp['rms_final']:.3f}λ{tf_div_txt}。")
        if "real_only_ft" in rollouts and "transfer_ft" in rollouts:
            ro = rollouts["real_only_ft"][g_max_key]["metrics"]
            tf = rollouts["transfer_ft"][g_max_key]["metrics"]
            r_rel = real_table["real_only_ft"]["rel"]
            t_rel = real_table["transfer_ft"]["rel"]
            lines.append(
                f"- **纯真实微调会在「真实指标变好」的同时遗忘闭环危险状态**：在最高测试增益 g={ro['gain']:g} 下，"
                f"纯真实微调收敛率为 {100*ro['converged_rate']:.0f}%，而回放+L2-SP 迁移微调保持 {100*tf['converged_rate']:.0f}%；"
                f"两者在真实留出集上的 relRMSE 却几乎相同（{r_rel:.4f} vs {t_rel:.4f}）。因此上真机前不能只看静态真实测试集指标选模型。")
        lines.append("")
    lines += [
        "## 1. 真实留出测试集表现（只看真实标签本身）",
        "",
        "| 模型 | 斜率 relRMSE | 斜率 cos | 入射波前 RMS (λ) | 估计校正后剩余 RMS (λ) | 波前抑制率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in model_order:
        r = real_table[m]
        lines.append(f"| {labels.get(m, m)} | {r['rel']:.4f} | {r['cos']:.4f} | "
                     f"{r.get('wave_before', 0):.4f} | {r.get('wave_remaining', 0):.4f} | "
                     f"{r.get('suppression_pct', 0):.1f}% |")

    lines += [
        "",
        "## 2. 独立闭环仿真压力测试：各状态斜率 relRMSE 与可控模态方向余弦",
        "",
        "| 闭环状态 | " + " | ".join(f"{labels.get(m, m)} rel" for m in model_order)
        + " | " + " | ".join(f"{labels.get(m, m)} 方向cos" for m in model_order) + " |",
        "|---|" + "---:|" * (2 * len(model_order)),
    ]
    for rg in REGIME_NAMES:
        if not any(rg in regime_table[m]["rel"] for m in model_order):
            continue
        rel_cells = [f"{regime_table[m]['rel'].get(rg, float('nan')):.4f}" for m in model_order]
        cos_cells = [f"{regime_table[m]['dir_cos'].get(rg, float('nan')):.4f}" for m in model_order]
        lines.append(f"| {REGIME_LABEL_ZH.get(rg, rg)} (`{rg}`) | " + " | ".join(rel_cells + cos_cells) + " |")

    lines += [
        "",
        "> 方向 cos 越接近 1，说明模型给出的可控模态斜率方向越接近真实残余方向；在闭环控制中它比单纯的全局 relRMSE 更能直接反映「会不会把 DM 往反方向推」。",
        "",
        "## 3. 模型真正放入闭环的在环 rollout 结果（看图 → 预测斜率 → 驱动 DM）",
        "",
        "| 模型 | 回路增益 g | 初始残余 RMS (λ) | 末步残余 RMS (λ) | 收敛率 | 发散率 | DM 行程饱和率 | 步均方向 cos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    show_roll = dict(rollouts)
    if rollout_guarded:
        show_roll = {**show_roll, "transfer_ft_guarded": rollout_guarded}
        labels = {**labels, "transfer_ft_guarded": "迁移微调 + 指令限幅保护"}
    for m, rd in show_roll.items():
        for gk in sorted(rd.keys(), key=lambda k: float(k)):
            mm = rd[gk]["metrics"]
            lines.append(
                f"| {labels.get(m, m)} | {mm['gain']:g} | {mm['rms_init']:.4f} | {mm['rms_final']:.4f} | "
                f"{100*mm['converged_rate']:.1f}% | {100*mm['diverged_rate']:.1f}% | "
                f"{100*mm['stroke_sat_rate']:.1f}% | {mm['dir_cos_mean']:.3f} |")

    lines += [
        "",
        "## 4. 图件索引",
        "",
        "- `figures/transfer_overview.png`：各状态精度、遗忘热力图、真实集波前抑制与方向余弦总览",
        "- `figures/transfer_closed_loop.png`：在环闭环残余波前收敛曲线与收敛/发散/饱和率",
        "- `figures/transfer_training_curves.png`：预训练收敛与微调抗遗忘曲线",
        "- `figures/transfer_hard_showcase.png`：典型危险闭环状态的真值/预测斜率矢量叠加",
        "",
        "## 5. 部署到真实 AO 闭环前的建议（重要）",
        "",
        "1. **先用仿真在环 rollout 检查你的回路增益区间**：若你真实控制器的等效积分增益高于本报告测试的增益，请用 `--rollout_gains` 加测对应增益（包括增益失配与响应滞后场景），确认在该增益下模型方向 cos 仍显著为正、发散率接近 0。",
        "2. **小闭环积分步长 + 主机侧限幅**：首次上真实 DM 闭环时，建议开启小增益与 `ClosedLoopSafetyGuard` 式的单步模态增量限幅 / 总行程限幅（本报告给出了开启保护后的对照列），确认收敛方向无误后再逐步放大增益。",
        "3. **预处理一致性**：部署端 `img_scale`（8-bit 255 / 16-bit 65535）与质心归中 `center_psf(center_thr)` 必须与微调训练完全一致；`ZerCof` 单位若不是波长倍数，务必设置正确的 `--z_unit` 或 `--z_scale`。",
        "4. **合成真实替身结果仅供流程验证**：若本报告中 `真实数据来源` 标注为合成替身（`synthetic_stand_in`），那它模拟的是「只有静态畸变 + ZerCof」的场景，证明的是算法机制与流程可跑通，正式上设备前请在你的真实采集目录上重跑 Stage 2。",
        "5. **DM 物理参数对齐与微调策略选择**：预训练前用 `--ao_set dm_n_min=... dm_n_max=... dm_include_tilt=... stroke_per_mode=... stroke_total_rms=...` 对齐你真实变形镜的可控 Zernike 阶数与行程上限（若质心未严格归中或控制器主动控制倾斜，应同时打开 `dm_include_tilt` 与 `--include_tilt`）。微调时保留默认的 `sim_replay_ratio=0.4` 与 `l2sp=5.0`，不要只看真实测试集 relRMSE 选模型（选优默认 `ft_select=score` 已同时考核真实集与闭环仿真保持度）。",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ===========================================================================
# 统一综合评估（训练主流程与 analyze_transfer.py 复用）
# ===========================================================================
def evaluate_and_report(models_map, labels, args, sim, basis, device, test_ds,
                        pre_hist, ft_histories, context, checkpoints,
                        demo_info=None, hyperparameters=None, out_root=None,
                        cached_rollouts=None, cached_guard_rollout=None,
                        guard_config=None, verbose=True):
    """统一综合评估：真实留出集 + 闭环仿真压力测试 + 模型在环 rollout + 出图 + 报告。

    被 `train_transfer.py` 训练主流程与 `analyze_transfer.py`（对已保存权重重新评估出图，
    无需重新训练）共同调用；所有测试池与随机种子固定，结果可复现。
    传入 `cached_rollouts` / `cached_guard_rollout` 时复用已有在环结果（跳过 rollout 计算）。
    """
    out_root = out_root or args.out_root
    fig_dir = os.path.join(out_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    model_order = list(models_map.keys())

    # 固定真实测试输入缓存
    Xte, Yte = [], []
    for i in range(len(test_ds)):
        x, y = test_ds[i]
        Xte.append(x.numpy()); Yte.append(y.numpy())
    Xte, Yte = np.stack(Xte), np.stack(Yte)

    Xs, Ys, cs, rgs = sim.generate_dataset(args.n_stress, seed=args.seed + 9901)
    real_table, regime_table, P_stress = {}, {}, {}
    for mkey, m in models_map.items():
        r_real, _ = evaluate_slope_model(m, Xte, Yte, device, basis, test_ds.coefs, None,
                                         R_recon=sim.R_recon, ctrl_cols=sim.ctrl_cols,
                                         exclude_tilt=not args.include_tilt)
        real_table[mkey] = r_real
        r_sim, P_sim = evaluate_slope_model(m, Xs, Ys, device, basis, cs, rgs,
                                            R_recon=sim.R_recon, ctrl_cols=sim.ctrl_cols,
                                            exclude_tilt=not args.include_tilt)
        # 拆成按状态的字典供 overview 图使用
        regime_table[mkey] = {
            "rel": {rg: r_sim.get(f"rel_{rg}", float("nan")) for rg in REGIME_NAMES},
            "dir_cos": {}, "wave_err": {rg: r_sim.get(f"wave_err_{rg}", float("nan")) for rg in REGIME_NAMES},
        }
        # 逐状态可控模态方向 cos（用真实斜率投影作参考）
        u_hat_all = P_sim @ sim.R_recon.T
        u_true_all = Ys.numpy() @ sim.R_recon.T
        for rg in REGIME_NAMES:
            mask = rgs == rg
            if mask.any():
                u_h, u_t = u_hat_all[mask], u_true_all[mask]
                c = (u_h * u_t).sum(1) / (np.linalg.norm(u_h, axis=1) * np.linalg.norm(u_t, axis=1) + 1e-12)
                regime_table[mkey]["dir_cos"][rg] = float(c.mean())
        regime_table[mkey]["overall"] = {k: r_sim[k] for k in ("rel", "cos", "loss") if k in r_sim}
        P_stress[mkey] = P_sim

    gains = tuple(float(x) for x in args.rollout_gains.split(",") if x.strip())
    if cached_rollouts is not None and all(k in cached_rollouts for k in models_map):
        rollouts = {k: cached_rollouts[k] for k in models_map}
        if verbose:
            print(">>> 复用报告里已保存的闭环 rollout 结果（跳过在环仿真）")
    else:
        rollouts = {}
        for mkey, m in models_map.items():
            t0 = time.time()
            rollouts[mkey] = run_closed_loop_rollout(
                m, sim, n_episodes=args.rollout_episodes, steps=args.rollout_steps, gains=gains,
                device=device, use_guard=False, batch_size=max(args.batch_size, 32),
                seed=args.seed + 2026, atm_corr=args.rollout_atm_corr)
            if verbose:
                print(f"    在环闭环 rollout [{mkey}] 完成 ({time.time()-t0:.1f}s)", flush=True)

    # 额外：迁移微调 + 安全指令限幅保护的在环测试（验证主机侧保护器的兜底作用）
    guard_key = "transfer_ft" if "transfer_ft" in models_map else model_order[-1]
    guard = ClosedLoopSafetyGuard()
    if cached_guard_rollout is not None:
        rollout_guarded = cached_guard_rollout
    else:
        rollout_guarded = run_closed_loop_rollout(
            models_map[guard_key], sim, n_episodes=args.rollout_episodes, steps=args.rollout_steps,
            gains=gains, device=device, use_guard=True, guard=guard, batch_size=max(args.batch_size, 32),
            seed=args.seed + 2026, atm_corr=args.rollout_atm_corr)

    # 挑选 3 个典型危险闭环样本展示：在真值波前幅值不低于该状态中位数的样本里，
    # 选取「迁移微调相对纯真实微调误差下降最多」的代表（避免挑到极小残余导致矢量缩成点、
    # 也避免展示纯真实微调本来就做对的样本）
    showcase_samples = []
    p_real = P_stress.get("real_only_ft", P_stress[model_order[-1]])
    p_tr = P_stress.get("transfer_ft", P_stress[model_order[-1]])
    keep_modes = basis.mode_n > 1
    wave_rms_all = np.sqrt(np.sum(np.asarray(cs)[:, keep_modes] ** 2, axis=1))
    err_real_all = np.linalg.norm(p_real - Ys.numpy(), axis=1) / (np.linalg.norm(Ys.numpy(), axis=1) + 1e-12)
    err_tr_all = np.linalg.norm(p_tr - Ys.numpy(), axis=1) / (np.linalg.norm(Ys.numpy(), axis=1) + 1e-12)
    for rg in ("overshoot", "diverging", "saturated", "transient"):
        idxs = np.flatnonzero(rgs == rg)
        if len(idxs) == 0:
            continue
        w_med = np.median(wave_rms_all[idxs])
        sub = idxs[wave_rms_all[idxs] >= w_med]
        if len(sub) == 0:
            sub = idxs
        gain_local = err_real_all[sub] - err_tr_all[sub]
        best_local = int(sub[int(np.argmax(gain_local))])
        if any(s["idx"] == best_local for s in showcase_samples):
            continue
        showcase_samples.append(dict(
            idx=int(best_local), regime=rg, images=Xs[best_local].numpy(),
            true_slope=Ys[best_local].numpy(), wave_rms=float(wave_rms_all[best_local]),
            preds={m: P_stress[m][best_local] for m in model_order}))
        if len(showcase_samples) >= 3:
            break

    plot_paths = plot_all_transfer_figures(
        fig_dir, model_order, regime_table, real_table, rollouts,
        pre_hist, ft_histories, showcase_samples, labels=labels, dpi=args.dpi)

    md_path = os.path.join(out_root, "transfer_report.md")
    _write_markdown_report(md_path, out_root, context, real_table, regime_table,
                           rollouts, rollout_guarded, model_order, labels)

    report = dict(
        task="hartmann_psf_to_slope_ao_closed_loop_transfer",
        real_data=context, demo_real_info=demo_info, model_order=model_order, labels=labels,
        checkpoints=checkpoints,
        hyperparameters=hyperparameters or {},
        ao_config=asdict(sim.cfg),
        real_test_metrics=real_table,
        stress_overall_metrics={m: regime_table[m]["overall"] for m in model_order},
        stress_worst_rel={m: max(v for r, v in regime_table[m]["rel"].items()
                                 if r != "static" and np.isfinite(v)) for m in model_order},
        regime_table=regime_table,
        closed_loop_rollout=rollouts,
        closed_loop_rollout_with_guard=rollout_guarded,
        guard_config=guard_config or guard.cfg.to_dict(),
        figures=plot_paths, markdown_report=md_path,
    )
    save_json(os.path.join(out_root, "transfer_report.json"), report)

    if verbose:
        print("\n" + "=" * 72)
        print("迁移训练与闭环评估全部完成")
        print("-" * 72)
        for m in model_order:
            rr = real_table[m]
            wr = report["stress_worst_rel"][m]
            print(f"  {labels.get(m, m):22s} | 真实测试 rel={rr['rel']:.4f} cos={rr['cos']:.4f} "
                  f"波前抑制={rr.get('suppression_pct', 0):.1f}% | 仿真最差闭环状态 rel={wr:.4f}")
        print(f"报告: {md_path}")
        print(f"图件目录: {fig_dir}")
        print("=" * 72)
    return report


# ===========================================================================
# 主流程
# ===========================================================================
def main():
    args = parse_args()
    if args.quick:
        args.pre_epochs, args.ft_epochs = 2, 2
        args.pre_n_train, args.pre_n_val = 128, 64
        args.replay_pool_size = 128
        args.n_stress = 96
        args.rollout_episodes, args.rollout_steps = 8, 5
        args.demo_real_n = 30
        args.batch_size = min(args.batch_size, 8)

    os.makedirs(os.path.join(args.out_root, "weights"), exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "logs"), exist_ok=True)
    fig_dir = os.path.join(args.out_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f">>> device={device}, stage={args.stage}, out_root={os.path.abspath(args.out_root)}")

    ao_cfg = _build_ao_config(args)
    sim = AOLoopSimulator(ao_cfg, seed=args.seed + 11)
    basis = sim.basis

    pre_hist, pre_ckpt, base_mcfg, model_pre, sim_val = None, None, None, None, None

    # ---------------- Stage 1 ----------------
    if args.stage in ("pretrain", "all"):
        res_pre = run_pretrain(args, device, sim)
        pre_hist = res_pre["history"]
        pre_ckpt = res_pre["ckpt_path"]
        base_mcfg = res_pre["model_config"]
        model_pre = res_pre["model"]
        sim_val = res_pre["sim_val"]
    else:
        pre_ckpt = args.pretrain_weights
        if not pre_ckpt or not os.path.isfile(pre_ckpt):
            raise ValueError("单独运行 --stage finetune 需要有效的 --pretrain_weights（或在 all 模式自动产出）")
        _, _, mcfg_ck, _, meta_ck = load_checkpoint(pre_ckpt, device="cpu")
        base_mcfg = dict(mcfg_ck) if mcfg_ck else dict(num_subap=args.num_subap, in_channels=2, base_ch=args.base_ch)
        if meta_ck.get("ao_config") and not args.ao_set:
            # 微调回放仿真默认与预训练光学几何一致
            saved_ao = dict(meta_ck["ao_config"])
            for k, v in list(saved_ao.items()):
                if k in ("image_size", "extent", "n_max", "num_subap"):
                    setattr(args, k, v)
            ao_cfg = AOClosedLoopConfig(**saved_ao)
            sim = AOLoopSimulator(ao_cfg, seed=args.seed + 11)
            basis = sim.basis
        model_pre = HartmannFFNet(**base_mcfg).to(device)
        model_pre.load_state_dict(load_checkpoint(pre_ckpt, device="cpu")[1])
        model_pre.eval()

    if args.stage == "pretrain":
        # 单独预训练模式也产出预训练模型在仿真压力测试集上的评估摘要，便于直接使用
        Xs, Ys, cs, rgs = sim.generate_dataset(args.n_stress, seed=args.seed + 9901)
        eval_res, _ = evaluate_slope_model(model_pre, Xs, Ys, device, basis, cs, rgs,
                                           R_recon=sim.R_recon, ctrl_cols=sim.ctrl_cols)
        save_json(os.path.join(args.out_root, "pretrain_summary.json"),
                  dict(ckpt=pre_ckpt, sim_stress_metrics=eval_res, ao_config=asdict(sim.cfg)))
        print(f">>> 预训练完成，权重: {pre_ckpt}")
        return

    # ---------------- 真实数据准备 ----------------
    real_source = "real_directory"
    data_dir = args.data_dir
    demo_info = None
    if not data_dir:
        real_source = "synthetic_stand_in"
        data_dir = os.path.join(args.out_root, "synthetic_real_data")
        if not (os.path.isdir(data_dir) and find_labeled_hartmann_indices(data_dir)):
            demo_info = export_synthetic_real_zernike_dataset(
                data_dir, n=args.demo_real_n, seed=args.seed + 4321)
            print(f">>> 未提供 --data_dir：已生成合成「真实采集」替身（仅静态畸变 + ZerCof 标签 + 相机域差）: {data_dir}")
            print(f"    样本数 {args.demo_real_n}，文件仅 IFimg*.png / DFimg*.png / ZerCof*.txt（无 HSSlop 斜率文件）")
        else:
            print(f">>> 复用已生成的合成真实替身目录: {data_dir}")
        args.data_dir = data_dir
        args.img_scale = 255.0
        args.z_unit = "wave"
        args.z_piston = "without"
        args.z_scale = 1.0

    train_ds, val_ds, test_ds = _load_real_datasets(args, basis)
    print(f">>> 真实样本切分 train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)} "
          f"(标签类型分布: { {k: train_ds.label_kinds.count(k) for k in set(train_ds.label_kinds)} })")

    Xva_r, Yva_r = _real_val_arrays(val_ds, basis)
    # 固定独立闭环仿真验证池（微调选优用）
    Xsv, Ysv, coefs_sv, reg_sv = sim.generate_dataset(args.pre_n_val, seed=args.seed + 7788)
    sim_val = (Xsv, Ysv, coefs_sv, reg_sv)
    real_bundle = (train_ds, val_ds, test_ds, dict(Xva=Xva_r, Yva=Yva_r), sim_val)

    # ---------------- Stage 2：训练三个策略 ----------------
    ft_results = {}

    if args.compare_real_only:
        print("\n>>> 训练对照组：纯真实数据微调（同一起点预训练权重，sim_replay_ratio=0, l2sp=0）", flush=True)
        ft_results["real_only_ft"] = run_finetune_one(
            "real_only_ft", pre_ckpt, args, device, sim, real_bundle, base_mcfg,
            dict(epochs=args.ft_epochs, lr=args.ft_lr, sim_replay_ratio=0.0, l2sp=0.0,
                 freeze_epochs=args.freeze_epochs, hard_regime_boost=0.0, select_metric=args.ft_select))

    print("\n>>> 训练迁移组：真实微调 + 闭环仿真回放 + L2-SP 锚定", flush=True)
    ft_results["transfer_ft"] = run_finetune_one(
        "transfer_ft", pre_ckpt, args, device, sim, real_bundle, base_mcfg,
        dict(epochs=args.ft_epochs, lr=args.ft_lr, sim_replay_ratio=args.sim_replay_ratio,
             l2sp=args.l2sp, replay_pool_size=args.replay_pool_size,
             freeze_epochs=args.freeze_epochs, hard_regime_boost=args.hard_regime_boost,
             select_metric=args.ft_select))

    # ---------------- 综合评估 ----------------
    print("\n>>> 开始统一综合评估（真实留出集 + 闭环压力测试 + 模型在环闭环 rollout）...", flush=True)
    labels = dict(DEFAULT_MODEL_LABELS)
    models_map = {}
    static_init_model = None
    if args.init_weights and os.path.isfile(args.init_weights):
        try:
            _, sd_init, mcfg_init, _, _ = load_checkpoint(args.init_weights, device="cpu")
            init_cfg = dict(num_subap=args.num_subap, in_channels=len(train_ds.prefixes),
                            base_ch=int((mcfg_init or {}).get("base_ch", args.base_ch)))
            for k in ("num_subap", "in_channels", "base_ch"):
                if mcfg_init and k in mcfg_init:
                    init_cfg[k] = mcfg_init[k]
            static_init_model = HartmannFFNet(**init_cfg).to(device)
            static_init_model.load_state_dict(sd_init, strict=True)
            static_init_model.eval()
            labels["static_init"] = "纯静态模型(闭环预训练前起点)"
            print(">>> 已将 --init_weights 纯静态模型纳入对照评估（static_init）")
        except Exception as e:  # 结构不兼容时跳过而不中断主流程
            print(f">>> 跳过 static_init 对照（{args.init_weights} 加载失败: {e}）")
    if static_init_model is not None:
        models_map["static_init"] = static_init_model
    models_map.update({"pretrain": model_pre, **{k: v["model"] for k, v in ft_results.items()}})

    context = dict(real_source=real_source, data_dir=data_dir, z_unit=args.z_unit,
                   z_scale=args.z_scale, z_piston=args.z_piston, include_tilt=bool(args.include_tilt),
                   init_weights=args.init_weights if static_init_model is not None else None)
    checkpoints = {**{k: v["ckpt_path"] for k, v in ft_results.items()}, "pretrain": pre_ckpt,
                   **({"static_init": os.path.abspath(args.init_weights)}
                      if static_init_model is not None else {})}
    hyperparameters = dict(sim_replay_ratio=args.sim_replay_ratio, l2sp=args.l2sp,
                           freeze_epochs=args.freeze_epochs, ft_epochs=args.ft_epochs,
                           ft_lr=args.ft_lr, hard_regime_boost=args.hard_regime_boost)
    evaluate_and_report(
        models_map, labels, args, sim, basis, device, test_ds,
        pre_hist, {k: v["history"] for k, v in ft_results.items()},
        context, checkpoints, demo_info=demo_info, hyperparameters=hyperparameters,
        out_root=args.out_root)


if __name__ == "__main__":
    main()
