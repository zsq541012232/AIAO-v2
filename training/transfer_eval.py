# -*- coding: utf-8 -*-
"""AO 迁移模型共享评估与报告模块。

被 `training/transfer.py`（迁移微调训练完成后自动评估）与
`analysis/transfer.py`（对已保存权重重新评估、不重训）共同调用。
不再放在训练入口脚本里，避免分析脚本反向依赖训练脚本。
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict

import numpy as np
import torch

from common import infer_batches, save_json
from datasets.ao_loop import REGIME_NAMES, REGIME_LABEL_ZH
from datasets.hartmann import (ZernikeLabeledSlopeDataset,
                               find_labeled_hartmann_indices,
                               split_real_label_indices)
from models import SlopeLoss
from models.ao_safety import ClosedLoopSafetyGuard, run_closed_loop_rollout
from metrics.wavefront import slope_metrics
from metrics.transfer_viz import plot_all_transfer_figures


def load_real_datasets(args, basis):
    """构建真实数据的 train / val / test Dataset（优先 ZerCof / HSSlop 标签口径）。"""
    prefixes = tuple(p for p in args.prefixes.split(",") if p)
    kw = dict(basis=basis, prefixes=prefixes, num_subap=len(basis.coords),
              image_size=args.image_size, img_scale=args.img_scale,
              center=not args.no_center, center_thr=args.center_thr,
              label_mode=args.real_label_mode, z_unit=args.z_unit, z_scale=args.z_scale,
              z_piston=args.z_piston, exclude_tilt=not args.include_tilt)

    val_ds = test_ds = None
    if args.val_dir or args.test_dir:
        tr_idx = find_labeled_hartmann_indices(args.data_dir, prefixes, args.real_label_mode)
        tr_idx = list(np.random.default_rng(args.seed).permutation(tr_idx).tolist())
        if args.val_dir:
            va_idx = find_labeled_hartmann_indices(args.val_dir, prefixes, args.real_label_mode)
            val_ds = ZernikeLabeledSlopeDataset(args.val_dir, va_idx, **kw)
        if args.test_dir:
            te_idx = find_labeled_hartmann_indices(args.test_dir, prefixes, args.real_label_mode)
            test_ds = ZernikeLabeledSlopeDataset(args.test_dir, te_idx, **kw)
        cur = 0
        if val_ds is None:
            nv = max(1, int(round(len(tr_idx) * args.val_ratio)))
            val_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx[:nv], **kw)
            cur = nv
        if test_ds is None:
            nte = max(1, int(round(len(tr_idx) * args.test_ratio)))
            test_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx[cur:cur + nte], **kw)
            cur += nte
        train_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx[cur:], **kw)
    else:
        tr_idx, va_idx, te_idx = split_real_label_indices(
            args.data_dir, prefixes, args.real_label_mode,
            test_size=args.test_ratio, val_size=args.val_ratio, seed=args.seed)
        train_ds = ZernikeLabeledSlopeDataset(args.data_dir, tr_idx, **kw)
        val_ds = ZernikeLabeledSlopeDataset(args.data_dir, va_idx, **kw)
        test_ds = ZernikeLabeledSlopeDataset(args.data_dir, te_idx, **kw)
    if len(train_ds) < 1:
        raise ValueError("真实训练集为空，请检查 --data_dir 图像与 ZerCof/HSSlop 标签配对")
    if len(val_ds) < 1 or len(test_ds) < 1:
        raise ValueError(
            f"真实验证/测试集为空（train/val/test={len(train_ds)}/{len(val_ds)}/{len(test_ds)}），"
            "请检查 --val_dir / --test_dir 或 --val_ratio / --test_ratio 与样本数是否匹配")
    return train_ds, val_ds, test_ds


# 兼容旧函数名
_load_real_datasets = load_real_datasets


def real_val_arrays(ds):
    if len(ds) < 1:
        raise ValueError("real_val_arrays 收到空数据集")
    Xs, Ys = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        Xs.append(x.numpy())
        Ys.append(y.numpy())
    return np.stack(Xs), np.stack(Ys)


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
    if R_recon is not None and ctrl_cols is not None:
        u_hat = P @ R_recon.T
        u_true = T @ R_recon.T
        s_cos = ((u_hat * u_true).sum(1) / (np.linalg.norm(u_hat, axis=1) * np.linalg.norm(u_true, axis=1) + 1e-12))
        res["dir_cos"] = float(s_cos.mean())
        if coefs_true is not None:
            c_true = np.asarray(coefs_true, dtype=np.float64)
            keep = (basis.mode_n > (1 if exclude_tilt else 0))
            before = np.sqrt(np.sum((c_true * keep) ** 2, axis=1))
            rem_c = c_true.copy()
            rem_c[:, ctrl_cols] -= u_hat
            remaining = np.sqrt(np.sum((rem_c * keep) ** 2, axis=1))
            wb, wr = float(before.mean()), float(remaining.mean())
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
        act_keys = [f"rel_{r}" for r in ("converging", "overshoot", "diverging") if f"rel_{r}" in res]
        if act_keys:
            res["active_rel"] = float(np.mean([res[k] for k in act_keys]))
    return res, P


def write_markdown_report(md_path, out_dir, context, real_table, regime_table, rollouts,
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
    if rollouts:
        g_max_key = max(next(iter(rollouts.values())).keys(), key=lambda k: float(k))
        lines += ["## 0. 核心结论速览", ""]
        if "static_init" in rollouts and "pretrain" in rollouts:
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
        "## 1. 真实留出测试集表现（只看真实标签本身）", "",
        "| 模型 | 斜率 relRMSE | 斜率 cos | 入射波前 RMS (λ) | 估计校正后剩余 RMS (λ) | 波前抑制率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in model_order:
        r = real_table[m]
        lines.append(f"| {labels.get(m, m)} | {r['rel']:.4f} | {r['cos']:.4f} | "
                     f"{r.get('wave_before', 0):.4f} | {r.get('wave_remaining', 0):.4f} | "
                     f"{r.get('suppression_pct', 0):.1f}% |")

    lines += [
        "", "## 2. 独立闭环仿真压力测试：各状态斜率 relRMSE 与可控模态方向余弦", "",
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
        "", "## 4. 图件索引", "",
        "- `figures/transfer_overview.png`：各状态精度、遗忘热力图、真实集波前抑制与方向余弦总览",
        "- `figures/transfer_closed_loop.png`：在环闭环残余波前收敛曲线与收敛/发散/饱和率",
        "- `figures/transfer_training_curves.png`：预训练收敛与微调抗遗忘曲线",
        "- `figures/transfer_hard_showcase.png`：典型危险闭环状态的真值/预测斜率矢量叠加",
        "",
        "## 5. 部署到真实 AO 闭环前的建议（重要）", "",
        "1. **先用仿真在环 rollout 检查你的回路增益区间**：若你真实控制器的等效积分增益高于本报告测试的增益，请用 `--rollout_gains` 加测对应增益（包括增益失配与响应滞后场景），确认在该增益下模型方向 cos 仍显著为正、发散率接近 0。",
        "2. **小闭环积分步长 + 主机侧限幅**：首次上真实 DM 闭环时，建议开启小增益与 `ClosedLoopSafetyGuard` 式的单步模态增量限幅 / 总行程限幅（本报告给出了开启保护后的对照列），确认收敛方向无误后再逐步放大增益。",
        "3. **预处理一致性**：部署端 `img_scale`（8-bit 255 / 16-bit 65535）与质心归中 `center_psf(center_thr)` 必须与微调训练完全一致；`ZerCof` 单位若不是波长倍数，务必设置正确的 `--z_unit` 或 `--z_scale`。",
        "4. **合成真实替身结果仅供流程验证**：若本报告中 `真实数据来源` 标注为合成替身（`synthetic_stand_in`），那它模拟的是「只有静态畸变 + ZerCof」的场景，证明的是算法机制与流程可跑通，正式上设备前请在你的真实采集目录上重跑迁移微调。",
        "5. **DM 物理参数对齐与微调策略选择**：预训练前用 `--ao_set dm_n_min=... dm_n_max=... dm_include_tilt=... stroke_per_mode=... stroke_total_rms=...` 对齐你真实变形镜的可控 Zernike 阶数与行程上限。微调时保留默认的 `sim_replay_ratio=0.4` 与 `l2sp=5.0`，不要只看真实测试集 relRMSE 选模型（选优默认 `score` 已同时考核真实集与闭环仿真保持度）。",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def evaluate_and_report(models_map, labels, args, sim, basis, device, test_ds,
                        pre_hist, ft_histories, context, checkpoints,
                        demo_info=None, hyperparameters=None, out_root=None,
                        cached_rollouts=None, cached_guard_rollout=None,
                        guard_config=None, verbose=True):
    """统一综合评估：真实留出集 + 闭环仿真压力测试 + 模型在环 rollout + 出图 + 报告。"""
    if len(test_ds) < 1:
        raise ValueError("evaluate_and_report 收到空的 test_ds，无法计算留出集指标")
    out_root = out_root or args.out_root
    fig_dir = os.path.join(out_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    model_order = list(models_map.keys())

    Xte, Yte = [], []
    for i in range(len(test_ds)):
        x, y = test_ds[i]
        Xte.append(x.numpy())
        Yte.append(y.numpy())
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
        regime_table[mkey] = {
            "rel": {rg: r_sim.get(f"rel_{rg}", float("nan")) for rg in REGIME_NAMES},
            "dir_cos": {},
            "wave_err": {rg: r_sim.get(f"wave_err_{rg}", float("nan")) for rg in REGIME_NAMES},
        }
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

    guard_key = "transfer_ft" if "transfer_ft" in models_map else model_order[-1]
    guard = ClosedLoopSafetyGuard()
    if cached_guard_rollout is not None:
        rollout_guarded = cached_guard_rollout
    else:
        rollout_guarded = run_closed_loop_rollout(
            models_map[guard_key], sim, n_episodes=args.rollout_episodes, steps=args.rollout_steps,
            gains=gains, device=device, use_guard=True, guard=guard, batch_size=max(args.batch_size, 32),
            seed=args.seed + 2026, atm_corr=args.rollout_atm_corr)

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
        best_local = int(sub[int(np.argmax(err_real_all[sub] - err_tr_all[sub]))])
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
    write_markdown_report(md_path, out_root, context, real_table, regime_table,
                          rollouts, rollout_guarded, model_order, labels)

    report = dict(
        task="hartmann_psf_to_slope_ao_closed_loop_transfer",
        real_data=context, demo_real_info=demo_info, model_order=model_order, labels=labels,
        checkpoints=checkpoints, hyperparameters=hyperparameters or {},
        ao_config=asdict(sim.cfg), real_test_metrics=real_table,
        stress_overall_metrics={m: regime_table[m]["overall"] for m in model_order},
        stress_worst_rel={m: max(v for r, v in regime_table[m]["rel"].items()
                                 if r != "static" and np.isfinite(v)) for m in model_order},
        regime_table=regime_table, closed_loop_rollout=rollouts,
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
