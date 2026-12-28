# -*- coding: utf-8 -*-
"""对已训练好的 PSF→斜率迁移模型重新评估、重新出图（无需重新训练）。

`train_transfer.py` 跑完后会在输出目录留下 `transfer_report.json`、`logs/*.csv` 与
`weights/*.pth`。本脚本读取该报告，按**与训练时完全相同的固定随机种子**重建：

  1. 真实留出测试集（与训练时相同的 train/val/test 切分，标签口径同报告）；
  2. 独立闭环仿真压力测试集（6 类闭环状态：static / converging / overshoot /
     diverging / saturated / transient）；
  3. 模型在环闭环 rollout（默认 3 个回路增益 × 32 episodes × 14 步，含限幅保护器对照）；

并重新生成 4 张分析图、`transfer_report.md` 与 `transfer_report.json`。

典型用途：
  - 只拿到权重和报告，换机器 / 换回路增益 / 换压力测试规模后快速重出图；
  - 调整了 `metrics/transfer_viz.py` 排版后快速重出图（不必重训）；
  - 只想看某几个模型（`--models pretrain,transfer_ft`）或复用已存 rollout（`--skip_rollout`）。

用法：
    python analyze.py transfer --report /workspace/transfer-verification/transfer_report.json
    python analyze.py transfer --report ... --out_root /tmp/reeval \
        --data_dir /path/to/real_dir --rollout_gains 0.3,0.6,1.0 \
        --rollout_episodes 48 --rollout_steps 16 --n_stress 960
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from common import load_checkpoint
from datasets.ao_loop import AOClosedLoopConfig, AOLoopSimulator
from models.hartmann import HartmannFFNet
from training.transfer_eval import load_real_datasets, evaluate_and_report


# 训练脚本 parse_args 的默认值；报告里没有保存到的字段用它兜底
DEFAULT_ARGS = dict(
    seed=0, batch_size=16, num_subap=148, base_ch=24, image_size=256,
    prefixes="IFimg,DFimg", img_scale=255.0, no_center=False, center_thr=0.05,
    real_label_mode="auto", z_unit="wave", z_scale=1.0, z_piston="auto",
    include_tilt=False, val_dir=None, test_dir=None, val_ratio=0.15, test_ratio=0.15,
    demo_real_n=120, n_stress=720, rollout_gains="0.4,0.7,1.1", rollout_episodes=32,
    rollout_steps=12, rollout_atm_corr=0.97, dpi=145, data_dir=None,
)


def add_transfer_analysis_args(p):
    p.add_argument("--report", type=str, required=True,
                   help="train_transfer.py 产出的 transfer_report.json")
    p.add_argument("--out_root", type=str, default=None, help="输出目录（默认与报告同目录）")
    p.add_argument("--data_dir", type=str, default=None,
                   help="覆盖真实数据目录（默认用报告里记录的数据目录）")
    p.add_argument("--allow_synthetic_fallback", action="store_true",
                   help="原真实数据目录缺失时，显式允许回退到报告目录下的 synthetic_real_data 合成替身"
                        "（会在重评估报告中改写 real_source 标注并同步替身标签口径）")
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda:0 等")
    p.add_argument("--models", type=str, default=None,
                   help="只评估指定模型（逗号分隔，如 pretrain,transfer_ft），默认全部")
    p.add_argument("--dpi", type=int, default=None, help="覆盖出图 DPI")
    p.add_argument("--n_stress", type=int, default=None, help="覆盖压力测试集帧数")
    p.add_argument("--rollout_gains", type=str, default=None, help="覆盖在环测试回路增益，如 0.3,0.6,1.0")
    p.add_argument("--rollout_episodes", type=int, default=None)
    p.add_argument("--rollout_steps", type=int, default=None)
    p.add_argument("--rollout_atm_corr", type=float, default=None,
                   help="在环大气相关系数（1.0=完全静态大气，默认沿用训练设置 0.97）")
    p.add_argument("--seed", type=int, default=None,
                   help="覆盖随机种子（默认沿用训练时 seed 以保证测试池一致）")
    p.add_argument("--skip_rollout", action="store_true",
                   help="不重跑在环 rollout，直接复用报告里已保存的结果（快速重出图）")
    return p


def _resolve_ckpt(path, search_dirs):
    """权重路径不存在时，按文件名回退到报告目录 / 输出目录的 weights/ 下查找。"""
    if not path:
        return path
    if os.path.isfile(path):
        return path
    base = os.path.basename(path)
    for d in search_dirs:
        for cand in (os.path.join(d, "weights", base), os.path.join(d, base)):
            if os.path.isfile(cand):
                return cand
    return path


def _load_hartmann(ckpt_path, device):
    _, sd, mcfg, _, _ = load_checkpoint(ckpt_path, device="cpu")
    cfg = {k: mcfg[k] for k in ("num_subap", "in_channels", "base_ch") if mcfg and k in mcfg}
    if not cfg:
        cfg = dict(num_subap=148, in_channels=2, base_ch=24)
    model = HartmannFFNet(**cfg)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _read_history_csv(path):
    if not path or not os.path.isfile(path):
        return None
    return pd.read_csv(path).to_dict("records")


def run_transfer_analysis(cli):
    report_path = os.path.abspath(cli.report)
    report_dir = os.path.dirname(report_path)
    with open(report_path, encoding="utf-8") as f:
        rep = json.load(f)
    out_root = os.path.abspath(cli.out_root or report_dir)
    os.makedirs(os.path.join(out_root, "figures"), exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if cli.device == "auto" else cli.device
    print(f">>> device={device}, report={report_path}, out_root={out_root}")

    # 1) 解析各模型权重（允许报告来自别的目录/机器，按文件名回退到 weights/）
    ckpts = dict(rep.get("checkpoints") or {})
    for k in list(ckpts):
        ckpts[k] = _resolve_ckpt(ckpts[k], [report_dir, out_root])
        if not (ckpts[k] and os.path.isfile(ckpts[k])):
            print(f">>> 警告：模型 {k} 的权重不存在，将被跳过: {ckpts[k]}")
            ckpts.pop(k)
    if not ckpts:
        raise SystemExit("报告中没有可用的权重路径，请检查 --report 或 weights/ 目录")

    # 2) 还原训练时的 args（优先取微调 ckpt 的 args，它包含真实数据预处理口径）
    saved_args = {}
    for k in ("transfer_ft", "real_only_ft", "pretrain", "static_init"):
        p = ckpts.get(k)
        if not p:
            continue
        try:
            _, _, _, sa, _ = load_checkpoint(p, device="cpu")
        except Exception:
            continue
        if sa:
            saved_args = dict(sa)
            break
    args = SimpleNamespace(**{**DEFAULT_ARGS, **saved_args})

    # 报告里的真实数据口径优先（合成替身模式训练时会改写 z_unit/z_piston 等）
    ctx = dict(rep.get("real_data") or {})
    if ctx.get("data_dir"):
        args.data_dir = ctx["data_dir"]
    for k in ("z_unit", "z_scale", "z_piston"):
        if ctx.get(k) is not None:
            setattr(args, k, ctx[k])
    if "include_tilt" in ctx:
        args.include_tilt = bool(ctx["include_tilt"])

    # CLI 覆盖
    if cli.data_dir:
        args.data_dir = cli.data_dir
    for k in ("dpi", "n_stress", "rollout_gains", "rollout_episodes", "rollout_steps",
              "rollout_atm_corr", "seed"):
        v = getattr(cli, k)
        if v is not None:
            setattr(args, k, v)
    args.out_root = out_root

    # 真实数据目录不存在时默认报错退出；只有显式加 --allow_synthetic_fallback 才回退合成替身
    original_data_dir = args.data_dir
    used_fallback = False
    if not args.data_dir or not os.path.isdir(args.data_dir):
        cand = os.path.join(report_dir, "synthetic_real_data")
        from datasets.hartmann import find_labeled_hartmann_indices
        if cli.allow_synthetic_fallback and os.path.isdir(cand) and find_labeled_hartmann_indices(cand):
            print(f">>> 警告：原真实数据目录不可用，按显式 --allow_synthetic_fallback 回退到合成替身: {cand}")
            args.data_dir = cand
            used_fallback = True
            from training.transfer import apply_synthetic_export_info, load_synthetic_export_info
            info, _ = load_synthetic_export_info(cand)
            apply_synthetic_export_info(args, info, respect_cli=True)
        else:
            raise SystemExit(
                f"真实数据目录不存在: {args.data_dir}。请用 --data_dir 指定有效真实数据目录；"
                "如确实要用合成替身数据重评估，请显式添加 --allow_synthetic_fallback")

    # checkpoint 里保存的 val_dir/test_dir 若已失效（如换机器），回退为从 data_dir 自动切分
    for attr in ("val_dir", "test_dir"):
        v = getattr(args, attr, None)
        if v and not os.path.isdir(v):
            print(f">>> 警告：训练记录的 {attr}={v} 已不存在，改为从 data_dir 重新切分")
            setattr(args, attr, None)

    # 3) 重建仿真环境与固定测试池（与训练时相同种子）
    ao_cfg = AOClosedLoopConfig(**(rep.get("ao_config") or {}))
    sim = AOLoopSimulator(ao_cfg, seed=args.seed + 11)
    basis = sim.basis
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    _, _, test_ds = load_real_datasets(args, basis)
    print(f">>> 真实留出测试集 {len(test_ds)} 帧；压力测试集 {args.n_stress} 帧；"
          f"在环 rollout {args.rollout_episodes} episodes × {args.rollout_steps} 步，增益 {args.rollout_gains}")

    # 4) 加载模型
    labels = dict(rep.get("labels") or {})
    order = list(rep.get("model_order") or ckpts.keys())
    if cli.models:
        wanted = [s.strip() for s in cli.models.split(",") if s.strip()]
        order = [k for k in order if k in wanted]
    model_order = [k for k in order if k in ckpts]
    if not model_order:
        raise SystemExit(f"没有可评估的模型（可选: {list(ckpts)}）")
    models_map = {}
    for k in model_order:
        models_map[k] = _load_hartmann(ckpts[k], device)
        print(f"    已加载 [{k}] <- {ckpts[k]}")
    labels.setdefault("static_init", "纯静态模型(闭环预训练前起点)")

    # 5) 训练曲线日志（缺日志时训练曲线图自动退化为只画微调 / 跳过缺失模型）
    logs_dir = os.path.join(report_dir, "logs")
    pre_hist = _read_history_csv(os.path.join(logs_dir, "pretrain_history.csv"))
    ft_histories = {}
    for k in ("real_only_ft", "transfer_ft"):
        if k in models_map:
            h = _read_history_csv(os.path.join(logs_dir, f"{k}_history.csv"))
            if h:
                ft_histories[k] = h

    # 6) 评估 + 出图 + 报告
    context = dict(ctx)
    if used_fallback:
        context["real_source"] = "synthetic_stand_in"
        context["original_data_dir"] = original_data_dir
        context["fallback_note"] = "原真实数据目录不可用，经 --allow_synthetic_fallback 显式使用合成替身重评估"
    context["data_dir"] = args.data_dir
    context["z_unit"], context["z_scale"], context["z_piston"] = args.z_unit, args.z_scale, args.z_piston
    context["include_tilt"] = bool(args.include_tilt)
    cached_rollouts = rep.get("closed_loop_rollout") if cli.skip_rollout else None
    cached_guard = rep.get("closed_loop_rollout_with_guard") if cli.skip_rollout else None
    evaluate_and_report(
        models_map, labels, args, sim, basis, device, test_ds,
        pre_hist, ft_histories, context, {k: ckpts[k] for k in model_order},
        demo_info=rep.get("demo_real_info"),
        hyperparameters=rep.get("hyperparameters"),
        out_root=out_root,
        cached_rollouts=cached_rollouts, cached_guard_rollout=cached_guard,
        guard_config=rep.get("guard_config") if cli.skip_rollout else None,
    )


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="对已训练的 AO 迁移模型重新评估、重新出图（无需重新训练）")
    add_transfer_analysis_args(p)
    args = p.parse_args(argv)
    return run_transfer_analysis(args)


if __name__ == "__main__":
    main()
