# -*- coding: utf-8 -*-
"""迁移微调模块：
1. AO 抗遗忘迁移（--task hartmann，默认）：闭环预训练权重 → 真实数据微调，
   配合仿真回放 + L2-SP + 可选冻结编码器，内置纯真实微调基线与闭环在环评估报告。
2. 通用有监督微调（--task shack / zernike，或 hartmann 加 --plain）：
   从预训练 checkpoint 继承网络结构与数据预处理参数，在目标域数据上微调，支持 L2-SP。
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from common import explicit_cli, load_checkpoint, seed_everything
from datasets.ao_loop import (AOLoopSimulator, export_synthetic_real_zernike_dataset)
from datasets.hartmann import find_labeled_hartmann_indices
from models import HartmannFFNet, WeightedSlopeLoss
from models.ao_safety import RelativeL2SP, set_encoder_frozen
from metrics.transfer_viz import DEFAULT_MODEL_LABELS
from .engine import CheckpointTracker, make_adamw_onecycle
from .pretrain import build_ao_config, make_sim_loader, run_supervised_training
from .transfer_eval import (evaluate_and_report, evaluate_slope_model,
                            load_real_datasets, real_val_arrays)


# ===========================================================================
# 参数定义
# ===========================================================================
def add_transfer_args(p):
    p.add_argument("--task", choices=["hartmann", "shack", "zernike"], default="hartmann",
                   help="hartmann 默认走 AO 抗遗忘迁移（可加 --plain 走普通微调）；shack/zernike 走通用微调")
    p.add_argument("--plain", action="store_true", help="hartmann 强制使用普通有监督微调而非 AO 抗遗忘迁移")
    p.add_argument("--pretrain_weights", "--init_weights", dest="pretrain_weights", type=str, default=None,
                   help="微调起点权重（预训练产出的 .pth）。train_pretrain.py 训练得到")
    p.add_argument("--static_baseline_weights", type=str, default=None,
                   help="AO 迁移可选对照：未做闭环预训练的纯静态模型权重（纳入报告 static_init 对比）")

    p.add_argument("--out_root", type=str, default="./transfer_out")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="微调轮数：默认 AO=12，通用微调=20")
    p.add_argument("--lr", type=float, default=None, help="微调学习率：默认 AO=3e-4，通用微调=2e-4")
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--l2sp", type=float, default=None,
                   help="L2-SP 锚定正则权重：默认 AO=5.0，通用微调=0.0（关闭）")
    p.add_argument("--select_metric", type=str, default=None,
                   help="选优指标：AO 默认 score（真实val rel + 仿真 worst_rel），通用微调默认沿用任务默认")

    # AO 迁移微调专属参数
    p.add_argument("--sim_replay_ratio", type=float, default=0.4)
    p.add_argument("--replay_pool_size", type=int, default=1200)
    p.add_argument("--freeze_epochs", type=int, default=0)
    p.add_argument("--hard_regime_boost", type=float, default=0.5)
    p.add_argument("--rel_loss_w", type=float, default=10.0)
    p.add_argument("--modal_loss_w", type=float, default=0.0)
    p.add_argument("--ao_set", action="append", default=[])
    p.add_argument("--num_subap", type=int, default=148)
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--n_max", type=int, default=7)
    p.add_argument("--compare_real_only", action="store_true", default=True)
    p.add_argument("--no_compare_real_only", action="store_false", dest="compare_real_only")

    # 真实微调数据参数
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--demo_real_n", type=int, default=120)
    p.add_argument("--val_dir", type=str, default=None)
    p.add_argument("--test_dir", type=str, default=None)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--real_label_mode", choices=["auto", "zernike", "slope"], default="auto")
    p.add_argument("--z_unit", choices=["wave", "rad"], default="wave")
    p.add_argument("--z_scale", type=float, default=1.0)
    p.add_argument("--z_piston", choices=["auto", "with", "without"], default="auto")
    p.add_argument("--include_tilt", action="store_true")
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--img_scale", type=float, default=255.0)
    p.add_argument("--no_center", action="store_true")
    p.add_argument("--center_thr", type=float, default=0.05)

    # 通用微调数据覆盖（缺省沿用预训练 saved_args）
    p.add_argument("--data", choices=["real", "sim", "cache"], default=None)
    p.add_argument("--target_dir", type=str, default=None)
    p.add_argument("--n_train", type=int, default=None)
    p.add_argument("--n_val", type=int, default=None)
    p.add_argument("--n_test", type=int, default=None)
    p.add_argument("--sim_set", action="append", default=[])
    p.add_argument("--phase_mode", choices=["universal", "turbulence"], default=None,
                   help="通用微调且 data=sim 时的仿真相位分布（默认沿用预训练 checkpoint 配置）")

    # 在环基准与出图
    p.add_argument("--rollout_gains", type=str, default="0.4,0.7,1.1")
    p.add_argument("--rollout_episodes", type=int, default=32)
    p.add_argument("--rollout_steps", type=int, default=12)
    p.add_argument("--rollout_atm_corr", type=float, default=0.97)
    p.add_argument("--n_stress", type=int, default=720)
    p.add_argument("--dpi", type=int, default=145)
    p.add_argument("--quick", action="store_true")
    return p


def apply_transfer_defaults(args):
    is_ao_mode = args.task == "hartmann" and not args.plain
    if args.epochs is None:
        args.epochs = 12 if is_ao_mode else 20
    if args.lr is None:
        args.lr = 3e-4 if is_ao_mode else 2e-4
    if args.batch_size is None:
        args.batch_size = 16 if is_ao_mode else 32
    if args.l2sp is None:
        args.l2sp = 5.0 if is_ao_mode else 0.0
    if is_ao_mode and args.select_metric is None:
        args.select_metric = "score"
    if args.quick:
        if is_ao_mode:
            args.epochs, args.replay_pool_size = 2, 128
            args.n_stress = min(args.n_stress, 96)
            args.rollout_episodes, args.rollout_steps = 8, 5
            args.demo_real_n = 30
            args.batch_size = min(args.batch_size, 8)
        else:
            args.epochs, args.batch_size = 2, 4
            if (args.data or "sim") == "sim":
                args.n_train, args.n_val, args.n_test = 16, 8, 8
    return args


# ===========================================================================
# AO 抗遗忘微调（单策略训练器）
# ===========================================================================
def _infinite(loader):
    while True:
        for b in loader:
            yield b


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

    model = HartmannFFNet(**dict(base_mcfg)).to(device)
    _, sd, _, _, _ = load_checkpoint(init_ckpt, device="cpu")
    model.load_state_dict(sd, strict=True)

    l2sp_w = float(hyper.get("l2sp", 0.0))
    l2sp_reg = RelativeL2SP(model) if l2sp_w > 0 else None

    replay_loader = None
    if r > 0:
        rep_pool = hyper.get("replay_pool_size", args.replay_pool_size)
        Xrp, Yrp, _, reg_rp = sim.generate_dataset(
            int(rep_pool), seed=args.seed + 555 + (0 if name == "transfer_ft" else 1000))
        # 保证 1 <= bs_s < bs，拼接后单步总批大小恒等于 bs（仿真与真实样本均非空）
        bs_s = min(bs - 1, max(1, int(round(bs * r)))) if bs > 1 else 1
        replay_loader = make_sim_loader(
            Xrp, Yrp, reg_rp, bs_s, args.num_workers, args.seed + 88, shuffle=True,
            hard_regime_boost=hyper.get("hard_regime_boost", 0.0))
        bs_r = bs - bs_s if bs > 1 else bs
    else:
        bs_r = bs

    train_loader = DataLoader(train_ds, batch_size=bs_r, shuffle=True,
                              num_workers=args.num_workers, drop_last=False,
                              generator=torch.Generator().manual_seed(args.seed + 11))

    epochs = int(hyper.get("epochs", args.epochs))
    lr = float(hyper.get("lr", args.lr))
    freeze_ep = int(hyper.get("freeze_epochs", 0))
    select_metric = hyper.get("select_metric", args.select_metric) or "score"
    # 固定每个 epoch 的优化步数与回放比例 r 无关（与 r=0 基线一致，便于公平消融）
    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(int(bs), 1)))
    ckpt_path = os.path.join(args.out_root, "weights", f"hartmann_{name}_best.pth")
    tracker = CheckpointTracker(
        ckpt_path, os.path.join(args.out_root, "logs", f"{name}_history.csv"),
        select_metric, "hartmann", dict(base_mcfg), vars(args))

    frozen_now = False

    def make_opt(rem_epochs):
        params = [p for p in model.parameters() if p.requires_grad]
        return make_adamw_onecycle(params, lr, 1e-2, steps_per_epoch, rem_epochs,
                                   pct_start=0.15)

    optimizer, scheduler = make_opt(epochs)

    for ep in range(epochs):
        t0 = time.time()
        want_freeze = ep < freeze_ep
        if want_freeze != frozen_now:
            set_encoder_frozen(model, freeze=want_freeze)
            frozen_now = want_freeze
            optimizer, scheduler = make_opt(epochs - ep)

        model.train()
        if want_freeze:
            for mod_name in ("stem", "d1", "d2", "d3"):
                getattr(model, mod_name).eval()

        tot, nb = 0.0, 0
        real_it = _infinite(train_loader)
        sim_it = _infinite(replay_loader) if replay_loader is not None else None

        for _step in range(steps_per_epoch):
            xr, yr = next(real_it)
            if sim_it is not None:
                xs, ys = next(sim_it)
                xb = torch.cat([xr, xs], dim=0).to(device)
                yb = torch.cat([yr, ys], dim=0).to(device)
            else:
                xb, yb = xr.to(device), yr.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if l2sp_reg is not None:
                loss = loss + l2sp_w * l2sp_reg.penalty(model)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"[{name}] Epoch {ep+1} step {_step+1} 训练 loss 非有限值: {float(loss.item())}"
                    "（请降低 --lr 或检查标签单位与 --img_scale/--z_scale 设置）")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot += float(loss.item()) * xb.size(0)
            nb += xb.size(0)

        val_res, _ = evaluate_slope_model(
            model, Xva_r, Yva_r, device, basis, coefs_true=val_ds.coefs,
            regimes=None, criterion=criterion, R_recon=sim.R_recon,
            ctrl_cols=sim.ctrl_cols, batch_size=max(bs, 32))
        Xsv, Ysv, coefs_sv, reg_sv = real_bundle[4]
        sim_res, _ = evaluate_slope_model(
            model, Xsv, Ysv, device, basis, coefs_sv, reg_sv,
            criterion=criterion, R_recon=sim.R_recon, ctrl_cols=sim.ctrl_cols,
            batch_size=max(bs, 32))

        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), lr=optimizer.param_groups[0]["lr"],
                   frozen_encoder=bool(frozen_now), sim_replay_ratio=r, l2sp=l2sp_w)
        row.update({f"val_{k}": v for k, v in val_res.items()})
        row.update({f"sim_val_{k}": v for k, v in sim_res.items()})
        row["score"] = float(row["val_rel"] + row.get("sim_val_worst_rel", 0.0))
        if select_metric not in row:
            raise KeyError(f"--select_metric '{select_metric}' 不在指标中，可选: {sorted(row.keys())}")
        if not math.isfinite(float(row[select_metric])):
            raise RuntimeError(f"[{name}] Epoch {ep+1} 选优指标 {select_metric}={row[select_metric]} 非有限值")

        meta = dict(stage=name, ao_config=asdict(sim.cfg), sim_replay_ratio=r, l2sp=l2sp_w,
                    freeze_epochs=freeze_ep, real_label_mode=args.real_label_mode,
                    z_unit=args.z_unit, z_scale=args.z_scale, z_piston=args.z_piston,
                    include_tilt=bool(args.include_tilt), img_scale=args.img_scale,
                    center=not args.no_center, mode_names=sim.names)
        tracker.record(
            row, row[select_metric], model, meta,
            epoch_note=(f"[{name}] Epoch {ep+1:2d}: val_rel={row['val_rel']:.4f} "
                        f"sim_val_rel={row['sim_val_rel']:.4f} "
                        f"sim_val_worst_rel={row.get('sim_val_worst_rel', float('nan')):.4f} "
                        f"score={row['score']:.4f} [{time.time()-t0:.1f}s]"))

    tracker.load_best(model, device, verbose=False)
    return dict(model=model, ckpt_path=ckpt_path, history=tracker.history, name=name)


# ===========================================================================
# AO 迁移主流程
# ===========================================================================
def load_synthetic_export_info(data_dir):
    """读取合成替身目录的 export_info.json；缺失时根据文件位深与 ZerCof 长度推断兼容参数。"""
    meta_path = os.path.join(data_dir, "export_info.json")
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f), True
    # 兼容没有 export_info.json 的旧导出目录：从图像模式判断 8-bit / 16-bit
    bit_depth = 8
    imgs = sorted(fn for fn in os.listdir(data_dir) if fn.startswith("IFimg"))
    if imgs:
        from PIL import Image
        with Image.open(os.path.join(data_dir, imgs[0])) as im:
            if im.mode in ("I;16", "I;16B", "I;16L", "I"):
                bit_depth = 16
    return dict(
        data_dir=os.path.abspath(data_dir), img_scale=65535.0 if bit_depth == 16 else 255.0,
        z_unit="wave", z_piston="without", bit_depth=bit_depth,
    ), False


def apply_synthetic_export_info(args, info, respect_cli=True):
    """把导出替身数据的缩放/单位/piston 参数写回 args（respect_cli=True 时显式 CLI 优先）。"""
    if "img_scale" in info and (not respect_cli or not explicit_cli("--img_scale")):
        args.img_scale = float(info["img_scale"])
    if "z_unit" in info and (not respect_cli or not explicit_cli("--z_unit")):
        args.z_unit = str(info["z_unit"])
    if "z_piston" in info and (not respect_cli or not explicit_cli("--z_piston")):
        args.z_piston = str(info["z_piston"])
    if not respect_cli or not explicit_cli("--z_scale"):
        args.z_scale = 1.0


def run_ao_transfer(args):
    pre_ckpt = args.pretrain_weights
    if not pre_ckpt or not os.path.isfile(pre_ckpt):
        raise ValueError(
            f"AO 迁移微调需要有效的 --pretrain_weights（收到: {pre_ckpt}）。"
            "请先运行：python train_pretrain.py --task ao --out_root ./pretrain_out")

    os.makedirs(os.path.join(args.out_root, "weights"), exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "logs"), exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "figures"), exist_ok=True)
    device = torch.device(args.device) if args.device != "auto" else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    print(f">>> device={device}, mode=ao_transfer, out_root={os.path.abspath(args.out_root)}")

    _, _, mcfg_ck, _, meta_ck = load_checkpoint(pre_ckpt, device="cpu")
    base_mcfg = dict(mcfg_ck) if mcfg_ck else dict(
        num_subap=args.num_subap, in_channels=2, base_ch=args.base_ch)
    saved_ao = meta_ck.get("ao_config")
    ao_overrides = None
    if saved_ao and not args.ao_set:
        # 微调回放仿真默认沿用预训练的光学与闭环几何配置
        ao_overrides = dict(saved_ao)
        args.image_size = int(ao_overrides.get("image_size", args.image_size))
        args.extent = float(ao_overrides.get("extent", args.extent))
        args.n_max = int(ao_overrides.get("n_max", args.n_max))
        args.num_subap = int(ao_overrides.get("num_subap", args.num_subap))
    ao_cfg = build_ao_config(args, overrides_from_ckpt=ao_overrides)
    sim = AOLoopSimulator(ao_cfg, seed=args.seed + 11)
    basis = sim.basis

    model_pre = HartmannFFNet(**base_mcfg).to(device)
    model_pre.load_state_dict(load_checkpoint(pre_ckpt, device="cpu")[1])
    model_pre.eval()
    pre_hist_path = os.path.join(args.out_root, "logs", "pretrain_history.csv")
    pre_hist = None
    if os.path.isfile(pre_hist_path):
        import pandas as pd
        pre_hist = pd.read_csv(pre_hist_path).to_dict("records")

    # 真实数据准备
    real_source = "real_directory"
    data_dir = args.data_dir
    demo_info = None
    if not data_dir:
        real_source = "synthetic_stand_in"
        data_dir = os.path.join(args.out_root, "synthetic_real_data")
        if not (os.path.isdir(data_dir) and find_labeled_hartmann_indices(data_dir)):
            demo_info = export_synthetic_real_zernike_dataset(
                data_dir, n=args.demo_real_n, seed=args.seed + 4321)
            print(f">>> 未提供 --data_dir：已生成合成「真实采集」替身: {data_dir}")
        else:
            demo_info, _ = load_synthetic_export_info(data_dir)
            print(f">>> 复用已生成的合成真实替身目录: {data_dir}（img_scale={demo_info.get('img_scale')}）")
        args.data_dir = data_dir
        apply_synthetic_export_info(args, demo_info, respect_cli=False)
    elif os.path.isdir(data_dir) and (
            os.path.isfile(os.path.join(data_dir, "export_info.json"))
            or find_labeled_hartmann_indices(data_dir)):
        # 用户显式指定了合成导出目录时，同样自动匹配其位深与标签口径，并在报告中如实标注来源
        if os.path.isfile(os.path.join(data_dir, "export_info.json")):
            demo_info, _ = load_synthetic_export_info(data_dir)
            real_source = "synthetic_stand_in"
            apply_synthetic_export_info(args, demo_info, respect_cli=True)

    train_ds, val_ds, test_ds = load_real_datasets(args, basis)
    print(f">>> 真实样本切分 train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    Xva_r, Yva_r = real_val_arrays(val_ds)
    sim_val = sim.generate_dataset(args.n_val or 360, seed=args.seed + 7788)
    real_bundle = (train_ds, val_ds, test_ds, dict(Xva=Xva_r, Yva=Yva_r), sim_val)

    ft_results = {}
    if args.compare_real_only:
        print("\n>>> 训练对照组：纯真实数据微调（同一起点，sim_replay_ratio=0, l2sp=0）", flush=True)
        ft_results["real_only_ft"] = run_finetune_one(
            "real_only_ft", pre_ckpt, args, device, sim, real_bundle, base_mcfg,
            dict(epochs=args.epochs, lr=args.lr, sim_replay_ratio=0.0, l2sp=0.0,
                 freeze_epochs=args.freeze_epochs, hard_regime_boost=0.0,
                 select_metric=args.select_metric))

    print("\n>>> 训练迁移组：真实微调 + 闭环仿真回放 + L2-SP 锚定", flush=True)
    ft_results["transfer_ft"] = run_finetune_one(
        "transfer_ft", pre_ckpt, args, device, sim, real_bundle, base_mcfg,
        dict(epochs=args.epochs, lr=args.lr, sim_replay_ratio=args.sim_replay_ratio,
             l2sp=args.l2sp, replay_pool_size=args.replay_pool_size,
             freeze_epochs=args.freeze_epochs, hard_regime_boost=args.hard_regime_boost,
             select_metric=args.select_metric))

    print("\n>>> 开始统一综合评估（真实留出集 + 闭环压力测试 + 模型在环闭环 rollout）...", flush=True)
    labels = dict(DEFAULT_MODEL_LABELS)
    labels["pretrain"] = "闭环预训练模型(微调前)"
    models_map = {"pretrain": model_pre}
    checkpoints = {"pretrain": pre_ckpt}
    static_init_model = None
    sbw = args.static_baseline_weights
    if sbw and os.path.isfile(sbw):
        _, sd_init, mcfg_init, _, _ = load_checkpoint(sbw, device="cpu")
        init_cfg = dict(num_subap=args.num_subap, in_channels=len(train_ds.prefixes),
                        base_ch=int((mcfg_init or {}).get("base_ch", args.base_ch)))
        for k in ("num_subap", "in_channels", "base_ch"):
            if mcfg_init and k in mcfg_init:
                init_cfg[k] = mcfg_init[k]
        static_init_model = HartmannFFNet(**init_cfg).to(device)
        static_init_model.load_state_dict(sd_init, strict=True)
        static_init_model.eval()
        labels["static_init"] = "纯静态模型(闭环预训练前起点)"
        models_map["static_init"] = static_init_model
        checkpoints["static_init"] = os.path.abspath(sbw)
    models_map.update({k: v["model"] for k, v in ft_results.items()})
    checkpoints.update({k: v["ckpt_path"] for k, v in ft_results.items()})

    context = dict(real_source=real_source, data_dir=data_dir, z_unit=args.z_unit,
                   z_scale=args.z_scale, z_piston=args.z_piston, include_tilt=bool(args.include_tilt),
                   init_weights=sbw if static_init_model is not None else None)
    hyperparameters = dict(sim_replay_ratio=args.sim_replay_ratio, l2sp=args.l2sp,
                           freeze_epochs=args.freeze_epochs, ft_epochs=args.epochs,
                           ft_lr=args.lr, hard_regime_boost=args.hard_regime_boost)
    report = evaluate_and_report(
        models_map, labels, args, sim, basis, device, test_ds,
        pre_hist, {k: v["history"] for k, v in ft_results.items()},
        context, checkpoints, demo_info=demo_info, hyperparameters=hyperparameters,
        out_root=args.out_root)
    return report


# ===========================================================================
# 通用有监督微调主流程（shack / zernike / hartmann --plain）
# ===========================================================================
_PLAIN_OVERRIDE_KEYS = (
    "data", "data_dir", "target_dir", "val_dir", "test_dir", "n_train", "n_val", "n_test",
    "batch_size", "num_workers", "seed", "epochs", "lr", "weight_decay", "select_metric",
    "out_root", "device", "phase_mode",
)


def run_plain_transfer(args):
    from common import load_model_from_checkpoint

    if not args.pretrain_weights or not os.path.isfile(args.pretrain_weights):
        raise ValueError(f"通用微调需要有效的 --pretrain_weights: {args.pretrain_weights}")
    _, _, mcfg_ck, sa_ck, _ = load_checkpoint(args.pretrain_weights, device="cpu")
    train_device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    if args.device in (None, "auto") else torch.device(args.device))

    defaults = dict(
        task=args.task, data="sim", model=None, loss=None, base_ch=None, base_channels=64,
        resnet_weight="./weights/resnet34-333f7ec4.pth", init_weights=None,
        num_subap=mcfg_ck.get("num_subap", 148), cell_px=16,
        outer_radius=mcfg_ck.get("outer_radius", 0.90), dim=128,
        depth=6, heads=4, no_cell_mask=False, w_pixel=1.0, w_half=0.5, w_flux=0.5,
        w_centroid=0.2, missing_boost=1.0, n_train=1000, n_val=120, n_test=120,
        image_size=256, sim_set=[], phase_mode="universal", img_scale=None,
        no_center=False, center_thr=0.05,
        extent=4.8, noise=0.002, defocus=4.0, wavefront=0.4, no_shift=False, num_modes=35,
        prefixes="IFimg,DFimg", no_log=False, device=str(train_device),
        data_dir=None, target_dir=None, val_dir=None, test_dir=None,
        val_target_dir=None, test_target_dir=None, num_workers=4, seed=0,
        batch_size=32, epochs=20, lr=2e-4, weight_decay=1e-2, select_metric=None,
        out_root="./transfer_out", quick=False)
    defaults.update({k: v for k, v in sa_ck.items() if v is not None})
    for k in _PLAIN_OVERRIDE_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            defaults[k] = v
    defaults.update(task=args.task, base_ch=mcfg_ck.get("base_ch"),
                    num_subap=mcfg_ck.get("num_subap", defaults["num_subap"]),
                    pretrain_weights=args.pretrain_weights)
    if args.sim_set:
        defaults["sim_set"] = list(sa_ck.get("sim_set") or []) + list(args.sim_set)
    ns = SimpleNamespace(**defaults)

    l2sp_w = float(args.l2sp or 0.0)
    l2sp_reg = None
    if l2sp_w > 0:
        anchor_model, _ = load_model_from_checkpoint(
            args.pretrain_weights, device=train_device, task=args.task)
        l2sp_reg = RelativeL2SP(anchor_model)
    return run_supervised_training(ns, mode="finetune", l2sp_reg=l2sp_reg, l2sp_weight=l2sp_w)


def run_transfer(args):
    if args.task == "hartmann" and not args.plain:
        return run_ao_transfer(args)
    return run_plain_transfer(args)
