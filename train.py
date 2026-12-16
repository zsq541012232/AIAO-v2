# -*- coding: utf-8 -*-
"""统一训练入口。

    # 哈特曼：仿真数据
    python train.py --task hartmann --data sim --n_train 1000 --epochs 20

    # 哈特曼：实测数据
    python train.py --task hartmann --data real --data_dir ../dataset/hartmann

    # Zernike（输出为Zernike系数时）
    python train.py --task zernike --data_dir ../dataset/zernike

输出：weights/<model>_best.pth（模型名不含任务前缀时为
      weights/<task>_<model>_best.pth）、logs/<task>_history.csv、
      results/<task>_curves.png
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from datasets import build_dataloaders
from metrics import (ZernikeSlopeBasis, mode_breakdown, sign_error_ratio,
                     slope_metrics, wavefront_rms)
from models import (HartmannFFNet, SlopeLoss, ZernikeNet, ZernikeUNet,
                    build_model)

torch.backends.cudnn.benchmark = True

LOSSES = {
    "mse": lambda: nn.MSELoss(),
    "slope": lambda: SlopeLoss(num_subap=148, cos_w=0.05),
}


def parse_args():
    p = argparse.ArgumentParser(description="统一训练入口")
    p.add_argument("--task", choices=["hartmann", "zernike"], default="hartmann")
    p.add_argument("--data", choices=["real", "sim"], default="sim",
                   help="hartmann 任务可选 sim（仿真）或 real（实测目录）")
    p.add_argument("--data_dir", type=str, default=None, help="实测数据目录")

    p.add_argument("--model", type=str, default=None,
                   help="模型名；默认 hartmann→hartmann, zernike→zernike_unet")
    p.add_argument("--loss", type=str, default=None, choices=sorted(LOSSES))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base_ch", type=int, default=24, help="HartmannFFNet 基础通道")
    p.add_argument("--base_channels", type=int, default=64, help="ZernikeUNet 基础通道")
    p.add_argument("--resnet_weight", type=str, default="./weights/resnet34-333f7ec4.pth")

    # 仿真数据参数
    p.add_argument("--n_train", type=int, default=1000)
    p.add_argument("--n_val", type=int, default=120)
    p.add_argument("--n_test", type=int, default=120)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--img_scale", type=float, default=255.0,
                   help="实测图像读数缩放系数（x = raw / img_scale）；"
                        "必须与部署端 deploy/tensorrt_infer.cpp 的 "
                        "NORMALIZE_DIVISOR 一致。传 0 表示不缩放")
    p.add_argument("--no_center", action="store_true",
                   help="关闭实测数据的光斑质心归中预处理（默认开启）；"
                        "必须与部署端 NORMALIZE_CENTER 一致")
    p.add_argument("--center_thr", type=float, default=0.05,
                   help="归中阈值比例（默认 0.05）；"
                        "必须与部署端 CENTER_THR_RATIO 一致")
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--noise", type=float, default=0.002)
    p.add_argument("--defocus", type=float, default=4.0)
    p.add_argument("--wavefront", type=float, default=0.4)
    p.add_argument("--no_shift", action="store_true",
                   help="关闭光斑随机平移（仅当实测光斑位置稳定时用）")

    # Zernike 任务参数
    p.add_argument("--num_modes", type=int, default=35)
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--no_log", action="store_true", help="关闭 log1p 预处理")

    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true", help="冒烟测试")
    return p.parse_args()


def build_task(args):
    """构建模型、损失、DataLoader。"""
    prefixes = tuple(x for x in args.prefixes.split(",") if x)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task == "hartmann":
        model_name = args.model or "hartmann"
        loss_name = args.loss or "slope"
        net = build_model(model_name, base_ch=args.base_ch,
                          in_channels=len(prefixes))
        kw = dict(extent=args.extent, noise_std=args.noise, defocus=args.defocus,
                  wavefront_rms_waves=args.wavefront, shift=not args.no_shift,
                  img_scale=args.img_scale, center=not args.no_center,
                  center_thr=args.center_thr)
        loaders = build_dataloaders(
            "hartmann", data=args.data, data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed, prefixes=prefixes, image_size=args.image_size,
            n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, **kw)
        meta = loaders[3]
        loaders = loaders[:3]
    else:
        model_name = args.model or "zernike_unet"
        loss_name = args.loss or "mse"
        if model_name == "zernike_resnet":
            net = ZernikeNet(num_outputs=args.num_modes,
                             in_channels=len(prefixes),
                             weight_path=args.resnet_weight)
        else:
            net = build_model(model_name, num_outputs=args.num_modes,
                              in_channels=len(prefixes),
                              base_channels=args.base_channels)
        loaders = build_dataloaders(
            "zernike", data_dir=args.data_dir, batch_size=args.batch_size,
            num_workers=args.num_workers, num_modes=args.num_modes,
            prefixes=prefixes, use_log_preprocess=not args.no_log)
        meta = loaders[3]
        loaders = loaders[:3]

    criterion = LOSSES[loss_name]()
    return net.to(device), criterion.to(device), loaders, meta, model_name, loss_name, device


def evaluate(net, loader, criterion, device, task, basis=None, coefs=None):
    """验证 / 测试：返回 loss 与任务相关指标。"""
    net.eval()
    tot, nb = 0.0, 0
    preds, trues = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            out = net(imgs)
            tot += float(criterion(out, targets))
            nb += 1
            preds.append(out.cpu().numpy())
            trues.append(targets.cpu().numpy())
    P = np.concatenate(preds, 0)
    T = np.concatenate(trues, 0)
    res = dict(loss=tot / max(nb, 1))
    if task == "hartmann":
        rel, cos = slope_metrics(P, T)
        res.update(rel=rel, cos=cos)
        if basis is not None and coefs is not None and len(coefs) == len(P):
            total, per = wavefront_rms(P, coefs, basis)
            bd = mode_breakdown(per, basis.mode_n)
            res.update(wave=total, **{f"wave_{k}": v for k, v in bd.items()
                                      if k != "total"})
    else:
        res.update(sign_err=sign_error_ratio(P, T))
    return res, P, T


def plot_history(history, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history)
    keys = [k for k in ("train_loss", "val_loss", "val_rel", "val_cos", "val_wave",
                        "val_sign_err", "lr") if k in df.columns]
    n = len(keys)
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4 * nrow), squeeze=False)
    for ax, k in zip(axes.flatten(), keys):
        ax.plot(df["epoch"], df[k], lw=2)
        ax.set_title(k)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":")
    for ax in axes.flatten()[n:]:
        ax.axis("off")
    plt.suptitle(title, y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    训练曲线: {path}")


def main():
    args = parse_args()
    if args.quick:
        args.n_train, args.n_val, args.n_test = 16, 6, 6
        args.epochs, args.batch_size = 2, 4

    for d in ("weights", "logs", "results"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net, criterion, loaders, meta, model_name, loss_name, device = build_task(args)
    train_loader, val_loader, test_loader = loaders
    print(f">>> task={args.task} model={model_name} loss={loss_name} device={device}")
    print(f"    参数量 {sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.3f} M")

    # 评估用：Zernike 打分尺（仅 hartmann 仿真数据可算，网络前向不经过 Zernike）
    basis = None
    if args.task == "hartmann" and args.data == "sim":
        from models.hartmann_geometry import build_circular_subap_coords
        basis = ZernikeSlopeBasis(
            build_circular_subap_coords(meta["num_subap"]), n_max=7,
            image_size=meta["image_size"], extent=meta["extent"],
            sub_radius=meta["sub_radius"])

    optimizer = optim.AdamW(net.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader),
        epochs=args.epochs, pct_start=0.1)

    history, best = [], float("inf")
    # 模型名已带任务前缀时不重复拼接：hartmann/hartmann → hartmann_best.pth
    task_prefix = "" if model_name.startswith(args.task) else f"{args.task}_"
    ckpt = os.path.join(args.out_root, "weights",
                        f"{task_prefix}{model_name}_best.pth")

    for ep in range(args.epochs):
        t0 = time.time()
        net.train()
        tot, nb = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{args.epochs} [Train]")
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = net(imgs)
            loss = criterion(out, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot += float(loss.detach())
            nb += 1
            pbar.set_postfix(loss=float(loss.detach()))

        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1),
                   lr=scheduler.get_last_lr()[0])
        res, _, _ = evaluate(net, val_loader, criterion, device, args.task,
                             basis, meta.get("coefs_val"))
        row.update({f"val_{k}": v for k, v in res.items()})
        history.append(row)

        pd.DataFrame(history).to_csv(
            os.path.join(args.out_root, "logs", f"{args.task}_history.csv"), index=False)
        if res["loss"] < best:
            best = res["loss"]
            torch.save({"state_dict": net.state_dict(),
                        "args": vars(args), "meta": {k: v for k, v in meta.items()
                                                     if k != "mode_names"}}, ckpt)
        msg = " ".join(f"{k}={v:.4f}" for k, v in res.items())
        print(f"    Epoch {ep+1}: {msg}  [{time.time()-t0:.1f}s]")

    plot_history(history, f"{args.task} / {model_name} / {loss_name}",
                 os.path.join(args.out_root, "results", f"{args.task}_curves.png"))

    # ---- 测试 ----
    res, P, T = evaluate(net, test_loader, criterion, device, args.task,
                         basis, meta.get("coefs_test"))
    lines = ["=" * 60, f"测试结果  task={args.task}  model={model_name}",
             "-" * 60]
    lines += [f"{k:<14} {v:.4f}" for k, v in res.items()]
    lines += ["=" * 60, f"权重: {ckpt}"]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(args.out_root, "results", f"{args.task}_test.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt + "\n")
    np.savez(os.path.join(args.out_root, "results", f"{args.task}_pred.npz"),
             pred=P, true=T)


if __name__ == "__main__":
    main()
