# -*- coding: utf-8 -*-
"""统一测试 / 评估入口。

    # 哈特曼（仿真，含波前残差分解）
    python test.py --task hartmann --data sim --weights weights/hartmann_best.pth

    # 哈特曼（实测）
    python test.py --task hartmann --data real --data_dir ../dataset/hartmann \
        --weights weights/hartmann_best.pth

    # Zernike
    python test.py --task zernike --data_dir ../dataset/def-onf-if/imgData-rr-z48 \
        --weights weights/zernike_unet_best.pth

输出：results/<task>_test_summary.txt、results/<task>_samples.csv、
      results/<task>_*.png、results/<task>_samples_plots/
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from datasets import build_dataloaders
from metrics import (ZernikeSlopeBasis, mode_breakdown, sign_error_ratio,
                     slope_metrics, wavefront_rms)
from models import build_model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="统一测试入口")
    p.add_argument("--task", choices=["hartmann", "zernike"], default="hartmann")
    p.add_argument("--data", choices=["real", "sim"], default="sim")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--num_subap", type=int, default=148)
    p.add_argument("--num_modes", type=int, default=35)
    p.add_argument("--prefixes", type=str, default="IFimg,DFimg")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--img_scale", type=float, default=255.0,
                   help="实测图像读数缩放系数（x = raw / img_scale）；"
                        "必须与部署端 NORMALIZE_DIVISOR 一致。传 0 表示不缩放")
    p.add_argument("--no_center", action="store_true",
                   help="关闭实测数据的光斑质心归中预处理（默认开启）；"
                        "必须与部署端 NORMALIZE_CENTER 一致")
    p.add_argument("--center_thr", type=float, default=0.05,
                   help="归中阈值比例（默认 0.05）；"
                        "必须与部署端 CENTER_THR_RATIO 一致")
    p.add_argument("--extent", type=float, default=4.8)
    p.add_argument("--n_test", type=int, default=120)
    p.add_argument("--noise", type=float, default=0.002)
    p.add_argument("--defocus", type=float, default=4.0)
    p.add_argument("--wavefront", type=float, default=0.4)
    p.add_argument("--no_shift", action="store_true")
    p.add_argument("--no_log", action="store_true")
    p.add_argument("--num_visualize", type=int, default=10)
    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.n_test, args.batch_size = 6, 4

    results_dir = os.path.join(args.out_root, "results")
    samples_dir = os.path.join(results_dir, f"{args.task}_samples_plots")
    os.makedirs(samples_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prefixes = tuple(x for x in args.prefixes.split(",") if x)

    # ---- 模型 ----
    model_name = args.model or ("hartmann" if args.task == "hartmann" else "zernike_unet")
    if model_name == "hartmann":
        net = build_model("hartmann", base_ch=args.base_ch, in_channels=len(prefixes))
    elif model_name == "zernike_resnet":
        from models import ZernikeNet
        net = ZernikeNet(num_outputs=args.num_modes, in_channels=len(prefixes),
                         weight_path=None)
    else:
        net = build_model(model_name, num_outputs=args.num_modes,
                          in_channels=len(prefixes), base_channels=args.base_channels)
    net = net.to(device)

    if args.weights and os.path.exists(args.weights):
        ck = torch.load(args.weights, map_location=device, weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        net.load_state_dict(sd)
        print(f">>> 加载权重: {args.weights}")
    else:
        print(f">>> 警告：未找到权重 {args.weights}，使用随机初始化")
    net.eval()

    # ---- 数据 ----
    kw = dict(extent=args.extent, noise_std=args.noise, defocus=args.defocus,
              wavefront_rms_waves=args.wavefront, shift=not args.no_shift,
              num_subap=args.num_subap, img_scale=args.img_scale,
              center=not args.no_center, center_thr=args.center_thr)
    _, _, test_loader, meta = build_dataloaders(
        args.task, data=args.data, data_dir=args.data_dir,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        prefixes=prefixes, image_size=args.image_size, n_test=args.n_test,
        num_modes=args.num_modes,
        use_log_preprocess=not args.no_log, **kw)

    # ---- 推理（含延迟）----
    preds, trues, lat, imgs_all = [], [], [], []
    with torch.no_grad():
        for imgs, targets in tqdm(test_loader, desc="Infer"):
            imgs_gpu = imgs.to(device)
            bs = imgs.size(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = net(imgs_gpu)
            if device.type == "cuda":
                torch.cuda.synchronize()
            per = (time.perf_counter() - t0) / bs
            lat.extend([per] * bs)
            preds.append(out.cpu().numpy())
            trues.append(targets.numpy())
            imgs_all.append(imgs.numpy())

    P = np.concatenate(preds, 0)
    T = np.concatenate(trues, 0)
    I = np.concatenate(imgs_all, 0)
    n = len(P)
    print(f">>> 推理完成：{n} 个样本，平均延迟 {np.mean(lat)*1e3:.2f} ms/样本")

    # ---- 指标 ----
    lines = ["=" * 62, f"评估报告  task={args.task}  model={model_name}",
             f"输入通道: {prefixes}", f"测试样本: {n}", "-" * 62]

    if args.task == "hartmann":
        rel, cos = slope_metrics(P, T)
        lines += [f"斜率 relRMSE          {rel:.4f}",
                  f"斜率 cos              {cos:.4f}",
                  f"输出形状              {P.shape}  (展平 [x0,y0,x1,y1,...])"]
        coefs = meta.get("coefs_test")
        if coefs is not None and len(coefs) == n:
            basis = ZernikeSlopeBasis(
                meta["coords"], n_max=7, image_size=meta["image_size"],
                extent=meta["extent"], sub_radius=meta["sub_radius"])
            total, per = wavefront_rms(P, coefs, basis)
            bd = mode_breakdown(per, basis.mode_n)
            zero, _ = wavefront_rms(np.zeros_like(P), coefs, basis)
            lines += ["-" * 62,
                      f"不校正基线残差        {zero:.4f} λ",
                      f"测试残差              {total:.4f} λ",
                      f"  tilt (n=1)          {bd['tilt']:.4f} λ",
                      f"  低阶 (n=2,3)        {bd['low']:.4f} λ",
                      f"  中阶 (n=4,5)        {bd['mid']:.4f} λ",
                      f"  高阶 (n=6,7)        {bd['high']:.4f} λ",
                      f"误差降低              {100*(1-total/zero):.1f}%"]
    else:
        mse = float(np.mean((P - T) ** 2))
        lines += [f"平均 MSE              {mse:.6f}",
                  f"符号错误比例          {sign_error_ratio(P, T):.2%}"]

    lines += [f"平均单样本延迟        {np.mean(lat)*1e3:.2f} ms", "=" * 62]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(results_dir, f"{args.task}_test_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt + "\n")

    # ---- 逐样本 CSV ----
    rows = []
    for i in range(n):
        r = {"Sample": i, "Latency_ms": lat[i] * 1e3}
        if args.task == "hartmann":
            p2 = P[i].reshape(-1, 2)
            t2 = T[i].reshape(-1, 2)
            r["Slope_RMSE"] = float(np.sqrt(np.mean((p2 - t2) ** 2)))
            r["Slope_Cos"] = float((p2 * t2).sum()
                                   / (np.linalg.norm(p2) * np.linalg.norm(t2) + 1e-12))
        else:
            r["MSE"] = float(np.mean((P[i] - T[i]) ** 2))
            r["Sign_Err"] = int(np.sum(np.sign(P[i]) * np.sign(T[i]) < 0))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, f"{args.task}_samples.csv"),
                              index=False)

    # ---- 图 ----
    if args.task == "hartmann":
        _plot_hartmann(P, T, results_dir, samples_dir, args, I)
    else:
        _plot_zernike(P, T, results_dir, samples_dir, args, I)
    print(f">>> 结果已保存至 {results_dir}")


def _plot_hartmann(P, T, results_dir, samples_dir, args, I):
    n = len(P)
    # 散点：预测 vs 真值斜率
    plt.figure(figsize=(7, 7))
    plt.scatter(T.flatten(), P.flatten(), s=6, alpha=0.25, color="#2563eb")
    lim = max(np.abs(T).max(), np.abs(P).max()) * 1.05
    plt.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="y = x")
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.xlabel("True Slope")
    plt.ylabel("Predicted Slope")
    plt.title("Hartmann Slopes: True vs Predicted")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "hartmann_scatter.png"), dpi=200)
    plt.close()

    # 逐子孔径 RMSE
    p2 = P.reshape(n, -1, 2)
    t2 = T.reshape(n, -1, 2)
    rmse = np.sqrt(np.mean((p2 - t2) ** 2, axis=(0, 2)))
    plt.figure(figsize=(11, 4))
    plt.bar(np.arange(len(rmse)), rmse, color="#2563eb", alpha=0.85)
    plt.xlabel("Subaperture Index")
    plt.ylabel("RMSE")
    plt.title("RMSE per Subaperture")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "hartmann_rmse_per_subap.png"), dpi=200)
    plt.close()

    # 逐样本对比
    for i in range(min(args.num_visualize, n)):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        axes[0].imshow(I[i, 0], cmap="gray")
        axes[0].set_title("In-Focus PSF")
        axes[1].imshow(I[i, 1] if I.shape[1] > 1 else I[i, 0], cmap="gray")
        axes[1].set_title("Defocus PSF")
        for a in axes[:2]:
            a.axis("off")
        k = np.arange(p2.shape[1])
        axes[2].plot(k, t2[i, :, 0], "o", ms=3, label="True x", color="#16a34a")
        axes[2].plot(k, p2[i, :, 0], "x", ms=3, label="Pred x", color="#dc2626")
        axes[2].plot(k, t2[i, :, 1], "o", ms=3, label="True y", color="#2563eb")
        axes[2].plot(k, p2[i, :, 1], "x", ms=3, label="Pred y", color="#ea580c")
        axes[2].set_title(f"Sample {i} Slopes")
        axes[2].set_xlabel("Subaperture")
        axes[2].legend(fontsize=7, ncol=2)
        axes[2].grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()


def _plot_zernike(P, T, results_dir, samples_dir, args, I):
    n, m = P.shape
    rmse = np.sqrt(np.mean((T - P) ** 2, axis=0))
    plt.figure(figsize=(10, 4))
    plt.bar([f"Z{i}" for i in range(m)], rmse, color="#2563eb", alpha=0.85)
    plt.ylabel("RMSE")
    plt.title("Absolute RMSE per Zernike Mode")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "zernike_rmse_per_mode.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.scatter(T.flatten(), P.flatten(), s=8, alpha=0.25, color="#2563eb")
    lim = max(np.abs(T).max(), np.abs(P).max()) * 1.05
    plt.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="y = x")
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.xlabel("True Coefficients")
    plt.ylabel("Predicted Coefficients")
    plt.title("Global True vs Predicted Zernike Coefficients")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "zernike_scatter.png"), dpi=200)
    plt.close()

    for i in range(min(args.num_visualize, n)):
        plt.figure(figsize=(12, 4))
        x = np.arange(m)
        w = 0.35
        plt.bar(x - w / 2, T[i], w, label="True", alpha=0.85, color="#16a34a")
        plt.bar(x + w / 2, P[i], w, label="Pred", alpha=0.85, color="#dc2626")
        plt.title(f"Sample {i} Zernike Coefficients")
        plt.xlabel("Mode Index")
        plt.legend()
        plt.grid(axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, f"sample_{i}.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
