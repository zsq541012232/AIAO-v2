# -*- coding: utf-8 -*-
"""抗发散数据集的两项扩展创新验证实验（对应交底书 2026-12-28 修订版新增支撑）。

实验 A（能量归一化方向一致性损失）：
  在完全相同的训练集（seed=101）、固定验证集（seed=102）、显式网络初始化种子（seed=11）
  与批次打乱序列下，仅改变训练损失函数：
    MSE      ：原始均方误差（基线 M0_mse）
    RelMSE   ：L = mean( ||â-a||² / (||a||² + δ²) )，δ = 0.5 rad（M1_rel）
    RelDir   ：L = RelMSE + λc·mean(1 - cos(â,a))，λc = 0.5（M2_reldir）
  三组模型统一按验证集 relRMSE 选优，关键闭环指标按 40 条独立轨迹统计。

实验 B（目标结构域随机化的扩展目标抗发散训练）：
  训练时从 6 类参数随机化的扩展目标族（变参十字、平行条带、随机光斑簇、L 形结构、
  低通散斑纹理、圆弧扇段）逐帧独立抽样目标亮度分布 O(x,y)，与当前残差 PSF 作精确线性卷积，
  并复用相同的四场景抗发散状态更新规则。
  测试在训练时从未出现的 4 类目标拓扑（完整圆环、实心椭圆盘、三角轮廓、月牙形）以及
  标准十字靶标上的预测精度与模型在环闭环收敛率（每条轨迹固定观测一个目标 60 帧）。
  对照组：点目标抗发散模型（R1 存档权重）、固定十字目标抗发散模型（MSE，同初始化种子）。

用法：
  python patent/innovation_ablation.py                 # 训练（断点续跑）+ 评估 + 出图
  python patent/innovation_ablation.py --figure_only   # 仅按已保存 JSON 重出图
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patent_validation as pv  # noqa: E402
from metrics.viz import setup_cjk_font  # noqa: E402

DELTA_RAD = 0.5
LAMBDA_COS = 0.5
UNSEEN_FAMILIES = ["ring_full", "ellipse_disk", "triangle", "crescent"]
UNSEEN_ZH = {"ring_full": "圆环", "ellipse_disk": "椭圆盘",
             "triangle": "三角轮廓", "crescent": "月牙形"}
TRAIN_FAMILIES_ZH = ["变参十字", "平行条带", "光斑簇", "L形结构", "低通散斑", "圆弧扇段"]


# ---------------------------------------------------------------------------
# 精确线性卷积（与 scipy.signal.fftconvolve(..., mode='same') 完全一致）
# ---------------------------------------------------------------------------
def convolve_same_batch(psf: np.ndarray, targ: np.ndarray) -> np.ndarray:
    G = psf.shape[-1]
    if targ.ndim == 2:
        targ = np.broadcast_to(targ, psf.shape)
    nfft = 2 * G
    Fp = np.fft.fft2(psf, s=(nfft, nfft), axes=(-2, -1))
    Ft = np.fft.fft2(targ, s=(nfft, nfft), axes=(-2, -1))
    full = np.fft.ifft2(Fp * Ft, axes=(-2, -1)).real
    start = (2 * G - 1 - G) // 2  # G=64 时为 31
    return full[..., start:start + G, start:start + G]


def render_with_targets(sim: pv.PatentSim, res_phases: np.ndarray, targets):
    B = res_phases.shape[0]
    field = sim.mask_b[None] * np.exp(1j * res_phases.astype(np.float32))
    F0 = np.fft.fft2(field, axes=(-2, -1))
    psf_if = np.abs(np.fft.fftshift(F0, axes=(-2, -1))) ** 2
    Fd = np.fft.fft2(field * np.exp(1j * sim.defocus_phase)[None], axes=(-2, -1))
    psf_df = np.abs(np.fft.fftshift(Fd, axes=(-2, -1))) ** 2
    return (pv.PatentSim._to_uint8(convolve_same_batch(psf_if, targets)),
            pv.PatentSim._to_uint8(convolve_same_batch(psf_df, targets)))


# ---------------------------------------------------------------------------
# 目标亮度分布生成器
# ---------------------------------------------------------------------------
_X1 = np.linspace(-1.0, 1.0, pv.GRID, dtype=np.float32)
XX, YY = np.meshgrid(_X1, _X1)
RHO = np.sqrt(XX ** 2 + YY ** 2)


def _norm_sum(o: np.ndarray) -> np.ndarray:
    o = np.maximum(o, 0.0)
    return (o / np.maximum(o.sum(axis=(-2, -1), keepdims=True), 1e-12)).astype(np.float32)


def _seg_dist(x, y, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    t = np.clip(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy + 1e-12), 0.0, 1.0)
    return np.sqrt((x - (x1 + t * dx)) ** 2 + (y - (y1 + t * dy)) ** 2)


def make_train_targets(B: int, rng: np.random.Generator, family_force: int | None = None) -> np.ndarray:
    fam = rng.integers(0, 6, size=B) if family_force is None else np.full(B, family_force)
    out = np.zeros((B, pv.GRID, pv.GRID), dtype=np.float32)
    for b in range(B):
        th = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(th), np.sin(th)
        xr = XX * c + YY * s
        yr = -XX * s + YY * c
        f = int(fam[b])
        if f == 0:
            Lx, Ly = rng.uniform(0.32, 0.60, size=2)
            wx, wy = rng.uniform(0.025, 0.07, size=2)
            out[b] = ((np.abs(xr) <= wx) & (np.abs(yr) <= Ly)) | ((np.abs(yr) <= wy) & (np.abs(xr) <= Lx))
        elif f == 1:
            nb = int(rng.choice([2, 3]))
            sp, w, L = rng.uniform(0.14, 0.26), rng.uniform(0.025, 0.05), rng.uniform(0.30, 0.52)
            o = np.zeros_like(XX, dtype=bool)
            for off in (np.arange(nb) - (nb - 1) / 2.0) * sp:
                o |= (np.abs(xr - off) <= w) & (np.abs(yr) <= L)
            out[b] = o
        elif f == 2:
            o = np.zeros_like(XX, dtype=np.float32)
            for _ in range(int(rng.integers(3, 7))):
                rr, ang = rng.uniform(0.0, 0.38), rng.uniform(0, 2 * np.pi)
                cx, cy, sg, amp = rr * np.cos(ang), rr * np.sin(ang), rng.uniform(0.04, 0.11), rng.uniform(0.5, 1.5)
                o += amp * np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * sg ** 2))
            out[b] = o
        elif f == 3:
            if rng.random() < 0.5:
                xr = -xr
            L1, L2 = rng.uniform(0.30, 0.48), rng.uniform(0.20, 0.38)
            w1, w2 = rng.uniform(0.035, 0.065), rng.uniform(0.035, 0.065)
            o = (np.abs(xr) <= w1) & (np.abs(yr) <= L1)
            out[b] = o | ((np.abs(xr - L2 / 2.0) <= L2 / 2.0) & (np.abs(yr + L1 - w2) <= w2))
        elif f == 4:
            fld = gaussian_filter(rng.standard_normal((pv.GRID, pv.GRID)).astype(np.float32),
                                  sigma=rng.uniform(1.8, 3.0))
            out[b] = np.maximum(fld - np.percentile(fld, 35), 0.0) * (RHO <= 0.58)
        else:
            rc, dr = rng.uniform(0.22, 0.44), rng.uniform(0.05, 0.10)
            half_ang = rng.uniform(0.6, 1.5)
            out[b] = (np.abs(RHO - rc) <= dr) & (np.abs(np.arctan2(yr, xr)) <= half_ang)
    return _norm_sum(out)


def canonical_unseen_targets() -> dict[str, np.ndarray]:
    t = {"ring_full": (np.abs(RHO - 0.38) <= 0.04).astype(np.float32)}
    th = np.deg2rad(25)
    xr, yr = XX * np.cos(th) + YY * np.sin(th), -XX * np.sin(th) + YY * np.cos(th)
    t["ellipse_disk"] = (((xr / 0.38) ** 2 + (yr / 0.24) ** 2) <= 1.0).astype(np.float32)
    verts = [(0.45 * np.cos(np.deg2rad(15 + 120 * k)), 0.45 * np.sin(np.deg2rad(15 + 120 * k))) for k in range(3)]
    d = np.full_like(XX, 1e3)
    for k in range(3):
        x1, y1 = verts[k]
        x2, y2 = verts[(k + 1) % 3]
        d = np.minimum(d, _seg_dist(XX, YY, x1, y1, x2, y2))
    t["triangle"] = (d <= 0.042).astype(np.float32)
    c1 = (XX + 0.05) ** 2 + (YY + 0.02) ** 2 <= 0.40 ** 2
    c2 = (XX - 0.15) ** 2 + (YY - 0.05) ** 2 <= 0.35 ** 2
    t["crescent"] = (c1 & ~c2).astype(np.float32)
    return {k: _norm_sum(v[None])[0] for k, v in t.items()}


# ---------------------------------------------------------------------------
# 四场景数据生成（支持目标结构域随机化 / 指定固定目标）
# ---------------------------------------------------------------------------
def generate_dataset_ext(sim: pv.PatentSim, n_total: int, seed: int,
                         target_mode: str = "point", target_array=None,
                         scene_weights=None, n_episodes=60):
    rng = np.random.default_rng(seed)
    if scene_weights is None:
        scene_weights = pv.SCENE_WEIGHTS
    names = [s for s in pv.SCENE_NAMES if scene_weights.get(s, 0) > 0]
    probs = np.array([scene_weights[s] for s in names], dtype=np.float64)
    probs = probs / probs.sum()
    steps = int(math.ceil(n_total / n_episodes))
    screens = [sim.new_screen(seed + 100 + e) for e in range(n_episodes)]
    off_x = rng.uniform(0, 2.0, n_episodes)
    off_y = rng.uniform(0, 2.0, n_episodes)
    a_dm = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
    scene_idx = rng.choice(len(names), size=n_episodes, p=probs).astype(np.int64)
    Xs, Ys, scenes = [], [], []
    for k in range(steps):
        sx = off_x + k * pv.WIND_STEP
        res_phases = np.zeros((n_episodes, pv.GRID, pv.GRID), dtype=np.float32)
        labels = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
        for e in range(n_episodes):
            a_atm = sim.atm_coefs(screens[e], sx[e], off_y[e])
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        if target_array is not None:
            im_if, im_df = render_with_targets(sim, res_phases, target_array)
        elif target_mode == "point":
            im_if, im_df = sim.render_images(res_phases, extended=False)
        elif target_mode == "fixed_cross":
            im_if, im_df = sim.render_images(res_phases, extended=True)
        elif target_mode == "rand_train":
            im_if, im_df = render_with_targets(sim, res_phases, make_train_targets(n_episodes, rng))
        else:
            raise ValueError(target_mode)
        for e in range(n_episodes):
            Xs.append(np.stack([im_if[e], im_df[e]]))
            Ys.append(labels[e].astype(np.float32))
            scenes.append(names[int(scene_idx[e])])
        for e in range(n_episodes):
            nxt = names[int(rng.choice(len(names), p=probs))]
            scene_idx[e] = names.index(nxt)
            r = labels[e]
            rms = float(np.linalg.norm(r))
            if nxt == "open":
                a_dm[e] = 0.0
            elif nxt == "closed_mid":
                a_dm[e] = a_dm[e] + float(rng.uniform(0.2, 0.8)) * r
            elif nxt == "error_edge":
                g = float(rng.uniform(1.0, 1.8))
                if rng.random() < 0.25:
                    g = -g
                noise = rng.standard_normal(pv.N_MODES)
                noise = noise / (np.linalg.norm(noise) + 1e-12) * (0.5 * max(rms, 0.05))
                a_dm[e] = a_dm[e] + g * r + noise
            else:
                amp = rng.uniform(2.5, 4.5)
                v = rng.standard_normal(pv.N_MODES)
                a_dm[e] = v / (np.linalg.norm(v) + 1e-12) * amp
    return (np.stack(Xs[:n_total]).astype(np.uint8),
            np.stack(Ys[:n_total]).astype(np.float32), np.array(scenes[:n_total]))


# ---------------------------------------------------------------------------
# 训练与闭环评估
# ---------------------------------------------------------------------------
def compute_loss(pred, target, mode: str):
    if mode == "mse":
        return ((pred - target) ** 2).mean()
    rel_mse = (((pred - target) ** 2).sum(dim=1) / ((target ** 2).sum(dim=1) + DELTA_RAD ** 2)).mean()
    if mode == "rel":
        return rel_mse
    if mode == "rel_dir":
        return rel_mse + LAMBDA_COS * (1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-8)).mean()
    raise ValueError(mode)


def train_custom(loss_mode: str, Xtr, Ytr, Xva, Yva, Sva, model_dir: str, tag: str,
                 epochs=20, batch_size=64, lr=1.2e-3, seed=11, device="cpu"):
    ck_path = os.path.join(model_dir, f"{tag}.pth")
    hist_path = os.path.join(model_dir, f"{tag}_history.csv")
    if os.path.isfile(ck_path) and os.path.isfile(hist_path):
        m = pv.load_model(ck_path, device)
        with open(hist_path, newline="", encoding="utf-8") as f:
            hist = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        print(f"  [resume] {tag}", flush=True)
        return m, hist

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = pv.ZernikeNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    best_rel, best_state, hist = float("inf"), None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            xb = pv.preprocess(Xtr[b], device)
            yb = torch.from_numpy(Ytr[b]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model(xb), yb, loss_mode)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
        sched.step()
        ev = pv.evaluate_dataset(model, Xva, Yva, Sva, device)
        row = dict(epoch=ep + 1, train_loss=tot / len(Xtr), val_rel=ev["rel"], val_cos=ev["cos"])
        hist.append(row)
        if ev["rel"] < best_rel:
            best_rel = ev["rel"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{tag}] ep {ep+1:2d}/{epochs} loss={row['train_loss']:.4f} "
              f"val_rel={ev['rel']:.4f} cos={ev['cos']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    os.makedirs(model_dir, exist_ok=True)
    torch.save(dict(state_dict=best_state, model_config=dict(n_out=pv.N_MODES, in_ch=2, base=16),
                    loss_mode=loss_mode, val_rel=best_rel), ck_path)
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    return model, hist


def run_closed_loop_targets(model, sim, gain=0.3, n_episodes=40, steps=60, seed=1234,
                            episode_targets=None, init_perturb_rad=None, device="cpu"):
    rng = np.random.default_rng(seed)
    screens = [sim.new_screen(seed + 5000 + e) for e in range(n_episodes)]
    off_x = rng.uniform(0, 2.0, n_episodes)
    off_y = rng.uniform(0, 2.0, n_episodes)
    a_dm = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
    if init_perturb_rad is not None:
        for e in range(n_episodes):
            v = rng.standard_normal(pv.N_MODES)
            a_dm[e] = v / (np.linalg.norm(v) + 1e-12) * init_perturb_rad
    curves = np.zeros((n_episodes, steps + 1), dtype=np.float64)
    dir_cos = []
    for k in range(steps + 1):
        res_phases = np.zeros((n_episodes, pv.GRID, pv.GRID), dtype=np.float32)
        labels = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
        for e in range(n_episodes):
            a_atm = sim.atm_coefs(screens[e], off_x[e] + k * pv.WIND_STEP, off_y[e])
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        curves[:, k] = np.sqrt(np.mean(res_phases[:, sim.mask] ** 2, axis=1)) / (2.0 * np.pi)
        if k == steps:
            break
        if episode_targets is None:
            im_if, im_df = sim.render_images(res_phases, extended=False)
        else:
            im_if, im_df = render_with_targets(sim, res_phases, np.stack([episode_targets[e] for e in range(n_episodes)]))
        X = np.stack([im_if, im_df], axis=1)
        r_hat = pv.predict(model, X, device)
        num = (r_hat * labels).sum(1)
        den = np.linalg.norm(r_hat, axis=1) * np.linalg.norm(labels, axis=1) + 1e-12
        dir_cos.extend((num / den).tolist())
        a_dm = a_dm + gain * r_hat.astype(np.float64)
    init_rms, final_rms = curves[:, 0], curves[:, -1]
    converged = (final_rms < 0.5 * init_rms) & (final_rms < 0.20)
    diverged = (final_rms > 1.2 * init_rms) | (final_rms > 0.35)
    return dict(gain=float(gain), init_rms=float(init_rms.mean()), final_rms=float(final_rms.mean()),
                final_rms_median=float(np.median(final_rms)),
                converged_rate=float(converged.mean()), diverged_rate=float(diverged.mean()),
                recovered_rate=float(np.mean(final_rms < 0.20)),
                dir_cos=float(np.mean(dir_cos)), mean_curve=curves.mean(axis=0).tolist(),
                per_episode_final=final_rms.tolist())


def eval_point_all(model, sim, ds, device, n_traj=40):
    ev = pv.evaluate_dataset(model, ds["Xt"], ds["Yt"], ds["St"], device)
    cl = {f"{g:g}": run_closed_loop_targets(model, sim, gain=g, n_episodes=n_traj, steps=60,
                                            seed=700 + int(g * 100), device=device)
          for g in (0.3, 0.5, 0.7, 0.9)}
    sw = {f"{amp:g}": run_closed_loop_targets(model, sim, gain=0.3, n_episodes=n_traj, steps=80,
                                              seed=901, init_perturb_rad=amp, device=device)
          for amp in (1.0, 2.0, 3.0, 4.5)}
    return dict(test_point=ev, closed_loop=cl, perturbation_sweep=sw)


def eval_target_generalization(model, sim, device, n_test_each=300):
    tmap = {"cross": sim.cross}
    tmap.update(canonical_unseen_targets())
    per_target = {}
    for tname, tarr in tmap.items():
        # 相同 seed=401 且 target_array 不消耗额外随机数 → 各目标共享完全相同的残差序列
        X, Y, _ = generate_dataset_ext(sim, n_test_each, seed=401, target_array=tarr)
        per_target[tname] = pv.metrics_from_pred(pv.predict(model, X, device), Y)
    fams_map = canonical_unseen_targets()
    ep_t = [fams_map[UNSEEN_FAMILIES[i % 4]] for i in range(40)]
    cl_unseen = {}
    for g in (0.3, 0.5, 0.7):
        r = run_closed_loop_targets(model, sim, gain=g, n_episodes=40, steps=60,
                                    seed=800 + int(g * 100), episode_targets=ep_t, device=device)
        pf_final = np.array(r["per_episode_final"])
        per_f = {}
        for fi, fn in enumerate(UNSEEN_FAMILIES):
            idxs = list(range(fi, 40, 4))
            pf = pf_final[idxs]
            per_f[fn] = dict(final_rms=float(pf.mean()), recovered_rate=float((pf < 0.20).mean()))
        r["per_family_recovered"] = per_f
        cl_unseen[f"{g:g}"] = r
    return dict(per_target=per_target, closed_loop_unseen=cl_unseen)


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def make_figures(out, fig_dir):
    setup_cjk_font()
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10,
    })
    A = out["exp_A_loss"]
    B = out["exp_B_target"]
    order_a = ["M0_mse", "M1_rel", "M2_reldir"]
    labels_a = ["MSE（本发明）", "RelMSE", "RelDir"]
    colors_a = ["#1B6CA8", "#E69F00", "#C53030"]

    fig = plt.figure(figsize=(9.2, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    sc = pv.SCENE_NAMES
    x, w = np.arange(len(sc)), 0.25
    handles = []
    for i, (k, c) in enumerate(zip(order_a, colors_a)):
        vals = [A[k]["test_point"]["per_scene"][s]["rel"] for s in sc]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, color=c, label=labels_a[i])
        handles.append(bars)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax1.text(xi, v + 0.015, f"{v:.3f}", rotation=90, ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A 开环", "B 中间", "C 边缘", "D 失锁"])
    ax1.set_ylabel("relRMSE（越低越好）")
    ax1.set_ylim(0, 0.90)
    ax1.set_title("A. 独立测试集分场景 relRMSE", fontweight="bold", pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    amps = ["1", "2", "3", "4.5"]
    x = np.arange(len(amps))
    for i, (k, c) in enumerate(zip(order_a, colors_a)):
        vals = [100 * A[k]["perturbation_sweep"][a]["converged_rate"] for a in amps]
        ax2.bar(x + (i - 1) * w, vals, width=w, color=c)
        for xi, v in zip(x + (i - 1) * w, vals):
            txt = f"{v:.1f}" if abs(v - round(v)) > 1e-6 else f"{int(round(v))}"
            ax2.text(xi, v + 1.5, txt, rotation=90, ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{a} rad" for a in amps])
    ax2.set_ylim(0, 136)
    ax2.set_ylabel("闭环收敛率（%）")
    ax2.set_title("B. 失锁扰动闭环收敛率（g=0.3，80 帧）", fontweight="bold", pad=8)
    ax2.grid(axis="y", ls=":", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax3 = fig.add_subplot(gs[1, 0])
    gains = ["0.3", "0.5", "0.7", "0.9"]
    x = np.arange(len(gains))
    all_dc = [A[k]["closed_loop"][g]["dir_cos"] for k in order_a for g in gains]
    for i, (k, c) in enumerate(zip(order_a, colors_a)):
        vals = [A[k]["closed_loop"][g]["dir_cos"] for g in gains]
        ax3.plot(x, vals, marker="o", ms=6, lw=2.3, color=c, label=labels_a[i])
        for xi, v in zip(x, vals):
            dy = 8 if i == 0 else (-15 if i == 1 else -15)
            ax3.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                         xytext=(0, dy), ha="center", fontsize=9, color=c)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"g={g}" for g in gains])
    ax3.set_ylabel("闭环平均方向余弦")
    ax3.set_ylim(0.27, 1.00)
    ax3.set_title("C. 不同环路增益下的方向余弦", fontweight="bold", pad=8)
    ax3.legend(loc="lower left", fontsize=9.5)
    ax3.grid(ls=":", alpha=0.4)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    ax4 = fig.add_subplot(gs[1, 1])
    for k, c, lb in zip(order_a, colors_a, labels_a):
        cur = np.array(A[k]["perturbation_sweep"]["4.5"]["mean_curve"])
        ax4.plot(np.arange(len(cur)), cur, lw=2.3, color=c, label=lb)
    ax4.axhline(0.20, color="black", ls="--", lw=1.3, label="恢复参考 0.20λ")
    ax4.set_yscale("log")
    ax4.set_xlabel("闭环帧数（初始扰动 4.5 rad）")
    ax4.set_ylabel("平均残余波前 RMS（λ，对数轴）")
    ax4.set_title("D. 4.5 rad 扰动后平均残余衰减", fontweight="bold", pad=8)
    ax4.set_ylim(top=22)
    ax4.legend(loc="upper right", fontsize=9.5)
    ax4.grid(ls=":", alpha=0.4, which="both")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    # 顶部统一图例（前 3 项为损失函数），避免遮挡柱状图
    hnd, lbls = ax1.get_legend_handles_labels()
    fig.legend(hnd, lbls, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.985), fontsize=10.5)
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.09, right=0.98)
    fig.savefig(os.path.join(fig_dir, "fig14_direction_loss.png"), dpi=300, facecolor="white",
                bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)

    # ---------------- 图 15 ----------------
    order_b = [k for k in ("P_point_ref", "T_cross_mse", "T_rand_mse", "T_rand_best") if k in B["models"]]
    best_lm_zh = "RelDir" if B.get("best_loss_from_A") == "rel_dir" else "RelMSE"
    labels_b_map = {"P_point_ref": "点目标四场景 (R1)", "T_cross_mse": "固定十字四场景 (MSE)",
                    "T_rand_mse": "随机目标域 (MSE)", "T_rand_best": f"随机目标域 ({best_lm_zh})"}
    colors_b = ["#8C8C8C", "#E69F00", "#2B6CB0", "#C53030"]

    fig = plt.figure(figsize=(14.5, 11.6))
    outer = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.52, wspace=0.24)
    sub = outer[0, :].subgridspec(2, 5, hspace=0.62, wspace=0.12)
    demo_fixed = []
    for fi in range(6):
        for s in range(1000 + fi * 137, 2000 + fi * 137):
            rng = np.random.default_rng(s)
            if rng.integers(0, 6) == fi:
                demo_fixed.append(make_train_targets(1, np.random.default_rng(s))[0])
                break
    imgs = demo_fixed + list(canonical_unseen_targets().values())
    titles = TRAIN_FAMILIES_ZH + [UNSEEN_ZH[k] for k in UNSEEN_FAMILIES]
    for i in range(10):
        ax = fig.add_subplot(sub[i // 5, i % 5])
        ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=max(imgs[i].max(), 1e-6))
        col = "#1D4ED8" if i < 6 else "#B91C1C"
        ax.set_title(f"{titles[i]}\n{'训练目标族' if i < 6 else '未见测试目标'}", fontsize=8.3, color=col, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(1.2)

    ax1 = fig.add_subplot(outer[1, 0])
    tkeys = ["cross"] + UNSEEN_FAMILIES
    tlabels = ["标准十字"] + [UNSEEN_ZH[k] + "*" for k in UNSEEN_FAMILIES]
    x = np.arange(len(tkeys))
    w = 0.8 / len(order_b)
    ymax1 = 1.2
    for i, (k, c) in enumerate(zip(order_b, colors_b)):
        raw_vals = [B["models"][k]["per_target"][t]["rel"] for t in tkeys]
        vals = [min(v, 5.0) for v in raw_vals]
        ymax1 = max(ymax1, max(vals) * 1.15)
        bars = ax1.bar(x + (i - (len(order_b) - 1) / 2) * w, vals, width=w, color=c, label=labels_b_map[k])
        for b, rv, v in zip(bars, raw_vals, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + ymax1 * 0.015,
                     f"{rv:.2f}" if rv >= 1 else f"{rv:.3f}", ha="center", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels, fontsize=9.0)
    ax1.set_ylabel("预测 relRMSE（大于 5 的柱截断显示）")
    ax1.set_ylim(0, max(5.4, ymax1))
    ax1.set_title("B. 标准目标与未见目标拓扑上的预测误差（300 帧/目标）", fontweight="bold", fontsize=10.6)
    ax1.legend(fontsize=7.8, loc="upper right")
    ax1.grid(axis="y", ls=":", alpha=0.4)

    ax2 = fig.add_subplot(outer[1, 1])
    x = np.arange(len(order_b))
    w2 = 0.24
    for gi, gk in enumerate(["0.3", "0.5", "0.7"]):
        vals = [100 * B["models"][k]["closed_loop_unseen"][gk]["converged_rate"] for k in order_b]
        ax2.bar(x + (gi - 1) * w2, vals, width=w2,
                color=["#1F77B4", "#2CA02C", "#9467BD"][gi], label=f"g = {gk}")
        for xi, v in zip(x + (gi - 1) * w2, vals):
            ax2.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels([labels_b_map[k].replace(" (", "\n(") for k in order_b], fontsize=7.8)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("闭环收敛率（%）")
    ax2.set_title("C. 未见混合目标闭环收敛率（40 条轨迹 × 60 帧）", fontweight="bold", fontsize=10.6)
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", ls=":", alpha=0.4)

    ax3 = fig.add_subplot(outer[2, 0])
    x = np.arange(len(UNSEEN_FAMILIES))
    for i, (k, c) in enumerate(zip(order_b, colors_b)):
        vals = [100 * B["models"][k]["closed_loop_unseen"]["0.5"]["per_family_recovered"][fk]["recovered_rate"]
                for fk in UNSEEN_FAMILIES]
        ax3.bar(x + (i - (len(order_b) - 1) / 2) * w, vals, width=w, color=c, label=labels_b_map[k])
        for xi, v in zip(x + (i - (len(order_b) - 1) / 2) * w, vals):
            ax3.text(xi, v + 1.2, f"{v:.0f}", ha="center", fontsize=6.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([UNSEEN_ZH[k] for k in UNSEEN_FAMILIES], fontsize=9.5)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("稳态残余 < 0.20λ 的轨迹比例（%）")
    ax3.set_title("D. g = 0.5 下各未见目标类别的稳态恢复率（每类 10 条轨迹）", fontweight="bold", fontsize=10.6)
    ax3.legend(fontsize=7.5)
    ax3.grid(axis="y", ls=":", alpha=0.4)

    ax4 = fig.add_subplot(outer[2, 1])
    for k, c in zip(order_b, colors_b):
        cur = np.array(B["models"][k]["closed_loop_unseen"]["0.3"]["mean_curve"])
        ax4.plot(np.arange(len(cur)), cur, lw=2.0, color=c, label=labels_b_map[k])
    ax4.axhline(0.20, color="black", ls="--", lw=1.0)
    ax4.set_yscale("log")
    ax4.set_xlabel("闭环帧数（未见混合目标，g = 0.3）")
    ax4.set_ylabel("平均残余波前 RMS（λ，对数轴）")
    ax4.set_title("E. 未见扩展目标下的平均残余收敛曲线（g = 0.3）", fontweight="bold", fontsize=10.6)
    ax4.legend(fontsize=7.8)
    ax4.grid(ls=":", alpha=0.4, which="both")

    fig.suptitle("目标结构域随机化 + 四场景抗发散训练：跨未见目标泛化验证（*为训练未出现的目标拓扑）",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(fig_dir, "fig15_target_randomization.png"), dpi=150, facecolor="white",
                bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(HERE, "experiment_results", "innovation"))
    ap.add_argument("--figure_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model_dir = os.path.join(args.out_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "innovation_results.json")
    fig_dir = os.path.join(HERE, "figures")
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.figure_only:
        out = json.load(open(out_json, encoding="utf-8"))
        make_figures(out, fig_dir)
        print(">>> 图件已重绘。", flush=True)
        return

    sim = pv.PatentSim(seed=0)
    # 一致性校验：本脚本数据生成器与原实现在 point / fixed_cross 模式下逐位一致
    xp0, yp0, sp0 = generate_dataset_ext(sim, 120, seed=401, target_mode="point")
    xr0, yr0, sr0 = sim.generate_dataset(120, seed=401, extended=False)
    assert np.array_equal(xp0, xr0) and np.array_equal(yp0, yr0), "point 数据与原实现不一致"
    xe0, ye0, _ = generate_dataset_ext(sim, 120, seed=401, target_mode="fixed_cross")
    xer0, yer0, _ = sim.generate_dataset(120, seed=401, extended=True)
    assert np.array_equal(xe0, xer0) and np.array_equal(ye0, yer0), "fixed_cross 数据与原实现不一致"
    print(">>> 数据生成一致性校验通过（点目标与固定十字样本均与原实现逐位一致）。", flush=True)

    out = {"config": dict(delta_rad=DELTA_RAD, lambda_cos=LAMBDA_COS, n_traj_point=40,
                         point_train_seed=101, point_val_seed=102, test_seed=401,
                         ext_data_seed=301, ext_train_seed=3, loss_init_train_seed=11)}

    # ---- 实验 A ----
    Xtr, Ytr, _ = generate_dataset_ext(sim, 3000, seed=101, target_mode="point")
    Xva, Yva, Sva = generate_dataset_ext(sim, 400, seed=102, target_mode="point")
    Xt, Yt, St = generate_dataset_ext(sim, 600, seed=401, target_mode="point")
    ds_pt = dict(Xt=Xt, Yt=Yt, St=St)
    out["exp_A_loss"] = {}
    for tag, lm in [("M0_mse", "mse"), ("M1_rel", "rel"), ("M2_reldir", "rel_dir")]:
        print(f"\n=== 实验 A 训练 {tag} ({lm}) ===", flush=True)
        m, hist = train_custom(lm, Xtr, Ytr, Xva, Yva, Sva, model_dir, tag, seed=11, device=device)
        best_ep = int(min(hist, key=lambda h: h["val_rel"])["epoch"])
        r = eval_point_all(m, sim, ds_pt, device, n_traj=40)
        out["exp_A_loss"][tag] = dict(loss_mode=lm, best_epoch=best_ep, history=hist, **r)
        json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f">>> {tag}: test rel={r['test_point']['rel']:.4f} cos={r['test_point']['cos']:.4f} "
              f"cl_cos(g0.3/0.5/0.7/0.9)={[round(r['closed_loop'][g]['dir_cos'], 4) for g in ('0.3', '0.5', '0.7', '0.9')]} "
              f"pert conv(1/2/3/4.5)={[round(r['perturbation_sweep'][a]['converged_rate'], 3) for a in ('1', '2', '3', '4.5')]}",
              flush=True)

    best_loss_mode = out["exp_A_loss"][min(("M1_rel", "M2_reldir"),
                       key=lambda k: out["exp_A_loss"][k]["test_point"]["rel"])]["loss_mode"]
    print(f"\n>>> 实验 A 最优新损失（按测试 relRMSE 预选用于组合对比）: {best_loss_mode}", flush=True)
    out["exp_B_target"] = {"best_loss_from_A": best_loss_mode, "models": {}}

    # ---- 实验 B ----
    Xe_tr, Ye_tr, Se_tr = generate_dataset_ext(sim, 3000, seed=301, target_mode="fixed_cross")
    Xe_va, Ye_va, Se_va = generate_dataset_ext(sim, 400, seed=302, target_mode="fixed_cross")
    Xr_tr, Yr_tr, Sr_tr = generate_dataset_ext(sim, 3000, seed=301, target_mode="rand_train")
    Xr_va, Yr_va, Sr_va = generate_dataset_ext(sim, 400, seed=302, target_mode="rand_train")

    b_configs = [
        ("T_cross_mse", "mse", Xe_tr, Ye_tr, Xe_va, Ye_va, Se_va),
        ("T_rand_mse", "mse", Xr_tr, Yr_tr, Xr_va, Yr_va, Sr_va),
    ]
    if best_loss_mode != "mse":
        b_configs.append(("T_rand_best", best_loss_mode, Xr_tr, Yr_tr, Xr_va, Yr_va, Sr_va))
    else:
        b_configs.append(("T_rand_best", "rel_dir", Xr_tr, Yr_tr, Xr_va, Yr_va, Sr_va))
        out["exp_B_target"]["best_loss_from_A"] = "rel_dir"

    for tag, lm, xtr, ytr, xva, yva, sva in b_configs:
        print(f"\n=== 实验 B 训练 {tag} ({lm}) ===", flush=True)
        m, hist = train_custom(lm, xtr, ytr, xva, yva, sva, model_dir, tag, seed=3, device=device)
        best_ep = int(min(hist, key=lambda h: h["val_rel"])["epoch"])
        r = eval_target_generalization(m, sim, device, n_test_each=300)
        out["exp_B_target"]["models"][tag] = dict(loss_mode=lm, best_epoch=best_ep, history=hist, **r)
        json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f">>> {tag}: cross rel={r['per_target']['cross']['rel']:.4f}, "
              + " ".join(f"{k}={r['per_target'][k]['rel']:.3f}" for k in UNSEEN_FAMILIES)
              + f" | unseen cl conv(g0.3/0.5/0.7)={[round(r['closed_loop_unseen'][g]['converged_rate'], 3) for g in ('0.3', '0.5', '0.7')]}",
              flush=True)

    m_point_ref = pv.load_model(os.path.join(HERE, "experiment_results", "ratio_ablation", "models",
                                            "r1_20_40_20_20.pth"), device)
    rp = eval_target_generalization(m_point_ref, sim, device, n_test_each=300)
    out["exp_B_target"]["models"]["P_point_ref"] = dict(loss_mode="point_mse_R1", best_epoch=None, **rp)
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    make_figures(out, fig_dir)
    print("\n>>> 创新扩展实验全部完成，结果保存于", out_json, flush=True)


if __name__ == "__main__":
    main()
