# -*- coding: utf-8 -*-
"""专利交底书实验验证脚本（自包含，可复现文中表 1/表 2 与实验数据）。

验证内容与交底书 S1–S7 一一对应：
  S1  64×64 瞳面/焦面网格、Noll j=2~16 共 15 阶泽尼克基、Taylor 冻结流大气相位屏；
  S2  11×11 连续面形 DM 高斯影响函数矩阵 H、Tikhonov 正则化伪逆 H^+、
      反射式相位放大 4π/λ，得到映射矩阵 M = H^+ · λZ/(4π)，并验证映射精度；
  S3  相位多样性双路成像（在焦 + Noll j=4 离焦 2 rad）与十字扩展目标卷积成像；
  S4  四场景抗发散数据集（开环态 20% / 闭环中间态 40% / 误差边缘态 20% / 完全失锁态 20%）；
  S5  轻量化 ZernikeNet（clip→最大值归一化→双通道堆叠→log1p→卷积网络→15 维系数）；
  S6  积分控制闭环（a_dm(k+1)=a_dm(k)+g·â_res(k)，默认 g=0.3），250 Hz 帧周期对应冻结流平移；
  S7  收敛曲线、收敛/发散率、失锁恢复率、扩展目标对比等量化评估。

用法：
    python patent/patent_validation.py --stage all \
        --out_dir patent/experiment_results --device cpu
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
import torch.nn as nn
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.viz import setup_cjk_font  # noqa: E402

# ---------------------------------------------------------------------------
# 物理与仿真参数（对应交底书表 1）
# ---------------------------------------------------------------------------
GRID = 64                 # 焦面/瞳面采样分辨率
R_PUPIL = 0.75            # 归一化坐标 [-1,1] 内的瞳孔半径（直径 1.5，占 48 像素）
N_MODES = 15              # Noll j=2~16 共 15 阶（不含活塞）
DEFOCUS_RAD = 2.0         # 离焦相位幅值（rad），Noll j=4
LAMBDA = 520e-9           # 工作波长（m）
DM_N = 11                 # 变形镜致动器阵列 11×11
DM_SIGMA_FACTOR = 0.65    # 高斯影响函数宽度 / 致动器间距
DM_PUPIL_MARGIN = 1.15    # 致动器阵列相对瞳孔半径的外扩系数
TIKHONOV_ALPHA = 1e-3     # Tikhonov 正则化系数 α
SCREEN_N = 256            # 大气相位屏网格
SCREEN_EXTENT = 4.0       # 相位屏覆盖范围（归一化坐标）
WIND_STEP = 0.03          # 每帧冻结流平移量（归一化长度，约 0.02D）
TARGET_RMS_WAVES = 0.32   # 开环大气波前 RMS（去 piston，λ）
LOOP_GAIN = 0.3           # 默认闭环积分增益
FRAME_HZ = 250            # 闭环帧率

# Noll 索引 j=2..16 的 (n, m) 序列（偶数 j 取 m>0，奇数 j 取 m<0）
NOLL_J2_16 = [
    (1, 1), (1, -1), (2, 0), (2, -2), (2, 2),
    (3, -1), (3, 1), (3, -3), (3, 3),
    (4, 0), (4, 2), (4, -2), (4, 4), (4, -4),
    (5, 1),
]
SCENE_NAMES = ["open", "closed_mid", "error_edge", "lost_lock"]
SCENE_LABELS_ZH = {
    "open": "开环态 A",
    "closed_mid": "闭环中间态 B",
    "error_edge": "误差边缘态 C",
    "lost_lock": "完全失锁态 D",
}
SCENE_WEIGHTS = {"open": 0.2, "closed_mid": 0.4, "error_edge": 0.2, "lost_lock": 0.2}


# ---------------------------------------------------------------------------
# 泽尼克基（Noll 排序，单位圆正交归一化）
# ---------------------------------------------------------------------------
def _radial(n, m_abs, rho):
    R = np.zeros_like(rho, dtype=np.float64)
    for s in range((n - m_abs) // 2 + 1):
        c = ((-1) ** s * math.factorial(n - s)) / (
            math.factorial(s) * math.factorial((n + m_abs) // 2 - s)
            * math.factorial((n - m_abs) // 2 - s))
        R += c * rho ** (n - 2 * s)
    return R


def build_basis():
    x = np.linspace(-1.0, 1.0, GRID, dtype=np.float32)
    X, Y = np.meshgrid(x, x)
    mask = (X ** 2 + Y ** 2) <= R_PUPIL ** 2 + 1e-6
    rho = np.sqrt(X ** 2 + Y ** 2) / R_PUPIL
    theta = np.arctan2(Y, X)
    modes = []
    for (n, m) in NOLL_J2_16:
        R = _radial(n, abs(m), rho)
        if m > 0:
            Z = R * np.cos(m * theta) * math.sqrt(2 * (n + 1))
        elif m < 0:
            Z = R * np.sin(-m * theta) * math.sqrt(2 * (n + 1))
        else:
            Z = R * math.sqrt(n + 1)
        modes.append((Z * mask).astype(np.float32))
    Z = np.stack(modes)  # [15, G, G]
    Zm = Z.reshape(N_MODES, -1)[:, mask.ravel()].astype(np.float64)  # [15, n_px]
    Z_pinv = np.linalg.pinv(Zm.T)  # [15, n_px]
    return X, Y, mask, Z, Zm, Z_pinv


# ---------------------------------------------------------------------------
# 真实连续面形 DM：高斯影响函数 + Tikhonov 映射（S2）
# ---------------------------------------------------------------------------
def build_dm(X, Y, mask, Z):
    ax = np.linspace(-R_PUPIL * DM_PUPIL_MARGIN, R_PUPIL * DM_PUPIL_MARGIN, DM_N)
    AX, AY = np.meshgrid(ax, ax)
    act = np.stack([AX.ravel(), AY.ravel()], axis=1)  # [121, 2]
    pitch = ax[1] - ax[0]
    sigma = DM_SIGMA_FACTOR * pitch
    dx = X[..., None] - act[:, 0]
    dy = Y[..., None] - act[:, 1]
    H_full = np.exp(-(dx ** 2 + dy ** 2) / (2.0 * sigma ** 2)).astype(np.float64)
    H_full = H_full.reshape(-1, act.shape[0])  # [G*G, 121]
    H_pup = H_full[mask.ravel()]
    Z_pup = Z.reshape(N_MODES, -1)[:, mask.ravel()].T.astype(np.float64)  # [n_px, 15]
    # Tikhonov 正则化伪逆 H^+ = (H^T H + α I)^{-1} H^T
    A = H_pup.T @ H_pup + TIKHONOV_ALPHA * np.eye(act.shape[0])
    H_pinv = np.linalg.solve(A, H_pup.T)  # [121, n_px]
    # 反射式 DM：h = λ φ / (4π)，u = H^+ h = H^+ · λZ/(4π) · a
    M = H_pinv @ ((LAMBDA / (4.0 * np.pi)) * Z_pup)  # [121, 15] m/rad
    P_full = (4.0 * np.pi / LAMBDA) * (H_full @ M)    # [G*G, 15] rad/rad
    P_grid = P_full.reshape(GRID, GRID, N_MODES).astype(np.float32)
    return dict(act=act, H_full=H_full, H_pup=H_pup, H_pinv=H_pinv, M=M,
                P_grid=P_grid, sigma=sigma, pitch=pitch)


def mapping_accuracy(dm, Z, mask, n_trials=300, seed=0):
    """随机 15 阶组合下，DM 实际相位与目标 Zernike 相位的相对 RMS 误差。"""
    rng = np.random.default_rng(seed)
    Z_pup = Z.reshape(N_MODES, -1)[:, mask.ravel()].T  # [n_px, 15]
    P_pup = dm["P_grid"].reshape(-1, N_MODES)[mask.ravel()]
    errs, per_mode = [], []
    for _ in range(n_trials):
        a = rng.standard_normal(N_MODES)
        a /= np.linalg.norm(a)  # 单位 RMS（rad）
        tgt = Z_pup @ a
        act = P_pup @ a
        errs.append(float(np.linalg.norm(act - tgt) / np.linalg.norm(tgt)))
    for k in range(N_MODES):
        a = np.zeros(N_MODES); a[k] = 1.0
        tgt = Z_pup @ a; act = P_pup @ a
        per_mode.append(float(np.linalg.norm(act - tgt) / np.linalg.norm(tgt)))
    # 单阶模式施加的致动器行程（归一化高度，单位 λ）
    strokes = []
    for k in range(N_MODES):
        a = np.zeros(N_MODES); a[k] = 1.0
        u = dm["M"] @ a  # meters
        strokes.append(float(np.max(np.abs(u)) / LAMBDA))
    return dict(mean_rel=float(np.mean(errs)), max_rel=float(np.max(errs)),
                per_mode_rel=per_mode, stroke_per_rad_lambda=strokes,
                actuator_pitch_mm=float(dm["pitch"] * 100.0),
                gaussian_sigma_mm=float(dm["sigma"] * 100.0))


# ---------------------------------------------------------------------------
# 大气相位屏（Kolmogorov 功率谱 + 泰勒冻结流平移）
# ---------------------------------------------------------------------------
def kolmogorov_screen(n=SCREEN_N, extent=SCREEN_EXTENT, seed=0):
    rng = np.random.default_rng(seed)
    fx = np.fft.fftfreq(n, d=extent / n)
    FY, FX = np.meshgrid(fx, fx)
    f = np.sqrt(FX ** 2 + FY ** 2)
    f[0, 0] = 1.0
    psd = f ** (-11.0 / 3.0)
    psd[0, 0] = 0.0
    noise = rng.standard_normal((n, n))
    F = np.fft.fft2(noise) * np.sqrt(psd)
    F[0, 0] = 0.0
    scr = np.fft.ifft2(F).real
    scr -= scr.mean()
    return scr


def sample_screen(screen, X, Y, shift_x, shift_y, extent=SCREEN_EXTENT):
    """φ(ρ,t)=φ0(ρ-vt)，在归一化瞳面坐标 (X,Y) 上采样。"""
    n = screen.shape[0]
    px = (X - shift_x + extent / 2.0) / extent * n
    py = (Y - shift_y + extent / 2.0) / extent * n
    return map_coordinates(screen, [py, px], order=1, mode="wrap")


def make_cross_target(grid=GRID):
    O = np.zeros((grid, grid), dtype=np.float32)
    c = grid // 2
    L = 16
    O[c - 1:c + 2, c - L:c + L + 1] = 1.0
    O[c - L:c + L + 1, c - 1:c + 2] = 1.0
    O /= O.sum()
    return O


# ---------------------------------------------------------------------------
# 仿真环境
# ---------------------------------------------------------------------------
class PatentSim:
    def __init__(self, seed=0, target_rms_waves=TARGET_RMS_WAVES):
        self.X, self.Y, self.mask, self.Z, self.Zm, self.Z_pinv = build_basis()
        self.Z_pup = self.Zm.T.astype(np.float64)  # [n_px, 15]
        self.dm = build_dm(self.X, self.Y, self.mask, self.Z)
        self.P_grid = self.dm["P_grid"]
        self.defocus_phase = (DEFOCUS_RAD * self.Z[2]).astype(np.float32)
        self.cross = make_cross_target(GRID)
        self.mask_b = self.mask.astype(np.float32)
        # 标定相位屏缩放：使 15 阶投影波前 RMS 达到目标值
        rng = np.random.default_rng(seed + 999)
        rms_list = []
        for i in range(12):
            scr = kolmogorov_screen(seed=int(rng.integers(1, 10 ** 6)))
            phi = sample_screen(scr, self.X, self.Y, 0.0, 0.0)
            a = self.Z_pinv @ phi[self.mask]
            rms_list.append(float(np.linalg.norm(a)))
        target_rad = target_rms_waves * 2.0 * np.pi
        self.screen_scale = target_rad / float(np.mean(rms_list))

    # ---- 基础工具 ----
    def new_screen(self, seed):
        return kolmogorov_screen(seed=seed) * self.screen_scale

    def atm_coefs(self, screen, shift_x, shift_y):
        phi = sample_screen(screen, self.X, self.Y, shift_x, shift_y)
        return self.Z_pinv @ phi[self.mask]

    def res_phase_grid(self, a_atm, a_dm):
        phi = np.tensordot(a_atm.astype(np.float32), self.Z, axes=(0, 0))  # [G,G]
        if a_dm is not None and np.any(a_dm):
            phi = phi - np.tensordot(self.P_grid, a_dm.astype(np.float32), axes=([2], [0]))
        return phi * self.mask_b

    def render_images(self, res_phases, extended=False):
        """res_phases [B,G,G] → (IF, DF) uint8 [B,G,G]（最大值归一化 + 8bit）。"""
        B = res_phases.shape[0]
        field = self.mask_b[None] * np.exp(1j * res_phases.astype(np.float32))
        F = np.fft.fft2(field, axes=(-2, -1))
        psf_if = np.abs(np.fft.fftshift(F, axes=(-2, -1))) ** 2
        Fd = np.fft.fft2(field * np.exp(1j * self.defocus_phase)[None], axes=(-2, -1))
        psf_df = np.abs(np.fft.fftshift(Fd, axes=(-2, -1))) ** 2
        if extended:
            out_if, out_df = [], []
            for b in range(B):
                im1 = fftconvolve(self.cross, psf_if[b], mode="same")
                im2 = fftconvolve(self.cross, psf_df[b], mode="same")
                out_if.append(im1); out_df.append(im2)
            psf_if = np.stack(out_if); psf_df = np.stack(out_df)
        return self._to_uint8(psf_if), self._to_uint8(psf_df)

    @staticmethod
    def _to_uint8(img):
        mx = img.max(axis=(-2, -1), keepdims=True)
        q = np.clip(np.round(img / np.maximum(mx, 1e-12) * 255.0), 0, 255).astype(np.uint8)
        return q

    # ---- 数据集生成（S4） ----
    def generate_dataset(self, n_total, seed, scene_weights=None, extended=False,
                         n_episodes=60):
        """按四场景分层概率逐帧生成 (IF, DF, 残差系数 rad, 场景标签)。"""
        rng = np.random.default_rng(seed)
        if scene_weights is None:
            scene_weights = SCENE_WEIGHTS
        names = [s for s in SCENE_NAMES if scene_weights.get(s, 0) > 0]
        probs = np.array([scene_weights[s] for s in names], dtype=np.float64)
        probs = probs / probs.sum()
        steps = int(math.ceil(n_total / n_episodes))
        # 每条轨迹一套相位屏与初始平移
        screens = [self.new_screen(seed + 100 + e) for e in range(n_episodes)]
        off_x = rng.uniform(0, 2.0, n_episodes)
        off_y = rng.uniform(0, 2.0, n_episodes)
        a_dm = np.zeros((n_episodes, N_MODES), dtype=np.float64)
        # 每条轨迹初始场景按同一概率分布抽样，保证总体场景占比严格符合配比
        scene_idx = rng.choice(len(names), size=n_episodes, p=probs).astype(np.int64)
        Xs, Ys, Ys_rad, scenes = [], [], [], []
        for k in range(steps):
            sx = off_x + k * WIND_STEP
            sy = off_y + 0.0 * k
            res_phases = np.zeros((n_episodes, GRID, GRID), dtype=np.float32)
            labels = np.zeros((n_episodes, N_MODES), dtype=np.float64)
            for e in range(n_episodes):
                a_atm = self.atm_coefs(screens[e], sx[e], sy[e])
                phi = self.res_phase_grid(a_atm, a_dm[e])
                res_phases[e] = phi
                labels[e] = self.Z_pinv @ phi[self.mask]
            im_if, im_df = self.render_images(res_phases, extended=extended)
            for e in range(n_episodes):
                Xs.append(np.stack([im_if[e], im_df[e]]))
                Ys_rad.append(labels[e].astype(np.float32))
                scenes.append(names[int(scene_idx[e])])
            # 按场景概率更新下一步 DM 指令（S4 迭代逻辑）
            for e in range(n_episodes):
                nxt = names[int(rng.choice(len(names), p=probs))]
                scene_idx[e] = names.index(nxt)
                r = labels[e]
                rms = float(np.linalg.norm(r))
                if nxt == "open":
                    a_dm[e] = 0.0
                elif nxt == "closed_mid":
                    g = float(rng.uniform(0.2, 0.8))
                    a_dm[e] = a_dm[e] + g * r
                elif nxt == "error_edge":
                    g = float(rng.uniform(1.0, 1.8))
                    if rng.random() < 0.25:
                        g = -g
                    noise = rng.standard_normal(N_MODES)
                    noise = noise / (np.linalg.norm(noise) + 1e-12) * (0.5 * max(rms, 0.05))
                    a_dm[e] = a_dm[e] + g * r + noise
                else:  # lost_lock：注入大振幅随机畸变指令
                    amp = rng.uniform(2.5, 4.5)  # rad RMS ≈ 0.40~0.72 λ
                    v = rng.standard_normal(N_MODES)
                    v = v / (np.linalg.norm(v) + 1e-12) * amp
                    a_dm[e] = v
        X = np.stack(Xs[:n_total]).astype(np.uint8)
        Y = np.stack(Ys_rad[:n_total]).astype(np.float32)
        scenes = scenes[:n_total]
        return X, Y, np.array(scenes)


# ---------------------------------------------------------------------------
# 网络：ZernikeNet（S5）
# ---------------------------------------------------------------------------
class ZernikeNet(nn.Module):
    def __init__(self, n_out=N_MODES, in_ch=2, base=16):
        super().__init__()
        c = base
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c, c * 2, 3, padding=1), nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c * 2, c * 4, 3, padding=1), nn.BatchNorm2d(c * 4), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c * 4, c * 8, 3, padding=1), nn.BatchNorm2d(c * 8), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * 8 * (GRID // 16) ** 2, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_out),
        )

    def forward(self, x):
        return self.head(self.features(x))


def preprocess(imgs_uint8, device="cpu"):
    """S5 预处理：单帧截负+最大值归一化 → 双通道堆叠 → log1p。"""
    if isinstance(imgs_uint8, np.ndarray):
        x = torch.from_numpy(imgs_uint8.astype(np.float32) / 255.0)
    else:
        x = imgs_uint8.float() / 255.0
    x = torch.clamp(x, min=0.0)
    mx = x.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    x = x / mx
    x = torch.log1p(x)
    return x.to(device)


def predict(model, X_uint8, device="cpu", batch_size=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_uint8), batch_size):
            xb = preprocess(X_uint8[i:i + batch_size], device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def metrics_from_pred(P, T):
    diff = P - T
    rel = np.linalg.norm(diff, axis=1) / (np.linalg.norm(T, axis=1) + 1e-9)
    cos = (P * T).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-9)
    return dict(rel=float(np.mean(rel)), cos=float(np.mean(cos)),
                rel_median=float(np.median(rel)), n=int(len(P)))


def evaluate_dataset(model, X, Y, scenes=None, device="cpu"):
    P = predict(model, X, device)
    res = metrics_from_pred(P, Y)
    if scenes is not None:
        per = {}
        for s in SCENE_NAMES:
            m = scenes == s
            if m.any():
                per[s] = metrics_from_pred(P[m], Y[m])
        res["per_scene"] = per
    return res


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def train_model(model, Xtr, Ytr, Xva, Yva, scenes_va, out_dir, name,
                epochs=20, batch_size=64, lr=1.2e-3, device="cpu", seed=0):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    crit = nn.MSELoss()
    hist, best_rel, best_state = [], float("inf"), None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            xb = preprocess(Xtr[b], device)
            yb = torch.from_numpy(Ytr[b]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
            nb += len(b)
        sched.step()
        ev = evaluate_dataset(model, Xva, Yva, scenes_va, device)
        row = dict(epoch=ep + 1, train_loss=tot / max(nb, 1), val_rel=ev["rel"], val_cos=ev["cos"],
                   val_rel_median=ev["rel_median"])
        for s, d in ev.get("per_scene", {}).items():
            row[f"val_rel_{s}"] = d["rel"]
        hist.append(row)
        if ev["rel"] < best_rel:
            best_rel = ev["rel"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    [{name}] epoch {ep+1:2d}/{epochs}: train_mse={row['train_loss']:.4f} "
              f"val_rel={ev['rel']:.4f} val_cos={ev['cos']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, model_config=dict(n_out=N_MODES, in_ch=2, base=16),
                    val_rel=best_rel), os.path.join(out_dir, f"{name}.pth"))
    with open(os.path.join(out_dir, f"{name}_history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    return model, hist, best_rel


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ZernikeNet(**ck["model_config"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


# ---------------------------------------------------------------------------
# 模型在环闭环 rollout（S6/S7）
# ---------------------------------------------------------------------------
def run_closed_loop(model, sim, gain=LOOP_GAIN, n_episodes=20, steps=60, seed=1234,
                    extended=False, lost_lock=False, init_perturb_rad=None, device="cpu"):
    """模型在环闭环仿真；init_perturb_rad 给定初始 DM 指令扰动 RMS（rad），
    用于测试误差边缘态 / 完全失锁态的恢复能力。"""
    rng = np.random.default_rng(seed)
    screens = [sim.new_screen(seed + 5000 + e) for e in range(n_episodes)]
    off_x = rng.uniform(0, 2.0, n_episodes)
    off_y = rng.uniform(0, 2.0, n_episodes)
    a_dm = np.zeros((n_episodes, N_MODES), dtype=np.float64)
    if init_perturb_rad is not None or lost_lock:
        for e in range(n_episodes):
            v = rng.standard_normal(N_MODES)
            amp = init_perturb_rad if init_perturb_rad is not None else rng.uniform(3.0, 4.5)
            v = v / (np.linalg.norm(v) + 1e-12) * amp
            a_dm[e] = v
    curves = np.zeros((n_episodes, steps + 1), dtype=np.float64)
    dir_cos = []
    for k in range(steps + 1):
        res_phases = np.zeros((n_episodes, GRID, GRID), dtype=np.float32)
        labels = np.zeros((n_episodes, N_MODES), dtype=np.float64)
        for e in range(n_episodes):
            a_atm = sim.atm_coefs(screens[e], off_x[e] + k * WIND_STEP, off_y[e])
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        # 实际相位 RMS（rad → λ），包含 DM 拟合误差
        curves[:, k] = np.sqrt(np.mean(res_phases[:, sim.mask] ** 2, axis=1)) / (2.0 * np.pi)
        if k == steps:
            break
        im_if, im_df = sim.render_images(res_phases, extended=extended)
        X = np.stack([im_if, im_df], axis=1)
        r_hat = predict(model, X, device)
        num = (r_hat * labels).sum(1)
        den = np.linalg.norm(r_hat, axis=1) * np.linalg.norm(labels, axis=1) + 1e-12
        dir_cos.extend((num / den).tolist())
        a_dm = a_dm + gain * r_hat.astype(np.float64)
    init_rms = curves[:, 0]
    final_rms = curves[:, -1]
    converged = (final_rms < 0.5 * init_rms) & (final_rms < 0.20)
    diverged = (final_rms > 1.2 * init_rms) | (final_rms > 0.35)
    return dict(
        gain=float(gain), init_rms=float(init_rms.mean()), final_rms=float(final_rms.mean()),
        final_rms_median=float(np.median(final_rms)),
        converged_rate=float(converged.mean()), diverged_rate=float(diverged.mean()),
        dir_cos=float(np.mean(dir_cos)),
        curve_mean=curves.mean(axis=0).tolist(),
        curve_p10=np.percentile(curves, 10, axis=0).tolist(),
        curve_p90=np.percentile(curves, 90, axis=0).tolist(),
        per_episode_final=final_rms.tolist(),
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "experiment_results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=600)
    ap.add_argument("--stage", default="all",
                    choices=["mapping", "data", "train", "eval", "figures", "all"])
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(fig_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    setup_cjk_font()
    results = {}

    # ---------------- 1. 基与 DM 映射精度（S1/S2） ----------------
    sim = PatentSim(seed=0)
    acc = mapping_accuracy(sim.dm, sim.Z, sim.mask)
    orth = (sim.Zm @ sim.Zm.T) / float(sim.mask.sum())
    print("Zernike 正交性检查 max|mean(Zi*Zj)-I|:", float(np.max(np.abs(orth - np.eye(N_MODES)))))
    print(f"DM 映射精度：15 阶随机组合平均相对 RMS 误差 = {100*acc['mean_rel']:.2f}% "
          f"(最大 {100*acc['max_rel']:.2f}%)；单阶最大 {100*max(acc['per_mode_rel']):.2f}%")
    results["basis"] = dict(
        n_modes=N_MODES, grid=GRID, pupil_radius_px=float(R_PUPIL * GRID / 2.0),
        orthogonality_max_err=float(np.max(np.abs(orth - np.eye(N_MODES)))),
        defocus_rad=DEFOCUS_RAD, wavelength_nm=LAMBDA * 1e9)
    results["dm"] = dict(
        n_actuators=DM_N * DM_N, actuator_pitch_norm=acc["actuator_pitch_mm"],
        gaussian_sigma_norm=acc["gaussian_sigma_mm"], alpha=TIKHONOV_ALPHA,
        mapping_rel_err_mean=acc["mean_rel"], mapping_rel_err_max=acc["max_rel"],
        mapping_rel_err_per_mode=acc["per_mode_rel"],
        stroke_per_rad_lambda=acc["stroke_per_rad_lambda"])
    with open(os.path.join(out_dir, "results_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"basis": results["basis"], "dm": results["dm"]}, f, ensure_ascii=False, indent=2)

    # ---------------- 2. 数据集（S4） ----------------
    cache = os.path.join(out_dir, "datasets.npz")
    if args.stage in ("all", "data") or not os.path.isfile(cache):
        t0 = time.time()
        print(">>> 生成抗发散数据集（四场景 20/40/20/20，点目标）...", flush=True)
        Xa, Ya, Sa = sim.generate_dataset(args.n_train, seed=101, extended=False)
        Xav, Yav, Sav = sim.generate_dataset(args.n_val, seed=102, extended=False)
        print(f"    anti-div point: train {Xa.shape}, val {Xav.shape} ({time.time()-t0:.1f}s)", flush=True)
        print(">>> 生成开环数据集（仅场景 A，点目标）...", flush=True)
        Xo, Yo, So = sim.generate_dataset(args.n_train, seed=201, extended=False,
                                          scene_weights={"open": 1.0})
        Xov, Yov, Sov = sim.generate_dataset(args.n_val, seed=202, extended=False,
                                             scene_weights={"open": 1.0})
        print(f"    open-only point: train {Xo.shape}, val {Xov.shape} ({time.time()-t0:.1f}s)", flush=True)
        print(">>> 生成扩展目标抗发散数据集...", flush=True)
        Xe, Ye, Se = sim.generate_dataset(args.n_train, seed=301, extended=True)
        Xev, Yev, Sev = sim.generate_dataset(args.n_val, seed=302, extended=True)
        print(f"    anti-div extended: train {Xe.shape}, val {Xev.shape} ({time.time()-t0:.1f}s)", flush=True)
        print(">>> 生成独立压力测试集（点目标 + 扩展目标同状态）...", flush=True)
        # 同一批状态同时渲染点目标与扩展目标
        Xt, Yt, St = sim.generate_dataset(args.n_test, seed=401, extended=False)
        Xte, Yte, Ste = sim.generate_dataset(args.n_test, seed=401, extended=True)
        np.savez_compressed(cache, Xa=Xa, Ya=Ya, Sa=Sa, Xav=Xav, Yav=Yav, Sav=Sav,
                            Xo=Xo, Yo=Yo, So=So, Xov=Xov, Yov=Yov, Sov=Sov,
                            Xe=Xe, Ye=Ye, Se=Se, Xev=Xev, Yev=Yev, Sev=Sev,
                            Xt=Xt, Yt=Yt, St=St, Xte=Xte, Yte=Yte, Ste=Ste)
        print(f"    数据集已缓存: {cache} ({time.time()-t0:.1f}s)", flush=True)
    ds = np.load(cache)
    Xa, Ya, Sa = ds["Xa"], ds["Ya"], ds["Sa"]
    Xav, Yav, Sav = ds["Xav"], ds["Yav"], ds["Sav"]
    Xo, Yo, So = ds["Xo"], ds["Yo"], ds["So"]
    Xov, Yov, Sov = ds["Xov"], ds["Yov"], ds["Sov"]
    Xe, Ye, Se = ds["Xe"], ds["Ye"], ds["Se"]
    Xev, Yev, Sev = ds["Xev"], ds["Yev"], ds["Sev"]
    Xt, Yt, St = ds["Xt"], ds["Yt"], ds["St"]
    Xte, Yte, Ste = ds["Xte"], ds["Yte"], ds["Ste"]
    results["dataset"] = dict(
        n_train=int(len(Xa)), n_val=int(len(Xav)), n_test=int(len(Xt)),
        scene_counts={s: int(np.sum(Sa == s)) for s in SCENE_NAMES},
        scene_weights=SCENE_WEIGHTS,
        label_rms_rad={s: float(np.mean(np.linalg.norm(Ya[Sa == s], axis=1))) for s in SCENE_NAMES},
        open_only_rms_rad=float(np.mean(np.linalg.norm(Yo, axis=1))),
    )

    # ---------------- 3. 训练三个模型（S5） ----------------
    model_dir = os.path.join(out_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    ck_anti = os.path.join(model_dir, "zernike_anti_point.pth")
    ck_open = os.path.join(model_dir, "zernike_open_point.pth")
    ck_ext = os.path.join(model_dir, "zernike_anti_extended.pth")
    hist = {}
    if not args.skip_train:
        print(">>> 训练 1/3：抗发散数据集（点目标）...", flush=True)
        m_anti, h, _ = train_model(ZernikeNet(), Xa, Ya, Xav, Yav, Sav, model_dir,
                                   "zernike_anti_point", epochs=args.epochs, device=device, seed=1)
        hist["anti_point"] = h
        print(">>> 训练 2/3：开环数据集（点目标，对照）...", flush=True)
        m_open, h, _ = train_model(ZernikeNet(), Xo, Yo, Xov, Yov, Sov, model_dir,
                                   "zernike_open_point", epochs=args.epochs, device=device, seed=2)
        hist["open_point"] = h
        print(">>> 训练 3/3：抗发散数据集（扩展目标）...", flush=True)
        m_ext, h, _ = train_model(ZernikeNet(), Xe, Ye, Xev, Yev, Sev, model_dir,
                                  "zernike_anti_extended", epochs=args.epochs, device=device, seed=3)
        hist["anti_extended"] = h
    else:
        m_anti = load_model(ck_anti, device)
        m_open = load_model(ck_open, device)
        m_ext = load_model(ck_ext, device)
    # 参数量与单帧推理耗时
    n_params = sum(p.numel() for p in m_anti.parameters())
    x_dummy = torch.zeros(1, 2, GRID, GRID)
    m_anti.eval()
    with torch.no_grad():
        for _ in range(5):
            m_anti(x_dummy)
        t0 = time.time()
        for _ in range(50):
            m_anti(x_dummy)
        infer_ms = (time.time() - t0) / 50 * 1000.0
    print(f"ZernikeNet 参数量 = {n_params/1e4:.1f} 万，CPU 单帧推理 = {infer_ms:.2f} ms")
    results["model"] = dict(params=int(n_params), infer_ms_cpu=float(infer_ms),
                            input_shape=[2, GRID, GRID], output_dim=N_MODES)

    # ---------------- 4. 评估（S7） ----------------
    print(">>> 评估：独立压力测试集预测精度...", flush=True)
    ev = {}
    for name, m, X, Y, S, tag in [
        ("anti_point", m_anti, Xt, Yt, St, "point"),
        ("open_point", m_open, Xt, Yt, St, "point"),
        ("anti_extended_on_point", m_ext, Xt, Yt, St, "point"),
        ("anti_point_on_extended", m_anti, Xte, Yte, Ste, "extended"),
        ("anti_extended", m_ext, Xte, Yte, Ste, "extended"),
        ("open_point_on_extended", m_open, Xte, Yte, Ste, "extended"),
    ]:
        r = evaluate_dataset(m, X, Y, S, device)
        r["target"] = tag
        ev[name] = r
        print(f"    {name:24s}: rel={r['rel']:.4f} cos={r['cos']:.4f} "
              + " ".join(f"{s}={d['rel']:.3f}" for s, d in r.get("per_scene", {}).items()), flush=True)
    results["prediction_eval"] = ev

    print(">>> 评估：模型在环闭环 rollout（250Hz 冻结流大气）...", flush=True)
    rollouts = {}
    for name, m, ext in [("anti_point", m_anti, False), ("open_point", m_open, False),
                         ("anti_extended", m_ext, True)]:
        rollouts[name] = {}
        for g in (0.3, 0.5, 0.7):
            t0 = time.time()
            r = run_closed_loop(m, sim, gain=g, n_episodes=20, steps=60,
                                seed=700 + int(g * 100), extended=ext, device=device)
            rollouts[name][f"{g:g}"] = r
            print(f"    {name:14s} g={g:g}: rms {r['init_rms']:.3f}->{r['final_rms']:.3f}λ "
                  f"conv={r['converged_rate']:.2f} div={r['diverged_rate']:.2f} cos={r['dir_cos']:.3f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
    results["closed_loop"] = rollouts

    print(">>> 评估：初始扰动幅度扫描（误差边缘态 / 失锁态恢复）...", flush=True)
    sweep = {}
    for amp in (1.0, 2.0, 3.0, 4.5):
        sweep[f"{amp:g}"] = {}
        for name, m, ext in [("anti_point", m_anti, False), ("open_point", m_open, False),
                             ("anti_extended", m_ext, True)]:
            r = run_closed_loop(m, sim, gain=0.3, n_episodes=20, steps=80, seed=901,
                                extended=ext, init_perturb_rad=amp, device=device)
            r["recovered_rate"] = float(np.mean(np.array(r["per_episode_final"]) < 0.20))
            sweep[f"{amp:g}"][name] = r
            print(f"    amp={amp:g}rad {name:14s}: rms {r['init_rms']:.3f}->{r['final_rms']:.3f}λ "
                  f"conv={r['converged_rate']:.2f} div={r['diverged_rate']:.2f} "
                  f"recovered={r['recovered_rate']:.2f}", flush=True)
    results["perturbation_sweep"] = sweep

    with open(os.path.join(out_dir, "results_eval.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("结果已保存:", os.path.join(out_dir, "results_eval.json"))


if __name__ == "__main__":
    main()
