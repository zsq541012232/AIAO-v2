# -*- coding: utf-8 -*-
"""大气湍流强度、风速与风向的工况域随机化 × 四场景抗发散训练协同验证（实验 C）。

对照模型：
  C0_fixed_atm_4scene ：固定标称工况（湍流 0.32λ、风速步长 0.03、风向 0°）+ 四场景 20/40/20/20
                        直接复用创新实验 A 中同初始化 seed=11、MSE 训练完成的 M0_mse 权重。
  C1_rand_atm_open    ：随机工况 + 纯开环数据（指令恒为 0）——控制“仅增加大气多样性”的变量。
  C2_rand_atm_4scene  ：随机工况 + 四场景 20/40/20/20 ——检验大气域随机化与四场景处方的协同作用。

随机化工况参数（按轨迹独立抽样）：
  前 15 阶投影波前 RMS T_e ~ U(0.18, 0.46)λ；每帧平移步长 v_e ~ U(0.01, 0.09)（归一化长度）；
  风向角 θ_e ~ U(-π, π)。测试覆盖训练区间内插值点与超出训练上下限的外推点。
C1 与 C2 使用同一固定验证集（随机工况四场景 seed=602，400 帧）按 relRMSE 选优，初始化种子均为 11。

用法：
  python patent/atm_condition_ablation.py
  python patent/atm_condition_ablation.py --figure_only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patent_validation as pv  # noqa: E402
from innovation_ablation import train_custom  # noqa: E402
from metrics.viz import setup_cjk_font  # noqa: E402

T_RANGE = (0.18, 0.46)     # 训练湍流强度范围（λ）
V_RANGE = (0.01, 0.09)     # 训练每帧平移步长范围（归一化坐标）


def generate_atm_dataset(sim, n_total: int, seed: int, rand_atm: bool, four_scene: bool, n_episodes=60):
    """与 PatentSim.generate_dataset 完全一致的随机数主干（保证固定工况下逐位复现），
    大气参数由独立 rng_atm 生成，避免改变场景指令抽样的随机序列。"""
    rng = np.random.default_rng(seed)
    rng_atm = np.random.default_rng(seed + 77777)
    weights = dict(pv.SCENE_WEIGHTS) if four_scene else {"open": 1.0, "closed_mid": 0.0,
                                                         "error_edge": 0.0, "lost_lock": 0.0}
    names = [s for s in pv.SCENE_NAMES if weights.get(s, 0) > 0]
    probs = np.array([weights[s] for s in names], dtype=np.float64)
    probs = probs / probs.sum()
    steps = int(math.ceil(n_total / n_episodes))
    screens = [sim.new_screen(seed + 100 + e) for e in range(n_episodes)]
    off_x = rng.uniform(0, 2.0, n_episodes)
    off_y = rng.uniform(0, 2.0, n_episodes)
    a_dm = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
    scene_idx = rng.choice(len(names), size=n_episodes, p=probs).astype(np.int64)
    if rand_atm:
        t_atm = rng_atm.uniform(T_RANGE[0], T_RANGE[1], n_episodes)
        v_wind = rng_atm.uniform(V_RANGE[0], V_RANGE[1], n_episodes)
        ang_w = rng_atm.uniform(-math.pi, math.pi, n_episodes)
    else:
        t_atm = np.full(n_episodes, pv.TARGET_RMS_WAVES)
        v_wind = np.full(n_episodes, pv.WIND_STEP)
        ang_w = np.zeros(n_episodes)
    scale = t_atm / pv.TARGET_RMS_WAVES
    Xs, Ys, scenes = [], [], []
    for k in range(steps):
        res_phases = np.zeros((n_episodes, pv.GRID, pv.GRID), dtype=np.float32)
        labels = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
        for e in range(n_episodes):
            sx = off_x[e] + k * v_wind[e] * math.cos(ang_w[e])
            sy = off_y[e] + k * v_wind[e] * math.sin(ang_w[e])
            a_atm = sim.atm_coefs(screens[e] * scale[e], sx, sy)
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        im_if, im_df = sim.render_images(res_phases, extended=False)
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


def rollout_atm(model, sim, t_rms: float, v_step: float, ang_deg: float, gain=0.3,
                n_episodes=20, steps=60, seed=3000, init_perturb_rad=None, device="cpu"):
    rng = np.random.default_rng(seed)
    screens = [sim.new_screen(seed + 5000 + e) * (t_rms / pv.TARGET_RMS_WAVES) for e in range(n_episodes)]
    off_x = rng.uniform(0, 2.0, n_episodes)
    off_y = rng.uniform(0, 2.0, n_episodes)
    a_dm = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
    if init_perturb_rad is not None:
        for e in range(n_episodes):
            v = rng.standard_normal(pv.N_MODES)
            a_dm[e] = v / (np.linalg.norm(v) + 1e-12) * init_perturb_rad
    ang = math.radians(ang_deg)
    curves = np.zeros((n_episodes, steps + 1), dtype=np.float64)
    dir_cos = []
    for k in range(steps + 1):
        res_phases = np.zeros((n_episodes, pv.GRID, pv.GRID), dtype=np.float32)
        labels = np.zeros((n_episodes, pv.N_MODES), dtype=np.float64)
        for e in range(n_episodes):
            sx = off_x[e] + k * v_step * math.cos(ang)
            sy = off_y[e] + k * v_step * math.sin(ang)
            a_atm = sim.atm_coefs(screens[e], sx, sy)
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        curves[:, k] = np.sqrt(np.mean(res_phases[:, sim.mask] ** 2, axis=1)) / (2.0 * np.pi)
        if k == steps:
            break
        im_if, im_df = sim.render_images(res_phases, extended=False)
        X = np.stack([im_if, im_df], axis=1)
        r_hat = pv.predict(model, X, device)
        num = (r_hat * labels).sum(1)
        den = np.linalg.norm(r_hat, axis=1) * np.linalg.norm(labels, axis=1) + 1e-12
        dir_cos.extend((num / den).tolist())
        a_dm = a_dm + gain * r_hat.astype(np.float64)
    init_rms, final_rms = curves[:, 0], curves[:, -1]
    converged = (final_rms < 0.5 * init_rms) & (final_rms < 0.20)
    diverged = (final_rms > 1.2 * init_rms) | (final_rms > 0.35)
    return dict(t_rms=float(t_rms), v_step=float(v_step), ang_deg=float(ang_deg), gain=float(gain),
                init_rms=float(init_rms.mean()), final_rms=float(final_rms.mean()),
                converged_rate=float(converged.mean()), diverged_rate=float(diverged.mean()),
                recovered_rate=float(np.mean(final_rms < 0.20)), dir_cos=float(np.mean(dir_cos)),
                mean_curve=curves.mean(axis=0).tolist())


TEST_CONDS = [
    (0.20, 0.03, 0.0, "T1 弱湍流(区间内)"),
    (0.32, 0.03, 0.0, "T2 标称工况"),
    (0.32, 0.12, 35.0, "T3 超风速+斜风向*"),
    (0.45, 0.06, -45.0, "T4 较强湍流(区间内)"),
    (0.60, 0.03, 0.0, "T5 超湍流强度*"),
    (0.60, 0.15, 50.0, "T6 强湍流+超风速*"),
]


def make_figure(res, fig_path):
    setup_cjk_font()
    models = ["C0_fixed_atm_4scene", "C1_rand_atm_open", "C2_rand_atm_4scene"]
    labels = ["固定工况 + 四场景", "随机工况 + 纯开环", "随机工况 + 四场景（本方案扩展）"]
    colors = ["#6E7B8B", "#E69F00", "#1D4ED8"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))
    # A: 训练与测试工况覆盖范围
    ax = axes[0][0]
    ax.add_patch(plt.Rectangle((T_RANGE[0], V_RANGE[0]), T_RANGE[1] - T_RANGE[0], V_RANGE[1] - V_RANGE[0],
                               fc="#DBEAFE", ec="#1D4ED8", lw=1.5, ls="--", label="训练湍流/风速随机抽样范围"))
    for (t, v, ang, lbl) in TEST_CONDS:
        in_box = (T_RANGE[0] <= t <= T_RANGE[1]) and (V_RANGE[0] <= v <= V_RANGE[1])
        ax.scatter([t], [v], s=65, color="#2CA02C" if in_box else "#D62728",
                   marker="o" if in_box else "^", zorder=5)
        off = (0.006, 0.004) if t < 0.55 else (-0.03, 0.006)
        ax.annotate(lbl.replace("*", ""), (t, v), xytext=(t + off[0], v + off[1]), fontsize=8.0,
                    color="#2CA02C" if in_box else "#B91C1C")
    ax.scatter([], [], s=55, color="#2CA02C", marker="o", label="区间内插值测试工况")
    ax.scatter([], [], s=65, color="#D62728", marker="^", label="超训练范围外推测试工况")
    ax.set_xlim(0.12, 0.70)
    ax.set_ylim(0.0, 0.185)
    ax.set_xlabel("大气 15 阶投影波前 RMS（λ）")
    ax.set_ylabel("每帧冻结流平移步长 v（归一化长度）")
    ax.set_title("A. 训练工况随机化包络与外推测试点", fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(ls=":", alpha=0.35)

    # B: 各测试工况闭环收敛率
    ax = axes[0][1]
    x = np.arange(len(TEST_CONDS))
    w = 0.25
    for i, (m, c) in enumerate(zip(models, colors)):
        vals = [100 * res["models"][m]["conditions"][str(idx)]["converged_rate"] for idx in range(len(TEST_CONDS))]
        ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=labels[i])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" + ("*" if (t > T_RANGE[1] or v > V_RANGE[1]) else "") for i, (t, v, _, _) in enumerate(TEST_CONDS)], fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("闭环收敛率（%，g=0.3，20 轨迹）")
    ax.set_title("B. 不同湍流与风场工况下的闭环收敛率", fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left")
    ax.grid(axis="y", ls=":", alpha=0.4)

    # C: 各测试工况最终残余 RMS
    ax = axes[1][0]
    for i, (m, c) in enumerate(zip(models, colors)):
        vals = [res["models"][m]["conditions"][str(idx)]["final_rms"] for idx in range(len(TEST_CONDS))]
        ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=labels[i])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.8)
    ax.axhline(0.20, color="black", ls="--", lw=1.0, label="0.20λ 稳态参考线")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(len(TEST_CONDS))], fontsize=9)
    ax.set_ylim(0, max(1.5, max(res["models"][m]["conditions"][str(idx)]["final_rms"] for m in models for idx in range(len(TEST_CONDS))) * 1.15))
    ax.set_ylabel("60 帧后平均残余波前 RMS（λ）")
    ax.set_title("C. 各工况 60 帧闭环残余 RMS（越低越好）", fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(axis="y", ls=":", alpha=0.4)

    # D: 外推工况下的 3 rad 失锁扰动恢复率
    ax = axes[1][1]
    pkeys = list(res["models"][models[0]]["perturb_tests"].keys())
    x = np.arange(len(pkeys))
    for i, (m, c) in enumerate(zip(models, colors)):
        conv = [100 * res["models"][m]["perturb_tests"][pk]["converged_rate"] for pk in pkeys]
        div = [100 * res["models"][m]["perturb_tests"][pk]["diverged_rate"] for pk in pkeys]
        b = ax.bar(x + (i - 1) * w, conv, width=w, color=c, label=labels[i])
        for xi, v in zip(x + (i - 1) * w, conv):
            ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["标称湍流下高速斜风\n(3 rad 初始失锁)", "强湍流 0.60λ*\n(3 rad 初始失锁)"], fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("闭环收敛率（%，80 帧）")
    ax.set_title("D. 复杂风场与强湍流中的 3 rad 失锁恢复能力", fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", ls=":", alpha=0.4)

    for ax in axes.flat:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("大气湍流强度与风场参数域随机化的跨工况闭环泛化验证（*为超出训练工况范围）",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(fig_path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(HERE, "experiment_results", "innovation"))
    ap.add_argument("--figure_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model_dir = os.path.join(args.out_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "atm_condition_results.json")
    fig_path = os.path.join(HERE, "figures", "fig16_atm_domain_randomization.png")
    pv.torch.set_num_threads(min(4, pv.os.cpu_count() or 4))
    device = "cuda" if pv.torch.cuda.is_available() else "cpu"

    if args.figure_only:
        make_figure(json.load(open(out_json, encoding="utf-8")), fig_path)
        return

    sim = pv.PatentSim(seed=0)
    # 一致性核对：关闭工况随机化 + 四场景时与原 generate_dataset 逐位一致
    xa, ya, sa = generate_atm_dataset(sim, 120, seed=101, rand_atm=False, four_scene=True)
    xb, yb, sb = sim.generate_dataset(120, seed=101, extended=False)
    assert np.array_equal(xa, xb) and np.array_equal(ya, yb), "固定工况数据未与原实现逐位一致"
    print(">>> 实验 C 固定工况数据一致性校验通过。", flush=True)

    res = {"config": dict(t_range=T_RANGE, v_range=V_RANGE, train_seed=601, val_seed=602,
                          init_seed=11, epochs=20, n_train=3000, n_val=400, n_traj_per_cond=20),
           "models": {}}

    Xc, Yc, Sc = generate_atm_dataset(sim, 3000, seed=601, rand_atm=True, four_scene=True)
    Xv, Yv, Sv = generate_atm_dataset(sim, 400, seed=602, rand_atm=True, four_scene=True)
    Xo, Yo, So = generate_atm_dataset(sim, 3000, seed=601, rand_atm=True, four_scene=False)

    # C0 直接加载实验 A 的同初始化 seed=11 MSE 固定工况模型（确保权重存在）
    m0_path = os.path.join(model_dir, "M0_mse.pth")
    assert os.path.isfile(m0_path), "未找到实验 A 的 M0_mse.pth，请先运行 innovation_ablation.py"
    m_c0 = pv.load_model(m0_path, device)
    res["models"]["C0_fixed_atm_4scene"] = {"label": "固定工况 + 四场景", "conditions": {}, "perturb_tests": {}}

    for tag, lm, xtr, ytr, xva, yva, sva in [
        ("C1_rand_atm_open", "mse", Xo, Yo, Xv, Yv, Sv),
        ("C2_rand_atm_4scene", "mse", Xc, Yc, Xv, Yv, Sv),
    ]:
        print(f"\n=== 实验 C 训练 {tag} ===", flush=True)
        m, hist = train_custom(lm, xtr, ytr, xva, yva, sva, model_dir, tag, seed=11, device=device)
        best_ep = int(min(hist, key=lambda h: h["val_rel"])["epoch"])
        res["models"][tag] = {"label": tag, "loss_mode": lm, "best_epoch": best_ep,
                              "history": hist, "conditions": {}, "perturb_tests": {}}
        m_dict_local = m
        # 评估当前模型并暂存到局部，统一循环在外层处理三个模型
        res["models"][tag]["_model_obj"] = m_dict_local
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "_model_obj"} for k, v in res["models"].items()},
                  open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    models_map = {"C0_fixed_atm_4scene": m_c0,
                  "C1_rand_atm_open": res["models"]["C1_rand_atm_open"].pop("_model_obj"),
                  "C2_rand_atm_4scene": res["models"]["C2_rand_atm_4scene"].pop("_model_obj")}

    for tag, m in models_map.items():
        print(f">>> 评估模型 {tag} ...", flush=True)
        for idx, (t, v, ang, _lbl) in enumerate(TEST_CONDS):
            r = rollout_atm(m, sim, t, v, ang, gain=0.3, n_episodes=20, steps=60, seed=3000 + idx * 100, device=device)
            res["models"][tag]["conditions"][str(idx)] = r
        # 3 rad 失锁恢复：T3（超风速斜向风）与 T5（超湍流强度 0.60λ）
        res["models"][tag]["perturb_tests"]["wind_extreme"] = rollout_atm(
            m, sim, 0.32, 0.12, 35.0, gain=0.3, n_episodes=20, steps=80, seed=901, init_perturb_rad=3.0, device=device)
        res["models"][tag]["perturb_tests"]["turb_extreme"] = rollout_atm(
            m, sim, 0.60, 0.03, 0.0, gain=0.3, n_episodes=20, steps=80, seed=901, init_perturb_rad=3.0, device=device)
        c6 = [round(res["models"][tag]["conditions"][str(i)]["converged_rate"], 2) for i in range(len(TEST_CONDS))]
        p2 = [round(res["models"][tag]["perturb_tests"][k]["converged_rate"], 2) for k in ("wind_extreme", "turb_extreme")]
        print(f"    6工况收敛率 T1..T6 = {c6}; 3rad恢复 = {p2}", flush=True)
        json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    make_figure(res, fig_path)
    print(">>> 实验 C 完成，JSON:", out_json, flush=True)


if __name__ == "__main__":
    main()
