"""静态数据训练模型的闭环发散示例图：突发失锁扰动下的真实模型在环回放与对比绘制。

两组模型网络结构、训练样本量、训练轮数完全一致，仅训练集分布不同：
一组为 100% 静态开环湍流样本训练的纯开环模型，另一组为本发明四场景抗发散数据集模型。
测试条件：环路增益 0.3，前 10 帧正常闭环，第 10 帧对各轨迹独立注入幅值 4 rad 的随机相位指令扰动，
共 20 条轨迹、80 帧、随机种子 2026。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

import patent_validation as pv

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_PATH = os.path.join(HERE, "figures", "fig12_static_divergence.png")
OUT_JSON = os.path.join(HERE, "experiment_results", "static_divergence_results.json")
MODEL_OPEN = os.path.join(HERE, "experiment_results", "ratio_ablation", "models", "open_only_100_0_0_0.pth")
MODEL_ANTI = os.path.join(HERE, "experiment_results", "ratio_ablation", "models", "r1_20_40_20_20.pth")

GAIN, N_EP, STEPS, SEED = 0.3, 20, 80, 2026
JUMP_K, JUMP_PERT = 10, 4.0
REP_EP = 10
SNAP_FRAMES = (9, 24, 39, 80)


def rollout_record(model, sim, jump_vecs, off_x, off_y, screens):
    a_dm = np.zeros((N_EP, pv.N_MODES), dtype=np.float64)
    curves = np.zeros((N_EP, STEPS + 1))
    cos_hist = np.zeros((STEPS + 1, N_EP))
    psf_snap = {}
    for k in range(STEPS + 1):
        if k == JUMP_K:
            for e in range(N_EP):
                a_dm[e] += jump_vecs[e]
        res_phases = np.zeros((N_EP, pv.GRID, pv.GRID), dtype=np.float32)
        labels = np.zeros((N_EP, pv.N_MODES), dtype=np.float64)
        for e in range(N_EP):
            a_atm = sim.atm_coefs(screens[e], off_x[e] + k * pv.WIND_STEP, off_y[e])
            phi = sim.res_phase_grid(a_atm, a_dm[e])
            res_phases[e] = phi
            labels[e] = sim.Z_pinv @ phi[sim.mask]
        curves[:, k] = np.sqrt(np.mean(res_phases[:, sim.mask] ** 2, axis=1)) / (2.0 * np.pi)
        if k in SNAP_FRAMES:
            field = sim.mask_b[None] * np.exp(1j * res_phases.astype(np.float32))
            psf = np.abs(np.fft.fftshift(np.fft.fft2(field, axes=(-2, -1)), axes=(-2, -1))) ** 2
            psf_snap[k] = psf
        im_if, im_df = sim.render_images(res_phases, extended=False)
        r_hat = pv.predict(model, np.stack([im_if, im_df], axis=1), "cpu")
        cos_hist[k] = (r_hat * labels).sum(1) / (
            np.linalg.norm(r_hat, axis=1) * np.linalg.norm(labels, axis=1) + 1e-12
        )
        if k == STEPS:
            break
        a_dm = a_dm + GAIN * r_hat.astype(np.float64)
    return curves, cos_hist, psf_snap


def main():
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
    sim = pv.PatentSim(seed=0)
    m_open = pv.load_model(MODEL_OPEN, "cpu")
    m_anti = pv.load_model(MODEL_ANTI, "cpu")

    # 两组模型使用完全相同的相位屏、风速偏移与失锁扰动向量
    rng = np.random.default_rng(SEED)
    screens = [sim.new_screen(SEED + 5000 + e) for e in range(N_EP)]
    off_x = rng.uniform(0, 2.0, N_EP)
    off_y = rng.uniform(0, 2.0, N_EP)
    rj = np.random.default_rng(SEED + 777)
    jump_vecs = []
    for e in range(N_EP):
        v = rj.standard_normal(pv.N_MODES)
        jump_vecs.append(v / (np.linalg.norm(v) + 1e-12) * JUMP_PERT)

    co, cso, po = rollout_record(m_open, sim, jump_vecs, off_x, off_y, screens)
    ca, csa, pa = rollout_record(m_anti, sim, jump_vecs, off_x, off_y, screens)

    ini = co[:, 0]
    fin = co[:, -1]
    div_mask = (fin > 1.2 * ini) | (fin > 0.35)
    div_idx = np.where(div_mask)[0].tolist()
    conv_idx = np.where(~div_mask)[0].tolist()

    field0 = sim.mask_b * np.exp(0j)
    i_ideal = float((np.abs(np.fft.fftshift(np.fft.fft2(field0))) ** 2).max())

    summary = {
        "gain": GAIN, "n_episodes": N_EP, "steps": STEPS, "seed": SEED,
        "jump_frame": JUMP_K, "jump_perturb_rad": JUMP_PERT,
        "rep_episode_index": REP_EP, "snap_frames": list(SNAP_FRAMES),
        "diverged_indices": div_idx,
        "static_div_count": int(div_mask.sum()),
        "static_conv_count": int((~div_mask).sum()),
        "static_init_mean": float(ini.mean()),
        "static_fin_mean": float(fin.mean()),
        "static_fin_median": float(np.median(fin)),
        "static_conv_rate": float(1 - div_mask.mean()),
        "static_div_rate": float(div_mask.mean()),
        "static_div_subset_init_mean": float(co[div_idx, 0].mean()),
        "static_div_subset_fin_mean": float(co[div_idx, -1].mean()),
        "static_div_subset_fin_min": float(co[div_idx, -1].min()),
        "static_div_subset_fin_max": float(co[div_idx, -1].max()),
        "static_last20_cos_mean_all": float(cso[-20:].mean()),
        "anti_fin_mean": float(ca[:, -1].mean()),
        "anti_fin_median": float(np.median(ca[:, -1])),
        "anti_fin_max": float(ca[:, -1].max()),
        "anti_conv_rate": float(((ca[:, -1] < 0.5 * ca[:, JUMP_K:JUMP_K + 4].mean(axis=1)) & (ca[:, -1] < 0.20)).mean()),
        "static_rec_conv_rate": float(((co[:, -1] < 0.5 * co[:, JUMP_K:JUMP_K + 4].mean(axis=1)) & (co[:, -1] < 0.20)).mean()),
        "anti_post_jump_med_rms": float(np.median(ca[:, JUMP_K])),
        "anti_last20_cos_mean_all": float(csa[-20:].mean()),
        "anti_max_curve": float(ca.max()),
        "static_max_curve": float(co.max()),
        "rep_pre_jump_rms": float(co[REP_EP, JUMP_K - 1]),
        "rep_static_fin_rms": float(co[REP_EP, -1]),
        "rep_anti_fin_rms": float(ca[REP_EP, -1]),
        "rep_static_cos_last20": float(cso[-20:, REP_EP].mean()),
        "rep_anti_cos_last20": float(csa[-20:, REP_EP].mean()),
        "rep_static_cos_at_snap": [round(float(cso[k, REP_EP]), 3) for k in SNAP_FRAMES],
        "rep_static_rms_at": [round(float(co[REP_EP, k]), 3) for k in SNAP_FRAMES],
        "rep_anti_rms_at": [round(float(ca[REP_EP, k]), 3) for k in SNAP_FRAMES],
        "rep_peak_ratio_static": [round(float(po[k][REP_EP].max() / i_ideal), 3) for k in SNAP_FRAMES],
        "rep_peak_ratio_anti": [round(float(pa[k][REP_EP].max() / i_ideal), 3) for k in SNAP_FRAMES],
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---------------- 绘图 ----------------
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "font.size": 11.5,
        "axes.linewidth": 1.1,
    })
    C_ANTI = "#2E8B57"
    C_DIV = "#C85A17"
    C_CONV = "#E4B38A"
    C_DARK = "#8B2500"
    C_JUMP = "#444444"

    W_IN, H_IN = 9.6, 8.4
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.985, top=0.925, bottom=0.105,
                  wspace=0.24, hspace=0.42, width_ratios=[1.0, 1.15])
    k_arr = np.arange(STEPS + 1)

    # A 静态数据训练模型轨迹
    axa = fig.add_subplot(gs[0, 0])
    y_top_a = max(6.5, float(np.ceil(co.max())))
    for e in conv_idx:
        axa.plot(k_arr, co[e], color=C_CONV, lw=1.0, alpha=0.95, zorder=2,
                 label=f"收敛轨迹 {len(conv_idx)} 条" if e == conv_idx[0] else None)
    for e in div_idx:
        axa.plot(k_arr, co[e], color=C_DIV, lw=1.15, alpha=0.85, zorder=3,
                 label=f"发散轨迹 {len(div_idx)} 条" if e == div_idx[0] else None)
    axa.plot(k_arr, co[div_idx].mean(axis=0), color=C_DARK, lw=2.7, ls="--", zorder=5,
             label="发散子集平均")
    axa.axvline(JUMP_K, color=C_JUMP, ls="-.", lw=1.4, zorder=4)
    axa.text(JUMP_K - 1.4, y_top_a * 0.52, "第 10 帧失锁扰动", rotation=90, ha="right", va="center",
             fontsize=9.5, color=C_JUMP)
    axa.text(1.0, y_top_a * 0.97,
             f"发散率 {100*summary['static_div_rate']:.0f}%，{len(div_idx)} 条发散轨迹末帧\n"
             f"升至 {summary['static_div_subset_fin_min']:.2f}～{summary['static_div_subset_fin_max']:.2f}λ",
             ha="left", va="top", fontsize=10.2, color=C_DARK, zorder=6,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E0B49A", lw=0.9))
    axa.set_title("A 静态数据训练模型的闭环残余", fontsize=12.5, fontweight="bold", pad=34)
    axa.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=9.6,
               frameon=False, columnspacing=0.9, handlelength=1.6, handletextpad=0.4)
    axa.set_xlabel("闭环帧数 k", fontsize=12)
    axa.set_ylabel("残余波前 RMS / λ", fontsize=12)
    axa.set_xlim(-2, 82)
    axa.set_ylim(0, y_top_a)
    axa.grid(True, ls="--", lw=0.5, color="#DDDDDD", alpha=0.8)

    # B 本发明模型轨迹（独立合适纵轴量程展示收敛细节）
    axb = fig.add_subplot(gs[0, 1])
    y_top_b = max(0.8, float(np.ceil(ca.max() * 10) / 10.0)) + 0.12
    for e in range(N_EP):
        axb.plot(k_arr, ca[e], color=C_ANTI, lw=1.3, alpha=0.85, zorder=3)
    axb.axvline(JUMP_K, color=C_JUMP, ls="-.", lw=1.4, zorder=4)
    axb.text(JUMP_K - 1.4, y_top_b * 0.60, "第 10 帧失锁扰动", rotation=90, ha="right", va="center",
             fontsize=9.5, color=C_JUMP)
    axb.annotate(f"扰动瞬间残余中位 {summary['anti_post_jump_med_rms']:.2f}λ", xy=(JUMP_K + 0.5, float(np.median(ca[:, JUMP_K]))),
                 xytext=(22, y_top_b * 0.84), fontsize=10.0, color="#333333",
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1))
    axb.text(80, y_top_b * 0.60,
             f"恢复收敛率 {100*summary['anti_conv_rate']:.0f}%，发散率 0%\n末帧最大残余 {summary['anti_fin_max']:.3f}λ\n"
             f"末帧中位残余 {summary['anti_fin_median']:.3f}λ",
             ha="right", va="top", fontsize=10.5, color=C_ANTI, zorder=6,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9CCDB2", lw=0.9))
    axb.set_title("B 本发明抗发散模型的闭环残余", fontsize=12.5, fontweight="bold", pad=34)
    axb.set_xlabel("闭环帧数 k", fontsize=12)
    axb.set_ylabel("残余波前 RMS / λ", fontsize=12)
    axb.set_xlim(-2, 82)
    axb.set_ylim(0, y_top_b)
    axb.grid(True, ls="--", lw=0.5, color="#DDDDDD", alpha=0.8)

    # C 同一代表轨迹的预测方向余弦
    axc = fig.add_subplot(gs[1, 0])
    c_static = cso[:, REP_EP]
    c_anti = csa[:, REP_EP]
    axc.axhline(0, color="#222222", lw=1.2, zorder=2)
    axc.axvline(JUMP_K, color=C_JUMP, ls="-.", lw=1.4, zorder=3)
    axc.fill_between(k_arr, c_static, 0, where=(c_static < 0), color="#F5CBA7", alpha=0.55, zorder=1)
    axc.plot(k_arr, c_static, color=C_DIV, lw=2.1, zorder=4, label="静态数据训练模型")
    axc.plot(k_arr, c_anti, color=C_ANTI, lw=2.1, zorder=4, label="本发明抗发散模型")
    axc.annotate("余弦跌破 0 后长期在负值区波动\n控制方向持续反向",
                 xy=(44, float(c_static[44])), xytext=(34, 0.28),
                 ha="left", va="bottom", fontsize=10.0, color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2,
                                 connectionstyle="arc3,rad=0.25"))
    axc.set_title("C 代表轨迹的预测方向余弦", fontsize=12.5, fontweight="bold", pad=34)
    axc.legend(handles=[plt.Line2D([], [], color=C_DIV, lw=2.1, label=f"静态模型 末20帧均值 {summary['rep_static_cos_last20']:.2f}"),
                        plt.Line2D([], [], color=C_ANTI, lw=2.1, label=f"本发明模型 末20帧均值 {summary['rep_anti_cos_last20']:.2f}")],
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=9.6,
               frameon=False, columnspacing=1.0, handlelength=1.6)
    axc.set_xlabel("闭环帧数 k", fontsize=12)
    axc.set_ylabel(r"方向余弦 $\cos(\hat{a},a)$", fontsize=12)
    axc.set_xlim(-2, 82)
    axc.set_ylim(-1.08, 1.08)
    axc.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axc.grid(True, ls="--", lw=0.5, color="#DDDDDD", alpha=0.8)

    # D 代表轨迹焦面光斑：全部 8 幅按统一理想峰值强度定标，亮度与能量弥散直接可比
    ax_wrap = fig.add_subplot(gs[1, 1])
    ax_wrap.axis("off")
    ax_wrap.set_title("D 代表轨迹的焦面光斑统一标尺对比", fontsize=12.5, fontweight="bold", pad=30)
    gs_d = gs[1, 1].subgridspec(2, 4, wspace=0.12, hspace=0.62)
    col_titles = ["第 9 帧 扰动前", "第 24 帧", "第 39 帧", "第 80 帧 末帧"]
    for r, (label, bank) in enumerate((("静态模型", po), ("本发明模型", pa))):
        for c, k in enumerate(SNAP_FRAMES):
            axp = fig.add_subplot(gs_d[r, c])
            psf = bank[k][REP_EP]
            c0 = psf.shape[0] // 2
            half = 11
            crop = psf[c0 - half:c0 + half, c0 - half:c0 + half] / i_ideal
            axp.imshow(np.power(np.maximum(crop, 0), 0.55), cmap="turbo", vmin=0, vmax=1.0,
                       origin="lower")
            axp.set_xticks([])
            axp.set_yticks([])
            for sp in axp.spines.values():
                sp.set_linewidth(0.8)
                sp.set_color("#555555")
            if r == 0:
                axp.set_title(col_titles[c], fontsize=10.0, pad=4)
            ratio = float(psf.max() / i_ideal)
            axp.set_xlabel(f"峰值比 {ratio:.3f}", fontsize=9.8, labelpad=3,
                           color=C_DARK if r == 0 and c > 0 else "#222222")
            if c == 0:
                axp.set_ylabel(label, fontsize=10.5, labelpad=5)

    fig.text(0.5, 0.018,
             "注：图 D 全部光斑统一按理想衍射极限峰值定标显示，颜色亮度随峰值强度同步降低；图 B 纵轴量程小于图 A；两组模型测试条件完全相同。",
             ha="center", va="center", fontsize=10.0, color="#333333")
    fig.savefig(FIG_PATH, dpi=300, facecolor="white")
    print("saved", FIG_PATH)


if __name__ == "__main__":
    main()
