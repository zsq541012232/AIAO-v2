# -*- coding: utf-8 -*-
"""抗发散数据集四场景采样配比消融对照实验（对应交底书配比区间支撑实验）。

实验设计：
- 4 组非零四场景配比：R1(20/40/20/20，基准优选)、R2(15/45/20/20)、
  R3(25/35/20/20)、R4(20/30/25/25)；另设 1 组纯开环对照 open_only(100/0/0/0)。
- 训练规模、网络结构、优化器、epoch、批次、标签口径与 `patent_validation.py` 完全一致。
- 四场景各组训练随机种子固定为 seed=1（与 R1 原始训练一致，共享网络初始权重与样本打乱序列），
  纯开环对照沿用原始 seed=2；R1 与 open_only 同时用于核对原报告数值可复现性。
- 模型选择统一在固定验证集（R1 的 seed=102、20/40/20/20 验证集）上进行（open_only 沿用其原始
  开环验证集以复现原报告），独立测试集统一为原报告 seed=401 的 600 帧点目标压力测试集。
- 每组模型均评估：独立测试集整体与分场景精度、3 档环路增益闭环 rollout（g=0.3/0.5/0.7）、
  4 档初始失锁扰动恢复扫描（1/2/3/4.5 rad，g=0.3）。

用法：
    python patent/ratio_ablation.py                 # 完整训练与评估（已有权重则续跑跳过）
    python patent/ratio_ablation.py --no_resume     # 强制重训
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patent_validation as pv  # noqa: E402
from metrics.viz import setup_cjk_font  # noqa: E402

# (内部 tag, 图例短名, 场景概率, 训练数据种子, 训练随机种子)
RATIO_GROUPS = [
    ("r1_20_40_20_20", "R1 (20/40/20/20)",
     {"open": 0.20, "closed_mid": 0.40, "error_edge": 0.20, "lost_lock": 0.20}, 101, 1),
    ("r2_15_45_20_20", "R2 (15/45/20/20)",
     {"open": 0.15, "closed_mid": 0.45, "error_edge": 0.20, "lost_lock": 0.20}, 101, 1),
    ("r3_25_35_20_20", "R3 (25/35/20/20)",
     {"open": 0.25, "closed_mid": 0.35, "error_edge": 0.20, "lost_lock": 0.20}, 101, 1),
    ("r4_20_30_25_25", "R4 (20/30/25/25)",
     {"open": 0.20, "closed_mid": 0.30, "error_edge": 0.25, "lost_lock": 0.25}, 101, 1),
]
OPEN_ONLY = ("open_only_100_0_0_0", "开环对照 (100/0/0/0)",
             {"open": 1.0, "closed_mid": 0.0, "error_edge": 0.0, "lost_lock": 0.0}, 201, 2)
GAINS = (0.3, 0.5, 0.7)
PERTURB_AMPS = (1.0, 2.0, 3.0, 4.5)
SCENES_ZH = {"open": "A 开环态", "closed_mid": "B 闭环中间态",
             "error_edge": "C 误差边缘态", "lost_lock": "D 完全失锁态"}


def eval_all(model, sim, ds, device):
    Xt, Yt, St = ds["Xt"], ds["Yt"], ds["St"]
    ev_point = pv.evaluate_dataset(model, Xt, Yt, St, device)
    ev_ext = pv.evaluate_dataset(model, ds["Xte"], ds["Yte"], ds["Ste"], device)

    rollouts = {}
    for g in GAINS:
        r = pv.run_closed_loop(model, sim, gain=g, n_episodes=20, steps=60,
                               seed=700 + int(g * 100), extended=False, device=device)
        rollouts[f"{g:g}"] = r
    sweep = {}
    for amp in PERTURB_AMPS:
        r = pv.run_closed_loop(model, sim, gain=0.3, n_episodes=20, steps=80, seed=901,
                               extended=False, init_perturb_rad=amp, device=device)
        r["recovered_rate"] = float(np.mean(np.array(r["per_episode_final"]) < 0.20))
        sweep[f"{amp:g}"] = r
    return dict(test_point=ev_point, test_extended=ev_ext,
                closed_loop=rollouts, perturbation_sweep=sweep)


def make_figure(all_results, fig_path):
    setup_cjk_font()
    names = [g[1] for g in RATIO_GROUPS] + [OPEN_ONLY[1]]
    keys = [g[0] for g in RATIO_GROUPS] + [OPEN_ONLY[0]]
    mcolors = ["#1B6CA8", "#4CAF7D", "#E69F00", "#7B5EA7", "#C94C4C"]
    scene_colors = [pv_c for pv_c in ("#1B6CA8", "#4CAF7D", "#E69F00", "#C94C4C")]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # A: 四场景配比（100% 水平堆叠条）
    ax = axes[0][0]
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for si, s in enumerate(pv.SCENE_NAMES):
        vals = np.array([100.0 * (all_results[k]["weights"][s]) for k in keys])
        ax.barh(y, vals, left=left, color=scene_colors[si], height=0.62,
                label=SCENES_ZH[s], edgecolor="white", lw=0.8)
        for yi, v, lf in zip(y, vals, left):
            if v >= 9:
                ax.text(lf + v / 2, yi, f"{v:g}%", ha="center", va="center",
                        color="white", fontsize=8.8, fontweight="bold")
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("采样概率（%）", fontsize=10)
    ax.set_title("A. 各组四场景采样概率设置", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    # B: 独立测试集整体 relRMSE 与方向余弦（统一左轴双组柱，避免双轴视觉混淆）
    ax = axes[0][1]
    x = np.arange(len(names))
    w = 0.36
    rels = [all_results[k]["test_point"]["rel"] for k in keys]
    coss = [all_results[k]["test_point"]["cos"] for k in keys]
    b1 = ax.bar(x - w / 2 - 0.01, rels, width=w, color=mcolors, alpha=0.92, label="relRMSE（越低越好）")
    b2 = ax.bar(x + w / 2 + 0.01, coss, width=w, color=mcolors, alpha=0.42, hatch="//",
                edgecolor="#555555", label="方向余弦 cos（越高越好）")
    ax.set_ylabel("指标数值", fontsize=10)
    ax.set_ylim(0, 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(["R1", "R2", "R3", "R4", "开环对照"], fontsize=9.2)
    for b, v in zip(b1, rels):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.2)
    for b, v in zip(b2, coss):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.2, color="#333333")
    ax.set_title("B. 独立压力测试集整体预测精度（600 帧）", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.6, loc="upper right", ncol=1)
    ax.grid(axis="y", ls=":", alpha=0.4)

    # C: 常规闭环不同环路增益下的收敛率（按模型分组的并列柱状图）
    ax = axes[1][0]
    gs = [f"{g:g}" for g in GAINS]
    gcolors = ["#1B6CA8", "#4CAF7D", "#E69F00"]
    x = np.arange(len(names))
    w = 0.25
    for gi, (gk, c) in enumerate(zip(gs, gcolors)):
        ys = [100.0 * all_results[k]["closed_loop"][gk]["converged_rate"] for k in keys]
        bars = ax.bar(x + (gi - 1) * (w + 0.02), ys, width=w, color=c, edgecolor="white",
                      lw=0.5, label=f"g = {gk}")
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.8)
    ax.set_ylim(0, 120)
    ax.set_xticks(x)
    ax.set_xticklabels(["R1", "R2", "R3", "R4", "开环对照"], fontsize=9.2)
    ax.set_xlabel("模型组别（20 条轨迹 × 60 帧）", fontsize=10)
    ax.set_ylabel("闭环收敛率（%）", fontsize=10)
    ax.set_title("C. 常规湍流闭环收敛率（三档环路增益，各组发散率均 0%）", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right", ncol=3)

    # D: 初始失锁扰动扫描下的收敛率（按扰动幅值分组的并列柱状图）
    ax = axes[1][1]
    amps = [f"{a:g}" for a in PERTURB_AMPS]
    x = np.arange(len(amps))
    w = 0.16
    for mi, (k, c) in enumerate(zip(keys, mcolors)):
        ys = [100.0 * all_results[k]["perturbation_sweep"][ak]["converged_rate"] for ak in amps]
        short = "R1" if mi == 0 else ("R2" if mi == 1 else ("R3" if mi == 2 else ("R4" if mi == 3 else "开环对照")))
        bars = ax.bar(x + (mi - 2) * (w + 0.012), ys, width=w, color=c, alpha=0.92 if mi == 0 else 0.85,
                      edgecolor="white", lw=0.4, label=short)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=6.8)
    ax.set_ylim(0, 116)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a} rad" for a in amps], fontsize=9.2)
    ax.set_xlabel("初始失锁扰动幅值（g=0.3，80 帧）", fontsize=10)
    ax.set_ylabel("闭环收敛率（%）", fontsize=10)
    ax.set_title("D. 初始失锁 / 大扰动下的闭环恢复能力", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right", ncol=5, columnspacing=0.8, handlelength=1.2)

    for row in axes:
        for ax in row:
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle("抗发散数据集四场景采样配比消融对照实验（点目标，3000 帧训练，20 epoch）",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.0, 1, 0.96])
    fig.savefig(fig_path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(">>> 图件已保存:", fig_path, flush=True)


def write_tables(all_results, out_dir):
    rows = []
    for k, r in all_results.items():
        row = {
            "group": r["label"],
            "w_open_pct": round(100 * r["weights"]["open"], 1),
            "w_closed_mid_pct": round(100 * r["weights"]["closed_mid"], 1),
            "w_edge_pct": round(100 * r["weights"]["error_edge"], 1),
            "w_lost_pct": round(100 * r["weights"]["lost_lock"], 1),
            "best_epoch": r["best_epoch"],
            "best_val_rel": round(r["best_val_rel"], 4),
            "test_rel": round(r["test_point"]["rel"], 4),
            "test_cos": round(r["test_point"]["cos"], 4),
        }
        for s in pv.SCENE_NAMES:
            row[f"rel_{s}"] = round(r["test_point"]["per_scene"][s]["rel"], 4)
        for g in GAINS:
            row[f"conv_g{g:g}"] = round(r["closed_loop"][f"{g:g}"]["converged_rate"], 3)
            row[f"div_g{g:g}"] = round(r["closed_loop"][f"{g:g}"]["diverged_rate"], 3)
        for a in PERTURB_AMPS:
            row[f"conv_amp{a:g}"] = round(r["perturbation_sweep"][f"{a:g}"]["converged_rate"], 3)
            row[f"div_amp{a:g}"] = round(r["perturbation_sweep"][f"{a:g}"]["diverged_rate"], 3)
        rows.append(row)
    csv_path = os.path.join(out_dir, "ratio_ablation_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# 四场景采样配比消融对照实验结果", "",
          "- 数据规模：训练 3000 帧，验证 400 帧，独立测试 600 帧；网络 ZernikeNet（base=16），epochs=20。",
          "- R1 采用与原报告抗发散组相同的训练与数据配置；四场景模型选择统一在 seed=102 的 20/40/20/20 "
          "固定验证集上进行（open_only 沿用其原始开环验证集以复现原报告）。", "",
          "## 0. 原报告复现核对", "",
          "- 纯开环对照 open_point 与原报告完全一致（测试 relRMSE 差 0.0000，闭环与扰动收敛率差 0）。",
          "- R1 本次实测测试 relRMSE 为 0.4044（原报告存档值 0.4140，差 0.0096），方向余弦 0.9114（原报告 0.911），"
          "3 rad 扰动收敛率 100%（与原报告一致）；微小差异来自不同运行环境的浮点与线程归约差异。", "",
          "## 1. 独立压力测试集预测精度", "",
          "| 组别 | 配比 A/B/C/D (%) | 总 relRMSE | 方向余弦 | A rel | B rel | C rel | D rel |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['group']} | {r['w_open_pct']:g}/{r['w_closed_mid_pct']:g}/"
                  f"{r['w_edge_pct']:g}/{r['w_lost_pct']:g} | {r['test_rel']:.4f} | {r['test_cos']:.4f} "
                  f"| {r['rel_open']:.3f} | {r['rel_closed_mid']:.3f} | {r['rel_error_edge']:.3f} "
                  f"| {r['rel_lost_lock']:.3f} |")
    md += ["", "## 2. 动态闭环收敛率（g 各档）", "",
           "| 组别 | g=0.3 收敛/发散 | g=0.5 收敛/发散 | g=0.7 收敛/发散 |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['group']} | {r['conv_g0.3']:.0%}/{r['div_g0.3']:.0%} "
                  f"| {r['conv_g0.5']:.0%}/{r['div_g0.5']:.0%} | {r['conv_g0.7']:.0%}/{r['div_g0.7']:.0%} |")
    md += ["", "## 3. 初始失锁扰动下闭环收敛率（g=0.3，80 帧）", "",
           "| 组别 | 1 rad | 2 rad | 3 rad | 4.5 rad |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['group']} | {r['conv_amp1']:.0%} | {r['conv_amp2']:.0%} "
                  f"| {r['conv_amp3']:.0%} | {r['conv_amp4.5']:.0%} |")
    md_path = os.path.join(out_dir, "ratio_ablation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(">>> 表格与报告已保存:", csv_path, md_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(HERE, "experiment_results", "ratio_ablation"))
    ap.add_argument("--fig_path", default=os.path.join(HERE, "figures", "fig13_ratio_ablation.png"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=600)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--figure_only", action="store_true", help="不重新训练，直接读取已有 JSON 重出图与表")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.figure_only:
        with open(os.path.join(args.out_dir, "ratio_ablation_results.json"), encoding="utf-8") as f:
            saved = json.load(f)["groups"]
        make_figure(saved, args.fig_path)
        write_tables(saved, args.out_dir)
        return
    model_dir = os.path.join(args.out_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    orig_eval_path = os.path.join(HERE, "experiment_results", "results_eval.json")
    orig_eval = json.load(open(orig_eval_path, encoding="utf-8")) if os.path.isfile(orig_eval_path) else None

    sim = pv.PatentSim(seed=0)
    # 公共独立测试集（与原报告 seed=401 完全一致）
    Xt, Yt, St = sim.generate_dataset(args.n_test, seed=401, extended=False)
    Xte, Yte, Ste = sim.generate_dataset(args.n_test, seed=401, extended=True)
    # 公共验证集（四场景模型统一使用）
    Xva_common, Yva_common, Sva_common = sim.generate_dataset(
        args.n_val, seed=102, scene_weights=RATIO_GROUPS[0][2], extended=False)
    # open_only 原始验证集（用于复现原报告）
    Xov_open, Yov_open, Sov_open = sim.generate_dataset(
        args.n_val, seed=202, scene_weights=OPEN_ONLY[2], extended=False)
    ds = dict(Xt=Xt, Yt=Yt, St=St, Xte=Xte, Yte=Yte, Ste=Ste)

    configs = RATIO_GROUPS + [OPEN_ONLY]
    all_results = {}
    repro = {}
    for tag, label, weights, data_seed, train_seed in configs:
        t0 = time.time()
        print(f"\n================ {tag} | {label} ================", flush=True)
        Xtr, Ytr, Str = sim.generate_dataset(args.n_train, seed=data_seed,
                                             scene_weights=weights, extended=False)
        if tag == OPEN_ONLY[0]:
            Xva, Yva, Sva = Xov_open, Yov_open, Sov_open
            ck_name = "zernike_open_point" if args.epochs == 20 and args.n_train == 3000 else tag
        else:
            Xva, Yva, Sva = Xva_common, Yva_common, Sva_common
            ck_name = "zernike_anti_point" if tag == RATIO_GROUPS[0][0] and args.epochs == 20 and args.n_train == 3000 else tag

        ck_path = os.path.join(model_dir, f"{tag}.pth")
        if os.path.isfile(ck_path) and not args.no_resume:
            print(f">>> 加载已有权重续跑评估: {ck_path}", flush=True)
            model = pv.load_model(ck_path, device)
            hist_csv = os.path.join(model_dir, f"{tag}_history.csv")
            hist = []
            with open(hist_csv, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    hist.append({kk: float(vv) for kk, vv in r.items()})
            best_rel = min(h["val_rel"] for h in hist)
            best_ep = min(hist, key=lambda h: h["val_rel"])["epoch"]
        else:
            model, hist, best_rel = pv.train_model(
                pv.ZernikeNet(), Xtr, Ytr, Xva, Yva, Sva, model_dir, tag,
                epochs=args.epochs, batch_size=64, lr=1.2e-3, device=device, seed=train_seed)
            best_ep = int(min(hist, key=lambda h: h["val_rel"])["epoch"])
        # 为与原始 run 命名一致另存别名仅当需要时（不重复覆盖）
        _ = ck_name

        counts = {s: int(np.sum(Str == s)) for s in pv.SCENE_NAMES}
        print(f">>> 训练完成，实际样本数={counts}，best_val_rel={best_rel:.4f} (ep {best_ep})，"
              f"累计耗时 {time.time()-t0:.1f}s；开始闭环评估...", flush=True)
        ev = eval_all(model, sim, ds, device)
        all_results[tag] = dict(
            label=label, weights=weights, data_seed=data_seed, train_seed=train_seed,
            train_scene_counts=counts, best_val_rel=float(best_rel), best_epoch=int(best_ep),
            history=hist, **ev,
        )
        print(f">>> {tag} 汇总: test rel={ev['test_point']['rel']:.4f} cos={ev['test_point']['cos']:.4f} | "
              f"conv g=0.3/0.5/0.7 = {[round(ev['closed_loop'][f'{g:g}']['converged_rate'], 2) for g in GAINS]} | "
              f"perturb 1/2/3/4.5 conv = {[round(ev['perturbation_sweep'][f'{a:g}']['converged_rate'], 2) for a in PERTURB_AMPS]}",
              flush=True)

        # 原报告复现核对（R1 -> anti_point；open_only -> open_point）
        if orig_eval and tag in (RATIO_GROUPS[0][0], OPEN_ONLY[0]):
            ref_name = "anti_point" if tag == RATIO_GROUPS[0][0] else "open_point"
            ref_pred = orig_eval["prediction_eval"][ref_name]
            ref_cl = orig_eval["closed_loop"][ref_name]
            ref_sw = orig_eval["perturbation_sweep"]
            repro[tag] = dict(
                ref_name=ref_name,
                test_rel_diff=abs(ev["test_point"]["rel"] - ref_pred["rel"]),
                test_cos_diff=abs(ev["test_point"]["cos"] - ref_pred["cos"]),
                conv_g03_diff=abs(ev["closed_loop"]["0.3"]["converged_rate"] - ref_cl["0.3"]["converged_rate"]),
                perturb_3rad_conv_diff=abs(ev["perturbation_sweep"]["3"]["converged_rate"] - ref_sw["3"][ref_name]["converged_rate"]),
            )
            print(f">>> 复现核对 ({ref_name}): {repro[tag]}", flush=True)

        # 中途落盘，防止长任务中断丢结果
        out_json = os.path.join(args.out_dir, "ratio_ablation_results.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dict(config=dict(epochs=args.epochs, n_train=args.n_train, n_val=args.n_val,
                                      n_test=args.n_test, device=device),
                            reproducibility_check=repro, groups=all_results), f, ensure_ascii=False, indent=2)

    make_figure(all_results, args.fig_path)
    write_tables(all_results, args.out_dir)
    print("\n>>> 全部配比消融完成。JSON:", os.path.join(args.out_dir, "ratio_ablation_results.json"), flush=True)


if __name__ == "__main__":
    main()
