# -*- coding: utf-8 -*-
"""实验分析与展示图统一入口（替代原 analyze_hartmann / analyze_shack / analyze_transfer 三个脚本）。

    # 1) PSF → 斜率（HartmannFFNet）独立分析
    python analyze.py hartmann --weights weights/hartmann_best.pth --out_dir analysis_hartmann_out

    # 2) Shack 图像去噪补全独立分析（支持真实无标签 / 成对真实）
    python analyze.py shack --weights weights/shack_best.pth --out_dir analysis_shack_out

    # 3) AO 迁移模型重新评估 / 重出图（读取 transfer_report.json，无需重训）
    python analyze.py transfer --report ./transfer_out/transfer_report.json
"""
import argparse

from analysis.hartmann import add_hartmann_analysis_args, run_hartmann_analysis
from analysis.shack import add_shack_analysis_args, run_shack_analysis
from analysis.transfer import add_transfer_analysis_args, run_transfer_analysis


def main():
    p = argparse.ArgumentParser(description="实验分析与展示图生成统一入口")
    sub = p.add_subparsers(dest="command", required=True)

    sp_h = sub.add_parser("hartmann", help="PSF → 斜率任务独立分析与展示图")
    add_hartmann_analysis_args(sp_h)
    sp_h.set_defaults(_fn=run_hartmann_analysis)

    sp_s = sub.add_parser("shack", help="Shack 图像去噪补全任务独立分析与展示图")
    add_shack_analysis_args(sp_s)
    sp_s.set_defaults(_fn=run_shack_analysis)

    sp_t = sub.add_parser("transfer", help="AO 迁移模型重新评估与重出图（不重训）")
    add_transfer_analysis_args(sp_t)
    sp_t.set_defaults(_fn=run_transfer_analysis)

    args = p.parse_args()
    args._fn(args)


if __name__ == "__main__":
    main()
