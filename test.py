# -*- coding: utf-8 -*-
"""标准测试集评估与延迟基准入口（核心实现位于 `analysis/test_eval.py`）。

    python test.py --task hartmann --data sim --weights weights/hartmann_best.pth
    python test.py --task hartmann --data real --data_dir ../dataset/hartmann --weights weights/hartmann_best.pth
    python test.py --task shack --weights weights/shack_best.pth
    python test.py --task shack --data real --data_dir real/raw --weights weights/shack_best.pth --img_scale auto
"""
import argparse

from analysis.test_eval import add_test_args, run_test

if __name__ == "__main__":
    args = add_test_args(argparse.ArgumentParser(description="统一标准测试评估入口")).parse_args()
    run_test(args)
