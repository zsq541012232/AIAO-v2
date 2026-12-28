# -*- coding: utf-8 -*-
"""迁移微调统一入口（加载预训练权重，在目标域数据上微调）。

    # 1) PSF→斜率 AO 抗遗忘迁移微调（闭环预训练权重 → 真实 ZerCof/HSSlop 数据微调）
    #    先用 train_pretrain.py --task ao 得到预训练权重：
    python train_transfer.py --task hartmann \
        --pretrain_weights ./pretrain_out/weights/hartmann_transfer_pretrain_best.pth \
        --data_dir /path/to/real_capture --epochs 12 --sim_replay_ratio 0.4 --l2sp 5.0 \
        --out_root ./transfer_out

    # 无真实硬件数据时用合成「真实采集」替身快速验证（加 --quick 做冒烟测试）：
    python train_transfer.py --task hartmann \
        --pretrain_weights ./pretrain_out/weights/hartmann_transfer_pretrain_best.pth \
        --quick --out_root /tmp/transfer_quick

    # 2) Shack 成对真实数据通用微调（结构参数自动继承预训练权重，无需重抄 --dim/--depth 等）：
    python train_transfer.py --task shack --data real --data_dir real/raw --target_dir real/clean \
        --pretrain_weights weights/shack_best.pth --lr 2e-4 --epochs 20 --out_root ./shack_ft

    # 3) 普通 hartmann / zernike 微调（非 AO 抗遗忘流程，加 --plain）：
    python train_transfer.py --task hartmann --plain --data real --data_dir ../dataset/hartmann \
        --pretrain_weights weights/hartmann_best.pth --out_root ./hartmann_ft
"""
import argparse

from training.transfer import (add_transfer_args, apply_transfer_defaults, run_transfer)


def main():
    parser = add_transfer_args(argparse.ArgumentParser(
        description="迁移微调入口（预训练权重 → 目标域微调）"))
    args = apply_transfer_defaults(parser.parse_args())
    run_transfer(args)


if __name__ == "__main__":
    main()
