# -*- coding: utf-8 -*-
"""预训练统一入口（从零或 --init_weights 暖启动训练基础模型）。

    # 常规监督预训练：PSF → 斜率（默认 universal 六族广义相位均匀分层，覆盖湍流与变形镜等因素）
    python train_pretrain.py --task hartmann --data sim --n_train 1000 --epochs 20

    # 仅用纯大气湍流相位预训练（与历史版本一致）
    python train_pretrain.py --task hartmann --data sim --phase_mode turbulence

    # 常规监督预训练：Zernike 系数
    python train_pretrain.py --task zernike --data_dir ../dataset/zernike

    # Shack 子孔径阵列去噪补全（在线仿真 / 缓存）
    python train_pretrain.py --task shack --data sim --n_train 4000 --epochs 50
    python -m datasets.shack --cache_dir data/shack_train --n 20000 --seed 0
    python train_pretrain.py --task shack --data cache --data_dir data/shack_train --epochs 50

    # AO 闭环仿真预训练（含 6 类闭环状态，供后续真实迁移微调使用）
    python train_pretrain.py --task ao --epochs 20 --n_train 2400 --out_root ./pretrain_out

    # 冒烟测试
    python train_pretrain.py --task hartmann --quick --num_workers 0
    python train_pretrain.py --task ao --quick
"""
import argparse

from training.pretrain import (add_pretrain_args, apply_pretrain_defaults,
                               run_ao_pretrain, run_supervised_training)


def main():
    parser = add_pretrain_args(argparse.ArgumentParser(
        description="预训练入口：--task hartmann / zernike / shack / ao"))
    args = apply_pretrain_defaults(parser.parse_args())
    if args.task == "ao":
        run_ao_pretrain(args)
    else:
        run_supervised_training(args, mode="pretrain")


if __name__ == "__main__":
    main()
