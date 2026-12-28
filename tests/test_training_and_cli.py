# -*- coding: utf-8 -*-
"""回放比例消融步数一致性、非有限 loss 保护、合成替身参数复用与分析模块入口的单元测试。"""
import argparse
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from analysis import hartmann as ana_h
from analysis import shack as ana_s
from analysis import transfer as ana_t
from datasets.ao_loop import (AOClosedLoopConfig, AOLoopSimulator,
                              export_synthetic_real_zernike_dataset)
from models.hartmann import HartmannFFNet
from training import transfer as tr


class _TinyRealDS:
    prefixes = ["IFimg", "DFimg"]

    def __init__(self, n, image_size, num_subap, K, seed):
        rng = np.random.default_rng(seed)
        self.x = torch.from_numpy(rng.uniform(0.1, 1.0, (n, 2, image_size, image_size)).astype(np.float32))
        self.y = torch.from_numpy(rng.normal(0, 0.3, (n, 2 * num_subap)).astype(np.float32))
        self.coefs = rng.normal(0, 0.2, (n, K)).astype(np.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class TestTrainingAndCLI(unittest.TestCase):
    def _args(self, out_root):
        p = argparse.ArgumentParser()
        tr.add_transfer_args(p)
        args = p.parse_args([])
        args = tr.apply_transfer_defaults(args)
        args.out_root = out_root
        args.batch_size = 4
        args.epochs = 1
        args.num_workers = 0
        args.modal_loss_w = 0.5
        args.rel_loss_w = 1.0
        return args

    def test_replay_ratio_steps_per_epoch_fixed_and_modal_loss_device(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = AOClosedLoopConfig(image_size=64, num_subap=37, n_max=5)
            sim = AOLoopSimulator(cfg, seed=1)
            base_mcfg = dict(num_subap=37, in_channels=2, base_ch=8)
            init_net = HartmannFFNet(**base_mcfg)
            init_ck = os.path.join(td, "init.pth")
            torch.save({"state_dict": init_net.state_dict(), "model_name": "hartmann",
                        "model_config": base_mcfg, "args": {}}, init_ck)

            ds = _TinyRealDS(12, 64, 37, sim.K, seed=2)
            ds_val = _TinyRealDS(4, 64, 37, sim.K, seed=22)
            Xva, Yva = ds_val.x.numpy(), ds_val.y.numpy()
            sim_val = sim.generate_dataset(8, seed=33)
            bundle = (ds, ds_val, ds_val, dict(Xva=Xva, Yva=Yva), sim_val)

            step_counts = {}
            real_adamw_step = torch.optim.AdamW.step

            for r in (0.0, 0.8):
                args = self._args(os.path.join(td, f"r_{r}"))
                counter = {"n": 0}

                def counting_adamw_step(self_opt, *oa, _cnt=counter, **okw):
                    _cnt["n"] += 1
                    return real_adamw_step(self_opt, *oa, **okw)

                with mock.patch.object(torch.optim.AdamW, "step", counting_adamw_step):
                    res = tr.run_finetune_one(
                        "transfer_ft", init_ck, args, torch.device("cpu"), sim, bundle,
                        base_mcfg, dict(epochs=1, lr=1e-3, sim_replay_ratio=r, l2sp=0.0,
                                        replay_pool_size=16, freeze_epochs=0,
                                        hard_regime_boost=0.0, select_metric="score"))
                expected = math.ceil(len(ds) / args.batch_size)
                self.assertEqual(counter["n"], expected,
                                 f"r={r} 时优化步数 {counter['n']} != {expected}")
                step_counts[r] = counter["n"]
                self.assertTrue(os.path.isfile(res["ckpt_path"]))
            self.assertEqual(step_counts[0.0], step_counts[0.8])

    def test_nonfinite_loss_raises_explicit_error(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = AOClosedLoopConfig(image_size=64, num_subap=37, n_max=5)
            sim = AOLoopSimulator(cfg, seed=1)
            base_mcfg = dict(num_subap=37, in_channels=2, base_ch=8)
            init_ck = os.path.join(td, "init.pth")
            torch.save({"state_dict": HartmannFFNet(**base_mcfg).state_dict(),
                        "model_name": "hartmann", "model_config": base_mcfg, "args": {}}, init_ck)
            ds = _TinyRealDS(8, 64, 37, sim.K, seed=5)
            bundle = (ds, ds, ds, dict(Xva=ds.x[:2].numpy(), Yva=ds.y[:2].numpy()),
                      sim.generate_dataset(4, seed=9))

            class NaNLoss(torch.nn.Module):
                def __init__(self, *a, **kw):
                    super().__init__()

                def forward(self, *a, **kw):
                    return torch.tensor(float("nan"), requires_grad=True)

            args = self._args(td)
            with mock.patch.object(tr, "WeightedSlopeLoss", NaNLoss):
                with self.assertRaisesRegex(RuntimeError, "非有限值"):
                    tr.run_finetune_one(
                        "transfer_ft", init_ck, args, torch.device("cpu"), sim, bundle,
                        base_mcfg, dict(epochs=1, lr=1e-3, sim_replay_ratio=0.0, l2sp=0.0))

    def test_synthetic_export_info_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            out16 = os.path.join(td, "exp16")
            export_synthetic_real_zernike_dataset(
                out16, n=4, seed=11, bit_depth=16, z_unit="rad", z_with_piston=True)
            info, from_file = tr.load_synthetic_export_info(out16)
            self.assertTrue(from_file)
            self.assertEqual(info["img_scale"], 65535.0)
            self.assertEqual(info["z_unit"], "rad")
            self.assertEqual(info["z_piston"], "with")

            # 非显式 CLI 覆盖时按导出元数据恢复
            args = SimpleNamespace(img_scale=255.0, z_unit="wave", z_piston="without", z_scale=1.0)
            with mock.patch("sys.argv", ["prog"]):
                tr.apply_synthetic_export_info(args, info, respect_cli=True)
            self.assertEqual(args.img_scale, 65535.0)
            self.assertEqual(args.z_unit, "rad")
            self.assertEqual(args.z_piston, "with")

            # 用户显式传 --img_scale 时尊重 CLI（未显式传入的 z_unit/z_piston 仍按元数据恢复）
            p = argparse.ArgumentParser()
            p.add_argument("--img_scale", type=float, default=255.0)
            p.add_argument("--z_unit", default="wave")
            p.add_argument("--z_piston", default="without")
            p.add_argument("--z_scale", type=float, default=1.0)
            with mock.patch("sys.argv", ["prog", "--img_scale", "4095"]):
                args = p.parse_args(["--img_scale", "4095"])
                tr.apply_synthetic_export_info(args, info, respect_cli=True)
            self.assertEqual(args.img_scale, 4095.0)
            self.assertEqual(args.z_unit, "rad")

            # 删除 export_info.json 后旧目录兼容推断（16-bit PNG → img_scale=65535）
            os.remove(os.path.join(out16, "export_info.json"))
            info_legacy, from_file2 = tr.load_synthetic_export_info(out16)
            self.assertFalse(from_file2)
            self.assertEqual(info_legacy["img_scale"], 65535.0)

    def test_analysis_module_main_entrypoints(self):
        for mod in (ana_h, ana_s, ana_t):
            self.assertTrue(callable(mod.main))
            with self.assertRaises(SystemExit) as cm:
                mod.main(["--help"])
            self.assertEqual(cm.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
