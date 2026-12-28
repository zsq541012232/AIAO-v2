# -*- coding: utf-8 -*-
"""损失跨设备兼容、安全限幅、检查点 weights_only 安全加载与 overrides 键统一的单元测试。"""
import os
import pickle
import tempfile
import unittest

import numpy as np
import torch

from common.checkpoint import (build_model_from_ckpt, load_checkpoint,
                               load_model_from_checkpoint, save_checkpoint)
from models import WeightedSlopeLoss
from models.ao_safety import (ClosedLoopSafetyGuard, SafetyGuardConfig,
                              run_closed_loop_rollout)
from training.engine import CheckpointTracker


class TestLossSafetyCheckpoint(unittest.TestCase):
    def test_weighted_slope_loss_dtype_and_device_cast(self):
        # recon_matrix 默认 float32，当 pred 为 float64 或跨设备时内部应自动对齐 pred
        R = np.random.default_rng(0).normal(size=(5, 20)).astype(np.float32)
        crit = WeightedSlopeLoss(num_subap=10, cos_w=0.05, modal_w=2.0, recon_matrix=R)
        pred = torch.randn(4, 20, dtype=torch.float64, requires_grad=True)
        tgt = torch.randn(4, 20, dtype=torch.float64)
        loss = crit(pred, tgt)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.dtype, torch.float64)
        loss.backward()
        self.assertIsNotNone(pred.grad)

        # 模拟 criterion 整体移到别的设备（如 GPU）但评估输入在 CPU 的情形：把 buffer 换设备/类型再调用
        crit2 = WeightedSlopeLoss(num_subap=10, modal_w=1.0, recon_matrix=R)
        crit2.recon_matrix = crit2.recon_matrix.to(dtype=torch.float64)
        loss2 = crit2(torch.randn(3, 20), torch.randn(3, 20))  # pred 为 float32，需内部转回 float32
        self.assertTrue(torch.isfinite(loss2))

        if torch.cuda.is_available():
            crit_cuda = crit.to("cuda")
            xg = torch.randn(4, 20, device="cuda")
            yg = torch.randn(4, 20, device="cuda")
            self.assertTrue(torch.isfinite(crit_cuda(xg, yg)))
            # criterion 在 GPU，但 CPU 张量传入也能算
            self.assertTrue(torch.isfinite(crit_cuda(torch.randn(2, 20), torch.randn(2, 20))))

    def test_safety_guard_limit_slopes_and_increment(self):
        guard = ClosedLoopSafetyGuard(SafetyGuardConfig(
            max_step_per_mode=0.05, max_step_total_rms=0.1, max_slope_norm=1.0))
        s = np.zeros(20, dtype=np.float32)
        s[0], s[1] = 3.0, 4.0   # 幅值 5 → 缩放到 1，方向不变
        s[2], s[3] = 0.3, 0.4   # 幅值 0.5 < 1 → 不变
        out, st = guard.limit_slopes(s)
        self.assertAlmostEqual(float(np.hypot(out[0], out[1])), 1.0, places=6)
        self.assertAlmostEqual(float(out[0] / out[1]), 0.75, places=5)
        np.testing.assert_allclose(out[2:4], s[2:4], atol=1e-7)
        self.assertEqual(st["n_clip_slope"], 1)

        # 非有限斜率整行置 0
        s_bad = np.full((2, 20), 0.5)
        s_bad[1, 0] = np.nan
        out_b, st_b = guard.limit_slopes(s_bad)
        self.assertEqual(st_b["n_rejected"], 1)
        np.testing.assert_allclose(out_b[1], 0.0)

        # 指令限幅仍正常
        du = np.array([1.0, -1.0, 0.01] * 2 + [0.0] * 4)[:12]
        du_lim, dst = guard.limit_increment(du)
        self.assertTrue(np.all(np.abs(du_lim) <= 0.05 + 1e-12))
        self.assertLessEqual(float(np.linalg.norm(du_lim)), 0.1 + 1e-9)
        self.assertGreaterEqual(dst["n_clip_mode"], 1)

    def test_rollout_with_slope_guard_runs(self):
        from datasets.ao_loop import AOClosedLoopConfig, AOLoopSimulator
        from models.hartmann import HartmannFFNet
        cfg = AOClosedLoopConfig(image_size=64, num_subap=37, n_max=5)
        sim = AOLoopSimulator(cfg, seed=3)
        model = HartmannFFNet(num_subap=37, in_channels=2, base_ch=8)
        guard = ClosedLoopSafetyGuard(SafetyGuardConfig(
            max_step_per_mode=0.05, max_step_total_rms=0.1, max_slope_norm=2.0))
        res = run_closed_loop_rollout(
            model, sim, n_episodes=4, steps=3, gains=(0.5,), device="cpu",
            use_guard=True, guard=guard, batch_size=4, seed=5)
        m = res["0.5"]["metrics"]
        self.assertIn("guard_slope_clip_count", m)
        self.assertTrue(np.isfinite(m["rms_final"]))

    def test_checkpoint_weights_only_and_overrides(self):
        from models import build_model
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = os.path.join(td, "z.pth")
            model = build_model("zernike_unet", num_outputs=35, in_channels=2, base_channels=8)
            # 小通道数下 CBAM 缩减层通道数至少为 1，前向可正常执行
            self.assertEqual(model(torch.randn(1, 2, 64, 64)).shape, (1, 35))
            save_checkpoint(ckpt_path, model, "zernike_unet",
                            dict(num_outputs=35, in_channels=2, base_channels=8),
                            dict(task="zernike", model="zernike_unet", num_modes=35), {},
                            "loss", 0.5)
            # load_checkpoint 内部 weights_only=True 可直接加载
            ck, sd, mcfg, sa, _ = load_checkpoint(ckpt_path)
            self.assertEqual(ck["model_name"], "zernike_unet")
            self.assertEqual(mcfg["num_outputs"], 35)

            # 两种键名覆盖均可生效
            _, _, cfg_a, _ = build_model_from_ckpt(ck, task="zernike", overrides={"num_modes": 12})
            _, _, cfg_b, _ = build_model_from_ckpt(ck, task="zernike", overrides={"num_outputs": 12})
            self.assertEqual(cfg_a["num_outputs"], 12)
            self.assertEqual(cfg_b["num_outputs"], 12)
            # in_channels 覆盖也生效
            _, _, cfg_c, _ = build_model_from_ckpt(
                ck, task="zernike", overrides={"in_channels": 4, "num_modes": 12})
            self.assertEqual(cfg_c["in_channels"], 4)
            # 冲突键显式报错
            with self.assertRaises(ValueError):
                build_model_from_ckpt(ck, task="zernike", overrides={"num_modes": 10, "num_outputs": 20})

            # shack 分支 in_channels 覆盖生效
            _, _, cfg_s, _ = build_model_from_ckpt(
                {}, task="shack", model_name="shack",
                overrides={"num_subap": 37, "in_channels": 2, "image_size": 128, "cell_px": 16})
            self.assertEqual(cfg_s["in_channels"], 2)
            self.assertEqual(cfg_s["image_size"], 128)

            # 通过权重文件完整重建加载
            model.eval()
            net2, _ = load_model_from_checkpoint(ckpt_path)
            self.assertIsNotNone(net2)

            # 恶意 pickle 全局调用 payload 不会被 weights_only=True 执行
            marker = os.path.join(td, "PWNED")
            class Evil:
                def __reduce__(self):
                    import os as _os
                    return (_os.system, (f"touch {marker}",))
            evil_path = os.path.join(td, "evil.pth")
            with open(evil_path, "wb") as f:
                pickle.dump({"state_dict": {}}, f)
            # 直接把 Evil 放进 state_dict 外字段并用 pickle 协议写裸对象
            with open(evil_path, "wb") as f:
                pickle.dump(Evil(), f)
            with self.assertRaises(Exception):
                load_checkpoint(evil_path)
            self.assertFalse(os.path.exists(marker))

    def test_tracker_rejects_nonfinite_and_load_best_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "w", "best.pth")
            csv = os.path.join(td, "logs", "h.csv")
            tracker = CheckpointTracker(ck, csv, "loss", "m", {}, {})
            model = torch.nn.Linear(2, 2)
            ok = tracker.record({"epoch": 1}, float("nan"), model, {})
            self.assertFalse(ok)
            self.assertFalse(os.path.isfile(ck))
            with self.assertRaisesRegex(RuntimeError, "未产生可用的最优权重"):
                tracker.load_best(model, "cpu", verbose=False)


if __name__ == "__main__":
    unittest.main()
