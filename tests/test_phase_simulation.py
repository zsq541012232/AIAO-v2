# -*- coding: utf-8 -*-
"""广义相位仿真（PSF 对 → 斜率）物理一致性、均匀分层与训练/测试链路测试。"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from common import parse_hartmann_sim_overrides
from datasets import OnlineHartmannSimDataset, build_dataloaders
from datasets.simulate import (PHASE_SOURCE_NAMES, PLAN_U_S_DIM, GeneralPhaseSimulator,
                               HartmannSimConfig, _make_turbulence_simulated_dataset,
                               _psf_from_phase, _rotate_zernike_coefs, _zernike_modes,
                               make_simulated_dataset)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _small_cfg(**kw):
    base = dict(image_size=64, extent=4.8, num_subap=37, modal_n_max=9,
                dm_actuators_range=(4, 8))
    base.update(kw)
    return HartmannSimConfig(**base)


class TestGeneralPhaseSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _small_cfg()
        cls.sim = GeneralPhaseSimulator(cls.cfg, seed=0)

    def test_labels_match_phase_gradient_and_zero_common_tilt(self):
        sim = self.sim
        for src in PHASE_SOURCE_NAMES:
            phi, sl = sim.simulate_phases(src, n=6, seed=17)
            self.assertEqual(phi.shape, (6, 64, 64))
            self.assertEqual(sl.shape, (6, 2 * 37))
            self.assertTrue(np.isfinite(phi).all() and np.isfinite(sl).all())
            ref = sim.slopes_from_phase(phi)
            np.testing.assert_allclose(sl, ref, rtol=1e-4, atol=1e-3)
            mean_slope = sl.reshape(6, -1, 2).mean(axis=1)
            self.assertLess(float(np.abs(mean_slope).max()), 1e-3, msg=f"{src} 残余公共倾斜未扣除")

    def test_labels_are_not_zernike_truncated(self):
        # 自由相位 / 局部缺陷包含 n>7 与连续频谱成分，真值标签必须保留它们（不能被 36 阶基截断）
        sim = self.sim
        _, Y, coefs, info = sim.generate(
            36, seed=5, source_weights={"freeform": 0.5, "localized": 0.5}, chunk_size=12)
        self.assertGreater(float(np.median(info["zernike_fit_resid"])), 0.05)
        labels = Y.numpy().astype(np.float64)
        proj = coefs.numpy().astype(np.float64) @ sim.G_eval.T
        resid_ratio = np.linalg.norm(labels - proj, axis=1) / np.linalg.norm(labels, axis=1)
        np.testing.assert_allclose(resid_ratio, info["zernike_fit_resid"], rtol=1e-4, atol=1e-4)
        self.assertTrue((resid_ratio > 0.05).all())

    def test_generate_coefs_equal_label_projection(self):
        X, Y, C, info = self.sim.generate(12, seed=8, chunk_size=5)
        self.assertEqual(X.shape, (12, 2, 64, 64))
        self.assertEqual(Y.shape, (12, 74))
        self.assertEqual(C.shape, (12, 36))
        np.testing.assert_allclose(
            C.numpy(), Y.numpy().astype(np.float64) @ self.sim.G_eval_pinv.T, atol=1e-4)
        self.assertTrue(float(X.min()) >= 0.0)
        # 每族精确配额：12 个样本、默认 6 族等权 -> 每族恰好 2 个
        self.assertTrue(all(v == 2 for v in info["source_counts"].values()))
        self.assertEqual(len(info["sources"]), 12)

    def test_clean_render_matches_reference_psf(self):
        cfg = _small_cfg(defocus_jitter=0.0, noise_std=0.0, noise_jitter=0.0, shot_noise=0.0,
                         bg_max=0.0, exposure_min=1.0, exposure_max=1.0, blur_sigma_max=0.0,
                         shift=False, center=False, center_residual_px=0.0, defocus=4.0)
        sim = GeneralPhaseSimulator(cfg, seed=0)
        phi_full, _ = sim.simulate_phases("dm_modal", n=3, seed=2)
        imgs = sim.render_images(phi_full, np.random.default_rng(0))
        dph = 4.0 * (2.0 * np.minimum(sim.rho, 1.0) ** 2 - 1.0)
        for i in range(3):
            ref1 = _psf_from_phase(phi_full[i], sim.pupil)
            ref2 = _psf_from_phase(phi_full[i], sim.pupil, dph)
            np.testing.assert_allclose(imgs[i, 0], ref1, atol=1e-5)
            np.testing.assert_allclose(imgs[i, 1], ref2, atol=1e-5)

    def test_zernike_rotation_exact(self):
        rng = np.random.default_rng(3)
        lin = np.linspace(-1.0, 1.0, 41)
        X, Y = np.meshgrid(lin, lin)
        rho, theta = np.hypot(X, Y), np.arctan2(Y, X)
        modes, names = _zernike_modes(7, np.minimum(rho, 1.0), theta)
        m_rot, _ = _zernike_modes(7, np.minimum(rho, 1.0), theta + 0.37)
        c = rng.normal(size=(4, len(names)))
        c_rot = _rotate_zernike_coefs(c, names, np.full(4, 0.37))
        p1 = np.tensordot(c_rot, modes, axes=1)
        p2 = np.tensordot(c, m_rot, axes=1)
        np.testing.assert_allclose(p1, p2, atol=1e-4)

    def test_plan_lhs_stratification_and_source_weights(self):
        sim = self.sim
        n = 60
        plan = sim.make_plan(n, np.random.SeedSequence(123))
        self.assertEqual(plan.u_s.shape, (n, PLAN_U_S_DIM))
        for f_idx, sname in enumerate(PHASE_SOURCE_NAMES):
            pos = np.flatnonzero(plan.source_ids == f_idx)
            self.assertEqual(len(pos), 10)
            for j in range(PLAN_U_S_DIM):
                col = plan.u_s[pos, j].astype(np.float64)
                self.assertTrue(np.all((col >= 0.0) & (col <= 1.0)))
                bins = np.floor(col * len(pos)).astype(int)
                self.assertEqual(sorted(bins.tolist()), list(range(len(pos))),
                                 msg=f"{sname} u_s 第 {j} 列未满足 LHS 分层")

        w_sub = {"turbulence": 0.5, "dm_modal": 0.5}
        plan_sub = sim.make_plan(30, np.random.SeedSequence(7), source_weights=w_sub)
        names = [PHASE_SOURCE_NAMES[i] for i in plan_sub.source_ids]
        self.assertEqual(names.count("turbulence"), 15)
        self.assertEqual(names.count("dm_modal"), 15)
        self.assertTrue(set(names) == {"turbulence", "dm_modal"})


class TestConfigAndLegacyCompatibility(unittest.TestCase):
    def test_parse_overrides_and_validation(self):
        ov = parse_hartmann_sim_overrides(
            ["slope_rms_range=[0.5,12.0]", "dm_quant_prob=0.5", "source_weights={\"dm_modal\": 2}"])
        self.assertEqual(ov["slope_rms_range"], (0.5, 12.0))
        cfg = HartmannSimConfig(**ov)
        self.assertAlmostEqual(cfg.source_weights["dm_modal"], 2.0)
        self.assertAlmostEqual(cfg.source_weights["turbulence"], 0.0)
        with self.assertRaises(ValueError):
            parse_hartmann_sim_overrides(["not_a_field=1"])
        with self.assertRaises(ValueError):
            HartmannSimConfig(phase_mode="bad_mode")
        with self.assertRaises(ValueError):
            HartmannSimConfig(exclude_tilt=False, center=True)

    def test_turbulence_mode_bitwise_matches_legacy(self):
        X1, Y1, C1, _ = make_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11, phase_mode="turbulence")
        X2, Y2, C2, _ = _make_turbulence_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11)
        self.assertTrue(torch.equal(X1, X2))
        self.assertTrue(torch.equal(Y1, Y2))
        self.assertTrue(torch.equal(C1, C2))

    def test_online_dataset_epoch_determinism(self):
        cfg = _small_cfg(online_train=True)
        ds = OnlineHartmannSimDataset(12, cfg=cfg, seed=0)
        ds.set_epoch(0)
        a1, b1 = ds[4]
        a2, b2 = ds[4]
        self.assertTrue(torch.equal(a1, a2) and torch.equal(b1, b2))
        batch = ds.__getitems__([0, 5, 2])
        self.assertEqual(len(batch), 3)
        self.assertEqual(batch[0][0].shape, (2, 64, 64))
        ds.set_epoch(1)
        c1, d1 = ds[4]
        self.assertFalse(torch.equal(a1, c1) and torch.equal(b1, d1))
        # 反序列化（模拟多进程 spawn）后仍可惰性重建并正常采样
        import pickle
        ds2 = pickle.loads(pickle.dumps(ds))
        x_w, y_w = ds2[4]
        self.assertEqual(x_w.shape, (2, 64, 64))
        self.assertTrue(torch.isfinite(x_w).all() and torch.isfinite(y_w).all())


class TestDataloaderAndCliIntegration(unittest.TestCase):
    def test_build_dataloaders_modes_and_eval_only(self):
        common_kw = dict(image_size=64, num_subap=37, batch_size=4, num_workers=0, seed=0,
                         n_train=12, n_val=6, n_test=6)
        sim_ov = dict(_small_cfg().__dict__)
        tr, va, te, meta = build_dataloaders(
            "hartmann", data="sim", sim_config=sim_ov, **common_kw)
        self.assertEqual(meta["phase_mode"], "universal")
        self.assertIsInstance(tr.dataset, OnlineHartmannSimDataset)
        self.assertEqual(len(meta["sources_test"]), 6)
        _, _, te_only, _ = build_dataloaders(
            "hartmann", data="sim", sim_config=sim_ov, eval_only=True, **common_kw)
        self.assertIs(te_only, te_only)
        Xte_ref, Yte_ref, _, _ = make_simulated_dataset(6, seed=99, sim_config=sim_ov)
        Xte_got = torch.cat([b[0] for b in te_only], dim=0)
        Yte_got = torch.cat([b[1] for b in te_only], dim=0)
        self.assertTrue(torch.equal(Xte_got, Xte_ref))
        self.assertTrue(torch.equal(Yte_got, Yte_ref))

        tr_t, va_t, te_t, meta_t = build_dataloaders(
            "hartmann", data="sim", phase_mode="turbulence",
            sim_config={"phase_mode": "turbulence", "image_size": 64, "num_subap": 37},
            **{k: v for k, v in common_kw.items() if k not in ("image_size", "num_subap")})
        Xte_t = torch.cat([b[0] for b in te_t], dim=0)
        Xte_leg, _, _, _ = make_simulated_dataset(
            6, image_size=64, num_subap=37, seed=99, phase_mode="turbulence")
        self.assertTrue(torch.equal(Xte_t, Xte_leg))
        self.assertEqual(meta_t["phase_mode"], "turbulence")

    def test_train_and_test_subprocess_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, PYTHONPATH=REPO_ROOT)
            cmd_tr = [
                sys.executable, os.path.join(REPO_ROOT, "train_pretrain.py"),
                "--task", "hartmann", "--data", "sim",
                "--image_size", "64", "--num_subap", "37", "--base_ch", "8",
                "--n_train", "12", "--n_val", "6", "--n_test", "6",
                "--epochs", "1", "--batch_size", "4", "--num_workers", "0",
                "--sim_set", "dm_actuators_range=[4,8]",
                "--out_root", td,
            ]
            p = subprocess.run(cmd_tr, cwd=REPO_ROOT, env=env, capture_output=True,
                               text=True, timeout=300)
            self.assertEqual(p.returncode, 0, msg=p.stdout[-2000:] + "\n" + p.stderr[-3000:])

            ckpt = os.path.join(td, "weights", "hartmann_best.pth")
            self.assertTrue(os.path.isfile(ckpt))
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["args"]["phase_mode"], "universal")
            self.assertEqual(saved["meta"]["sim_config"]["phase_mode"], "universal")
            import pandas as pd
            hist = pd.read_csv(os.path.join(td, "logs", "hartmann_history.csv"))
            self.assertIn("val_worst_src_rel", hist.columns)

            out_te = os.path.join(td, "eval_universal")
            p2 = subprocess.run(
                [sys.executable, os.path.join(REPO_ROOT, "test.py"),
                 "--weights", ckpt, "--data", "sim", "--quick", "--out_root", out_te],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(p2.returncode, 0, msg=p2.stdout[-2000:] + "\n" + p2.stderr[-3000:])
            with open(os.path.join(out_te, "results", "hartmann_test_summary.txt"),
                      encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("跨相位族最差 relRMSE", txt)
            self.assertIn("[dm_modal]", txt)

            # 旧格式 checkpoint（无 phase_mode / sim_config）应回退到纯湍流测试池且正常评估
            legacy_ck = os.path.join(td, "legacy.pth")
            sd = saved["state_dict"]
            torch.save({"state_dict": sd, "model_name": "hartmann",
                        "model_config": saved["model_config"],
                        "args": {"task": "hartmann", "data": "sim", "num_subap": 37,
                                 "image_size": 64, "seed": 0, "n_test": 6}},
                       legacy_ck)
            out_old = os.path.join(td, "eval_legacy")
            p3 = subprocess.run(
                [sys.executable, os.path.join(REPO_ROOT, "test.py"),
                 "--weights", legacy_ck, "--data", "sim", "--quick", "--out_root", out_old],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(p3.returncode, 0, msg=p3.stdout[-2000:] + "\n" + p3.stderr[-3000:])
            with open(os.path.join(out_old, "results", "hartmann_test_summary.txt"),
                      encoding="utf-8") as f:
                txt_old = f.read()
            self.assertNotIn("跨相位族最差 relRMSE", txt_old)
            self.assertNotIn("[turbulence]", txt_old)


if __name__ == "__main__":
    unittest.main()
