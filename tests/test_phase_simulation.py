# -*- coding: utf-8 -*-
"""自由任意相位仿真（PSF 对 → 斜率）物理一致性、函数空间均匀分层与训练/测试链路测试。"""
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from common import parse_hartmann_sim_overrides
from datasets import OnlineHartmannSimDataset, build_dataloaders
from datasets.hartmann import HartmannSimDataset
from datasets.simulate import (PHASE_SOURCE_NAMES, PLAN_U_S_DIM, GeneralPhaseSimulator,
                               HartmannSimConfig, _make_turbulence_simulated_dataset,
                               _psf_from_phase, _zernike_modes, make_simulated_dataset)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _small_cfg(**kw):
    base = dict(image_size=128, extent=4.8, num_subap=37)
    base.update(kw)
    return HartmannSimConfig(**base)


class TestGeneralPhaseSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _small_cfg()
        cls.sim = GeneralPhaseSimulator(cls.cfg, seed=0)

    def test_free_sources_have_no_device_assumption(self):
        self.assertEqual(len(PHASE_SOURCE_NAMES), 5)
        for name in PHASE_SOURCE_NAMES:
            self.assertLessEqual(len(name), 16)
            self.assertNotIn("dm", name.lower())
            self.assertNotIn("turbulence", name.lower())
            self.assertIn(name, ("spectral", "isotropic_field", "localized_bumps",
                                 "piecewise", "free_mix"))

    def test_labels_match_phase_gradient_and_zero_common_tilt(self):
        sim = self.sim
        for src in PHASE_SOURCE_NAMES:
            phi, sl = sim.simulate_phases(src, n=6, seed=17)
            self.assertEqual(phi.shape, (6, 128, 128))
            self.assertEqual(sl.shape, (6, 2 * 37))
            self.assertTrue(np.isfinite(phi).all() and np.isfinite(sl).all())
            ref = sim.slopes_from_phase(phi)
            np.testing.assert_allclose(sl, ref, rtol=1e-4, atol=1e-4)
            mean_slope = sl.reshape(6, -1, 2).mean(axis=1)
            self.assertLess(float(np.abs(mean_slope).max()), 1e-3, msg=f"{src} 残余公共倾斜未扣除")

    def test_labels_are_not_zernike_truncated(self):
        # 任意自由相位包含丰富高阶/局部结构，真值标签必须保留它们（不能被 36 个 n<=7 Zernike 系数截断）
        sim = self.sim
        _, Y, coefs, info = sim.generate(
            40, seed=5, source_weights={"localized_bumps": 0.5, "piecewise": 0.5}, chunk_size=16)
        self.assertGreater(float(np.median(info["zernike_fit_resid"])), 0.05)
        labels = Y.numpy().astype(np.float64)
        proj = coefs.numpy().astype(np.float64) @ sim.G_eval.T
        resid_ratio = np.linalg.norm(labels - proj, axis=1) / np.linalg.norm(labels, axis=1)
        np.testing.assert_allclose(resid_ratio, info["zernike_fit_resid"], rtol=1e-4, atol=1e-4)
        self.assertGreater(float((resid_ratio > 0.05).mean()), 0.8)

    def test_spectral_direction_isotropy_no_axis_preference(self):
        # 连续随机方向 θ∈[0,2π) 不应有 x/y 轴偏好：二阶矩 ⟨sx²⟩ 与 ⟨sy²⟩ 应接近
        phi, _ = self.sim.simulate_phases("spectral", n=120, seed=23)
        sl = self.sim.slopes_from_phase(phi).reshape(120, -1, 2).astype(np.float64)
        msx2 = float((sl[:, :, 0] ** 2).mean())
        msy2 = float((sl[:, :, 1] ** 2).mean())
        rel_diff = abs(msx2 - msy2) / max(msx2 + msy2, 1e-12) * 2.0
        self.assertLess(rel_diff, 0.2)

    def test_generate_coefs_equal_label_projection_and_exact_quota(self):
        X, Y, C, info = self.sim.generate(20, seed=8, chunk_size=7)
        self.assertEqual(X.shape, (20, 2, 128, 128))
        self.assertEqual(Y.shape, (20, 74))
        self.assertEqual(C.shape, (20, 36))
        np.testing.assert_allclose(
            C.numpy(), Y.numpy().astype(np.float64) @ self.sim.G_eval_pinv.T, atol=1e-4)
        self.assertTrue(float(X.min()) >= 0.0)
        # 每形态层精确配额：20 个样本、默认 5 层等权 -> 每层恰好 4 个
        self.assertEqual(len(info["source_counts"]), 5)
        self.assertTrue(all(v == 4 for v in info["source_counts"].values()))
        self.assertEqual(len(info["sources"]), 20)
        self.assertEqual(set(info["sources"].tolist()), set(PHASE_SOURCE_NAMES))

    def test_chunk_size_item_and_batch_invariance(self):
        sim = self.sim
        X1, Y1, C1, info1 = sim.generate(23, seed=7, chunk_size=32)
        X2, Y2, C2, info2 = sim.generate(23, seed=7, chunk_size=5)
        self.assertTrue(torch.equal(X1, X2))
        self.assertTrue(torch.equal(Y1, Y2))
        self.assertTrue(torch.equal(C1, C2))
        # 单行 sample_one 与批量 generate 对同一计划行完全一致
        plan = sim.make_plan(23, np.random.SeedSequence(7))
        im_i, sl_i = sim.sample_one(int(plan.source_ids[11]), plan.u_s[11], plan.u_m[11])
        np.testing.assert_array_equal(im_i, X1[11].numpy())
        np.testing.assert_array_equal(sl_i, Y1[11].numpy())

    def test_clean_render_matches_reference_psf(self):
        cfg = _small_cfg(defocus_jitter=0.0, noise_std=0.0, noise_jitter=0.0, shot_noise=0.0,
                         bg_max=0.0, exposure_min=1.0, exposure_max=1.0, blur_sigma_max=0.0,
                         shift=False, center=False, center_residual_px=0.0, defocus=4.0)
        sim = GeneralPhaseSimulator(cfg, seed=0)
        phi_full, _ = sim.simulate_phases("spectral", n=3, seed=2)
        imgs = sim.render_images(phi_full, np.random.default_rng(0))
        dph = 4.0 * (2.0 * np.minimum(sim.rho, 1.0) ** 2 - 1.0)
        for i in range(3):
            ref1 = _psf_from_phase(phi_full[i], sim.pupil)
            ref2 = _psf_from_phase(phi_full[i], sim.pupil, dph)
            np.testing.assert_allclose(imgs[i, 0], ref1, atol=1e-5)
            np.testing.assert_allclose(imgs[i, 1], ref2, atol=1e-5)

    def test_zernike_eval_basis_shape(self):
        modes, names = _zernike_modes(7, np.minimum(self.sim.rho_p, 1.0), self.sim.theta_p)
        self.assertEqual(modes.shape[0], 36)
        self.assertEqual(len(names), 36)

    def test_plan_lhs_stratification_and_source_weights(self):
        sim = self.sim
        n = 60
        plan = sim.make_plan(n, np.random.SeedSequence(123))
        self.assertEqual(plan.u_s.shape, (n, PLAN_U_S_DIM))
        self.assertEqual(plan.u_m.shape, (n, sim.plan_u_m_dim))
        self.assertTrue(hasattr(plan, "log_amp") is False)
        for f_idx, sname in enumerate(PHASE_SOURCE_NAMES):
            pos = np.flatnonzero(plan.source_ids == f_idx)
            cnt = len(pos)
            self.assertEqual(cnt, 12)
            self.assertTrue(np.all((plan.u_s[pos] >= 0.0) & (plan.u_s[pos] <= 1.0)))
            bins_s = np.floor(plan.u_s[pos] * cnt).astype(int)
            self.assertTrue(np.all(np.sort(bins_s, axis=0) == np.arange(cnt)[:, None]),
                            msg=f"{sname} u_s 存在未满足 LHS 分层的列")
            bins_m = np.floor(plan.u_m[pos] * cnt).astype(int)
            self.assertTrue(np.all(np.sort(bins_m, axis=0) == np.arange(cnt)[:, None]),
                            msg=f"{sname} u_m 存在未满足 LHS 分层的列")

        w_sub = {"spectral": 0.5, "piecewise": 0.5}
        plan_sub = sim.make_plan(30, np.random.SeedSequence(7), source_weights=w_sub)
        names = [PHASE_SOURCE_NAMES[i] for i in plan_sub.source_ids]
        self.assertEqual(names.count("spectral"), 15)
        self.assertEqual(names.count("piecewise"), 15)
        self.assertTrue(set(names) == {"spectral", "piecewise"})

        # 配置字段非空 source_weights 视为完整配比（未列出层权重为 0）
        cfg_w = _small_cfg(source_weights={"spectral": 2.0})
        self.assertEqual(cfg_w.source_weights["spectral"], 2.0)
        self.assertEqual(cfg_w.source_weights["piecewise"], 0.0)
        sim_w = GeneralPhaseSimulator(cfg_w, seed=0)
        self.assertAlmostEqual(sim_w.effective_source_weights()["spectral"], 1.0)


class TestConfigAndLegacyCompatibility(unittest.TestCase):
    def test_parse_overrides_and_validation(self):
        ov = parse_hartmann_sim_overrides(
            ["slope_rms_range=[0.5,20.0]", "amp_log_uniform=false", "source_weights={\"spectral\": 2}"])
        self.assertEqual(ov["slope_rms_range"], (0.5, 20.0))
        self.assertIs(ov["amp_log_uniform"], False)
        cfg = HartmannSimConfig(**ov)
        self.assertAlmostEqual(cfg.source_weights["spectral"], 2.0)
        self.assertAlmostEqual(cfg.source_weights["piecewise"], 0.0)
        self.assertTrue(cfg.online_train)
        with self.assertRaises(ValueError):
            parse_hartmann_sim_overrides(["not_a_field=1"])
        with self.assertRaises(ValueError):
            HartmannSimConfig(phase_mode="bad_mode")
        with self.assertRaises(ValueError):
            HartmannSimConfig(phase_mode="universal")
        with self.assertRaises(ValueError):
            HartmannSimConfig(exclude_tilt=False, center=True)
        with self.assertRaises(ValueError):
            HartmannSimConfig(spectral_waves_range=(4, 99))
        with self.assertRaises(ValueError):
            HartmannSimConfig(source_weights={"dm_modal": 1})

    def test_turbulence_mode_bitwise_matches_legacy(self):
        X1, Y1, C1, meta1 = make_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11, phase_mode="turbulence")
        X2, Y2, C2, _ = _make_turbulence_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11)
        self.assertTrue(torch.equal(X1, X2))
        self.assertTrue(torch.equal(Y1, Y2))
        self.assertTrue(torch.equal(C1, C2))
        self.assertEqual(meta1["phase_mode"], "turbulence")

        # 即使传 sim_config 覆盖原生参数，turbulence 仍逐位走旧函数且强制关闭 online_train
        cfg_t = HartmannSimConfig(phase_mode="turbulence", online_train=True, defocus=5.0,
                                  image_size=64, num_subap=37)
        self.assertFalse(cfg_t.online_train)
        X3, Y3, C3, _ = make_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11, sim_config=cfg_t)
        X4, Y4, C4, _ = _make_turbulence_simulated_dataset(
            4, image_size=64, num_subap=37, seed=11, defocus=5.0)
        self.assertTrue(torch.equal(X3, X4))
        self.assertTrue(torch.equal(Y3, Y4))
        self.assertTrue(torch.equal(C3, C4))

    def test_online_dataset_epoch_determinism(self):
        cfg = _small_cfg(online_train=True)
        ds = OnlineHartmannSimDataset(12, cfg=cfg, seed=0)
        ds.set_epoch(0)
        a1, b1 = ds[4]
        a2, b2 = ds[4]
        self.assertTrue(torch.equal(a1, a2) and torch.equal(b1, b2))
        batch = ds.__getitems__([0, 5, 4])
        self.assertEqual(len(batch), 3)
        self.assertEqual(batch[0][0].shape, (2, 128, 128))
        self.assertTrue(torch.equal(batch[2][0], a1) and torch.equal(batch[2][1], b1))
        ds.set_epoch(1)
        c1, d1 = ds[4]
        self.assertFalse(torch.equal(a1, c1) and torch.equal(b1, d1))
        # 反序列化（模拟多进程 spawn）后仍可惰性重建并给出完全相同的样本
        ds2 = pickle.loads(pickle.dumps(ds))
        x_w, y_w = ds2[4]
        self.assertTrue(torch.equal(x_w, c1) and torch.equal(y_w, d1))


class TestDataloaderAndCliIntegration(unittest.TestCase):
    def test_build_dataloaders_modes_and_eval_only(self):
        common_kw = dict(image_size=64, num_subap=37, batch_size=4, num_workers=0, seed=0,
                         n_train=12, n_val=6, n_test=6)
        sim_ov = dict(_small_cfg().__dict__)
        tr, va, te, meta = build_dataloaders(
            "hartmann", data="sim", sim_config=sim_ov, **common_kw)
        self.assertEqual(meta["phase_mode"], "free")
        self.assertIsInstance(tr.dataset, OnlineHartmannSimDataset)
        self.assertEqual(len(meta["sources_test"]), 6)
        self.assertTrue(meta["train_online"])
        _, _, te_only, _ = build_dataloaders(
            "hartmann", data="sim", sim_config=sim_ov, eval_only=True, **common_kw)
        self.assertIs(te_only, te_only)
        Xte_ref, Yte_ref, _, _ = make_simulated_dataset(
            6, seed=99, sim_config=dict(sim_ov, image_size=64, num_subap=37))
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
        self.assertFalse(meta_t["train_online"])
        self.assertIsNone(meta_t["sources_test"])
        self.assertIsInstance(tr_t.dataset, HartmannSimDataset)

    def test_train_and_test_subprocess_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, PYTHONPATH=REPO_ROOT)
            cmd_tr = [
                sys.executable, os.path.join(REPO_ROOT, "train_pretrain.py"),
                "--task", "hartmann", "--data", "sim",
                "--image_size", "64", "--num_subap", "37", "--base_ch", "8",
                "--n_train", "12", "--n_val", "6", "--n_test", "6",
                "--epochs", "1", "--batch_size", "4", "--num_workers", "0",
                "--sim_set", "slope_rms_range=[1.0,15.0]",
                "--out_root", td,
            ]
            p = subprocess.run(cmd_tr, cwd=REPO_ROOT, env=env, capture_output=True,
                               text=True, timeout=300)
            self.assertEqual(p.returncode, 0, msg=p.stdout[-2000:] + "\n" + p.stderr[-3000:])

            ckpt = os.path.join(td, "weights", "hartmann_best.pth")
            self.assertTrue(os.path.isfile(ckpt))
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["args"]["phase_mode"], "free")
            self.assertEqual(saved["meta"]["sim_config"]["phase_mode"], "free")
            import pandas as pd
            hist = pd.read_csv(os.path.join(td, "logs", "hartmann_history.csv"))
            self.assertIn("val_worst_src_rel", hist.columns)
            self.assertIn("val_rel_spectral", hist.columns)

            out_te = os.path.join(td, "eval_free")
            p2 = subprocess.run(
                [sys.executable, os.path.join(REPO_ROOT, "test.py"),
                 "--weights", ckpt, "--data", "sim", "--quick", "--out_root", out_te],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(p2.returncode, 0, msg=p2.stdout[-2000:] + "\n" + p2.stderr[-3000:])
            with open(os.path.join(out_te, "results", "hartmann_test_summary.txt"),
                      encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("跨相位族最差 relRMSE", txt)
            self.assertIn("[spectral]", txt)
            self.assertIn("[free_mix]", txt)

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
