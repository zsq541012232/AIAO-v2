from pathlib import Path
# -*- coding: utf-8 -*-
"""TensorRT 导出限制、sidecar 自动读取与 C++ 预处理对拍、评估脚本 img_scale 与回退控制的测试。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from analysis.test_eval import _measure_single_sample_latency
from analysis.transfer import run_transfer_analysis
from common.checkpoint import save_checkpoint
from datasets.ao_loop import (AOClosedLoopConfig, export_synthetic_real_zernike_dataset)
from datasets.hartmann import center_psf
from models.hartmann import HartmannFFNet


class TestDeployAndEval(unittest.TestCase):
    def _save_tiny_hartmann(self, path, sa_extra=None):
        net = HartmannFFNet(num_subap=148, in_channels=2, base_ch=8)
        mcfg = dict(num_subap=148, in_channels=2, base_ch=8)
        sa = dict(task="hartmann", model="hartmann", image_size=256, img_scale="4095",
                  no_center=False, center_thr=0.05)
        sa.update(sa_extra or {})
        save_checkpoint(path, net, "hartmann", mcfg, sa, {}, "loss", 1.0)
        return path

    def test_build_engine_rejects_zernike(self):
        from deploy.build_engine import resolve_paths_and_shape
        for mname in ("zernike_unet", "zernike_resnet"):
            ns = SimpleNamespace(model=mname, weights=None, onnx=None, out=None,
                                 input_shape=None, base_channels=None, base_ch=None)
            with self.assertRaises(SystemExit) as cm:
                resolve_paths_and_shape(ns)
            self.assertIn("zernike", str(cm.exception))

        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "z.pth")
            torch.save({"state_dict": {}, "model_name": "zernike_unet",
                        "model_config": {"num_outputs": 35, "in_channels": 2},
                        "args": {"task": "zernike"}}, ck)
            ns = SimpleNamespace(model="auto", weights=ck, onnx=None, out=None,
                                 input_shape=None, base_channels=None, base_ch=None)
            with self.assertRaises(SystemExit):
                resolve_paths_and_shape(ns)

    def test_build_engine_export_only_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            ck = self._save_tiny_hartmann(os.path.join(td, "h.pth"))
            out_eng = os.path.join(td, "out", "h.engine")
            proc = subprocess.run(
                [sys.executable, os.path.join(REPO_ROOT, "deploy", "build_engine.py"),
                 "--weights", ck, "--export_only", "--out", out_eng],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, msg=proc.stdout[-1500:] + proc.stderr[-1500:])
            self.assertTrue(os.path.isfile(out_eng.replace(".engine", ".onnx")))
            sidecar_p = out_eng.replace(".engine", ".config.json")
            sc = json.loads(Path(sidecar_p).read_text(encoding="utf-8"))
            self.assertEqual(sc["model_name"], "hartmann")
            self.assertEqual(sc["cpp_model_kind"], 0)
            self.assertEqual(sc["preprocess"]["kind"], "slope_psf")
            # 字符串形式的 img_scale "4095" 应正确解析为数值 4095.0，而不是回退 255
            self.assertAlmostEqual(sc["preprocess"]["divisor"], 4095.0)
            self.assertTrue(sc["preprocess"]["center"])

    def test_cpp_sidecar_and_preprocess_parity(self):
        gxx = shutil.which("g++") or shutil.which("clang++")
        if not gxx:
            self.skipTest("无 C++ 编译器，跳过 C++ 对拍测试")
        with tempfile.TemporaryDirectory() as td:
            exe = os.path.join(td, "cpp_test")
            compile_cmd = [
                gxx, "-std=c++17", "-O2",
                "-I", os.path.join(REPO_ROOT, "tests", "cpp_stubs"),
                "-I", os.path.join(REPO_ROOT, "deploy"),
                os.path.join(REPO_ROOT, "tests", "cpp_sidecar_test.cpp"),
                os.path.join(REPO_ROOT, "deploy", "tensorrt_infer.cpp"),
                os.path.join(REPO_ROOT, "deploy", "model_dll.cpp"),
                "-o", exe,
            ]
            cp = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=120)
            self.assertEqual(cp.returncode, 0, msg=cp.stderr[-3000:])

            def probe(eng_path):
                r = subprocess.run([exe, "probe", eng_path], capture_output=True, text=True)
                return r.returncode, r.stdout.strip()

            rng = np.random.default_rng(42)
            im0 = np.zeros((32, 32), np.float32)
            im1 = np.zeros((32, 32), np.float32)
            yy, xx = np.mgrid[:32, :32]
            im0 = np.exp(-((xx - 12.3) ** 2 + (yy - 19.7) ** 2) / 15.0)
            im1 = np.exp(-((xx - 22.1) ** 2 + (yy - 11.4) ** 2) / 20.0)
            u0 = np.round(im0 * 255).astype(np.uint8)
            u1 = np.round(im1 * 255).astype(np.uint8)

            eng = os.path.join(td, "slope.engine")
            Path(eng).write_bytes(b"FAKE_ENGINE_BYTES")
            sc_path = os.path.join(td, "slope.config.json")
            sc = {
                "model_name": "hartmann",
                "cpp_model_kind": 0,
                "preprocess": {"kind": "slope_psf", "divisor": 4095.0,
                               "center": True, "center_thr": 0.1},
            }
            Path(sc_path).write_text(json.dumps(sc), encoding="utf-8")

            rc, out = probe(eng)
            self.assertEqual(rc, 0, msg=out)
            self.assertIn("kind=0", out)

            p0 = os.path.join(td, "in0.bin")
            p1 = os.path.join(td, "in1.bin")
            u0.tofile(p0)
            u1.tofile(p1)

            # 1) sidecar divisor=4095, center=True, thr=0.1 与 Python center_psf 对拍
            out_bin = os.path.join(td, "out.bin")
            r = subprocess.run([exe, "infer_s", eng, p0, p1, "0", out_bin],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            got = np.fromfile(out_bin, dtype=np.float32).reshape(2, 32, 32)
            ref = np.stack([
                center_psf(u0.astype(np.float32) / 4095.0, 0.1),
                center_psf(u1.astype(np.float32) / 4095.0, 0.1),
            ], axis=0)
            np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-3)
            # 且与默认 255 结果明显不同（证明确实读取了 sidecar divisor）
            ref_default = np.stack([center_psf(u0.astype(np.float32) / 255.0, 0.05),
                                    center_psf(u1.astype(np.float32) / 255.0, 0.05)])
            self.assertGreater(float(np.abs(got - ref_default).max()), 1e-2)

            # 2) Model_InferEx 运行时 img_scale 覆盖
            r2 = subprocess.run([exe, "infer_s", eng, p0, p1, "1000", out_bin],
                                capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, msg=r2.stdout + r2.stderr)
            got2 = np.fromfile(out_bin, dtype=np.float32).reshape(2, 32, 32)
            ref2 = np.stack([center_psf(u0.astype(np.float32) / 1000.0, 0.1),
                             center_psf(u1.astype(np.float32) / 1000.0, 0.1)])
            np.testing.assert_allclose(got2, ref2, atol=2e-4, rtol=2e-3)

            # 3) sidecar center=False 时不做归中，输出 = raw / divisor
            sc["preprocess"]["center"] = False
            sc["preprocess"]["divisor"] = 512.0
            Path(sc_path).write_text(json.dumps(sc), encoding="utf-8")
            subprocess.run([exe, "infer_s", eng, p0, p1, "0", out_bin], check=True,
                           capture_output=True)
            got3 = np.fromfile(out_bin, dtype=np.float32).reshape(2, 32, 32)
            np.testing.assert_allclose(got3[0], u0.astype(np.float32) / 512.0, atol=1e-6)

            # 4) 无 sidecar 时回退默认 255 / True / 0.05
            os.remove(sc_path)
            subprocess.run([exe, "infer_s", eng, p0, p1, "0", out_bin], check=True,
                           capture_output=True)
            got4 = np.fromfile(out_bin, dtype=np.float32).reshape(2, 32, 32)
            np.testing.assert_allclose(got4[0], center_psf(u0.astype(np.float32) / 255.0, 0.05),
                                       atol=2e-4, rtol=2e-3)

            # 5) zernike 模型 sidecar 或 kind 与形状不匹配时拒绝加载
            sc_bad1 = {"model_name": "zernike_unet", "cpp_model_kind": 0,
                       "preprocess": {"kind": "slope_psf"}}
            Path(sc_path).write_text(json.dumps(sc_bad1), encoding="utf-8")
            self.assertEqual(probe(eng)[0], 2)

            sc_bad2 = {"model_name": "shack", "cpp_model_kind": 1,
                       "preprocess": {"kind": "shack_image"}}
            Path(sc_path).write_text(json.dumps(sc_bad2), encoding="utf-8")
            self.assertEqual(probe(eng)[0], 2)
            os.remove(sc_path)

            # 6) Shack 图像模型读取 sidecar u8_scale 与不做质心归中
            seng = os.path.join(td, "shack.engine")
            Path(seng).write_bytes(b"FAKE_SHACK_ENGINE")
            Path(os.path.join(td, "shack.config.json")).write_text(
                json.dumps({"model_name": "shack", "cpp_model_kind": 1,
                            "preprocess": {"kind": "shack_image", "center": False,
                                           "u8_scale": 200.0, "u16_scale": 40000.0}}),
                encoding="utf-8")
            self.assertEqual(probe(seng)[0], 0)
            us = np.round(rng.uniform(0, 255, (16, 16))).astype(np.uint8)
            pin = os.path.join(td, "shack_in.bin")
            us.tofile(pin)
            pout = os.path.join(td, "shack_out.bin")
            subprocess.run([exe, "infer_shack8", seng, pin, "0", pout], check=True,
                           capture_output=True)
            gs = np.fromfile(pout, dtype=np.float32).reshape(16, 16)
            np.testing.assert_allclose(gs, np.clip(us.astype(np.float32) / 200.0, 0, 1), atol=1e-6)

    def test_single_sample_latency_helper(self):
        ds = torch.utils.data.TensorDataset(torch.randn(10, 1, 8, 8))
        # 转成 test_eval 期望的 (input, target) tuple 形式
        class Wrap(torch.utils.data.Dataset):
            def __len__(self):
                return len(ds)

            def __getitem__(self, i):
                return ds[i][0], torch.zeros(2)

        net = torch.nn.Conv2d(1, 1, 3, padding=1)
        lat = _measure_single_sample_latency(net, Wrap(), torch.device("cpu"), 0, n=10, max_samples=6)
        self.assertEqual(len(lat), 10)
        self.assertTrue(np.all(lat > 0))
        # 超出 max_samples 的部分取实测均值，前 max_samples 为逐一实测值
        np.testing.assert_allclose(lat[6:], np.mean(lat[:6]), rtol=1e-9, atol=1e-12)

    def test_transfer_analysis_fallback_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as td:
            report_dir = os.path.join(td, "rep")
            os.makedirs(os.path.join(report_dir, "weights"), exist_ok=True)
            ck = self._save_tiny_hartmann(os.path.join(report_dir, "weights", "pre.pth"))
            syn_dir = os.path.join(report_dir, "synthetic_real_data")
            export_synthetic_real_zernike_dataset(syn_dir, n=20, seed=4, bit_depth=16)

            rep = dict(
                checkpoints={"pretrain": ck}, model_order=["pretrain"],
                labels={"pretrain": "pre"},
                real_data=dict(real_source="real_directory", data_dir="/nonexistent_real_xyz",
                               z_unit="wave", z_scale=1.0, z_piston="auto", include_tilt=False),
                ao_config=asdict(AOClosedLoopConfig(image_size=256, num_subap=148)),
            )
            rep_path = os.path.join(report_dir, "transfer_report.json")
            Path(rep_path).write_text(json.dumps(rep), encoding="utf-8")

            base_kw = dict(report=rep_path, out_root=os.path.join(td, "out"), data_dir=None,
                           device="cpu", models=None, dpi=50, n_stress=4, rollout_gains="0.4",
                           rollout_episodes=1, rollout_steps=1, rollout_atm_corr=0.9,
                           seed=0, skip_rollout=True, allow_synthetic_fallback=False)

            # 未显式允许回退 → SystemExit
            with self.assertRaises(SystemExit) as cm:
                run_transfer_analysis(SimpleNamespace(**base_kw))
            self.assertIn("--allow_synthetic_fallback", str(cm.exception))

            # 显式允许回退 → 使用合成目录并改写 real_source，同步 16-bit 替身 img_scale
            captured = {}

            def fake_eval2(*args, **kwargs):
                captured["data_dir"] = args[2].data_dir
                captured["img_scale"] = args[2].img_scale
                captured["context"] = args[9] if len(args) > 9 else kwargs.get("context")

            with mock.patch("analysis.transfer.evaluate_and_report", side_effect=fake_eval2):
                run_transfer_analysis(SimpleNamespace(**{**base_kw, "allow_synthetic_fallback": True}))
            self.assertEqual(captured["data_dir"], syn_dir)
            self.assertEqual(captured["img_scale"], 65535.0)
            self.assertEqual(captured["context"]["real_source"], "synthetic_stand_in")
            self.assertEqual(captured["context"]["original_data_dir"], "/nonexistent_real_xyz")


if __name__ == "__main__":
    unittest.main()
