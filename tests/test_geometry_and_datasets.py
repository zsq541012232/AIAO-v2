# -*- coding: utf-8 -*-
"""几何布局与子孔径坐标、HSSlop tilt 剔除、多格式读图与合成导出兼容的单元测试。"""
import json
import os
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from datasets.ao_loop import export_synthetic_real_zernike_dataset
from datasets.hartmann import ZernikeLabeledSlopeDataset
from datasets.zernike import ZernikeDataset, get_indices_from_dir
from metrics.shack import ShackGeometry
from models.hartmann_geometry import (build_circular_subap_coords,
                                      build_subap_pixel_layout)
from models.losses import ShackRestoreLoss
from metrics.wavefront import ZernikeSlopeBasis


class TestGeometryAndDatasets(unittest.TestCase):
    def test_small_num_subap_default_outer_radius_works(self):
        for n in (4, 10, 20, 50, 100, 120, 148):
            with self.subTest(num_subap=n):
                lay = build_subap_pixel_layout(n, 16, 256, 0.90)
                self.assertEqual(int((lay["token_index_map"] >= 0).sum()), n)
                self.assertLessEqual(lay["outer_radius"], 0.90 + 1e-7)
                # 每个有效子孔径格子的四个角点都必须落在光瞳半径内
                rows, cols = np.where(lay["token_index_map"] >= 0)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    for yy in (r * 16, (r + 1) * 16):
                        for xx in (c * 16, (c + 1) * 16):
                            dist = float(np.hypot(xx - 128.0, yy - 128.0))
                            self.assertLessEqual(dist, lay["pupil_radius_px"] + 1e-4)
                # coords_norm 与独立 build_circular_subap_coords 完全一致
                c2 = build_circular_subap_coords(n, 0.90)
                np.testing.assert_allclose(lay["coords_norm"], c2, atol=1e-6)
                # ShackGeometry 与像素布局使用同一 outer_radius
                geom = ShackGeometry(num_subap=n, cell_px=16, image_size=256, outer_radius=0.90)
                self.assertAlmostEqual(geom.outer_radius, lay["outer_radius"], places=6)
                np.testing.assert_allclose(geom.coords, lay["coords_norm"], atol=1e-6)
                # 损失函数可直接构建并反向传播
                loss_fn = ShackRestoreLoss(num_subap=n, cell_px=16, image_size=256, outer_radius=0.90)
                x = torch.rand(1, 1, 256, 256, requires_grad=True)
                t = torch.rand(1, 1, 256, 256)
                loss = loss_fn(x, t)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()

    def test_default_148_geometry_unchanged(self):
        lay = build_subap_pixel_layout(148, 16, 256, 0.90)
        coords = build_circular_subap_coords(148)
        # 默认 148 下 outer_radius 仍为 0.90
        self.assertEqual(lay["outer_radius"], 0.90)
        # 坐标与独立构造完全一致，且最外圈半径归一化为 0.90
        np.testing.assert_allclose(coords, lay["coords_norm"], atol=1e-6)
        r_norm = np.sqrt((coords ** 2).sum(1))
        self.assertAlmostEqual(float(r_norm.max()), 0.90, places=6)

    def test_non_ring_selection_rotation_symmetry(self):
        # n 为 4 的倍数时，子孔径集合在 90° 旋转下保持不变（含非整圈截断情形）
        for n in (8, 12, 20, 28, 52, 100):
            c = build_circular_subap_coords(n, 0.9)
            # 归一化到网格整数坐标（间距 = 1 个网格单位对应的归一化尺度）
            diffs = c[:, None, :] - c[None, :, :]
            d2 = (diffs ** 2).sum(-1)
            nn_d = np.sqrt(np.min(np.where(d2 > 0, d2, np.inf), axis=1))
            step = float(np.median(nn_d))
            pts = np.round(c / step * 2.0).astype(int)  # 半整数网格乘 2 后为整数
            rot = np.stack([-pts[:, 1], pts[:, 0]], axis=1)
            orig_set = {tuple(p) for p in pts.tolist()}
            rot_set = {tuple(p) for p in rot.tolist()}
            self.assertEqual(orig_set, rot_set, f"num_subap={n} 不满足 90° 旋转对称")

    def test_hsslope_exclude_tilt_removes_common_slope(self):
        coords = build_circular_subap_coords(148)
        basis = ZernikeSlopeBasis(coords, n_max=7, image_size=64, extent=4.8)
        with tempfile.TemporaryDirectory() as td:
            for i in (0, 1):
                for p in ("IFimg", "DFimg"):
                    img = np.zeros((64, 64), np.float32)
                    yy, xx = np.mgrid[:64, :64]
                    img = np.exp(-((xx - (28 + i)) ** 2 + (yy - (35 - i)) ** 2) / 18.0)
                    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(
                        os.path.join(td, f"{p}{i}.png"))
            # 纯公共 tilt 斜率 + 非 tilt 斜率
            tilt_vec = np.tile(np.array([0.35, -0.27], dtype=np.float64), 148)
            c_notilt = np.zeros(basis.G.shape[1])
            c_notilt[basis.mode_n == 3] = 0.4
            s_notilt = basis.slopes_from_coefs(c_notilt)
            s_mix = s_notilt + tilt_vec
            for i, s in [(0, s_mix), (1, tilt_vec)]:
                with open(os.path.join(td, f"HSSlop{i}.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(map(str, s)) + "\n")

            ds_ex = ZernikeLabeledSlopeDataset(
                td, [0, 1], basis, num_subap=148, image_size=64, label_mode="slope", exclude_tilt=True)
            ds_in = ZernikeLabeledSlopeDataset(
                td, [0, 1], basis, num_subap=148, image_size=64, label_mode="slope", exclude_tilt=False)
            # exclude_tilt=True：所有子孔径上的常数公共斜率被精确剔除，逐孔径剩余均值归零
            s2_expected = (s_mix.reshape(148, 2) - s_mix.reshape(148, 2).mean(axis=0, keepdims=True))
            np.testing.assert_allclose(ds_ex.slopes_all[0].reshape(148, 2), s2_expected, atol=1e-4)
            np.testing.assert_allclose(ds_ex.slopes_all[0].reshape(148, 2).mean(0), 0.0, atol=1e-5)
            self.assertLess(float(np.linalg.norm(ds_ex.slopes_all[1])), 1e-4)
            # exclude_tilt=False：保留原标签
            np.testing.assert_allclose(ds_in.slopes_all[0], s_mix, atol=1e-4)
            # exclude_tilt=True 后非 tilt 模态系数也应接近 0（纯 tilt 输入）
            self.assertLess(float(np.linalg.norm(ds_ex.coefs[1, basis.mode_n > 1])), 1e-3)

    def test_synthetic_export_loadable_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "exp")
            info = export_synthetic_real_zernike_dataset(out, n=10, seed=7, bit_depth=8)
            self.assertTrue(os.path.isfile(os.path.join(out, "export_info.json")))
            with open(os.path.join(out, "export_info.json"), encoding="utf-8") as _f:
                on_disk = json.load(_f)
            self.assertEqual(on_disk["img_scale"], 255.0)
            self.assertEqual(on_disk["z_piston"], "without")
            self.assertEqual(on_disk["z_unit"], "wave")
            self.assertAlmostEqual(info["img_scale"], 255.0)

            # ZernikeDataset 现在能直接加载 .png 导出文件
            zd = ZernikeDataset(out, [0, 1, 2])
            x, y = zd[0]
            self.assertEqual(tuple(x.shape), (2, info["image_size"], info["image_size"]))
            self.assertEqual(tuple(y.shape), (35,))
            self.assertTrue(torch.isfinite(x).all())

            # 减小 n 重导出会清理残留旧样本
            export_synthetic_real_zernike_dataset(out, n=4, seed=8, bit_depth=8)
            self.assertEqual(max(get_indices_from_dir(out)), 3)
            self.assertEqual(len(get_indices_from_dir(out)), 4)

            # 16-bit 导出记录正确 img_scale 且 ZernikeDataset 可读取
            out16 = os.path.join(td, "exp16")
            info16 = export_synthetic_real_zernike_dataset(out16, n=4, seed=9, bit_depth=16)
            self.assertEqual(info16["img_scale"], 65535.0)
            zd16 = ZernikeDataset(out16, [0])
            x16, _ = zd16[0]
            self.assertTrue(torch.isfinite(x16).all() and float(x16.max()) > 0.0)


if __name__ == "__main__":
    unittest.main()
