# -*- coding: utf-8 -*-
"""哈特曼子孔径几何：井字形（正方形）网格 + 圆形光瞳截断。

真实 Shack-Hartmann 微透镜阵列本身是正方形网格，每个格子是一个子孔径，
只保留落在圆形光瞳内的格子。坐标取 (i+0.5, j+0.5)（无中心遮挡点，D4 对称），
截断半径取使点数恰好等于 num_subap 的那个 r²（148 时即 r²=48.5，对应 14×14 裁圆）。

标签与网络采样共用本实现，保证顺序一致。
"""
import numpy as np


def build_circular_subap_coords(num_subap=148, outer_radius=0.90):
    """生成子孔径中心坐标 float32 [num_subap, 2]（归一化域，光瞳半径 = 1.0）。

    顺序在此固定：按 (r², 极角) 排序，标签生成与网络采样共用。
    """
    lim = 14
    ij = np.array([(i + 0.5, j + 0.5)
                   for j in range(-lim, lim + 1)
                   for i in range(-lim, lim + 1)], dtype=np.float64)
    r2 = (ij ** 2).sum(1)
    cut = None
    for u in np.unique(np.round(r2, 6)):
        if int((r2 < u - 1e-9).sum()) == num_subap:
            cut = u
            break
    if cut is None:
        sel = ij[np.argsort(r2, kind="stable")[:num_subap]]
    else:
        sel = ij[r2 < cut - 1e-9]
        order = np.lexsort((np.arctan2(sel[:, 1], sel[:, 0]), (sel ** 2).sum(1)))
        sel = sel[order]

    assert len(sel) == num_subap, f"子孔径数量错误: {len(sel)} != {num_subap}"
    rmax = np.sqrt((sel ** 2).sum(1)).max()
    return (sel * (outer_radius / max(rmax, 1e-8))).astype(np.float32)


def grid_spacing_from_coords(coords):
    """从坐标反推网格间距（= 子孔径尺寸），取最近邻距离的中位数。"""
    c = np.asarray(coords, dtype=np.float64)
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.median(d2.min(1))))
