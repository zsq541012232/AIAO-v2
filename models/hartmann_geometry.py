# -*- coding: utf-8 -*-
"""哈特曼子孔径几何：井字形（正方形）网格 + 圆形光瞳截断。

真实 Shack-Hartmann 微透镜阵列本身是正方形网格，每个格子是一个子孔径，
只保留落在圆形光瞳内的格子。坐标取 (i+0.5, j+0.5)（无中心遮挡点，D4 对称），
截断半径取使点数恰好等于 num_subap 的那个 r²（148 时即 r²=48.5，对应 14×14 裁圆）。

标签与网络采样共用本实现，保证顺序一致。

``build_subap_pixel_layout`` 把同一套子孔径落到**整幅哈特曼图的像素晶格**上
（每个子孔径占 cell_px×cell_px 像素），供「整幅图 → 整幅图」的恢复任务使用；
子孔径顺序与 ``build_circular_subap_coords`` 完全一致。
"""
import numpy as np


def _select_grid_points(num_subap=148):
    """在井字网格上选出圆内的 num_subap 个点（网格单位，半整数坐标）。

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
    return sel


def build_circular_subap_coords(num_subap=148, outer_radius=0.90):
    """生成子孔径中心坐标 float32 [num_subap, 2]（归一化域，光瞳半径 = 1.0）。

    顺序在此固定：按 (r², 极角) 排序，标签生成与网络采样共用。
    """
    sel = _select_grid_points(num_subap)
    rmax = np.sqrt((sel ** 2).sum(1)).max()
    return (sel * (outer_radius / max(rmax, 1e-8))).astype(np.float32)


def build_subap_pixel_layout(num_subap=148, cell_px=16, image_size=256,
                             outer_radius=0.90):
    """把子孔径阵列落到整幅哈特曼图的像素晶格上。

    默认布局：256×256 图像，16×16 像素一个子孔径格子，14×14 格有效区居中
    （四周各留 1 格边距），其中圆内 148 个格子是有效子孔径。

    Args:
        num_subap:     有效子孔径数（与 build_circular_subap_coords 一致）
        cell_px:       每个子孔径格子的边长（像素）
        image_size:    图像边长（像素），须能被 cell_px 整除
        outer_radius:  最外圈子孔径中心所在半径（光瞳半径归一化为 1.0）

    Returns:
        dict:
            centers_px       [N, 2] float32  子孔径中心像素坐标 (x, y)
            coords_norm      [N, 2] float32  归一化坐标（与 build_circular_subap_coords 相同）
            token_index_map  [G, G] int64    第 (row=y, col=x) 格对应的子孔径序号，
                                            -1 表示该格无效（G = image_size // cell_px）
            num_subap, cell_px, image_size, n_cells, offset_px,
            pupil_radius_px, spacing_px
    """
    if image_size % cell_px != 0:
        raise ValueError(f"image_size={image_size} 必须能被 cell_px={cell_px} 整除")
    sel = _select_grid_points(num_subap)
    rmax = float(np.sqrt((sel ** 2).sum(1)).max())

    n_cells = int(np.ceil(2.0 * rmax - 1e-6))
    offset = (image_size - n_cells * cell_px) / 2.0
    if offset < 0 or abs(offset - round(offset)) > 1e-6:
        raise ValueError(
            f"image_size={image_size} 与 cell_px={cell_px} 不匹配："
            f"{n_cells} 格有效区无法居中放在整幅图内")
    offset = int(round(offset))

    pupil_radius_px = rmax / outer_radius * cell_px
    # 最外圈格子的角点必须仍在光瞳内，否则边缘子孔径不是整格受光
    if (rmax + np.sqrt(0.5)) * cell_px >= pupil_radius_px:
        raise ValueError("outer_radius 过大：边缘子孔径的角点落到光瞳外")

    G = image_size // cell_px
    token_index_map = -np.ones((G, G), dtype=np.int64)
    for k, (gx, gy) in enumerate(sel):
        col = int(round(gx + G / 2.0 - 0.5))
        row = int(round(gy + G / 2.0 - 0.5))
        token_index_map[row, col] = k

    return dict(
        centers_px=(image_size / 2.0 + sel * cell_px).astype(np.float32),
        coords_norm=(sel * (outer_radius / rmax)).astype(np.float32),
        token_index_map=token_index_map,
        num_subap=int(num_subap), cell_px=int(cell_px),
        image_size=int(image_size), n_cells=n_cells, offset_px=offset,
        pupil_radius_px=float(pupil_radius_px), spacing_px=float(cell_px),
    )


def subap_cell_slices(layout):
    """按规范子孔径序号 k=0..N-1 返回每个子孔径格子的 (y0, x0) 与质心坐标偏移。

    保证与 ``build_circular_subap_coords`` / ``HartmannSimDataset`` 标签 /
    ``shack_sim`` 辅助标签的 k 顺序完全一致（不依赖行优先遍历顺序）。

    Returns:
        y0, x0: [N] int64，各格子左上角像素坐标
        ar:     [c] float32，格子内像素中心相对格子边界中心的偏移（-c/2+0.5 ... c/2-0.5）
        flat_idx: [N, c*c] int64，格子像素在行优先一维数组中的下标
    """
    G = int(layout["image_size"] // layout["cell_px"])
    tmap = np.asarray(layout["token_index_map"])
    rows, cols = np.where(tmap >= 0)
    order = tmap[rows, cols].astype(np.int64)
    n = int(layout["num_subap"])
    y0 = np.zeros(n, dtype=np.int64)
    x0 = np.zeros(n, dtype=np.int64)
    y0[order] = rows * int(layout["cell_px"])
    x0[order] = cols * int(layout["cell_px"])
    c = int(layout["cell_px"])
    ar = (np.arange(c, dtype=np.float32) + 0.5 - c / 2.0)
    yy = y0[:, None, None] + np.arange(c)[None, :, None]
    xx = x0[:, None, None] + np.arange(c)[None, None, :]
    flat_idx = (yy * layout["image_size"] + xx).reshape(n, c * c)
    assert G * layout["cell_px"] == layout["image_size"]
    return y0, x0, ar, flat_idx


def extract_cells_np(img, layout):
    """从整幅图取出 N 个有效子孔径格，按规范序号 k 排列。

    Args:
        img:    [..., H, W] 数组
        layout: build_subap_pixel_layout 返回值

    Returns:
        [..., N, c, c] 数组（float32）
    """
    a = np.asarray(img, dtype=np.float32)
    _, _, _, flat_idx = subap_cell_slices(layout)
    shp = a.shape[:-2]
    flat = a.reshape(shp + (-1,))
    cells = np.take(flat, flat_idx.reshape(-1), axis=-1)
    return cells.reshape(shp + (int(layout["num_subap"]), int(layout["cell_px"]),
                               int(layout["cell_px"])))


def cell_centroids_np(img, layout, eps=1e-12):
    """计算各有效子孔径格内的强度和与强度质心（纯 numpy，与仿真口径一致）。

    Args:
        img: [..., H, W] 强度图
        layout: build_subap_pixel_layout 返回值

    Returns:
        (centroid, flux): centroid [..., N, 2]（(dx, dy)，相对格子中心，单位像素），
                          flux [..., N]（格内强度和）
    """
    cells = extract_cells_np(img, layout).astype(np.float64)
    _, _, ar, _ = subap_cell_slices(layout)
    tot = cells.sum(axis=(-2, -1))
    gx1d = cells.sum(axis=-2)              # [..., N, c] 按行求和 -> 每列强度
    gy1d = cells.sum(axis=-1)              # [..., N, c] 按列求和 -> 每行强度
    denom = np.maximum(tot, eps)
    cx = (gx1d * ar.astype(np.float64)).sum(-1) / denom
    cy = (gy1d * ar.astype(np.float64)).sum(-1) / denom
    return np.stack([cx, cy], axis=-1).astype(np.float32), tot.astype(np.float32)


def grid_spacing_from_coords(coords):
    """从坐标反推网格间距（= 子孔径尺寸），取最近邻距离的中位数。"""
    c = np.asarray(coords, dtype=np.float64)
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.median(d2.min(1))))
