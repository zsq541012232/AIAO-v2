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

    优先取完整圆环；当 num_subap 落在某一环中间（非整圈截断）时，从最外边界环按极角
    均匀选取所需点数（点数是 4 的倍数时保持 90° 旋转对称），不按行优先顺序硬切半环。
    最终顺序固定：按 (r², 极角) 排序，标签生成与网络采样共用。
    """
    num_subap = int(num_subap)
    if num_subap < 1:
        raise ValueError(f"num_subap 必须 >= 1，收到 {num_subap}")
    lim = max(14, int(np.ceil(np.sqrt(num_subap))) + 3)
    while True:
        ij = np.array([(i + 0.5, j + 0.5)
                       for j in range(-lim, lim + 1)
                       for i in range(-lim, lim + 1)], dtype=np.float64)
        if len(ij) >= num_subap:
            r2 = (ij ** 2).sum(1)
            uniq = np.unique(np.round(r2, 6))
            cum = np.array([int((r2 <= u + 1e-6).sum()) for u in uniq])
            if cum[-1] >= num_subap:
                break
        lim *= 2

    # 严格内环点数 < num_subap 且包含边界环后点数 >= num_subap 的最小环
    u_cut = next(u for u in uniq if int((r2 <= u + 1e-6).sum()) >= num_subap)
    inner = ij[r2 < u_cut - 1e-6]
    if len(inner) == num_subap:
        sel = inner
    else:
        ring = ij[np.abs(r2 - u_cut) <= 1e-6]
        ring = ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0]), kind="stable")]
        m = num_subap - len(inner)
        M = len(ring)
        if m % 4 == 0:
            # 在一个象限内按角度等距选 m/4 个点，再旋转复制 4 份，严格保持 90° 旋转对称
            ang = np.arctan2(ring[:, 1], ring[:, 0])
            q_idx = np.flatnonzero((ang >= 0.0) & (ang < np.pi / 2.0 - 1e-9))
            q_idx = q_idx[np.argsort(ang[q_idx], kind="stable")]
            k = m // 4
            pick_local = np.unique(np.clip(np.round((np.arange(k) + 0.5) * len(q_idx) / k - 0.5).astype(int),
                                           0, len(q_idx) - 1))
            if len(pick_local) < k:
                pick_local = np.linspace(0, len(q_idx) - 1, k).round().astype(int)
            base_ang = ang[q_idx[pick_local]]
            chosen_ang = np.concatenate([base_ang + q * (np.pi / 2.0) for q in range(4)])
            ring_ang = np.arctan2(ring[:, 1], ring[:, 0])
            chosen_idx = []
            for a in chosen_ang:
                j = int(np.argmin(np.abs(np.angle(np.exp(1j * (ring_ang - a))))))
                if j not in chosen_idx:
                    chosen_idx.append(j)
            for j in np.argsort(np.abs(np.arange(M)[:, None]
                                        - np.asarray(chosen_idx)[None, :]).min(1)):
                if len(chosen_idx) >= m:
                    break
                if int(j) not in chosen_idx:
                    chosen_idx.append(int(j))
            extra = ring[np.sort(np.asarray(chosen_idx[:m], dtype=int))]
            sel = np.concatenate([inner, extra], axis=0)
        else:
            # 非 4 的倍数：按极角均匀取样
            extra_idx = []
            for j in range(m):
                idx = int(round((j + 0.5) * M / m)) % M
                if idx not in extra_idx:
                    extra_idx.append(idx)
            for j in range(M):
                if len(extra_idx) >= m:
                    break
                if j not in extra_idx:
                    extra_idx.append(j)
            extra = ring[np.sort(np.asarray(extra_idx[:m], dtype=int))]
            sel = np.concatenate([inner, extra], axis=0)

    order = np.lexsort((np.arctan2(sel[:, 1], sel[:, 0]), (sel ** 2).sum(1)))
    sel = sel[order]
    assert len(sel) == num_subap, f"子孔径数量错误: {len(sel)} != {num_subap}"
    return sel


def _max_safe_outer_radius(rmax):
    """最外圈中心归一化半径的安全上限，使边缘整格四个角点都落在光瞳内。"""
    return float(rmax / (rmax + np.sqrt(0.5)) * (1.0 - 1e-4))


def resolve_outer_radius(num_subap=148, outer_radius=0.90):
    """解析实际生效的 outer_radius（保证最外圈子孔径整格在光瞳内，且幂等）。

    默认 0.90 在 148 个子孔径时保持不变；小阵列（如 10/20/50/100 个）下 0.90 会使边缘
    子孔径角点落到光瞳外，这里自动下调到安全上限，保证标签与像素布局坐标一致。
    """
    sel = _select_grid_points(num_subap)
    rmax = float(np.sqrt((sel ** 2).sum(1)).max())
    if rmax <= 1e-8:
        raise ValueError(f"无法为 num_subap={num_subap} 构建有效几何（rmax={rmax}）")
    cap = _max_safe_outer_radius(rmax)
    if outer_radius is None:
        return cap
    or_val = float(outer_radius)
    if or_val <= 0:
        raise ValueError(f"outer_radius 必须为正数，收到 {outer_radius}")
    return float(min(or_val, cap))


def build_circular_subap_coords(num_subap=148, outer_radius=0.90):
    """生成子孔径中心坐标 float32 [num_subap, 2]（归一化域，光瞳半径 = 1.0）。

    outer_radius 会经 `resolve_outer_radius` 约束在安全范围内，与像素布局一致。
    顺序固定：按 (r², 极角) 排序，标签生成与网络采样共用。
    """
    sel = _select_grid_points(num_subap)
    rmax = float(np.sqrt((sel ** 2).sum(1)).max())
    or_eff = resolve_outer_radius(num_subap, outer_radius)
    return (sel * (or_eff / max(rmax, 1e-8))).astype(np.float32)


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
    outer_radius = resolve_outer_radius(num_subap, outer_radius)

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
        outer_radius=float(outer_radius),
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
