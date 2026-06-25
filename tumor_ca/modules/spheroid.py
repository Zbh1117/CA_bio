"""致密球体向内重排 (Brüningk 2019: continuously shuffled inwards)

维持 spheroid 球形结构, 避免网格中 EMPTY 空洞积累导致散架。
策略: 每 N 步对所有 cell 计算距球心的距离, 距离偏大的外围 cell
按概率 0.1 随机尝试向内位移 1 体素, 若新位置 EMPTY 则填入, 原位置变 EMPTY。
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from ..core.enums import CellType


def get_centroid(grid):
    """计算 non-empty cell 的几何中心"""
    coords = np.argwhere(grid != CellType.EMPTY)
    if len(coords) == 0:
        return None
    return coords.mean(axis=0)


def get_current_radius(grid, centroid):
    """球体当前半径 (最远 cell 距质心距离)"""
    coords = np.argwhere(grid != CellType.EMPTY)
    if len(coords) == 0:
        return 0
    return np.linalg.norm(coords - centroid, axis=1).max()


def shuffle_inward(grid, p, step):
    """每 N 步执行一次: 外围 cell 随机向内移动 1 体素

    仅移动非治疗相关的稳定 cell (NORMAL/CANCER/DORMANT),
    保留 VESSEL/DYING_* 不动 (避免破坏血管和治疗计数).
    """
    if not p.USE_SHUFFLE_INWARD:
        return grid
    if step % p.SHUFFLE_EVERY_N != 0:
        return grid

    centroid = get_centroid(grid)
    if centroid is None:
        return grid
    r_max = get_current_radius(grid, centroid)

    # 找可移动 cell (外围, 半径 > 0.7 * r_max)
    candidates_mask = (grid == CellType.CANCER) | (grid == CellType.NORMAL) | (grid == CellType.DORMANT)
    if not np.any(candidates_mask):
        return grid

    coords = np.argwhere(candidates_mask)
    dists = np.linalg.norm(coords - centroid, axis=1)
    r_threshold = 0.7 * r_max
    outer_mask = dists > r_threshold
    if not np.any(outer_mask):
        return grid
    outer_coords = coords[outer_mask]

    # 按概率 0.1 抽样
    n_outer = len(outer_coords)
    rand_sel = np.random.random(n_outer) < p.SHUFFLE_PROB
    moving_coords = outer_coords[rand_sel]
    if len(moving_coords) == 0:
        return grid

    # 对每个移动 cell, 计算向内方向 (指向质心), 沿该方向 1 步找 EMPTY
    for c in moving_coords:
        direction = centroid - c
        norm = np.linalg.norm(direction)
        if norm < 0.1:
            continue
        unit = direction / norm
        new_pos_float = c + unit
        new_pos = np.round(new_pos_float).astype(int)
        # 边界检查
        if any(new_pos[i] < 0 or new_pos[i] >= grid.shape[i] for i in range(grid.ndim)):
            continue
        new_pos = tuple(new_pos)
        old_pos = tuple(c)
        if grid[new_pos] == CellType.EMPTY and grid[old_pos] != CellType.EMPTY:
            ct = grid[old_pos]
            grid[new_pos] = ct
            grid[old_pos] = CellType.EMPTY
    return grid
