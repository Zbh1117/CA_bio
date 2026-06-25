"""Helmholtz 氧气求解器 - 2D/3D 通用 (阶段 C1 实施)"""
import numpy as np
from ..core.enums import CellType, neighbors_for


def solve_oxygen_2d(grid, o2, p):
    """原 2D Jacobi 求解"""
    S = p.GRID_SIZE
    k = np.zeros((S, S))
    k[grid == CellType.NORMAL] = p.K_N
    k[(grid == CellType.CANCER) | (grid == CellType.DORMANT)] = p.K_T
    k[(grid == CellType.DYING_CHEMO) | (grid == CellType.DYING_HT)] = p.K_T * 0.3
    denom = 4 * p.D_P + k
    denom[denom == 0] = 1
    vessel = (grid == CellType.VESSEL)
    o2.fill(0.02)
    o2[vessel] = p.P_VESSEL
    for it in range(p.O2_MAX_ITER):
        o2_old = o2.copy()
        nb = np.zeros_like(o2)
        nb[1:-1, 1:-1] = (o2[2:, 1:-1] + o2[:-2, 1:-1] + o2[1:-1, 2:] + o2[1:-1, :-2])
        nb[0, 1:-1] = o2[0, 1:-1] + o2[1, 1:-1] + o2[0, 2:] + o2[0, :-2]
        nb[-1, 1:-1] = o2[-1, 1:-1] + o2[-2, 1:-1] + o2[-1, 2:] + o2[-1, :-2]
        nb[1:-1, 0] = o2[2:, 0] + o2[:-2, 0] + o2[1:-1, 0] + o2[1:-1, 1]
        nb[1:-1, -1] = o2[2:, -1] + o2[:-2, -1] + o2[1:-1, -2] + o2[1:-1, -1]
        nb[0, 0] = o2[0, 0] + o2[1, 0] + o2[0, 0] + o2[0, 1]
        nb[0, -1] = o2[0, -1] + o2[1, -1] + o2[0, -2] + o2[0, -1]
        nb[-1, 0] = o2[-1, 0] + o2[-2, 0] + o2[-1, 0] + o2[-1, 1]
        nb[-1, -1] = o2[-1, -1] + o2[-2, -1] + o2[-1, -2] + o2[-1, -1]
        o2[:] = p.D_P * nb / denom
        o2[vessel] = p.P_VESSEL
        if it % 50 == 0 and np.max(np.abs(o2 - o2_old)) < p.O2_TOL:
            break
    return o2


def solve_oxygen_3d(grid, o2, p):
    """3D Helmholtz 求解 - 6 邻接 (von Neumann) 模板, 向量化"""
    S = p.GRID_SIZE
    k = np.zeros((S, S, S))
    k[grid == CellType.NORMAL] = p.K_N
    k[(grid == CellType.CANCER) | (grid == CellType.DORMANT)] = p.K_T
    k[(grid == CellType.DYING_CHEMO) | (grid == CellType.DYING_HT)] = p.K_T * 0.3
    denom = 6 * p.D_P + k  # 6 邻接 (与 2D 4 邻接的 denom=4 对应)
    denom[denom == 0] = 1
    vessel = (grid == CellType.VESSEL)
    o2.fill(0.02)
    o2[vessel] = p.P_VESSEL
    for it in range(p.O2_MAX_ITER):
        o2_old = o2.copy()
        nb = np.zeros_like(o2)
        # 6 邻接
        nb[1:-1, :, :] += o2[:-2, :, :]
        nb[:-2, :, :] += o2[1:-1, :, :]
        nb[:, 1:-1, :] += o2[:, :-2, :]
        nb[:, :-2, :] += o2[:, 1:-1, :]
        nb[:, :, 1:-1] += o2[:, :, :-2]
        nb[:, :, :-2] += o2[:, :, 1:-1]
        o2[:] = p.D_P * nb / denom
        o2[vessel] = p.P_VESSEL
        if it % 20 == 0 and np.max(np.abs(o2 - o2_old)) < p.O2_TOL:
            break
    return o2


def solve_oxygen(grid, o2, p):
    """维度自适应入口"""
    if grid.ndim == 2:
        return solve_oxygen_2d(grid, o2, p)
    if grid.ndim == 3:
        return solve_oxygen_3d(grid, o2, p)
    raise ValueError(f"unsupported ndim={grid.ndim}")
