"""细胞类型 + 周期 + 邻域 (2D/3D 统一)"""
import numpy as np

class CellType:
    EMPTY = 0
    NORMAL = 1
    CANCER = 2
    DORMANT = 3
    DEAD = 4
    VESSEL = 5
    DYING_CHEMO = 6
    DYING_HT = 7

class CellPhase:
    G1 = 0; S = 1; G2 = 2; M = 3; G0 = 4

# 2D Moore (8 邻居)
NEIGHBORS_2D = [(-1,0),(1,0),(0,-1),(0,1),
                (-1,-1),(-1,1),(1,-1),(1,1)]

# 3D Moore (26 邻居) - 立方 27 格 - 自身
def make_neighbors_3d():
    out = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                out.append((dx, dy, dz))
    return out
NEIGHBORS_3D = make_neighbors_3d()


def neighbors_for(dim):
    if dim == 2: return NEIGHBORS_2D
    if dim == 3: return NEIGHBORS_3D
    raise ValueError(f"unsupported dim={dim}")
