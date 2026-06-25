"""血管新生 (2D/3D 通用)"""
import numpy as np
from scipy.ndimage import gaussian_filter
from ..core.enums import CellType


def update_vegf(vegf, grid, o2, p):
    hypoxic = (((grid == CellType.CANCER) | (grid == CellType.DORMANT)) & (o2 < p.CT2))
    vegf[hypoxic] += p.VEGF_SECRETE
    vegf *= p.VEGF_DECAY
    if np.max(vegf) > 0.005:
        vegf[:] = gaussian_filter(vegf, sigma=p.VEGF_DIFF_SIGMA, mode='constant')
    return vegf


def angiogenesis(grid, vegf, p):
    candidates = (vegf > p.ANGIO_THRESHOLD) & (grid == CellType.EMPTY)
    if not np.any(candidates):
        return grid
    coords = np.argwhere(candidates)
    n = min(p.MAX_NEW_VESSELS, len(coords))
    chosen = coords[np.random.choice(len(coords), n, replace=False)]
    for c in chosen:
        idx = tuple(c)
        grid[idx] = CellType.VESSEL
    return grid
