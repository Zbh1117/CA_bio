"""细胞周期状态机 (维度无关)"""
import numpy as np
from ..core.enums import CellPhase, CellType


def init_cell_cycle(cell_timer, cell_phase, grid, p):
    cancer_mask = (grid == CellType.CANCER)
    n = int(np.sum(cancer_mask))
    if n > 0:
        cell_timer[cancer_mask] = np.random.randint(0, p.CELL_CYCLE_LENGTH, size=n)
        update_phase_array(cell_timer, cell_phase, cancer_mask, p)


def update_phase_array(cell_timer, cell_phase, mask, p):
    if mask is None or not np.any(mask):
        return
    progress = cell_timer[mask].astype(float) / p.CELL_CYCLE_LENGTH
    phases = np.full(int(np.sum(mask)), CellPhase.G1, dtype=np.int8)
    phases[progress >= p.PHASE_G1_END] = CellPhase.S
    phases[progress >= p.PHASE_S_END] = CellPhase.G2
    phases[progress >= p.PHASE_G2_END] = CellPhase.M
    cell_phase[mask] = phases
