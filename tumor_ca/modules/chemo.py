"""化疗模块: Emax/Hill + LQ + OER (2D/3D 通用)"""
import numpy as np
from scipy.ndimage import gaussian_filter
from ..core.enums import CellType, CellPhase


def update_chemo_field(chemo, grid, p, step):
    if not p.CHEMO_ENABLED:
        return chemo
    on = p.CHEMO_START <= step < p.CHEMO_START + p.CHEMO_DURATION
    if on:
        chemo[grid == CellType.VESSEL] = p.CHEMO_CONC
        # 边界源: 对所有维度边界
        for ax in range(chemo.ndim):
            sl = [slice(None)] * chemo.ndim
            sl[ax] = 0; chemo[tuple(sl)] = np.maximum(chemo[tuple(sl)], p.CHEMO_CONC * 0.5)
            sl[ax] = -1; chemo[tuple(sl)] = np.maximum(chemo[tuple(sl)], p.CHEMO_CONC * 0.5)
    chemo[:] = gaussian_filter(chemo, sigma=p.CHEMO_DIFF_SIGMA, mode='constant')
    chemo *= p.CHEMO_DECAY
    chemo[grid == CellType.CANCER] *= 0.96
    np.clip(chemo, 0, 10, out=chemo)
    return chemo


def compute_oer(o2_normalized, p, c):
    """OER (氧增比): Brüningk 2019 Eq.3 分段函数 (USE_OER_CONTINUOUS=True)
    
    OER(PO2) = 1                if PO2 > 11 mmHg
             = 3 - 2·PO2/11    if PO2 ≤ 11 mmHg
    """
    po2_mmhg = o2_normalized * c.P_VESSEL_MMHG
    if not p.USE_OER_CONTINUOUS:
        # 旧: 常数
        if po2_mmhg >= p.PO2_NORMOXIC_MMHG:
            return 1.0
        return 1.0 + (p.OER_MAX - 1.0) * (p.PO2_NORMOXIC_MMHG - po2_mmhg) / p.PO2_NORMOXIC_MMHG
    # v8: 连续分段
    return np.where(po2_mmhg > p.PO2_NORMOXIC_MMHG,
                    1.0,
                    p.OER_MAX - (p.OER_MAX - 1.0) * po2_mmhg / p.PO2_NORMOXIC_MMHG)


def gamma_chemo(phase, p):
    if phase == CellPhase.S: return p.GAMMA_S
    if phase == CellPhase.G0: return p.GAMMA_G0
    return p.GAMMA_G1G2M


def survival_fraction(drug_conc, o2_val, phase, p, c, cem43_avg=0):
    if drug_conc < 0.01:
        return 1.0
    oer = compute_oer(o2_val, p, c)
    d_eff = drug_conc / oer
    gamma = gamma_chemo(phase, p)
    potentiation = 1.0
    if p.HT_ENABLED and cem43_avg > 0:
        potentiation = 1.0 + p.THERMAL_CHEMO_KAPPA * cem43_avg
    if p.CHEMO_MODEL == "emax":
        ratio = (d_eff / p.CHEMO_IC50) ** p.CHEMO_EMAX_H
        exponent = -gamma * potentiation * p.CHEMO_EMAX_K * ratio / (1.0 + ratio)
    else:
        exponent = -gamma * potentiation * (p.CHEMO_ALPHA * d_eff + p.CHEMO_BETA * d_eff**2)
    return float(np.exp(exponent))
