"""热疗模块: CEM43 + AlphaR + Pearce2019 (2D/3D 通用)

阶段 F: 支持任意 sub-step 精度 (HT_SUBSTEP_MIN), 默认 6 min/step
- 在 HT 段内, 每 step 累积 6h 真实 CEM43 (47°C 下 1 step ≈ 5358 CEM43)
- HT_DURATION 仍是步数, 但当需要更细时间精度 (如 47°C 15 min) 时,
  请设置 HT_SUBSTEP_MIN=15 并将 STEP_HOURS 调为 6 min

注: Brüningk 2019 HT 标定 47°C×15 min = 240 CEM43, 需 sub-stepping.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from ..core.enums import CellType, CellPhase


def update_temperature(temperature, cem43, p, c, step, active_minutes=None):
    if not p.HT_ENABLED:
        return temperature, cem43, 0.0
    on = p.HT_START <= step < p.HT_START + p.HT_DURATION
    if on:
        temperature.fill(p.HT_TEMP)
    else:
        temperature += (p.HT_AMBIENT - temperature) * 0.3
    temperature[:] = gaussian_filter(temperature, sigma=p.HT_DIFF_SIGMA, mode='nearest')
    if p.CEM43_R_FORMULA == "pearce2019" or p.USE_PEARCE_R:
        R_arr = 0.42 * np.exp(0.0041 * temperature)
    else:
        R_arr = np.where(temperature >= 43.0, p.CEM43_R_AT_43, p.CEM43_R_BELOW_43)
    if on:
        # 阶段 F: 物理正确的 CEM43 累加
        # CEM43 = t_min × R^(43-T)
        # 默认按整个主时间步累加; 若提供 active_minutes, 则只累加该主步内的真实治疗分钟数
        substep = max(0.1, p.HT_SUBSTEP_MIN)
        total_minutes = c.STEP_HOURS * 60.0 if active_minutes is None else float(active_minutes)
        n_substeps = int(round(total_minutes / substep))
        if n_substeps < 1:
            n_substeps = 1
        delta_per_min = R_arr ** (43.0 - temperature)
        cem43 += delta_per_min * substep * n_substeps
    return temperature, cem43, float(np.mean(cem43))


def survival_fraction(t43, phase, p):
    if t43 < 0.1:
        return 1.0
    gamma = p.HT_GAMMA_G0 if phase == CellPhase.G0 else p.HT_GAMMA_CYCLING
    DT = p.HT_ALPHA0 / (2 * p.HT_BETA) if p.HT_BETA > 0 else 999
    if t43 <= DT:
        exponent = -gamma * p.HT_BETA * t43**2
    else:
        exponent = -gamma * (p.HT_ALPHA0 * t43 - p.HT_ALPHA0**2 / (4 * p.HT_BETA))
    s = float(np.exp(exponent))
    return max(s, p.HT_PLATEAU)
