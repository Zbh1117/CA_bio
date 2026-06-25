"""放疗 RT 模块 (Brüningk 2019 Eq.2 + Fig.1)

实现:
1. RT 增殖依赖性死亡: S_RT = exp(-γ·(α·d_OER + β·d_OER²))
2. mitotic death 延迟: 细胞标 dying 后, 每次尝试分裂时按 p_mitoticDeath 死亡
3. 两段 p_mitoticDeath: t < t_delayRT 时 < 0.5 (净生长), t > t_delayRT 时 > 0.5 (净收缩)
"""
import numpy as np
from ..core.enums import CellType, CellPhase
from .chemo import compute_oer, gamma_chemo


def _coerce_rtht_context(rtht_context):
    if not rtht_context:
        return {
            'ht_synergy_memory': 0.0,
            'ht_stress_memory': 0.0,
        }
    return {
        'ht_synergy_memory': float(rtht_context.get('ht_synergy_memory', 0.0)),
        'ht_stress_memory': float(rtht_context.get('ht_stress_memory', 0.0)),
    }


def effective_rtht_synergy(p, rtht_context=None):
    """Return the effective RTHT synergy gate after optional M2 protection."""
    if not p.USE_RTHT_SYNERGY:
        return 0.0

    ctx = _coerce_rtht_context(rtht_context)
    synergy_memory = max(0.0, ctx['ht_synergy_memory'])
    protection = 0.0
    if p.USE_HT_STRESS_MEMORY:
        protection = min(1.0, max(0.0, ctx['ht_stress_memory']) * p.HT_STRESS_RT_PROTECTION_MAX)
    return max(0.0, synergy_memory * (1.0 - protection))


def effective_rt_lq_params(p, rtht_context=None):
    """Return RT alpha/beta with optional v10 RTHT gating."""
    alpha_eff = float(p.RT_ALPHA)
    beta_eff = float(p.RT_BETA)
    synergy_eff = effective_rtht_synergy(p, rtht_context)
    if synergy_eff <= 0.0:
        return alpha_eff, beta_eff

    alpha_eff *= 1.0 + p.RTHT_SYNERGY_ALPHA_MAX * synergy_eff
    beta_eff *= 1.0 + p.RTHT_SYNERGY_BETA_MAX * synergy_eff
    return alpha_eff, beta_eff


def effective_mitotic_death_prob(p, hours_since_rt, rtht_context=None):
    """Return mitotic-death probability with optional RTHT repair-inhibition boost."""
    base = (p.P_MITOTIC_DEATH_LT_DELAY if hours_since_rt < p.T_DELAY_RT_HOURS
            else p.P_MITOTIC_DEATH_GT_DELAY)
    synergy_eff = effective_rtht_synergy(p, rtht_context)
    if synergy_eff <= 0.0 or p.RTHT_SYNERGY_MITOTIC_MAX <= 0.0:
        return float(base)
    boosted = base + (1.0 - base) * p.RTHT_SYNERGY_MITOTIC_MAX * synergy_eff
    return float(min(1.0, max(base, boosted)))


def apply_rt(grid, o2, cell_phase, dying_rt_mask, p, c, step, hours_since_rt, rtht_context=None):
    """对所有 CANCER/NORMAL cell 应用 RT 杀伤

    在 RT_TIME_HOURS 时刻施加, 立即计算 surviving fraction, 把 1-S_RT 的 cell 标 dying (延迟死亡)

    返回更新后的 dying_rt_mask
    """
    if not p.RT_ENABLED or p.RT_DOSE_GY <= 0:
        return dying_rt_mask
    if step != p.RT_TIME_HOURS:
        return dying_rt_mask

    cancer_mask = (grid == CellType.CANCER) | (grid == CellType.DORMANT)
    if not np.any(cancer_mask):
        return dying_rt_mask

    n_cells = cancer_mask.sum()
    if n_cells == 0:
        return dying_rt_mask

    # 对每个 cancer cell 计算 S_RT
    cancer_coords = np.argwhere(cancer_mask)
    for c_coord in cancer_coords:
        idx = tuple(c_coord)
        po2_norm = float(o2[idx])
        phase = cell_phase[idx]
        # OER
        oer = float(compute_oer(po2_norm, p, c))
        d_oer = p.RT_DOSE_GY / oer
        # γ (cell cycle weight)
        gamma = gamma_chemo(phase, p)
        # LQ
        rt_alpha_eff, rt_beta_eff = effective_rt_lq_params(p, rtht_context)
        exponent = -gamma * (rt_alpha_eff * d_oer + rt_beta_eff * d_oer**2)
        s_rt = float(np.exp(exponent))
        # 随机决定 dying
        if np.random.random() > s_rt:
            dying_rt_mask[idx] = True
    return dying_rt_mask


def check_mitotic_death(dying_rt_mask, cell_phase, p, hours_since_rt, rtht_context=None):
    """mitotic 死亡: dying cell 每次尝试分裂时, 按 p_mitoticDeath 死亡

    两段式: t < t_delayRT 时 < 0.5 (净生长), t > t_delayRT 时 > 0.5 (净收缩)
    """
    if not p.RT_ENABLED or not np.any(dying_rt_mask):
        return np.zeros_like(dying_rt_mask, dtype=bool)

    p_mitotic = effective_mitotic_death_prob(p, hours_since_rt, rtht_context)
    # 仅对处于 M/G2 期 (分裂中) 的 dying cell 抽样
    in_division = (cell_phase == CellPhase.M) | (cell_phase == CellPhase.G2)
    candidates = dying_rt_mask & in_division
    if not np.any(candidates):
        return np.zeros_like(dying_rt_mask, dtype=bool)

    death_roll = np.random.random(dying_rt_mask.shape) < p_mitotic
    return candidates & death_roll
