"""阶段 C6: 校准-验证分离流水线"""
import os, json
import tempfile
import numpy as np
from scipy.optimize import differential_evolution
from tumor_ca import TumorCA, Params, Constants

DEFAULT_STEP_HOURS = Constants().STEP_HOURS
CALIB_TMP_DIR = os.path.join(tempfile.gettempdir(), 'tumor_ca_calib')


def run_simulation(params, seed=42, step_hours=DEFAULT_STEP_HOURS):
    p = Params()
    for k, v in params.items():
        if hasattr(p, k):
            setattr(p, k, v)
    ca = TumorCA(params=p, seed=seed, step_hours=step_hours)
    history, _ = ca.run(verbose=False, out_dir=CALIB_TMP_DIR)
    return history


def ht_calib_loss(x, p, calib_data, seed=42):
    """x = [HT_ALPHA0, HT_BETA, HT_PLATEAU]"""
    p.HT_ALPHA0, p.HT_BETA, p.HT_PLATEAU = x
    p.HT_ENABLED = True
    p.CHEMO_ENABLED = False
    p.N_STEPS = 60
    hist = run_simulation(vars(p), seed=seed, step_hours=DEFAULT_STEP_HOURS)
    pred = np.array([h['cancer']+h['dormant']+h['dying_chemo']+h['dying_ht'] for h in hist])
    obs = np.array(calib_data)
    # 对齐长度
    L = min(len(pred), len(obs))
    return float(np.mean((pred[:L] - obs[:L])**2))


def run_ht_calibration(calib_240, valid_80, valid_40, out_dir='./calib_output'):
    """阶段 B2 标定 - 用 240 CEM43 数据反演 HT_ALPHA0/BETA/PLATEAU"""
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Calib] 目标: 反演 HT_ALPHA0/BETA/PLATEAU")
    print(f"  标定集: 240 CEM43, 长度 {len(calib_240)}")
    print(f"  验证集: 80/40 CEM43, 长度 {len(valid_80)}/{len(valid_40)}")

    p = Params()
    # 统一使用与主模型一致的 6h 主时间步。
    # 当前 calibration 例程仍按 HT_DURATION 的步数做扫描, 但不再混用 1h 与 6h 时标。
    p.HT_ENABLED = True
    p.HT_START = 0
    p.HT_DURATION = 60
    p.N_STEPS = 60

    bounds = [(0.01, 0.30), (0.0001, 0.005), (0.001, 0.10)]
    res = differential_evolution(
        ht_calib_loss, bounds, args=(p, calib_240, 42),
        maxiter=10, seed=42, tol=1e-3, polish=False
    )
    best = {'HT_ALPHA0': float(res.x[0]), 'HT_BETA': float(res.x[1]), 'HT_PLATEAU': float(res.x[2])}
    print(f"[Calib] 最优参数: {best}")
    print(f"[Calib] loss={res.fun:.1f}")

    # 验证: 用相同参数, 缩短 duration 模拟 80 / 40 CEM43
    valid_results = {}
    for label, target_cem, dur in [('80', 80, 20), ('40', 40, 10)]:
        p_v = Params()
        p_v.HT_ENABLED = True
        p_v.HT_START = 0
        p_v.HT_DURATION = dur
        p_v.HT_ALPHA0 = best['HT_ALPHA0']
        p_v.HT_BETA = best['HT_BETA']
        p_v.HT_PLATEAU = best['HT_PLATEAU']
        p_v.N_STEPS = 60
        hist = run_simulation(vars(p_v), seed=42, step_hours=DEFAULT_STEP_HOURS)
        pred = [h['cancer']+h['dormant']+h['dying_chemo']+h['dying_ht'] for h in hist]
        valid_results[label] = pred

    out = {
        'best_params': best,
        'calib_loss': float(res.fun),
        'valid_results': valid_results,
        'step_hours': DEFAULT_STEP_HOURS,
    }
    with open(f"{out_dir}/ht_calib_result.json", 'w') as f:
        json.dump(out, f, indent=2, default=float)
    return out
