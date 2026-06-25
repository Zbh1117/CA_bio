"""阶段 C5: Sobol 全局敏感度分析"""
import os, json
import tempfile
import numpy as np
from tumor_ca import TumorCA, Params, Constants

DEFAULT_STEP_HOURS = Constants().STEP_HOURS
SOBOL_TMP_DIR = os.path.join(tempfile.gettempdir(), 'tumor_ca_sobol')

# 17 个关键参数 + 范围
PROBLEM = {
    'num_vars': 8,
    'names': [
        'K_N', 'K_T',
        'NT1', 'CT1',
        'CHEMO_EMAX_K', 'CHEMO_IC50', 'OER_MAX',
        'HT_BETA'
    ],
    'bounds': [
        [0.01, 0.2], [0.01, 0.2],
        [0.10, 0.40], [0.01, 0.08],
        [0.5, 3.0], [0.05, 0.5], [2.0, 3.5],
        [0.0001, 0.002],
    ]
}


def run_one(params_values_row, baseline='combo', step_hours=DEFAULT_STEP_HOURS):
    """单次实验 - 跑 combo 场景, 返回最终肿瘤负荷。"""
    p = Params()
    for k, v in zip(PROBLEM['names'], params_values_row):
        setattr(p, k, float(v))
    if baseline == 'combo':
        p.CHEMO_ENABLED = True
        p.HT_ENABLED = True
    elif baseline == 'ht':
        p.HT_ENABLED = True
    elif baseline == 'chemo':
        p.CHEMO_ENABLED = True
    ca = TumorCA(params=p, seed=42, step_hours=step_hours)
    history, _ = ca.run(verbose=False, out_dir=SOBOL_TMP_DIR)
    # 指标: 最终肿瘤负荷 (cancer + dormant + dying)
    final = history[-1]
    return final['cancer'] + final['dormant'] + final['dying_chemo'] + final['dying_ht']


def run_sobol(scenario='combo', N=64, out_dir='./sobol_output', step_hours=DEFAULT_STEP_HOURS):
    """Sobol 主函数, 默认与主模型一致使用 6h 主时间步。"""
    from SALib.sample import saltelli
    from SALib.analyze import sobol

    os.makedirs(out_dir, exist_ok=True)
    print(f"[Sobol] scenario={scenario}, N={N} -> 总样本数 {17*(2*N+2)}")
    param_values = saltelli.sample(PROBLEM, N, calc_second_order=False)
    Y = np.zeros(param_values.shape[0])
    for i, row in enumerate(param_values):
        Y[i] = run_one(row, baseline=scenario, step_hours=step_hours)
        if (i+1) % 200 == 0:
            print(f"  [Sobol] {i+1}/{len(param_values)} done  Y_mean={Y[:i+1].mean():.1f}")
    np.save(f"{out_dir}/sobol_Y_{scenario}.npy", Y)
    np.save(f"{out_dir}/sobol_X_{scenario}.npy", param_values)
    Si = sobol.analyze(PROBLEM, Y, calc_second_order=False, print_to_console=False)
    # 保存 Si 结果
    result = {
        'names': PROBLEM['names'],
        'S1': Si['S1'].tolist(),
        'S1_conf': Si['S1_conf'].tolist(),
        'ST': Si['ST'].tolist(),
        'ST_conf': Si['ST_conf'].tolist(),
        'step_hours': step_hours,
    }
    with open(f"{out_dir}/sobol_result_{scenario}.json", 'w') as f:
        json.dump(result, f, indent=2)
    return result


def load_sobol(out_dir, scenario):
    with open(f"{out_dir}/sobol_result_{scenario}.json") as f:
        return json.load(f)
