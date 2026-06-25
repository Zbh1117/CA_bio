"""实验运行入口 - 阶段 C 模块化: 配置驱动"""
import os, json
import numpy as np
from tumor_ca import TumorCA, Params, Constants

DEFAULT_STEP_HOURS = Constants().STEP_HOURS


def run_one(name, params, seed=42, out_dir='./out', verbose=False, step_hours=DEFAULT_STEP_HOURS):
    p = Params()
    for k, v in params.items():
        if hasattr(p, k):
            setattr(p, k, v)
    ca = TumorCA(params=p, seed=seed, step_hours=step_hours)
    history, snaps = ca.run(verbose=verbose, out_dir=out_dir)
    return history, snaps


# 标准 5 组实验配置
STANDARD_EXPERIMENTS = {
    'Baseline': {},
    'Chemo_Emax': {'CHEMO_ENABLED': True, 'CHEMO_MODEL': 'emax'},
    'Chemo_LQ':   {'CHEMO_ENABLED': True, 'CHEMO_MODEL': 'lq'},
    'Hyperthermia': {'HT_ENABLED': True, 'HT_TEMP': 47.0,
                     'CEM43_R_FORMULA': 'constant', 'HT_DURATION': 10},
    'Combination': {'CHEMO_ENABLED': True, 'CHEMO_MODEL': 'emax',
                    'HT_ENABLED': True, 'HT_TEMP': 47.0,
                    'CEM43_R_FORMULA': 'constant', 'HT_DURATION': 10,
                    'THERMAL_CHEMO_KAPPA': 0.02},
}


def run_all_seeds(seeds=[42, 7, 2024], out_root='./output', step_hours=DEFAULT_STEP_HOURS):
    """v4: 多 seed 取平均, 默认与主模型一致使用 6h 主时间步。"""
    os.makedirs(out_root, exist_ok=True)
    results = {}
    for name, params in STANDARD_EXPERIMENTS.items():
        per_seed = []
        for s in seeds:
            od = f"{out_root}/{name}/seed{s}"
            h, _ = run_one(name, params, seed=s, out_dir=od, step_hours=step_hours)
            per_seed.append(h)
        results[name] = per_seed
        # 保存聚合
        agg = aggregate_seeds(per_seed)
        with open(f"{out_root}/{name}/agg.json", 'w') as f:
            json.dump(agg, f, indent=2, default=float)
    return results


def aggregate_seeds(per_seed):
    """对 3 seed 取均值/标准差"""
    L = max(len(h) for h in per_seed)
    keys = ['normal', 'cancer', 'dormant', 'dying_chemo', 'dying_ht',
            'vessel', 'o2_mean', 'o2_min', 'o2_mmhg_mean',
            'chemo_mean', 'cem43_max', 'cem43_mean']
    agg = {'steps': list(range(L)), 'mean': {}, 'std': {}}
    for k in keys:
        arr = np.full((len(per_seed), L), np.nan)
        for i, h in enumerate(per_seed):
            for j, e in enumerate(h):
                arr[i, j] = e[k]
        agg['mean'][k] = np.nanmean(arr, axis=0).tolist()
        agg['std'][k] = np.nanstd(arr, axis=0).tolist()
    return agg
