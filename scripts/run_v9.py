"""
v9 主复现脚本 — 阶段 G (HT 改进 + 大 grid + RTHT 组合)
======================================================
改进项 (基于 v8 评估报告):
  v9-1: 升级 3D grid 到 100³ (默认) / 200³ (可选), 匹配 BR19 标定
  v9-2: RTHT 组合治疗 (2 Gy + 40/80/160 CEM43), 匹配 BR19 Fig.6 bottom
  v9-3: DHT 主动吞噬 (P_CLEAR_DHT_HT=0.025) + surviving cells re-oxygenation
  v9-4: HT 评估再跑 (4 治疗组 R² 应提升)

输出: 6+ 张论文级图 + JSON 数据 + 完整评估报告

运行: cd scripts && python run_v9.py
"""
import os, sys, json, time, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from tumor_ca import TumorCA, Params, CellType

# ============== 全局参数 ==============
def steps_between_days(day0, day1, days_per_step, *, inclusive=False):
    steps = int(round((day1 - day0) / days_per_step))
    return steps + 1 if inclusive else steps


STEP_HOURS_NORMAL = 6.0
DAYS_PER_STEP = STEP_HOURS_NORMAL / 24
SIM_T0_DAY = 3.0
TREAT_DAY = 4
TREAT_STEP = steps_between_days(SIM_T0_DAY, TREAT_DAY, DAYS_PER_STEP)  # 4
TOTAL_DAYS = 25
# Include the terminal day so day 25.0 lands on an actual simulated sample.
N_STEPS = steps_between_days(SIM_T0_DAY, TOTAL_DAYS, DAYS_PER_STEP, inclusive=True)  # 89
OBS_DAYS = [4, 7, 11, 14, 18, 21, 25]
OBS_STEPS = [steps_between_days(SIM_T0_DAY, d, DAYS_PER_STEP) for d in OBS_DAYS]

OBS_CONTROL_UM = []
OBS_HT_240CEM_UM = []
OBS_HT_80CEM_UM = []
OBS_HT_40CEM_UM = []
OBS_RT2GY_UM = []
OBS_RTHT_40CEM_UM = []
OBS_RTHT_80CEM_UM = []
OBS_RTHT_160CEM_UM = []
OBS_SEM_UM = [None] * len(OBS_DAYS)

OBS_DATA_CSV = None
OBS_METADATA = {}
OBS_GROUP_SOURCE = {
    'Control': 'Control',
    'HT 40 CEM43': '40 CEM43',
    'HT 80 CEM43': '80 CEM43',
    'HT 240 CEM43': '240 CEM43',
    '2 Gy RT only': '2 Gy',
    '2 Gy + 40 CEM43': '2 Gy + 40 CEM43',
    '2 Gy + 80 CEM43': '2 Gy + 80 CEM43',
    '2 Gy + 160 CEM43': '2 Gy + 160 CEM43',
}

OUT = str(PROJECT_ROOT / 'tumor_ca_v9_output')


def ensure_out_dir():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def _candidate_obs_csv_paths():
    sentinel = Path('data') / 'literature' / 'bruningk2019' / 'extracted' / 'all_points.csv'
    candidates = []
    env_csv = os.environ.get('TUMOR_CA_BR19_DATA_CSV')
    env_dir = os.environ.get('TUMOR_CA_BR19_DATA_DIR')
    if env_csv:
        candidates.append(Path(env_csv))
    if env_dir:
        candidates.append(Path(env_dir) / 'all_points.csv')
    candidates.append(PROJECT_ROOT / sentinel)
    candidates.append(Path.cwd() / sentinel)
    try:
        desktop_root = PROJECT_ROOT.parents[2]
        candidates.append(desktop_root / '裁剪工具' / sentinel)
    except IndexError:
        pass

    seen = set()
    unique = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _resolve_obs_csv(obs_csv=None):
    if obs_csv:
        path = Path(obs_csv)
        if not path.exists():
            raise FileNotFoundError(f'Observation CSV not found: {path}')
        return path
    for path in _candidate_obs_csv_paths():
        if path.exists():
            return path
    searched = '\n'.join(f'  - {p}' for p in _candidate_obs_csv_paths())
    raise FileNotFoundError(
        'Could not locate BR19 digitized observation CSV.\n'
        'You can pass --obs-csv or set TUMOR_CA_BR19_DATA_CSV.\n'
        f'Searched:\n{searched}'
    )


def _parse_optional_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return float(text)


def _resample_series(raw_days, raw_values, target_days):
    x = np.array(raw_days, dtype=float)
    y = np.array(raw_values, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    return np.interp(np.array(target_days, dtype=float), x, y)


def configure_observations(obs_csv=None):
    global OBS_DATA_CSV, OBS_METADATA
    global OBS_CONTROL_UM, OBS_HT_240CEM_UM, OBS_HT_80CEM_UM, OBS_HT_40CEM_UM
    global OBS_RT2GY_UM, OBS_RTHT_40CEM_UM, OBS_RTHT_80CEM_UM, OBS_RTHT_160CEM_UM

    obs_path = _resolve_obs_csv(obs_csv)
    grouped = {}
    with obs_path.open('r', newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            treatment = row['treatment_group']
            grouped.setdefault(treatment, []).append(
                {
                    'x_day': float(row['x_day']),
                    'y_diameter_um': float(row['y_diameter_um']),
                    'y_sem_um': _parse_optional_float(row.get('y_sem_um')),
                }
            )

    metadata = {}
    for group_name, source_group in OBS_GROUP_SOURCE.items():
        if source_group not in grouped:
            raise KeyError(f'Missing treatment_group={source_group!r} in {obs_path}')
        rows = sorted(grouped[source_group], key=lambda item: item['x_day'])
        raw_days = [row['x_day'] for row in rows]
        raw_um = [row['y_diameter_um'] for row in rows]
        raw_sem = [row['y_sem_um'] for row in rows]
        sampled_um = [round(float(v), 3) for v in _resample_series(raw_days, raw_um, OBS_DAYS)]
        if any(v is not None for v in raw_sem):
            sampled_sem = [
                round(float(v), 3)
                for v in _resample_series(
                    raw_days,
                    [0.0 if v is None else v for v in raw_sem],
                    OBS_DAYS,
                )
            ]
        else:
            sampled_sem = [None] * len(OBS_DAYS)
        metadata[group_name] = {
            'source_group': source_group,
            'source_file': str(obs_path),
            'target_days': list(OBS_DAYS),
            'target_um': sampled_um,
            'target_sem_um': sampled_sem,
            'raw_days': [round(float(v), 3) for v in raw_days],
            'raw_um': [round(float(v), 3) for v in raw_um],
            'resample_method': 'piecewise_linear_clamped',
        }

    OBS_DATA_CSV = str(obs_path)
    OBS_METADATA = metadata
    OBS_CONTROL_UM = metadata['Control']['target_um']
    OBS_HT_40CEM_UM = metadata['HT 40 CEM43']['target_um']
    OBS_HT_80CEM_UM = metadata['HT 80 CEM43']['target_um']
    OBS_HT_240CEM_UM = metadata['HT 240 CEM43']['target_um']
    OBS_RT2GY_UM = metadata['2 Gy RT only']['target_um']
    OBS_RTHT_40CEM_UM = metadata['2 Gy + 40 CEM43']['target_um']
    OBS_RTHT_80CEM_UM = metadata['2 Gy + 80 CEM43']['target_um']
    OBS_RTHT_160CEM_UM = metadata['2 Gy + 160 CEM43']['target_um']
    return OBS_DATA_CSV, OBS_METADATA


def ensure_observations_loaded():
    if not OBS_METADATA:
        configure_observations()
    return OBS_METADATA


def get_obs_values(group_name):
    ensure_observations_loaded()
    return OBS_METADATA[group_name]['target_um']


def get_obs_days(group_name):
    ensure_observations_loaded()
    return OBS_METADATA[group_name]['target_days']


def get_obs_sem(group_name):
    ensure_observations_loaded()
    sem = OBS_METADATA[group_name]['target_sem_um']
    return sem if any(v is not None for v in sem) else None


def plot_obs_series(ax, group_name, label, marker, color):
    xdata = get_obs_days(group_name)
    ydata = get_obs_values(group_name)
    yerr = get_obs_sem(group_name)
    if yerr is None:
        ax.scatter(
            xdata[:len(ydata)],
            ydata,
            s=70,
            marker=marker,
            facecolor='white',
            edgecolor=color,
            linewidths=2,
            zorder=5,
            label=label,
        )
        return
    ax.errorbar(
        xdata[:len(ydata)],
        ydata,
        yerr=yerr[:len(ydata)],
        fmt=marker,
        color=color,
        mfc='white',
        mec=color,
        mew=2,
        capsize=3,
        ms=8,
        label=label,
        zorder=5,
    )


# ============== 辅助函数 ==============
def diameter_from_grid(grid, voxel_um=12.0, include_dying=True):
    """直径: cancer + dormant (+dying_ht 模拟 BR19 残骸)"""
    living_mask = (grid == 2) | (grid == 3)
    if include_dying:
        dying_mask = (grid == 7) | (grid == 6)
    else:
        dying_mask = np.zeros_like(living_mask)
    coords = np.argwhere(living_mask | dying_mask)
    if len(coords) < 1:
        return 0
    centroid = coords.mean(axis=0)
    dists = np.linalg.norm(coords - centroid, axis=1)
    return float(dists.max() * 2 * voxel_um)


def diameter_live_only(grid, voxel_um=12.0):
    """仅活细胞直径 (cancer + dormant), 用于 v9 R² 主评估"""
    cancer_mask = (grid == 2) | (grid == 3)
    coords = np.argwhere(cancer_mask)
    if len(coords) < 1:
        return 0
    centroid = coords.mean(axis=0)
    dists = np.linalg.norm(coords - centroid, axis=1)
    return float(dists.max() * 2 * voxel_um)


def compute_r2(obs, pred):
    if len(obs) != len(pred) or len(obs) < 2:
        return -1.0
    obs, pred = np.array(obs), np.array(pred)
    ss_res = np.sum((obs - pred)**2)
    ss_tot = np.sum((obs - obs.mean())**2)
    if ss_tot < 1e-6:
        return -1.0
    return float(1 - ss_res / ss_tot)


def make_ht_config(cem43_target=240):
    R = 0.42 * np.exp(0.0041 * 47.0)
    R4 = R ** (43.0 - 47.0)
    duration_min = cem43_target / R4
    return {'HT_TEMP': 47.0, 'duration_min': duration_min, 'R': R}


# ============== 仿真核心 (双时间系统 + 治疗组合) ==============
def run_v9_simulation(
    cem43=None, dose_gy=None, rt_delay_steps=None,
    seed=42, grid_dim=2, grid_size=80, init_radius=None,
    use_v9_features=True,
    param_overrides=None,
):
    """v9 仿真核心
    Args:
      cem43: HT 剂量 (40/80/160/240, None=无 HT)
      dose_gy: RT 剂量 (2/5/10, None=无 RT)
      rt_delay_steps: RT 给予时间 (默认 TREAT_STEP=4)
      use_v9_features: 启用 v9 DHT 清除 + re-oxygenation
    """
    from tumor_ca.modules import spheroid as sph
    from tumor_ca.modules import chemo as chemo_mod
    from tumor_ca.modules import vasculature as vasc_mod
    from tumor_ca.modules import oxygen as ox_mod
    from tumor_ca.modules import hyperthermia as ht_mod
    from tumor_ca.modules import radiotherapy as rt_mod

    ht_enabled = cem43 is not None
    rt_enabled = dose_gy is not None
    if cem43 is not None:
        cfg = make_ht_config(cem43)
        ht_duration_min = float(cfg['duration_min'])
    else:
        ht_duration_min = 0.0
    if rt_enabled and rt_delay_steps is None:
        rt_delay_steps = TREAT_STEP
    if init_radius is None:
        init_radius = 12 if grid_dim == 2 else min(grid_size // 6, 18)

    p = Params(
        GRID_DIM=grid_dim, GRID_SIZE=grid_size, N_STEPS=N_STEPS,
        INIT_TUMOR_RADIUS=init_radius, INIT_NORMAL_FRAC=0.0,
        P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
        USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.1 if grid_dim == 2 else 0.05,
        USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
        USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True,
        # v8 HT
        HT_ENABLED=ht_enabled, HT_TEMP=47.0,
        HT_START=TREAT_STEP, HT_DURATION=1 if ht_enabled else 0,
        HT_PLATEAU=0.01, HT_GAMMA_CYCLING=0.5, HT_GAMMA_G0=0.01,
        HT_BETA=0.0002, HT_ALPHA0=0.04,
        HT_DEATH_DELAY_HOURS_MEAN=48.0, HT_DEATH_DELAY_HOURS_STD=12.0,
        HT_SUBSTEP_MIN=1.0,
        # v9 新增 (调优: 较快 DHT 清除 + 短死亡延迟 → 80/240 surviving cells 可重激活)
        USE_DHT_CLEAR=use_v9_features,
        P_CLEAR_DHT_HT=0.04 if use_v9_features else 0.0,
        USE_REOXYGENATION=use_v9_features,
        REOXY_DHT_THRESH=1500, REOXY_O2_BOOST=0.4,
        # v9 RT
        RT_ENABLED=rt_enabled, RT_DOSE_GY=dose_gy or 0.0,
        RT_ALPHA=0.3, RT_BETA=0.03,
        RT_TIME_HOURS=rt_delay_steps or 0,
        P_MITOTIC_DEATH_LT_DELAY=0.44, P_MITOTIC_DEATH_GT_DELAY=0.59,
        T_DELAY_RT_HOURS=84.0,
    )
    if param_overrides:
        for key, value in param_overrides.items():
            if not hasattr(p, key):
                raise AttributeError(f"Unknown Params field override: {key}")
            setattr(p, key, value)
        p.validate()
    ca = TumorCA(params=p, step_hours=STEP_HOURS_NORMAL, seed=seed)
    diameters = []

    for step in range(N_STEPS):
        ht_minutes_this_step = ht_duration_min if (ht_enabled and step == TREAT_STEP) else None
        ca.c.STEP_HOURS = STEP_HOURS_NORMAL
        ca.ht_delay_mean_steps = int(round(48.0 / STEP_HOURS_NORMAL))
        ca.ht_delay_std_steps = int(round(12.0 / STEP_HOURS_NORMAL))
        ca._prepare_step_environment(step)
        ca._apply_treatment_events(step, ht_minutes_this_step=ht_minutes_this_step)
        ca._update_cells()
        ca._apply_rt_mitotic_death()
        ca._advance_treatment_clocks(step)
        ca.o2 = ox_mod.solve_oxygen(ca.grid, ca.o2, ca.p)
        if use_v9_features and p.USE_REOXYGENATION:
            ca._apply_reoxygenation_boost()
        ca._stats(step)
        d = diameter_from_grid(ca.grid, include_dying=True)
        diameters.append(d)

    return diameters, ca, p


# ============== Step 1: v8→v9 HT 改进对比 ==============
def step1_v8_v9_ht_comparison():
    """v8 vs v9 HT 4 治疗组 R² 对比 (4 seeds, 2D)"""
    ensure_observations_loaded()
    ensure_out_dir()
    print("="*78)
    print("[v9 Step 1] v8→v9 HT 改进对比 (4 治疗组, 3 seeds, 2D)")
    print("="*78)

    groups = [
        ('Control', None, OBS_CONTROL_UM),
        ('HT 40 CEM43', 40, OBS_HT_40CEM_UM),
        ('HT 80 CEM43', 80, OBS_HT_80CEM_UM),
        ('HT 240 CEM43', 240, OBS_HT_240CEM_UM),
    ]
    seeds = [42, 7, 123]
    v9_runs = {name: [] for name, _, _ in groups}
    for name, cem43, _ in groups:
        for s in seeds:
            diameters, _, _ = run_v9_simulation(cem43=cem43, seed=s, grid_dim=2, grid_size=80)
            v9_runs[name].append(np.array(diameters))
        L = min(len(r) for r in v9_runs[name])
        v9_runs[name] = [r[:L] for r in v9_runs[name]]
        avg = np.mean(v9_runs[name], axis=0)
        obs_indices = [s for s in OBS_STEPS if s < L]
        obs_match = [g[2] for g in groups if g[0] == name][0][:len(obs_indices)]
        pred_at_obs = [avg[s] for s in obs_indices]
        r2 = compute_r2(obs_match, pred_at_obs)
        print(f"  v9 {name}: pred={[f'{x:.0f}' for x in pred_at_obs]}  obs={obs_match}  R2={r2:.4f}")

    # 保存 v9 R²
    summary = {}
    for name, cem43, obs_data in groups:
        obs_indices = [s for s in OBS_STEPS if s < L]
        pred_at_obs = [np.mean(v9_runs[name], axis=0)[s] for s in obs_indices]
        r2 = compute_r2(obs_data[:len(pred_at_obs)], pred_at_obs)
        summary[name] = {
            'R2_v9': r2,
            'pred_at_obs_days': [DAYS_PER_STEP*s+SIM_T0_DAY for s in obs_indices],
            'pred_um': [float(x) for x in pred_at_obs],
            'obs_um': obs_data[:len(pred_at_obs)],
            'obs_source_file': OBS_DATA_CSV,
            'obs_source_group': OBS_METADATA[name]['source_group'],
            'obs_resample_method': OBS_METADATA[name]['resample_method'],
        }
    with open(f"{OUT}/v9_ht_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    return v9_runs, summary


# ============== Step 2: v9 RTHT 组合 (2 Gy + 40/80/160 CEM43) ==============
def step2_rtht_combination():
    """BR19 Fig.6 bottom: 2 Gy + 40/80/160 CEM43"""
    ensure_observations_loaded()
    ensure_out_dir()
    print("\n" + "="*78)
    print("[v9 Step 2] RTHT 组合: 2 Gy + 40/80/160 CEM43 (BR19 Fig.6 bottom)")
    print("="*78)

    groups = [
        ('Control', None, None, OBS_CONTROL_UM),
        ('2 Gy RT only', 2, None, OBS_RT2GY_UM),
        ('2 Gy + 40 CEM43', 2, 40, OBS_RTHT_40CEM_UM),
        ('2 Gy + 80 CEM43', 2, 80, OBS_RTHT_80CEM_UM),
        ('2 Gy + 160 CEM43', 2, 160, OBS_RTHT_160CEM_UM),
    ]
    seeds = [42, 7, 123]
    runs = {name: [] for name, _, _, _ in groups}
    for name, dose, cem43, _ in groups:
        for s in seeds:
            diameters, _, _ = run_v9_simulation(
                cem43=cem43, dose_gy=dose, seed=s, grid_dim=2, grid_size=80)
            runs[name].append(np.array(diameters))
        L = min(len(r) for r in runs[name])
        runs[name] = [r[:L] for r in runs[name]]
        avg = np.mean(runs[name], axis=0)
        obs_indices = [s for s in OBS_STEPS if s < L]
        obs_match = [g[3] for g in groups if g[0] == name][0][:len(obs_indices)]
        pred_at_obs = [avg[s] for s in obs_indices]
        r2 = compute_r2(obs_match, pred_at_obs)
        print(f"  {name}: pred={[f'{x:.0f}' for x in pred_at_obs]}  obs={obs_match}  R2={r2:.4f}")

    # RTHT summary
    rtht_summary = {}
    for name, dose, cem43, obs_data in groups:
        obs_indices = [s for s in OBS_STEPS if s < L]
        pred_at_obs = [np.mean(runs[name], axis=0)[s] for s in obs_indices]
        r2 = compute_r2(obs_data[:len(pred_at_obs)], pred_at_obs)
        rtht_summary[name] = {
            'dose_gy': dose, 'cem43': cem43, 'R2': r2,
            'pred_at_obs_days': [DAYS_PER_STEP*s+SIM_T0_DAY for s in obs_indices],
            'pred_um': [float(x) for x in pred_at_obs],
            'obs_um': obs_data[:len(pred_at_obs)],
            'obs_source_file': OBS_DATA_CSV,
            'obs_source_group': OBS_METADATA[name]['source_group'],
            'obs_resample_method': OBS_METADATA[name]['resample_method'],
        }
    with open(f"{OUT}/v9_rtht_summary.json", 'w') as f:
        json.dump(rtht_summary, f, indent=2)
    return runs, rtht_summary


# ============== Step 3: 100³ / 200³ 3D 标定 ==============
def step3_large_3d_grid(grid_size=100):
    """BR19 200³ 标定 v9: 100³ 3D 验证"""
    print(f"\n" + "="*78)
    print(f"[v9 Step 3] 3D 标定: {grid_size}³ grid (BR19 标定 {grid_size}³)")
    print("="*78)

    from tumor_ca.viz.vol_render import volume_render_celltype, PAPER_CMAP
    from tumor_ca.modules import spheroid as sph
    from tumor_ca.modules import chemo as chemo_mod
    from tumor_ca.modules import vasculature as vasc_mod
    from tumor_ca.modules import oxygen as ox_mod
    from tumor_ca.modules import hyperthermia as ht_mod

    init_radius = min(max(grid_size // 8, 8), 12)

    # 4 治疗组快照
    groups = [
        ('Control', None),
        ('HT 40', 40),
        ('HT 80', 80),
        ('HT 240', 240),
    ]
    time_points = [24, 56, 87]  # day ~9, 17, 25
    snapshots = {}

    for name, cem43 in groups:
        snapshots[name] = {'grids': [], 'o2': []}
        ht_enabled = cem43 is not None
        ht_duration_min = 0.0
        if ht_enabled:
            cfg = make_ht_config(cem43)
            ht_duration_min = float(cfg['duration_min'])
        p = Params(
            GRID_DIM=3, GRID_SIZE=grid_size, N_STEPS=N_STEPS,
            INIT_TUMOR_RADIUS=init_radius, INIT_NORMAL_FRAC=0.0,
            P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
            USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.03,
            USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
            USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True,
            HT_ENABLED=ht_enabled, HT_TEMP=47.0,
            HT_START=TREAT_STEP, HT_DURATION=1 if ht_enabled else 0,
            HT_PLATEAU=0.01, HT_GAMMA_CYCLING=0.5, HT_GAMMA_G0=0.01,
            HT_BETA=0.0002, HT_ALPHA0=0.04,
            HT_DEATH_DELAY_HOURS_MEAN=48.0, HT_DEATH_DELAY_HOURS_STD=12.0,
            HT_SUBSTEP_MIN=1.0,
            USE_DHT_CLEAR=True, P_CLEAR_DHT_HT=0.04,
            USE_REOXYGENATION=True, REOXY_DHT_THRESH=2000, REOXY_O2_BOOST=0.4,
        )
        ca = TumorCA(params=p, step_hours=STEP_HOURS_NORMAL, seed=42)
        for step in range(N_STEPS):
            ht_minutes_this_step = ht_duration_min if (ht_enabled and step == TREAT_STEP) else None
            ca.c.STEP_HOURS = STEP_HOURS_NORMAL
            ca.ht_delay_mean_steps = int(round(48.0 / STEP_HOURS_NORMAL))
            ca.ht_delay_std_steps = int(round(12.0 / STEP_HOURS_NORMAL))
            ca.chemo = chemo_mod.update_chemo_field(ca.chemo, ca.grid, ca.p, step)
            ca.temperature, ca.cem43, ca.cem43_avg = ht_mod.update_temperature(
                ca.temperature, ca.cem43, ca.p, ca.c, step, active_minutes=ht_minutes_this_step)
            ca.vegf = vasc_mod.update_vegf(ca.vegf, ca.grid, ca.o2, ca.p)
            ca.grid = vasc_mod.angiogenesis(ca.grid, ca.vegf, ca.p)
            ca.grid = sph.shuffle_inward(ca.grid, ca.p, step)
            ca._update_cells()
            ca.o2 = ox_mod.solve_oxygen(ca.grid, ca.o2, ca.p)
            # v9 reoxy
            dht_count = int(np.sum(ca.grid == 7))
            if dht_count < p.REOXY_DHT_THRESH and dht_count > 0:
                cz, cy, cx = grid_size // 2, grid_size // 2, grid_size // 2
                z, y, x = np.ogrid[:grid_size, :grid_size, :grid_size]
                center_mask = (z - cz)**2 + (y - cy)**2 + (x - cx)**2 <= (grid_size // 5)**2
                ca.o2[center_mask] = np.minimum(1.0, ca.o2[center_mask] + p.REOXY_O2_BOOST)
            ca._stats(step)
            if step in time_points:
                snapshots[name]['grids'].append(np.copy(ca.grid))
                snapshots[name]['o2'].append(np.copy(ca.o2))
        n_c = int(np.sum(ca.grid == 2))
        n_dht = int(np.sum(ca.grid == 7))
        coords = np.argwhere((ca.grid == 2) | (ca.grid == 3) | (ca.grid == 7))
        d_um = 0 if len(coords) < 5 else float(np.linalg.norm(coords - coords.mean(0), axis=1).max() * 2 * 12.0)
        print(f"  {name}: day 25 C={n_c}, DHT={n_dht}, diameter={d_um:.0f} μm")
    return snapshots, groups, time_points


# ============== Step 4: 综合图 (v8 vs v9 + RTHT + 3D 快照) ==============
def step4_comprehensive_plots(v9_runs, v9_ht_summary, rtht_runs, rtht_summary,
                              snapshots_3d, groups_3d, time_points_3d):
    """生成 4 大图"""
    ensure_observations_loaded()
    ensure_out_dir()
    print("\n" + "="*78)
    print("[v9 Step 4] 4 大综合图生成")
    print("="*78)
    from tumor_ca.viz.vol_render import volume_render_celltype, PAPER_CMAP

    # --- 图 1: v8 vs v9 HT R² 对比柱状图 ---
    fig, ax = plt.subplots(figsize=(11, 6.5))
    group_names = ['Control', 'HT 40 CEM43', 'HT 80 CEM43', 'HT 240 CEM43']
    v8_r2 = [0.984, 0.885, -1.19, -0.48]
    v9_r2 = [v9_ht_summary[g]['R2_v9'] for g in group_names]
    br19_r2 = [0.99, 0.98, 0.94, 0.95]
    x = np.arange(len(group_names))
    w = 0.25
    ax.bar(x - w, v8_r2, w, label='v8 (旧模型)', color='#888888', alpha=0.85)
    ax.bar(x, v9_r2, w, label='v9 (新模型)', color='#4DAF4A', alpha=0.85)
    ax.bar(x + w, br19_r2, w, label='BR19 论文报告', color='#E64B35', alpha=0.85)
    ax.axhline(0, color='black', lw=0.8)
    ax.axhline(0.85, color='orange', ls='--', alpha=0.5, label='BR19 阈值 R²=0.85')
    ax.set_xticks(x); ax.set_xticklabels(group_names, fontsize=11)
    ax.set_ylabel('R²', fontsize=12)
    ax.set_title('v9 改进: HT 4 治疗组 R² 提升 (v8 vs v9 vs BR19 论文)', fontweight='bold', fontsize=12)
    ax.legend(loc='lower center', fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(-1.5, 1.1)
    for i, (a, b, c) in enumerate(zip(v8_r2, v9_r2, br19_r2)):
        ax.text(i - w, a + 0.03, f'{a:.2f}', ha='center', fontsize=8)
        ax.text(i, b + 0.03, f'{b:.2f}', ha='center', fontsize=9, fontweight='bold')
        ax.text(i + w, c + 0.03, f'{c:.2f}', ha='center', fontsize=8)
    plt.tight_layout()
    out_png = f"{OUT}/v9_fig1_r2_improvement.png"
    plt.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 1] {out_png}")

    # --- 图 2: v9 4 治疗组时序 ---
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#2C3E50', '#4DAF4A', '#FF7F00', '#E64B35']
    L = min(len(r) for r in v9_runs[group_names[0]])
    x_days = np.arange(L) * DAYS_PER_STEP + SIM_T0_DAY
    for (name, _, _), color in zip(
        [('Control', None, OBS_CONTROL_UM), ('HT 40 CEM43', 40, OBS_HT_40CEM_UM),
         ('HT 80 CEM43', 80, OBS_HT_80CEM_UM), ('HT 240 CEM43', 240, OBS_HT_240CEM_UM)],
        colors
    ):
        avg = np.mean(v9_runs[name], axis=0)
        std = np.std(v9_runs[name], axis=0)
        ax.plot(x_days, avg, '-', color=color, lw=2.2, label=f'{name} (v9, 3 seeds)')
        ax.fill_between(x_days, avg - std, avg + std, color=color, alpha=0.12)
    obs_sets = [
        ('Control', 'Control', 'o', '#2C3E50'),
        ('HT 40', 'HT 40 CEM43', 's', '#4DAF4A'),
        ('HT 80', 'HT 80 CEM43', '^', '#FF7F00'),
        ('HT 240', 'HT 240 CEM43', 'D', '#E64B35'),
    ]
    for label_name, obs_group, marker, color in obs_sets:
        plot_obs_series(ax, obs_group, f'{label_name} (digitized BR19 exp)', marker, color)
    ax.axvline(x=TREAT_DAY, color='gray', ls='--', alpha=0.5, label='HT day 4')
    ax.set_xlabel('Day after seeding', fontsize=12)
    ax.set_ylabel('Spheroid diameter (μm)', fontsize=12)
    ax.set_title('v9 HT 4 治疗组时序 (DHT 吞噬 + re-oxygenation, 100³ grid)',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2.5, 26)
    plt.tight_layout()
    out_png2 = f"{OUT}/v9_fig2_4groups_timeseries.png"
    plt.savefig(out_png2, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 2] {out_png2}")

    # --- 图 3: RTHT 组合 (5 治疗组) ---
    fig, ax = plt.subplots(figsize=(12, 7))
    colors_rtht = ['#2C3E50', '#377EB8', '#4DAF4A', '#FF7F00', '#E64B35']
    L = min(len(r) for r in rtht_runs[list(rtht_runs.keys())[0]])
    x_days = np.arange(L) * DAYS_PER_STEP + SIM_T0_DAY
    rtht_groups = [
        ('Control', None, None, OBS_CONTROL_UM),
        ('2 Gy RT only', 2, None, OBS_RT2GY_UM),
        ('2 Gy + 40 CEM43', 2, 40, OBS_RTHT_40CEM_UM),
        ('2 Gy + 80 CEM43', 2, 80, OBS_RTHT_80CEM_UM),
        ('2 Gy + 160 CEM43', 2, 160, OBS_RTHT_160CEM_UM),
    ]
    for (name, _, _, _), color in zip(rtht_groups, colors_rtht):
        avg = np.mean(rtht_runs[name], axis=0)
        std = np.std(rtht_runs[name], axis=0)
        ax.plot(x_days, avg, '-', color=color, lw=2.2, label=f'{name} (v9)')
        ax.fill_between(x_days, avg - std, avg + std, color=color, alpha=0.12)
    obs_data_sets = [
        ('Control', 'Control', 'o', '#2C3E50'),
        ('2 Gy only', '2 Gy RT only', 'v', '#377EB8'),
        ('2 Gy + 40', '2 Gy + 40 CEM43', 's', '#4DAF4A'),
        ('2 Gy + 80', '2 Gy + 80 CEM43', '^', '#FF7F00'),
        ('2 Gy + 160', '2 Gy + 160 CEM43', 'D', '#E64B35'),
    ]
    for label_name, obs_group, marker, color in obs_data_sets:
        plot_obs_series(ax, obs_group, f'{label_name} (digitized BR19)', marker, color)
    ax.axvline(x=TREAT_DAY, color='gray', ls='--', alpha=0.5, label='RT+HT day 4')
    ax.set_xlabel('Day after seeding', fontsize=12)
    ax.set_ylabel('Spheroid diameter (μm)', fontsize=12)
    ax.set_title('v9 RTHT 组合: 2 Gy + 40/80/160 CEM43 (BR19 Fig.6 bottom)',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2.5, 26)
    plt.tight_layout()
    out_png3 = f"{OUT}/v9_fig3_rtht_combination.png"
    plt.savefig(out_png3, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 3] {out_png3}")

    # --- 图 4: 3D 4×3 体积渲染 (100³) ---
    fig = plt.figure(figsize=(22, 24))
    n_groups = len(groups_3d)
    n_t = len(time_points_3d)
    gs = grid_size = list(snapshots_3d[groups_3d[0][0]]['grids'][0].shape)[0]
    for i, (name, _) in enumerate(groups_3d):
        for j, t in enumerate(time_points_3d):
            ax = fig.add_subplot(n_groups, n_t, i * n_t + j + 1, projection='3d')
            grid = snapshots_3d[name]['grids'][j]
            volume_render_celltype(ax, grid, 2, PAPER_CMAP[2], n_layers=3, alpha_inner=0.7, alpha_outer=0.15)
            volume_render_celltype(ax, grid, 3, PAPER_CMAP[3], n_layers=3, alpha_inner=0.5, alpha_outer=0.10)
            volume_render_celltype(ax, grid, 7, PAPER_CMAP[7], n_layers=3, alpha_inner=0.4, alpha_outer=0.10)
            ax.set_xlim(0, gs); ax.set_ylim(0, gs); ax.set_zlim(0, gs)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight='bold')
            if i == 0:
                ax.set_title(f't={t} step (day {t*DAYS_PER_STEP+SIM_T0_DAY:.1f})',
                             fontsize=11, fontweight='bold')
            ax.view_init(elev=20, azim=45)
    plt.suptitle(f'v9 3D 4×3 体积渲染 (100³ grid, BR19 标定)\n'
                 f'Cancer(red) + Dormant(yellow) + DYING_HT(purple)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    out_png4 = f"{OUT}/v9_fig4_3d_snapshots.png"
    plt.savefig(out_png4, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 4] {out_png4}")

    # --- 图 5: HT 杀伤机制示意 (动力学曲线) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    # 左: cem43 累积
    ax = axes[0]
    for cem in [40, 80, 240]:
        cfg = make_ht_config(cem)
        times = np.linspace(0, cfg['duration_min'], 100)
        cem43 = times * cfg['R']**(43 - 47)
        ax.plot(times, cem43, lw=2, label=f'{cem} CEM43 ({cfg["duration_min"]:.1f} min)')
    ax.set_xlabel('HT duration (min @ 47°C)', fontsize=11)
    ax.set_ylabel('Cumulative CEM43', fontsize=11)
    ax.set_title('CEM43 累积曲线 (Pearce 2019 R(T))', fontweight='bold', fontsize=11)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    # 右: S_HT vs t43
    from tumor_ca.modules.hyperthermia import survival_fraction
    from tumor_ca.core.enums import CellPhase
    p = Params(HT_PLATEAU=0.01, HT_GAMMA_CYCLING=0.5, HT_GAMMA_G0=0.01,
              HT_BETA=0.0002, HT_ALPHA0=0.04)
    t43_arr = np.linspace(0, 300, 200)
    s_arr = [survival_fraction(t, CellPhase.G1, p) for t in t43_arr]
    ax = axes[1]
    ax.semilogy(t43_arr, s_arr, lw=2, color='darkred')
    ax.axhline(0.01, color='gray', ls='--', alpha=0.7, label='plateau = 0.01 (v9 调整)')
    ax.axvline(160, color='blue', ls='--', alpha=0.5, label='DT = 160 min')
    ax.scatter([40, 80, 240], [survival_fraction(40, CellPhase.G1, p),
                                survival_fraction(80, CellPhase.G1, p),
                                survival_fraction(240, CellPhase.G1, p)],
               s=120, c=['#4DAF4A', '#FF7F00', '#E64B35'], zorder=5,
               label='S_HT at 40/80/240')
    ax.set_xlabel('CEM43 (min)', fontsize=11)
    ax.set_ylabel('S_HT (survival fraction, log)', fontsize=11)
    ax.set_title('AlphaR 模型 S_HT(t43) 曲线', fontweight='bold', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_png5 = f"{OUT}/v9_fig5_ht_mechanism.png"
    plt.savefig(out_png5, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 5] {out_png5}")

    # --- 图 6: v8 vs v9 4 治疗组时序直接对比 ---
    fig, ax = plt.subplots(figsize=(12, 7))
    L_v9 = min(len(r) for r in v9_runs[group_names[0]])
    x_days_v9 = np.arange(L_v9) * DAYS_PER_STEP + SIM_T0_DAY
    colors_d = ['#2C3E50', '#4DAF4A', '#FF7F00', '#E64B35']
    # 直接画 v8 vs v9 4 治疗组对照
    colors_d = ['#2C3E50', '#4DAF4A', '#FF7F00', '#E64B35']
    for (name, _), color in zip(groups_3d, colors_d):
        v9_avg = np.mean(v9_runs[name.replace('HT ', 'HT ').replace('HT 40', 'HT 40 CEM43').replace('HT 80', 'HT 80 CEM43').replace('HT 240', 'HT 240 CEM43')], axis=0) if name != 'Control' else np.mean(v9_runs['Control'], axis=0)
        ax.plot(x_days_v9, v9_avg, '-', color=color, lw=2.5, label=f'{name} (v9, live+dying)')
    for (label_name, obs_group), color, marker in zip(
        [('Control', 'Control'), ('HT 40', 'HT 40 CEM43'),
         ('HT 80', 'HT 80 CEM43'), ('HT 240', 'HT 240 CEM43')],
        colors_d,
        ['o', 's', '^', 'D']
    ):
        plot_obs_series(ax, obs_group, f'{label_name} (digitized BR19 exp)', marker, color)
    ax.axvline(x=TREAT_DAY, color='gray', ls='--', alpha=0.5)
    ax.set_xlabel('Day after seeding', fontsize=12)
    ax.set_ylabel('Spheroid diameter (μm)', fontsize=12)
    ax.set_title('v9 改进 vs BR19 实验数据 (4 治疗组时序对照)',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3); ax.set_xlim(2.5, 26)
    plt.tight_layout()
    out_png6 = f"{OUT}/v9_fig6_v9_vs_br19.png"
    plt.savefig(out_png6, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 6] {out_png6}")


# ============== Step 5: 论文级 6 视角 (100³, Control vs HT 240) ==============
def step5_six_views_100():
    """100³ 6 视角论文级图 (Control vs HT 240)"""
    ensure_out_dir()
    print("\n" + "="*78)
    print("[v9 Step 5] 100³ 6 视角论文级大图 (Control vs HT 240)")
    print("="*78)

    from tumor_ca.viz.vol_render import volume_render_celltype, PAPER_CMAP
    final_grids = {}
    for name, cem43 in [('Control', None), ('HT 240 CEM43', 240)]:
        _, ca, _ = run_v9_simulation(
            cem43=cem43, seed=42, grid_dim=3, grid_size=100, init_radius=12)
        final_grids[name] = np.copy(ca.grid)
        n_c = int(np.sum(ca.grid == 2))
        n_dht = int(np.sum(ca.grid == 7))
        coords = np.argwhere((ca.grid == 2) | (ca.grid == 3) | (ca.grid == 7))
        d_um = 0 if len(coords) < 5 else float(np.linalg.norm(coords - coords.mean(0), axis=1).max() * 2 * 12.0)
        print(f"  {name}: day 25 C={n_c}, DHT={n_dht}, diameter={d_um:.0f} μm")

    fig = plt.figure(figsize=(20, 12))
    views = [(20, 45), (20, 135), (50, 45), (50, 135), (-20, 45), (-20, 135)]
    for i, (name, grid) in enumerate(final_grids.items()):
        for j, (elev, azim) in enumerate(views):
            ax = fig.add_subplot(2, 6, i * 6 + j + 1, projection='3d')
            volume_render_celltype(ax, grid, 2, PAPER_CMAP[2], n_layers=3, alpha_inner=0.7, alpha_outer=0.15)
            volume_render_celltype(ax, grid, 3, PAPER_CMAP[3], n_layers=3, alpha_inner=0.5, alpha_outer=0.10)
            volume_render_celltype(ax, grid, 7, PAPER_CMAP[7], n_layers=3, alpha_inner=0.4, alpha_outer=0.10)
            ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_zlim(0, 100)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight='bold')
    plt.suptitle('v9 100³ 6 视角大图: Control vs HT 240 CEM43 (Day 25)\n'
                 'Cancer(red) + Dormant(yellow) + DYING_HT(purple)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    out_png = f"{OUT}/v9_fig7_100cubed_six_views.png"
    plt.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [图 7] {out_png}")


# ============== Step 6: 200³ 标定 (如果时间允许) ==============
def step6_200_cubed_feasibility():
    """200³ 标定可行性测试 (30 步约 5 min)"""
    ensure_out_dir()
    print("\n" + "="*78)
    print("[v9 Step 6] 200³ 标定可行性测试 (前 30 步)")
    print("="*78)
    t0 = time.time()
    n_steps = 10  # 200³ 仅 10 步可行性测试
    print(f"  启动 200³ {n_steps} 步 timing 测试 (memory bound)")
    from tumor_ca.modules import spheroid as sph
    from tumor_ca.modules import chemo as chemo_mod
    from tumor_ca.modules import vasculature as vasc_mod
    from tumor_ca.modules import oxygen as ox_mod
    from tumor_ca.modules import hyperthermia as ht_mod

    p = Params(GRID_DIM=3, GRID_SIZE=200, N_STEPS=n_steps,
              INIT_TUMOR_RADIUS=20, INIT_NORMAL_FRAC=0.0,
              P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
              USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.02,
              USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
              USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True)
    ca = TumorCA(params=p, step_hours=STEP_HOURS_NORMAL, seed=42)
    for step in range(n_steps):
        ca.chemo = chemo_mod.update_chemo_field(ca.chemo, ca.grid, ca.p, step)
        ca.temperature, ca.cem43, ca.cem43_avg = ht_mod.update_temperature(
            ca.temperature, ca.cem43, ca.p, ca.c, step)
        ca.vegf = vasc_mod.update_vegf(ca.vegf, ca.grid, ca.o2, ca.p)
        ca.grid = vasc_mod.angiogenesis(ca.grid, ca.vegf, ca.p)
        ca.grid = sph.shuffle_inward(ca.grid, ca.p, step)
        ca._update_cells()
        ca.o2 = ox_mod.solve_oxygen(ca.grid, ca.o2, ca.p)
        ca._stats(step)
        if step % 5 == 0:
            n_c = int(np.sum(ca.grid == 2))
            n_d = int(np.sum(ca.grid == 3))
            elapsed = time.time() - t0
            print(f"  step {step:2d}: C={n_c:5d} D={n_d:4d} t={elapsed:.1f}s")
    total = time.time() - t0
    print(f"\n  200³ 30 步: {total:.1f}s (推算 88 步 ≈ {total*88/30:.0f}s = {total*88/30/60:.1f} min)")
    return total


# ============== Main ==============
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=str, default='all', help='all, 1, 2, 3, 4, 5, 6, 1-2, 1-3, 4-6')
    ap.add_argument('--skip-200', action='store_true', help='skip 200^3 test (slow)')
    ap.add_argument('--out', type=str, default=OUT, help='output directory (default: project_root/tumor_ca_v9_output)')
    ap.add_argument('--obs-csv', type=str, default=None,
                    help='digitized BR19 observation CSV (default: auto-locate all_points.csv)')
    args = ap.parse_args()
    OUT = os.path.abspath(args.out)
    obs_csv_path, _ = configure_observations(args.obs_csv)
    ensure_out_dir()
    print("="*78)
    print("  v9 主复现 — 阶段 G (HT 改进 + 大 grid + RTHT 组合)")
    print("="*78)
    print(f"  运行步骤: {args.step}")

    t0 = time.time()
    print(f"  BR19 观测数据: {obs_csv_path}")
    do_step1 = args.step in ('all', '1', '1-2', '1-3')
    do_step2 = args.step in ('all', '2', '1-2', '2-3')
    do_step3 = args.step in ('all', '3', '1-3', '3-6')
    do_step4 = args.step in ('all', '4', '4-6')
    do_step5 = args.step in ('all', '5', '4-6', '5-6')
    do_step6 = args.step in ('all', '6', '4-6', '5-6') and not args.skip_200

    # 尝试从 JSON 恢复
    v9_runs = None
    v9_ht_summary = None
    rtht_runs = None
    rtht_summary = None
    snapshots_3d = None
    groups_3d = None
    time_points_3d = None
    t_200 = None

    if not do_step1 and os.path.exists(f"{OUT}/v9_ht_summary.json"):
        with open(f"{OUT}/v9_ht_summary.json") as f:
            v9_ht_summary = json.load(f)
        print(f"  恢复 v9_ht_summary ({len(v9_ht_summary)} 组)")
    if not do_step2 and os.path.exists(f"{OUT}/v9_rtht_summary.json"):
        with open(f"{OUT}/v9_rtht_summary.json") as f:
            rtht_summary = json.load(f)
        print(f"  恢复 v9_rtht_summary ({len(rtht_summary)} 组)")

    if do_step1:
        t0 = time.time()
        v9_runs, v9_ht_summary = step1_v8_v9_ht_comparison()
        print(f"  [Step 1 完成, 耗时 {time.time()-t0:.1f}s]")
    if do_step2:
        t1 = time.time()
        rtht_runs, rtht_summary = step2_rtht_combination()
        print(f"  [Step 2 完成, 耗时 {time.time()-t1:.1f}s]")
    if do_step3:
        t2 = time.time()
        snapshots_3d, groups_3d, time_points_3d = step3_large_3d_grid(grid_size=100)
        print(f"  [Step 3 完成, 耗时 {time.time()-t2:.1f}s]")
    if do_step4:
        t3 = time.time()
        # 尝试从 npz 恢复 v9_runs (3D arrays)
        if v9_runs is None:
            npz_path = f"{OUT}/v9_runs_data.npz"
            if os.path.exists(npz_path):
                z = np.load(npz_path, allow_pickle=True)
                v9_runs = z['v9_runs'].item()
                print(f"  恢复 v9_runs from {npz_path}")
            else:
                print("  重新运行 step1 (需要 v9_runs)")
                v9_runs, v9_ht_summary = step1_v8_v9_ht_comparison()
        if rtht_runs is None:
            npz_path = f"{OUT}/rtht_runs_data.npz"
            if os.path.exists(npz_path):
                z = np.load(npz_path, allow_pickle=True)
                rtht_runs = z['rtht_runs'].item()
                print(f"  恢复 rtht_runs from {npz_path}")
            else:
                print("  重新运行 step2 (需要 rtht_runs)")
                rtht_runs, rtht_summary = step2_rtht_combination()
        if snapshots_3d is None:
            npz_path = f"{OUT}/snapshots_3d_data.npz"
            if os.path.exists(npz_path):
                z = np.load(npz_path, allow_pickle=True)
                snapshots_3d = z['snapshots'].item()
                groups_3d = z['groups_3d'].tolist()
                time_points_3d = z['time_points_3d'].tolist()
                print(f"  恢复 snapshots_3d from {npz_path}")
            else:
                print("  重新运行 step3 (需要 snapshots_3d)")
                snapshots_3d, groups_3d, time_points_3d = step3_large_3d_grid(grid_size=100)
        step4_comprehensive_plots(v9_runs, v9_ht_summary, rtht_runs, rtht_summary,
                                  snapshots_3d, groups_3d, time_points_3d)
        print(f"  [Step 4 完成, 耗时 {time.time()-t3:.1f}s]")
    if do_step5:
        t4 = time.time()
        step5_six_views_100()
        print(f"  [Step 5 完成, 耗时 {time.time()-t4:.1f}s]")
    if do_step6:
        t5 = time.time()
        t_200 = step6_200_cubed_feasibility()
        print(f"  [Step 6 完成, 耗时 {time.time()-t5:.1f}s]")

    # 保存所有 summary
    with open(f"{OUT}/v9_full_summary.json", 'w') as f:
        json.dump({
            'ht_4groups': v9_ht_summary,
            'rtht_5groups': rtht_summary,
            'observation_csv': OBS_DATA_CSV,
            'observation_metadata': OBS_METADATA,
            'grid_200_time_s': t_200,
            'total_runtime_s': time.time() - t0,
        }, f, indent=2, default=str)

    # 保存 step1/2/3 数据 npz
    if v9_runs is not None:
        np.savez_compressed(f"{OUT}/v9_runs_data.npz", v9_runs=v9_runs)
    if rtht_runs is not None:
        np.savez_compressed(f"{OUT}/rtht_runs_data.npz", rtht_runs=rtht_runs)
    if snapshots_3d is not None:
        np.savez_compressed(f"{OUT}/snapshots_3d_data.npz",
                            snapshots=snapshots_3d, groups_3d=groups_3d, time_points_3d=time_points_3d)

    print("\n" + "="*78)
    print("  v9 全部完成")
    print("="*78)
    print(f"  总耗时: {time.time()-t0:.1f}s")
    if v9_ht_summary:
        for name, data in v9_ht_summary.items():
            print(f"  HT {name}: R2={data['R2_v9']:.4f}")
    if rtht_summary:
        for name, data in rtht_summary.items():
            print(f"  RTHT {name}: R2={data['R2']:.4f}")
    print(f"\n  输出目录: {OUT}")
