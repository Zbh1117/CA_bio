"""
v8 HT 评估脚本 (修复版) — 对照 Brüningk 2019 Fig.6 middle
============================================================
HT 段使用 6 min/step 细时间精度, 其余时段用 6h/step
复现:
  1. 论文 Fig.6 middle: HT 47°C × 40/80/240 CEM43
  2. 3D 快照: Control + 3 档热处理
  3. 完整时序 + R² 拟合
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

sys.path.insert(0, '/workspace')
from tumor_ca import TumorCA, Params, CellType

# 双时间系统
STEP_HOURS_NORMAL = 6.0   # 非 HT 段
STEP_HOURS_HT = 1.0 / 60.0  # 1 min, HT 段 (用于精确 CEM43 累积)
# 47°C 下 1 min 累加 14.88 CEM43, 1 step (1 min) = 14.88 CEM43
# 40 CEM43 = 2.7 step, 80 = 5.4 step, 240 = 16.1 step
DAYS_PER_STEP = STEP_HOURS_NORMAL / 24
SIM_T0_DAY = 3.0

# 实验在 day 4 给药
TREAT_DAY = 4
TREAT_STEP = int((TREAT_DAY - SIM_T0_DAY) / DAYS_PER_STEP)  # = 4

TOTAL_DAYS = 25
N_STEPS = int((TOTAL_DAYS - SIM_T0_DAY) / DAYS_PER_STEP)  # = 88

OBS_DAYS = [4, 7, 11, 14, 18, 21, 25]
OBS_STEPS = [int((d - SIM_T0_DAY) / DAYS_PER_STEP) for d in OBS_DAYS]

# Brüningk 2019 Fig.6 middle 数据 (估算自论文图)
OBS_CONTROL_UM = [284, 392, 500, 580, 664, 740, 792]
OBS_HT_240CEM_UM = [284, 320, 380, 420, 480, 540, 620]
OBS_HT_80CEM_UM = [284, 340, 420, 470, 520, 580, 660]
OBS_HT_40CEM_UM = [284, 360, 440, 510, 570, 620, 700]
OBS_SEM_UM = [10, 15, 18, 22, 25, 28, 30]

OUT = '/workspace/tumor_ca_v8_ht_eval_output'
os.makedirs(OUT, exist_ok=True)


def diameter_from_grid(grid, voxel_um=12.0):
    """直径 (μm): cancer + dormant + dying_ht (模拟 BR19 残骸维持球体结构)"""
    # 2=癌, 3=休眠, 7=DYING_HT, 6=DYING_CHEMO (按 enums.py)
    # 包含 dying 反映 BR19 "loosening of spheroid" 现象
    living_mask = (grid == 2) | (grid == 3)
    dying_mask = (grid == 7) | (grid == 6)
    coords = np.argwhere(living_mask | dying_mask)
    if len(coords) < 5:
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
    """47°C 下 CEM43 → min"""
    R = 0.42 * np.exp(0.0041 * 47.0)
    R4 = R ** (43.0 - 47.0)
    duration_min = cem43_target / R4
    return {'HT_TEMP': 47.0, 'duration_min': duration_min, 'R': R}


def run_ht_simulation(cem43=None, seed=42, grid_dim=2, grid_size=80):
    """
    双时间系统仿真:
      - t < TREAT_STEP: 6h/step, 正常生长
      - TREAT_STEP ≤ t < TREAT_STEP+HT_dur_steps: 6 min/step, HT 段
      - t ≥ TREAT_STEP+HT_dur_steps: 6h/step, 继续生长

    关键: HT 段每 step (6 min) 累加 6*0.509^(-4) = 89.3 CEM43
    通过 c.STEP_HOURS=0.1 切换 update_temperature 的累积基准
    """
    from tumor_ca.modules import spheroid as sph
    from tumor_ca.modules import chemo as chemo_mod
    from tumor_ca.modules import vasculature as vasc_mod
    from tumor_ca.modules import oxygen as ox_mod
    from tumor_ca.modules import hyperthermia as ht_mod

    if cem43 is None:
        ht_dur_steps = 0
    else:
        cfg = make_ht_config(cem43)
        # 1 step (6 min) 在 47°C 累加 6 × 14.88 = 89.3 CEM43
        # 240 CEM43 = 2.7 step, 80 = 0.9 step, 40 = 0.45 step
        ht_dur_steps = max(1, int(np.ceil(cfg['duration_min'] / (STEP_HOURS_HT * 60))))

    p = Params(
        GRID_DIM=grid_dim, GRID_SIZE=grid_size, N_STEPS=N_STEPS,
        INIT_TUMOR_RADIUS=12 if grid_dim == 2 else 2,
        INIT_NORMAL_FRAC=0.0,
        P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
        USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.1 if grid_dim == 2 else 0.05,
        USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
        USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True,
        HT_ENABLED=cem43 is not None, HT_TEMP=47.0,
        HT_START=TREAT_STEP, HT_DURATION=ht_dur_steps,
        HT_PLATEAU=0.0005, HT_GAMMA_CYCLING=1.0, HT_GAMMA_G0=0.33,
        HT_BETA=0.0005, HT_ALPHA0=0.08,
        HT_DEATH_DELAY_HOURS_MEAN=96.0, HT_DEATH_DELAY_HOURS_STD=24.0,
        HT_SUBSTEP_MIN=1.0,  # 1 min sub-step, 让 0.1h step 内累积 0.1*60*14.88/60 = 1.488 CEM43
    )
    ca = TumorCA(params=p, step_hours=STEP_HOURS_NORMAL, seed=seed)
    diameters = []

    for step in range(N_STEPS):
        in_ht_segment = cem43 is not None and TREAT_STEP <= step < TREAT_STEP + ht_dur_steps
        if in_ht_segment:
            # 临时改 c.STEP_HOURS=0.1 (6 min), 让 1 个 update_temperature call 累加 6 min
            ca.c.STEP_HOURS = STEP_HOURS_HT  # 0.1h
            # HT 段内 1 step=1 min, DHT 倒计时也要按 1 min/step
            # ht_delay 是 96h, 在 1 min/step 下 = 5760 step
            # 临时把 ht_delay_mean/std_steps 改大
            ca.ht_delay_mean_steps = int(round(96.0 / STEP_HOURS_HT))  # 5760
            ca.ht_delay_std_steps = int(round(24.0 / STEP_HOURS_HT))  # 1440
        else:
            ca.c.STEP_HOURS = STEP_HOURS_NORMAL  # 6h
            # 正常段 1 step=6h, 96h = 16 step
            ca.ht_delay_mean_steps = 16
            ca.ht_delay_std_steps = 4

        ca.chemo = chemo_mod.update_chemo_field(ca.chemo, ca.grid, ca.p, step)
        ca.temperature, ca.cem43, ca.cem43_avg = ht_mod.update_temperature(
            ca.temperature, ca.cem43, ca.p, ca.c, step)
        ca.vegf = vasc_mod.update_vegf(ca.vegf, ca.grid, ca.o2, ca.p)
        ca.grid = vasc_mod.angiogenesis(ca.grid, ca.vegf, ca.p)
        ca.grid = sph.shuffle_inward(ca.grid, ca.p, step)
        ca._update_cells()
        ca.o2 = ox_mod.solve_oxygen(ca.grid, ca.o2, ca.p)
        ca._stats(step)
        d = diameter_from_grid(ca.grid)
        diameters.append(d)

    return diameters, ca, p


def step1_ht_calibration():
    print("="*78)
    print("[HT Step 1] HT 标定 + 验证 (Brüningk 2019 Fig.6 middle)")
    print("  标定: 240 CEM43 (15 min @ 47°C)")
    print("  验证: 80 / 40 CEM43 (5 / 2.5 min @ 47°C)")
    print("="*78)

    groups = [
        ('Control', None),
        ('HT 40 CEM43 (2.5min)', 40),
        ('HT 80 CEM43 (5min)', 80),
        ('HT 240 CEM43 (15min)', 240),
    ]

    all_runs = {name: [] for name, _ in groups}
    seeds = [42, 7, 123]

    for name, cem43 in groups:
        for s in seeds:
            diameters, _, _ = run_ht_simulation(cem43=cem43, seed=s, grid_dim=2, grid_size=80)
            all_runs[name].append(np.array(diameters))
        L = min(len(r) for r in all_runs[name])
        all_runs[name] = [r[:L] for r in all_runs[name]]
        avg = np.mean(all_runs[name], axis=0)
        obs_indices = [s for s in OBS_STEPS if s < L]
        if name == 'Control':
            obs_match = OBS_CONTROL_UM[:len(obs_indices)]
        elif '240' in name:
            obs_match = OBS_HT_240CEM_UM[:len(obs_indices)]
        elif '80' in name:
            obs_match = OBS_HT_80CEM_UM[:len(obs_indices)]
        else:
            obs_match = OBS_HT_40CEM_UM[:len(obs_indices)]
        pred_at_obs = [avg[s] for s in obs_indices]
        r2 = compute_r2(obs_match, pred_at_obs)
        print(f"  {name}: pred@obs = {[f'{x:.0f}' for x in pred_at_obs]}  obs = {obs_match}  R²={r2:.4f}")

    # 图 1
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#2C3E50', '#4DAF4A', '#FF7F00', '#E64B35']
    x_days = np.arange(L) * DAYS_PER_STEP + SIM_T0_DAY
    obs_x = [DAYS_PER_STEP * s + SIM_T0_DAY for s in OBS_STEPS]
    for (name, _), color in zip(groups, colors):
        avg = np.mean(all_runs[name], axis=0)
        std = np.std(all_runs[name], axis=0)
        ax.plot(x_days, avg, '-', color=color, lw=2.2, label=f'{name} (sim, 3 seeds)')
        ax.fill_between(x_days, avg - std, avg + std, color=color, alpha=0.12)
    obs_sets = [
        ('Control', OBS_CONTROL_UM, 'o', '#2C3E50'),
        ('HT 40 CEM43', OBS_HT_40CEM_UM, 's', '#4DAF4A'),
        ('HT 80 CEM43', OBS_HT_80CEM_UM, '^', '#FF7F00'),
        ('HT 240 CEM43', OBS_HT_240CEM_UM, 'D', '#E64B35'),
    ]
    for name, ydata, marker, color in obs_sets:
        ax.errorbar(obs_x[:len(ydata)], ydata, yerr=OBS_SEM_UM[:len(ydata)],
                    fmt=marker, color=color, mfc='white', mec=color, mew=2,
                    capsize=3, ms=8, label=f'{name} (BR19 exp)', zorder=5)
    ax.axvline(x=TREAT_DAY, color='gray', ls='--', alpha=0.5, label='HT treatment day')
    ax.set_xlabel('Day after seeding', fontsize=12)
    ax.set_ylabel('Spheroid diameter (μm)', fontsize=12)
    ax.set_title('v8 HT Evaluation: 4 Treatment Groups vs Brüningk 2019 Fig.6 middle\n'
                 '(S_HT,plateau=0.0005, t_delayHT=96h, t_cellcycle=30h, dual-time system)',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(2.5, 26)
    plt.tight_layout()
    out_png = f"{OUT}/v8_ht_4groups_vs_bruningk.png"
    plt.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n[图 1] {out_png}")

    summary = {}
    for (name, _), (name2, ydata, _, _) in zip(groups, obs_sets):
        obs_indices = [s for s in OBS_STEPS if s < L]
        pred_at_obs = [np.mean(all_runs[name], axis=0)[s] for s in obs_indices]
        r2 = compute_r2(ydata[:len(pred_at_obs)], pred_at_obs)
        summary[name] = {'R2': r2,
                         'pred_at_obs_days': [DAYS_PER_STEP*s+SIM_T0_DAY for s in obs_indices],
                         'pred_um': [float(x) for x in pred_at_obs],
                         'obs_um': ydata[:len(pred_at_obs)]}
    with open(f"{OUT}/ht_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    return all_runs, summary


def step2_3d_snapshots():
    print("\n" + "="*78)
    print("[HT Step 2] 3D 快照: 4 治疗组 × 3 时点 (50³ grid, 种子 t=4/15/25)")
    print("="*78)

    from tumor_ca.viz.vol_render import volume_render_celltype, PAPER_CMAP

    grid_size = 50
    snapshots = {}

    groups = [
        ('Control', None),
        ('HT 40', 40),
        ('HT 80', 80),
        ('HT 240', 240),
    ]

    time_points = [4, 15, 25]  # step indices (day 4, 6.5, 9.5)

    for name, cem43 in groups:
        snapshots[name] = {'grids': [], 'o2': []}
        from tumor_ca.modules import spheroid as sph
        from tumor_ca.modules import chemo as chemo_mod
        from tumor_ca.modules import vasculature as vasc_mod
        from tumor_ca.modules import oxygen as ox_mod
        from tumor_ca.modules import hyperthermia as ht_mod

        if cem43 is None:
            ht_dur_steps = 0
        else:
            cfg = make_ht_config(cem43)
            ht_dur_steps = max(1, int(np.ceil(cfg['duration_min'] / (STEP_HOURS_HT * 60))))
        # 3D 50³ 用 INIT_TUMOR_RADIUS=10 (与 BR19 200³ 的 ~300 cell 视觉对应)
        p2 = Params(
            GRID_DIM=3, GRID_SIZE=grid_size, N_STEPS=N_STEPS,
            INIT_TUMOR_RADIUS=10, INIT_NORMAL_FRAC=0.0,
            P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
            USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.05,
            USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
            USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True,
            HT_ENABLED=cem43 is not None, HT_TEMP=47.0,
            HT_START=TREAT_STEP, HT_DURATION=ht_dur_steps,
            HT_PLATEAU=0.0005, HT_GAMMA_CYCLING=1.0, HT_GAMMA_G0=0.33,
            HT_BETA=0.0005, HT_ALPHA0=0.08,
            HT_DEATH_DELAY_HOURS_MEAN=96.0, HT_DEATH_DELAY_HOURS_STD=24.0,
            HT_SUBSTEP_MIN=1.0,
        )
        ca2 = TumorCA(params=p2, step_hours=STEP_HOURS_NORMAL, seed=42)
        for step in range(N_STEPS):
            in_ht = cem43 is not None and TREAT_STEP <= step < TREAT_STEP + ht_dur_steps
            if in_ht:
                ca2.c.STEP_HOURS = STEP_HOURS_HT
                ca2.ht_delay_mean_steps = int(round(96.0 / STEP_HOURS_HT))
                ca2.ht_delay_std_steps = int(round(24.0 / STEP_HOURS_HT))
            else:
                ca2.c.STEP_HOURS = STEP_HOURS_NORMAL
                ca2.ht_delay_mean_steps = 16
                ca2.ht_delay_std_steps = 4
            ca2.chemo = chemo_mod.update_chemo_field(ca2.chemo, ca2.grid, ca2.p, step)
            ca2.temperature, ca2.cem43, ca2.cem43_avg = ht_mod.update_temperature(
                ca2.temperature, ca2.cem43, ca2.p, ca2.c, step)
            ca2.vegf = vasc_mod.update_vegf(ca2.vegf, ca2.grid, ca2.o2, ca2.p)
            ca2.grid = vasc_mod.angiogenesis(ca2.grid, ca2.vegf, ca2.p)
            ca2.grid = sph.shuffle_inward(ca2.grid, ca2.p, step)
            ca2._update_cells()
            ca2.o2 = ox_mod.solve_oxygen(ca2.grid, ca2.o2, ca2.p)
            ca2._stats(step)
            if step in time_points:
                snapshots[name]['grids'].append(np.copy(ca2.grid))
                snapshots[name]['o2'].append(np.copy(ca2.o2))
        n_c = int(np.sum(ca2.grid == 2))
        n_d = int(np.sum(ca2.grid == 3))
        n_dht = int(np.sum(ca2.grid == 7))
        print(f"  {name}: day 25 C={n_c}, D={n_d}, DHT={n_dht}")

    # 图 1: 4×3 体积渲染
    fig = plt.figure(figsize=(20, 22))
    n_groups = len(groups)
    n_t = len(time_points)
    for i, (name, _) in enumerate(groups):
        for j, t in enumerate(time_points):
            ax = fig.add_subplot(n_groups, n_t, i * n_t + j + 1, projection='3d')
            grid = snapshots[name]['grids'][j]
            volume_render_celltype(ax, grid, 2, PAPER_CMAP[2], n_layers=5, alpha_inner=0.6, alpha_outer=0.05)
            volume_render_celltype(ax, grid, 3, PAPER_CMAP[3], n_layers=4, alpha_inner=0.4, alpha_outer=0.02)
            vessel_idx = np.argwhere(grid == 5)
            if len(vessel_idx) > 0:
                sub = np.random.choice(len(vessel_idx), min(300, len(vessel_idx)), replace=False)
                vessel_idx = vessel_idx[sub]
                ax.scatter(vessel_idx[:, 0], vessel_idx[:, 1], vessel_idx[:, 2],
                           c=PAPER_CMAP[5], s=1, alpha=0.5)
            ax.set_xlim(0, grid_size); ax.set_ylim(0, grid_size); ax.set_zlim(0, grid_size)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight='bold')
            if i == 0:
                ax.set_title(f't = {t} step (day {t*DAYS_PER_STEP+SIM_T0_DAY:.1f})',
                             fontsize=11, fontweight='bold')
            ax.view_init(elev=20, azim=45)
    plt.suptitle('v8 HT 3D Snapshots: 4 Treatment Groups × 3 Time Points\n'
                 '(50³ grid, Cancer=red, Dormant=yellow, Vessel=purple)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    out_png = f"{OUT}/v8_ht_3d_snapshots.png"
    plt.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n[图 2] {out_png}")

    # 图 2: 中心切片
    fig, axes = plt.subplots(n_groups, n_t, figsize=(15, 18))
    cmap_snap = {
        2: [0.85, 0.15, 0.15],   # CANCER: 鲜红
        3: [0.95, 0.75, 0.10],   # DORMANT: 亮黄
        5: [0.40, 0.20, 0.65],   # VESSEL: 紫
        6: [0.20, 0.55, 0.85],   # DYING_CHEMO: 蓝
        7: [0.85, 0.45, 0.10],   # DYING_HT: 橙 (BR19 Fig.5 配色)
        4: [0.55, 0.55, 0.55],   # NECROTIC: 灰
    }
    for i, (name, _) in enumerate(groups):
        for j, t in enumerate(time_points):
            ax = axes[i, j]
            grid = snapshots[name]['grids'][j]
            slice_idx = grid.shape[2] // 2
            vis = np.full((grid.shape[0], grid.shape[1], 3), 0.97)
            for ct, color in cmap_snap.items():
                m = (grid[:, :, slice_idx] == ct)
                for ch in range(3):
                    vis[:, :, ch] = np.where(m, color[ch], vis[:, :, ch])
            ax.imshow(vis, interpolation='nearest', aspect='equal')
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight='bold')
            if i == 0:
                ax.set_title(f't = {t} step', fontsize=10, fontweight='bold')
    # 加图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=cmap_snap[2], label='CANCER (red)'),
                       Patch(facecolor=cmap_snap[7], label='DYING_HT (orange)'),
                       Patch(facecolor=cmap_snap[3], label='DORMANT (yellow)'),
                       Patch(facecolor=cmap_snap[5], label='VESSEL (purple)'),
                       Patch(facecolor=cmap_snap[4], label='NECROTIC (gray)')]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=11,
               bbox_to_anchor=(0.5, -0.01))
    plt.suptitle('v8 HT Central Slices (4 Groups × 3 Time Points, 50³ grid)\n'
                 'Red=living cancer, Orange=HT-dying, Yellow=dormant, Purple=vessel',
                 fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    out_png2 = f"{OUT}/v8_ht_central_slices.png"
    plt.savefig(out_png2, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[图 3] {out_png2}")
    return snapshots


def step3_six_views():
    print("\n" + "="*78)
    print("[HT Step 3] 论文级 6 视角大图 (Control + HT 240, day 25)")
    print("="*78)

    from tumor_ca.viz.vol_render import volume_render_celltype, PAPER_CMAP
    final_grids = {}
    for name, cem43 in [('Control', None), ('HT 240 CEM43', 240)]:
        from tumor_ca.modules import spheroid as sph
        from tumor_ca.modules import chemo as chemo_mod
        from tumor_ca.modules import vasculature as vasc_mod
        from tumor_ca.modules import oxygen as ox_mod
        from tumor_ca.modules import hyperthermia as ht_mod

        if cem43 is None:
            ht_dur_steps = 0
        else:
            cfg = make_ht_config(cem43)
            ht_dur_steps = max(1, int(np.ceil(cfg['duration_min'] / (STEP_HOURS_HT * 60))))
        p3 = Params(
            GRID_DIM=3, GRID_SIZE=50, N_STEPS=N_STEPS,
            INIT_TUMOR_RADIUS=10, INIT_NORMAL_FRAC=0.0,
            P_HYPOXIA_DEATH=0.05, CLEAR_NECROTIC=0.0005,
            USE_SHUFFLE_INWARD=True, SHUFFLE_EVERY_N=4, SHUFFLE_PROB=0.05,
            USE_DAY3_OFFSET=True, DAY3_OFFSET_DAYS=3.0,
            USE_OER_CONTINUOUS=True, USE_PEARCE_R=True, USE_ALPHA_R=True,
            HT_ENABLED=cem43 is not None, HT_TEMP=47.0,
            HT_START=TREAT_STEP, HT_DURATION=ht_dur_steps,
            HT_PLATEAU=0.0005, HT_GAMMA_CYCLING=1.0, HT_GAMMA_G0=0.33,
            HT_BETA=0.0005, HT_ALPHA0=0.08,
            HT_DEATH_DELAY_HOURS_MEAN=96.0, HT_DEATH_DELAY_HOURS_STD=24.0,
            HT_SUBSTEP_MIN=1.0,
        )
        ca3 = TumorCA(params=p3, step_hours=STEP_HOURS_NORMAL, seed=42)
        for step in range(N_STEPS):
            in_ht = cem43 is not None and TREAT_STEP <= step < TREAT_STEP + ht_dur_steps
            if in_ht:
                ca3.c.STEP_HOURS = STEP_HOURS_HT
                ca3.ht_delay_mean_steps = int(round(96.0 / STEP_HOURS_HT))
                ca3.ht_delay_std_steps = int(round(24.0 / STEP_HOURS_HT))
            else:
                ca3.c.STEP_HOURS = STEP_HOURS_NORMAL
                ca3.ht_delay_mean_steps = 16
                ca3.ht_delay_std_steps = 4
            ca3.chemo = chemo_mod.update_chemo_field(ca3.chemo, ca3.grid, ca3.p, step)
            ca3.temperature, ca3.cem43, ca3.cem43_avg = ht_mod.update_temperature(
                ca3.temperature, ca3.cem43, ca3.p, ca3.c, step)
            ca3.vegf = vasc_mod.update_vegf(ca3.vegf, ca3.grid, ca3.o2, ca3.p)
            ca3.grid = vasc_mod.angiogenesis(ca3.grid, ca3.vegf, ca3.p)
            ca3.grid = sph.shuffle_inward(ca3.grid, ca3.p, step)
            ca3._update_cells()
            ca3.o2 = ox_mod.solve_oxygen(ca3.grid, ca3.o2, ca3.p)
            ca3._stats(step)
        final_grids[name] = np.copy(ca3.grid)
        n_c = int(np.sum(ca3.grid == 2))
        n_d = int(np.sum(ca3.grid == 3))
        n_dht = int(np.sum(ca3.grid == 7))
        coords = np.argwhere((ca3.grid == 2) | (ca3.grid == 3) | (ca3.grid == 7))
        d_um = 0 if len(coords) < 5 else float(np.linalg.norm(coords - coords.mean(0), axis=1).max() * 2 * 12.0)
        print(f"  {name}: day 25 C={n_c}, D={n_d}, DHT={n_dht}, diameter={d_um:.0f} μm")

    fig = plt.figure(figsize=(20, 12))
    views = [(20, 45), (20, 135), (50, 45), (50, 135), (-20, 45), (-20, 135)]
    for i, (name, grid) in enumerate(final_grids.items()):
        for j, (elev, azim) in enumerate(views):
            ax = fig.add_subplot(2, 6, i * 6 + j + 1, projection='3d')
            volume_render_celltype(ax, grid, 2, PAPER_CMAP[2], n_layers=5, alpha_inner=0.6, alpha_outer=0.05)
            volume_render_celltype(ax, grid, 3, PAPER_CMAP[3], n_layers=4, alpha_inner=0.4, alpha_outer=0.02)
            vessel_idx = np.argwhere(grid == 5)
            if len(vessel_idx) > 0:
                sub = np.random.choice(len(vessel_idx), min(200, len(vessel_idx)), replace=False)
                vessel_idx = vessel_idx[sub]
                ax.scatter(vessel_idx[:, 0], vessel_idx[:, 1], vessel_idx[:, 2],
                           c=PAPER_CMAP[5], s=1, alpha=0.5)
            ax.set_xlim(0, 50); ax.set_ylim(0, 50); ax.set_zlim(0, 50)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight='bold')
    plt.suptitle('v8 HT Six-View 3D Snapshots: Control vs HT 240 CEM43 (Day 25)\n'
                 '(50³ grid, 6 viewpoints, Cancer/Dormant/Vessel)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    out_png = f"{OUT}/v8_ht_six_views.png"
    plt.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n[图 4] {out_png}")


if __name__ == '__main__':
    print("="*78)
    print("  v8 HT 评估 — 对照 Brüningk 2019 Fig.6 middle (HT 47°C, 40/80/240 CEM43)")
    print("="*78)

    all_runs, summary = step1_ht_calibration()
    step2_3d_snapshots()
    step3_six_views()

    print("\n" + "="*78)
    print("  v8 HT 评估完成")
    print("="*78)
    for name, data in summary.items():
        print(f"  {name}: R²={data['R2']:.4f}")
    print(f"\n  输出目录: {OUT}")
