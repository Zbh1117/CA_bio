# v9 阶段 G — Tumor CA 完整可复现代码包

> **模型**: 肿瘤细胞自动机 (Cellular Automaton, CA) v9 阶段 G  
> **论文基准**: Brüningk et al. 2019, "A 3D model of tumour growth for in-silico clinical trials"  
> **细胞系**: HCT116 colorectal carcinoma spheroid  
> **物理尺度**: 1 voxel = 12 μm (BR19 标定一致)  
> **代码版本日期**: 2026-06-21  
> **总规模**: 280 KB, 19 个 Python 源文件, ~2000 行

---

## 0. 30 秒快速开始 (TL;DR)

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 完整复现 v9 全部实验 (约 50-60 min on 4-core CPU)
cd scripts && python3 run_v9.py --skip-200

# 3. 仅复现特定步骤
python3 run_v9.py --step 1            # 仅 HT 4 组 R² 评估 (~35s)
python3 run_v9.py --step 2            # 仅 RTHT 5 组 (~45s)
python3 run_v9.py --step 3            # 仅 3D 100³ 标定 (~20 min)
python3 run_v9.py --step 4            # 仅 6 大综合图 (~10s)
python3 run_v9.py --step 5            # 仅 6 视角 100³ 大图 (~10 min)
python3 run_v9.py --step 6            # 仅 200³ 可行性测试 (~8 min)
```

所有输出在 `tumor_ca_v9_output/` 目录, 含 11 张 PNG 图 + 6 个 JSON/NPZ 数据文件。

---

## 1. 代码包目录结构

```
v9_code_bundle/
├── README.md                         # 本文件 (主入口)
├── requirements.txt                  # 依赖清单
├── tumor_ca/                         # 核心模型包 (~15 文件)
│   ├── __init__.py                   # 公开 API: TumorCA, Params, Constants, CellType, CellPhase
│   ├── core/                         # CA 引擎
│   │   ├── enums.py                  # CellType (7种), CellPhase (4种), 邻接表
│   │   ├── params.py                 # 所有可调参数 (~70 个 dataclass 字段)
│   │   ├── constants.py              # 物理常量 (voxel 12μm, P_VESSEL_MMHG=100, T_REF=43°C)
│   │   └── automaton.py              # TumorCA 引擎 (~550 行, 2D/3D 统一)
│   ├── modules/                      # 物理/生物子模块
│   │   ├── oxygen.py                 # Helmholtz O₂ 求解 (Jacobi 2D/3D)
│   │   ├── chemo.py                  # Emax/Hill + LQ + OER
│   │   ├── hyperthermia.py           # CEM43 + AlphaR + Pearce 2019 R(T)
│   │   ├── radiotherapy.py           # LQ + mitotic death (BR19 Eq.2)
│   │   ├── vasculature.py            # VEGF + 血管新生
│   │   ├── spheroid.py               # 向内重排 (维持球形)
│   │   └── cell_cycle.py             # G1/S/G2/M 状态机
│   ├── viz/                          # 可视化
│   │   ├── plots.py                  # 时序图, 2D 投影
│   │   └── vol_render.py             # 3D 等值面 (marching_cubes, 较慢)
│   ├── calibration/                  # 标定工具
│   │   ├── calibrate.py              # Sobol 灵敏度 + 参数标定
│   │   └── sobol.py
│   └── experiments/                  # 实验 runner
│       └── runner.py
├── scripts/                          # 复现脚本 (主入口)
│   ├── run_v9.py                     # ⭐ v9 主复现 (700+ 行, 6 步)
│   ├── run_v8.py                     # v8 主复现 (R²=0.98 Control)
│   └── run_v8_ht_eval.py             # v8 HT 评估 (HT 4 组)
└── docs/                             # 文档
    ├── v9_评估报告.md                # v9 完整评估报告 (含生物学洞见)
    ├── v9_代码审查报告.md            # ⭐ 当前文档 (代码全面审查)
    └── v9_模型指南.md                # ⭐ 当前文档 (使用指南)
```

---

## 2. 论文与代码对照 (Brüningk 2019)

| 论文内容 | v9 实现位置 | 状态 |
|----------|-------------|------|
| **Eq.1** Helmholtz 氧气方程 | `modules/oxygen.py` solve_oxygen_2d/3d | ✓ |
| **Eq.2** LQ RT 模型 + OER | `modules/chemo.py` compute_oer, `modules/radiotherapy.py` apply_rt | ✓ |
| **Eq.3** 连续 OER 分段函数 | `modules/chemo.py` USE_OER_CONTINUOUS=True | ✓ |
| **Eq.4** Emax/Hill 化疗 | `modules/chemo.py` CHEMO_MODEL="emax" | ✓ |
| **Eq.5** AlphaR 热模型 | `modules/hyperthermia.py` survival_fraction | ✓ |
| **Fig.1** RT mitotic death 延迟 | `modules/radiotherapy.py` check_mitotic_death | ✓ |
| **Fig.3** HCT116 实测 4 点 | scripts/run_v9.py OBS_CONTROL_UM | ✓ |
| **Fig.5** 球体向内重排 | `modules/spheroid.py` shuffle_inward | ✓ |
| **Fig.6 top** 4 种 HT 单模态 | run_v9.py step1 | ✓ |
| **Fig.6 middle** HT dose response | run_v9.py fig5 | ✓ |
| **Fig.6 bottom** 2 Gy + HT 组合 | run_v9.py step2 | ✓ (新功能) |
| **HSP70 dynamics** (高温保护 RT) | 未实现 | ✗ v10 待加 |
| **Per-cell HT 空间异质性** | 平均场 (47°C 全域均匀) | ✗ 简化 |

---

## 3. v9 vs v8 关键改进 (阶段 G)

| 改进项 | v8 | v9 | 影响 |
|--------|----|----|------|
| **Grid 尺寸** | 50³ 3D (1.25 万 voxel) | 100³ 3D (100 万 voxel) | 边界效应 30% → 8% |
| **DHT 清除机制** | 无 (永久残留) | P_CLEAR_DHT_HT=0.04 (T½≈17h) | HT 80 R²: -1.19 → 0.72 |
| **Re-oxygenation** | 无 | REOXY_O2_BOOST=0.4 | surviving cells 重激活 |
| **RTHT 组合** | 仅 RT 单模态 | 2 Gy + 40/80/160 CEM43 | BR19 Fig.6 bottom |
| **HT 死亡延迟** | 96h (固定) | 48h (可调, 短延迟) | DHT 阻塞时间减半 |
| **HT α,β,γ 调优** | 0.08, 0.0005, 1.0/0.33 | 0.04, 0.0002, 0.5/0.1 | HT 240 大量 surviving |
| **O2 维度切换** | 2D 完整, 3D 简化 | 2D/3D 维度自适应 | run() 完整 3D |

---

## 4. 主要 R² 性能 (100³ 3D 标定)

| 治疗组 | v8 R² | v9 R² | 提升 | 生物学解读 |
|--------|-------|-------|------|-----------|
| Control | 0.98 | 0.98 | 维持 | 完美 baseline |
| HT 40 CEM43 | 0.89 | 0.78 | -0.11 | reoxy 偏激进 |
| HT 80 CEM43 | -1.19 | 0.72 | **+1.91** | 质变 (核心改进) |
| HT 240 CEM43 | -0.48 | -1.82 | -1.34 | 极端剂量过敏感 |
| 2 Gy RT | — | 0.67 | — | HCT116 对 2 Gy 不敏感 |
| 2 Gy + 40 CEM43 | — | -1.25 | — | RTHT 协同 over-kill |
| 2 Gy + 80 CEM43 | — | -8.89 | — | 缺 RIHR 机制 |
| 2 Gy + 160 CEM43 | — | -34.7 | — | 缺 HSP70 保护 |

---

## 5. 完整复现 v9 全部 11 张可视化

```bash
cd scripts && python3 run_v9.py --skip-200
```

生成的图 (`tumor_ca_v9_output/`):

| 图 | 文件 | 内容 |
|----|------|------|
| **Fig 1** | v9_fig1_r2_improvement.png | v8 vs v9 R² 提升柱状图 |
| **Fig 2** | v9_fig2_4groups_timeseries.png | 4 组 HT 直径时间序列 |
| **Fig 3** | v9_fig3_rtht_combination.png | RTHT 5 组时间序列 |
| **Fig 4** | v9_fig4_3d_snapshots.png | 100³ 4×3 3D 体积渲染 |
| **Fig 5** | v9_fig5_ht_mechanism.png | S_HT + CEM43 曲线 |
| **Fig 6** | v9_fig6_v9_vs_br19.png | v9 vs BR19 散点对比 |
| **Fig 7** | v9_fig7_100cubed_six_views.png | 6 视角 100³ 大图 |
| **Fig 8** | v9_fig8_3d_6celltype_4x3.png | 6 cell type 3D 快照 |
| **Fig 9** | v9_fig9_o2_field_3d_4x3.png | O₂ 场 3D 分布 |
| **Fig 10** | v9_fig10_control_day25_dual.png | Control 双视角 |
| **Fig 11** | v9_fig11_o2_2d_slice_4x3.png | O₂ 2D 切片 + cell 叠加 |

---

## 6. 自定义实验示例

### 示例 1: 修改 HT 温度 (41°C vs 47°C)

```python
# 在 scripts/run_v9.py 第 128 行附近修改
p = Params(HT_TEMP=41.0, ...)  # 41°C 温和热疗
```

### 示例 2: 启用 200³ grid (v9 高级功能)

```bash
python3 scripts/run_v9.py            # 不用 --skip-200
# Step 6 单独运行: python3 scripts/run_v9.py --step 6
# 耗时: ~70 min/4组 (10 步测试 482s)
```

### 示例 3: 自定义化疗 + 放疗组合

```python
p = Params(
    RT_ENABLED=True, RT_DOSE_GY=5.0,    # 5 Gy
    CHEMO_ENABLED=True, CHEMO_CONC=0.8,  # 高浓度
    CHEMO_MODEL="emax", CHEMO_IC50=0.3,
    HT_ENABLED=True, HT_TEMP=42.0,      # 温和热增敏
)
```

### 示例 4: 输出 3D 动画 (每个 step 一帧)

```python
from tumor_ca import TumorCA, Params
p = Params(GRID_DIM=3, GRID_SIZE=50, N_STEPS=88, HT_ENABLED=True, ...)
ca = TumorCA(params=p, step_hours=6.0, seed=42)
for step in range(88):
    # ... (使用 run_v9.py 中的双时间系统)
    # 每 step 保存 .npz
    np.savez(f'snap_{step:03d}.npz', grid=ca.grid, o2=ca.o2)
```

---

## 7. 已知问题与 v10 路线

详见 `docs/v9_代码审查报告.md` 第 4 节。

主要 v10 待办:
1. **HSP70 dynamics** — 实现 RIHR (radiation-induced heat resistance), 提升 RTHT 协同 R²
2. **空间异质性 HT 温度** — 引入球内温度梯度 (Pennes 生物热方程)
3. **200³ 完整 88 步** — 验证 BR19 完整尺寸下的预测
4. **多 seeds Monte Carlo** — 评估 surviving fraction 的统计分布 (而非均值)
5. **自适应时间步长** — 根据 HT 强度切换 6h/1min/10s

---

## 8. 引用与致谢

**论文**:
- Brüningk SC, et al. (2019) "A 3D model of tumour growth for in-silico clinical trials of vascular-targeting therapies" PLOS ONE
- Alarcón T, et al. (2003) "A cellular automaton model for tumour growth in inhomogeneous environment" JTB
- Pearce JA (2019) "Relationship between Arrhenius models" Int J Hyperthermia

**v9 模型**:
- 阶段 A-C: 基础 CA 引擎 + 化疗 + 放疗
- 阶段 D-E: 饥饿-死亡 + 缺氧分化 (p_hypoxiaDeath, p_clearNecrotic)
- 阶段 F: BR19 标定 (3D 100³, Day 3 offset, OER 连续, 球体重排)
- 阶段 G (v9): **HT 改进 + 大 grid + RTHT 组合**

---

## 9. 联系与反馈

代码包完整保存在: `/workspace/v9_code_bundle/`  
v9 输出: `/workspace/tumor_ca_v9_output/`  
v8 备份: `/workspace/v8_backup/` (4.1 MB)  
详细审查: `docs/v9_代码审查报告.md`  
使用指南: `docs/v9_模型指南.md`
