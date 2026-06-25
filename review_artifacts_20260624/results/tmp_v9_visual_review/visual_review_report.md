# v9 可视化与审查报告

## 输出文件
- `fig_main_trajectories`: `E:\桌面2.0\裁剪工具\tmp_v9_visual_review\fig_main_trajectories.png`
- `supp_s1_r2_heatmap`: `E:\桌面2.0\裁剪工具\tmp_v9_visual_review\supp_s1_r2_heatmap.png`
- `supp_s2_terminal_error`: `E:\桌面2.0\裁剪工具\tmp_v9_visual_review\supp_s2_terminal_error.png`
- `supp_s3_raw_vs_resampled`: `E:\桌面2.0\裁剪工具\tmp_v9_visual_review\supp_s3_raw_vs_resampled.png`
- `supp_s4_mechanism_matrix`: `E:\桌面2.0\裁剪工具\tmp_v9_visual_review\supp_s4_mechanism_matrix.png`

## 图注
- 主图 `fig_main_trajectories`：对 6 个关键处理组叠加展示原始图片抽提点、当前 7 个统一观测日重采样点，以及 `v9 baseline`、`v10 M1 best`、`v10 M1 + HT recal` 三个代表模型轨迹。它直接回答“当前偏差来自 HT-only 还是 RTHT 联合机制”。
- 补图 `supp_s1_r2_heatmap`：按“模型版本 × 处理组”展示 R² 热图，用来快速定位哪些机制或调参只是在转移误差，而不是真正提升整体一致性。
- 补图 `supp_s2_terminal_error`：展示各模型在终点直径上的预测偏差（pred - obs）。正值表示高估肿瘤残留或再增长，负值表示过度杀伤 / 过早清零。
- 补图 `supp_s3_raw_vs_resampled`：逐组对照原始抽提点与统一 7 点重采样结果，审查数据压缩是否扭曲原始时间走势。
- 补图 `supp_s4_mechanism_matrix`：汇总 `M1/M2/M3` 在两组 RTHT 敏感组上的 R²，专门检查“中剂量联合改善”与“高剂量联合解耦”是否能同时成立。

## 生物学洞见
- `Control` 与 `2 Gy RT only` 在多个版本下都保持高 R²，说明基础增殖和纯 RT 路径已经相对稳定，当前主偏差不在肿瘤自然生长主时标。
- `HT 240 CEM43` 与 `2 Gy + 160 CEM43` 是最强冲突源。基线模型容易把高热组推向过早塌零，而一旦单独重标定 HT-only 参数，又会把联合组拉成明显过长再增长，说明问题更像“RTHT 联合动力学缺失”，而不是单纯 HT 杀伤强度不对。
- `M1` 能改善 `2 Gy + 80 CEM43` 而基本不动 `RT only`，支持“即时 radiosensitization / repair inhibition”方向成立；但它无法同时修好 `HT 240` 和 `RTHT 160`，说明联合机制不能只有一个单调增强通道。
- `M2` 在 `80` 与 `160` 之间制造了可观察的剂量门控，提示高热端可能存在 stress-memory / thermotolerance / protection-like 饱和效应；不过当前参数下它更像是在两端搬运误差，而不是完成解耦。
- `M3` 让 `RT before HT` 与 `HT before RT` 真正产生差异，说明项目里此前最关键的“时序压缩”问题已经被技术上打开。下一轮若继续推进机制，应优先围绕事件级 repair window 和 delayed death/clearance，而不是继续只拧 4 个 HT 参数。

## 数据审查摘要
- 当前数字化数据共 `204` 个点，覆盖 `10` 个处理组：`{'10 Gy': 20, '2 Gy': 21, '2 Gy + 160 CEM43': 19, '2 Gy + 40 CEM43': 21, '2 Gy + 80 CEM43': 20, '240 CEM43': 20, '40 CEM43': 22, '5 Gy': 22, '80 CEM43': 21, 'Control': 18}`。
- 数据来源为截图半自动抽提，`y_sem_um` 目前为空；适合用于模型对照与机制筛查，但不应被误写成出版社原始测量表。
- 当前统一观测日为 `4, 7, 11, 14, 18, 21, 25` 天，使用 `piecewise_linear_clamped` 重采样，与现行 `run_v9.py` 一致。

## 关键数值提示
- 当前最差 R²: `ht_only_best` / `2 Gy + 160 CEM43` = `-59.2062`。
- 当前最好 R²: `m1_best` / `2 Gy RT only` = `0.9702`。
- 最大终点偏差: `ht240_fit_candidate` / `2 Gy + 160 CEM43` = `471.20 um`。