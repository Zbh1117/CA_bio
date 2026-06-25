# 方案 A 校准结果

## 输入
- 项目: `E:\桌面2.0\bioai\v9_code_bundle\v9_code_bundle`
- 观测 CSV: `E:\桌面2.0\裁剪工具\data\literature\bruningk2019\extracted\all_points.csv`
- 总耗时: `126.7s`

## 基线
- aggregate_loss: 6.9552
- mean_primary_r2: -8.3947
- params: HT_ALPHA0=0.04, HT_BETA=0.0002, HT_PLATEAU=0.01, P_CLEAR_DHT_HT=0.04
- HT 80 CEM43: R2=0.7034, terminal=597.9/754.3 um
- HT 240 CEM43: R2=-7.5048, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-0.4514, terminal=544.1/544.0 um
- 2 Gy + 160 CEM43: R2=-26.3261, terminal=0.0/180.7 um

## 粗筛最优
- aggregate_loss: 7.1933
- mean_primary_r2: -7.0085
- params: HT_ALPHA0=0.02865, HT_BETA=0.00013396, HT_PLATEAU=0.068633, P_CLEAR_DHT_HT=0.072028
- HT 80 CEM43: R2=0.9026, terminal=709.6/754.3 um
- HT 240 CEM43: R2=-7.4838, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-1.6886, terminal=669.9/544.0 um
- 2 Gy + 160 CEM43: R2=-19.7642, terminal=0.0/180.7 um

## 细化最优
- aggregate_loss: 7.2577
- mean_primary_r2: -7.1422
- params: HT_ALPHA0=0.035187, HT_BETA=0.00010798, HT_PLATEAU=0.061294, P_CLEAR_DHT_HT=0.064244
- HT 80 CEM43: R2=0.8355, terminal=692.4/754.3 um
- HT 240 CEM43: R2=-7.4738, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-1.9225, terminal=699.9/544.0 um
- 2 Gy + 160 CEM43: R2=-20.0078, terminal=0.0/180.7 um

## 3-seed 复核最优
- aggregate_loss: 7.3268
- mean_primary_r2: -4.9262
- params: HT_ALPHA0=0.035187, HT_BETA=0.00010798, HT_PLATEAU=0.061294, P_CLEAR_DHT_HT=0.064244
- HT 80 CEM43: R2=0.8555, terminal=708.8/754.3 um
- HT 240 CEM43: R2=-7.4902, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-2.2501, terminal=696.4/544.0 um
- 2 Gy + 160 CEM43: R2=-10.8202, terminal=0.0/180.7 um

## 结论
- 若 `HT 240` 与 `2 Gy + 160` 仍显著负 R2，说明高剂量 HT 杀伤曲线仍偏陡，仅靠这 4 个参数微调不能完全解释 RTHT 偏差。
- 若 `HT 80` 和 `2 Gy + 80` 有改善而高剂量仍差，偏差来源更像是高剂量 HT 机制缺失，而不是 RT 参数本身。
