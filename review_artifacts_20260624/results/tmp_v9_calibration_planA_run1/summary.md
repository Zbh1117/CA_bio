# 方案 A 校准结果

## 输入
- 项目: `E:\桌面2.0\bioai\v9_code_bundle\v9_code_bundle`
- 观测 CSV: `E:\桌面2.0\裁剪工具\data\literature\bruningk2019\extracted\all_points.csv`
- 总耗时: `541.4s`

## 基线
- aggregate_loss: 6.9552
- mean_primary_r2: -8.3947
- params: HT_ALPHA0=0.04, HT_BETA=0.0002, HT_PLATEAU=0.01, P_CLEAR_DHT_HT=0.04
- HT 80 CEM43: R2=0.7034, terminal=597.9/754.3 um
- HT 240 CEM43: R2=-7.5048, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-0.4514, terminal=544.1/544.0 um
- 2 Gy + 160 CEM43: R2=-26.3261, terminal=0.0/180.7 um

## 粗筛最优
- aggregate_loss: 4.7624
- mean_primary_r2: -14.4904
- params: HT_ALPHA0=0.012, HT_BETA=3e-05, HT_PLATEAU=0.1, P_CLEAR_DHT_HT=0.06
- HT 80 CEM43: R2=0.8193, terminal=784.4/754.3 um
- HT 240 CEM43: R2=-2.5202, terminal=452.0/465.2 um
- 2 Gy + 80 CEM43: R2=-3.6610, terminal=786.0/544.0 um
- 2 Gy + 160 CEM43: R2=-52.5995, terminal=607.4/180.7 um

## 细化最优
- aggregate_loss: 4.7363
- mean_primary_r2: -16.9208
- params: HT_ALPHA0=0.05082, HT_BETA=3.145e-05, HT_PLATEAU=0.138164, P_CLEAR_DHT_HT=0.05953
- HT 80 CEM43: R2=0.7743, terminal=785.5/754.3 um
- HT 240 CEM43: R2=-2.1297, terminal=458.5/465.2 um
- 2 Gy + 80 CEM43: R2=-3.3163, terminal=756.6/544.0 um
- 2 Gy + 160 CEM43: R2=-63.0113, terminal=659.2/180.7 um

## 3-seed 复核最优
- aggregate_loss: 4.7540
- mean_primary_r2: -16.0200
- params: HT_ALPHA0=0.05082, HT_BETA=3.145e-05, HT_PLATEAU=0.138164, P_CLEAR_DHT_HT=0.05953
- HT 80 CEM43: R2=0.7994, terminal=763.4/754.3 um
- HT 240 CEM43: R2=-2.2902, terminal=464.8/465.2 um
- 2 Gy + 80 CEM43: R2=-3.3831, terminal=759.0/544.0 um
- 2 Gy + 160 CEM43: R2=-59.2062, terminal=646.9/180.7 um

## 结论
- 若 `HT 240` 与 `2 Gy + 160` 仍显著负 R2，说明高剂量 HT 杀伤曲线仍偏陡，仅靠这 4 个参数微调不能完全解释 RTHT 偏差。
- 若 `HT 80` 和 `2 Gy + 80` 有改善而高剂量仍差，偏差来源更像是高剂量 HT 机制缺失，而不是 RT 参数本身。
