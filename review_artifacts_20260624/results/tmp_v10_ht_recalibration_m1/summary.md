# 方案 A 校准结果

## 输入
- 项目: `E:\桌面2.0\bioai\v9_code_bundle\v9_code_bundle`
- 观测 CSV: `E:\桌面2.0\裁剪工具\data\literature\bruningk2019\extracted\all_points.csv`
- 总耗时: `387.8s`

## 基线
- aggregate_loss: 6.9743
- mean_primary_r2: -8.4103
- params: HT_ALPHA0=0.04, HT_BETA=0.0002, HT_PLATEAU=0.01, P_CLEAR_DHT_HT=0.04
- HT 80 CEM43: R2=0.7034, terminal=597.9/754.3 um
- HT 240 CEM43: R2=-7.5048, terminal=0.0/465.2 um
- 2 Gy + 80 CEM43: R2=-0.5371, terminal=561.0/544.0 um
- 2 Gy + 160 CEM43: R2=-26.3025, terminal=0.0/180.7 um

## 粗筛最优
- aggregate_loss: 4.4692
- mean_primary_r2: -14.3522
- params: HT_ALPHA0=0.038593, HT_BETA=3.41e-05, HT_PLATEAU=0.115347, P_CLEAR_DHT_HT=0.024079
- HT 80 CEM43: R2=0.8377, terminal=767.4/754.3 um
- HT 240 CEM43: R2=-1.2322, terminal=311.1/465.2 um
- 2 Gy + 80 CEM43: R2=-3.6054, terminal=759.2/544.0 um
- 2 Gy + 160 CEM43: R2=-53.4088, terminal=627.8/180.7 um

## 细化最优
- aggregate_loss: 4.5334
- mean_primary_r2: -14.2191
- params: HT_ALPHA0=0.043729, HT_BETA=2.749e-05, HT_PLATEAU=0.101158, P_CLEAR_DHT_HT=0.016295
- HT 80 CEM43: R2=0.7910, terminal=777.7/754.3 um
- HT 240 CEM43: R2=-1.5475, terminal=495.2/465.2 um
- 2 Gy + 80 CEM43: R2=-3.7718, terminal=780.6/544.0 um
- 2 Gy + 160 CEM43: R2=-52.3479, terminal=605.0/180.7 um

## 3-seed 复核最优
- aggregate_loss: 4.7160
- mean_primary_r2: -14.6598
- params: HT_ALPHA0=0.047213, HT_BETA=3.276e-05, HT_PLATEAU=0.126775, P_CLEAR_DHT_HT=0.032837
- HT 80 CEM43: R2=0.8017, terminal=763.6/754.3 um
- HT 240 CEM43: R2=-2.1895, terminal=257.6/465.2 um
- 2 Gy + 80 CEM43: R2=-3.5492, terminal=765.2/544.0 um
- 2 Gy + 160 CEM43: R2=-53.7022, terminal=629.4/180.7 um

## 结论
- 若 `HT 240` 与 `2 Gy + 160` 仍显著负 R2，说明高剂量 HT 杀伤曲线仍偏陡，仅靠这 4 个参数微调不能完全解释 RTHT 偏差。
- 若 `HT 80` 和 `2 Gy + 80` 有改善而高剂量仍差，偏差来源更像是高剂量 HT 机制缺失，而不是 RT 参数本身。
