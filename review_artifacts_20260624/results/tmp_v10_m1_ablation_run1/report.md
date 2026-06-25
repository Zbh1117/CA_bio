# T2 / M1 即时 RT+HT 增敏独立消融验收

## 设计
- 只启用 `USE_RTHT_SYNERGY`。
- 本轮只扫描 `RTHT_SYNERGY_ALPHA_MAX` 与 `RTHT_SYNERGY_CEM50`。
- 保持 `RTHT_SYNERGY_BETA_MAX = 0.0`，避免在 T2 就引入过强二次项。
- 目的不是最终联合拟合，而是验证 `M1` 能否只动 `RTHT`，并优先改善 `2 Gy + 80 CEM43`。

## 最优候选
- name: `m1_alpha0.45_cem40`
- overrides: `{'HT_ALPHA0': 0.04, 'HT_BETA': 0.0002, 'HT_PLATEAU': 0.01, 'P_CLEAR_DHT_HT': 0.04, 'USE_RTHT_SYNERGY': True, 'RTHT_SYNERGY_ALPHA_MAX': 0.45, 'RTHT_SYNERGY_BETA_MAX': 0.0, 'RTHT_SYNERGY_CEM50': 40.0, 'RTHT_SYNERGY_DECAY_HOURS': 24.0}`
- score: `0.0458`

## 相对基线变化
- HT 240 CEM43: ΔR2=+0.0000, terminal=0.0->0.0 um
- 2 Gy RT only: ΔR2=+0.0000, terminal=783.4->783.4 um
- 2 Gy + 80 CEM43: ΔR2=+0.0458, terminal=577.1->572.2 um
- 2 Gy + 160 CEM43: ΔR2=+0.7935, terminal=0.0->0.0 um

## 验收判断
- 若 `2 Gy + 80 CEM43` 明显改善、`2 Gy RT only` 基本不动、`HT 240` 不受影响，则说明 `M1` 作为联合特异性通道成立。
- 若 `2 Gy + 160 CEM43` 同时恶化，则符合预期：这说明还需要 `M2` 的高剂量保护 / 饱和机制。
