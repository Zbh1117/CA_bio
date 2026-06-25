# P2-9 RTHT 联合机制复审

## 代码级机制盘点
- RT 仅在 `step == RT_TIME_HOURS` 时触发，且在当前顺序里先于 HT 后续效应与 reoxygenation 计算。
- HT 直接杀伤发生在 `_update_cells()` 内，作用于分裂中的癌细胞和 dormant 细胞。
- `USE_DHT_CLEAR` 与 `USE_REOXYGENATION` 是当前唯一显式新增的 RTHT 相关后处理机制，但它们本质上是 HT 后效，不是 RT 特异性交互。
- 代码中未发现 `HSP70`、`thermotolerance`、`repair inhibition`、`TER` 或 `RIHR` 的显式状态变量或动力学。
- 因此外推结论是：当前模型的 RTHT 基本上仍是“RT + HT + 一点 HT 后 reoxygenation”，而不是文献意义上的机制化 thermoradiotherapy。

## 消融结果
### 关闭 v9 新增机制
- 与 baseline 相比：
- HT 80 CEM43: ΔR2=+0.0938, terminal Δ=+53.7 um (589.2 -> 642.9)
- HT 240 CEM43: ΔR2=+0.0063, terminal Δ=+0.0 um (0.0 -> 0.0)
- 2 Gy + 80 CEM43: ΔR2=-1.1832, terminal Δ=+74.5 um (577.1 -> 651.6)
- 2 Gy + 160 CEM43: ΔR2=+3.8450, terminal Δ=+0.0 um (0.0 -> 0.0)

### 单独关闭 DHT clear
- HT 80 CEM43: ΔR2=+0.0126, terminal Δ=-0.5 um (589.2 -> 588.7)
- HT 240 CEM43: ΔR2=+0.0071, terminal Δ=+0.0 um (0.0 -> 0.0)
- 2 Gy + 80 CEM43: ΔR2=-0.3076, terminal Δ=+44.5 um (577.1 -> 621.7)
- 2 Gy + 160 CEM43: ΔR2=+5.8008, terminal Δ=+0.0 um (0.0 -> 0.0)

### 单独关闭 reoxygenation
- HT 80 CEM43: ΔR2=+0.0963, terminal Δ=+58.6 um (589.2 -> 647.8)
- HT 240 CEM43: ΔR2=+0.0280, terminal Δ=+0.0 um (0.0 -> 0.0)
- 2 Gy + 80 CEM43: ΔR2=-0.5545, terminal Δ=+61.3 um (577.1 -> 638.4)
- 2 Gy + 160 CEM43: ΔR2=+0.3628, terminal Δ=+0.0 um (0.0 -> 0.0)

### 代表性参数折中验证
- `ht240_fit_candidate` 能明显缓解 `HT 240` 塌零，但会把 `2 Gy + 160` 拉到严重过长。
- `rtht80_fit_candidate` 能相对保住 `2 Gy + 80`，但 `HT 240` 仍然接近塌零。

## 机制层结论
- DHT clear 与 reoxygenation 的确会改变曲线，但影响主要集中在 HT-only 与 HT 后再生长形态上。
- 它们不足以解释或修复 `RTHT 80 / 160` 与 `HT 240` 之间的结构性冲突。
- 当前代码里缺少的不是单纯一个“再调强一点或弱一点”的参数，而是 RT 与 HT 之间的显式联动机制。
- 从代码结构看，最值得进入下一轮实现与验收的机制优先级是：
- 1. 并发 RT+HT 的即时 radiosensitization / repair inhibition 通道。
- 2. 具有时间记忆的 HT-induced stress state，用于描述 thermotolerance 或 HSP70 保护。
- 3. 更真实的 RTHT 时序分辨率，不再把所有联合作用压缩到一个 6h 主步内。

## 验收判断
- 通过：已经完成代码级盘点、机制消融、代表性参数反例验证，并形成可复跑结果。
- 结论：P2-9 可以从“实现误差排查”正式转入“机制增强设计”，不建议继续只做 HT 侧 4 参数微调。
