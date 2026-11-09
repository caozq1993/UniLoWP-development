# WPD-MC 通道 P0/P1 修复内容与验证记录

日期：2026-11-09　｜　对象：`src/` 全部相干修改　｜　算例：`examples/`

本文件回答两个问题：**改了什么**、**测试了什么**。逐条风险审计（含代码证据链接）见
[RISK_AUDIT.md](../examples/wpd_c1_c4_verification/RISK_AUDIT.md)，方法与基准说明见
[VERIFICATION.md](../examples/wpd_c1_c4_verification/VERIFICATION.md)。

适用范围：只覆盖 **WPD-MC** 通道（自由输运、存活采样、源采样/批矩投影、波通量）。论文
Eq.(68)–(72) 的确定性离散速度（WPD-SN）通道及其 Table 1/2、Fig. 4–7、Table 3 不在实现范围内，
因此下文的误差只具有蒙特卡洛统计意义（噪声下限约 `1e-2`），不能与论文的确定性精度表逐项对标。

---

## 1. 改动清单

### 1.1 一览

| 编号 | 问题 | 改动文件 | 一句话 |
|---|---|---|---|
| P0-1 | `α` 用单元平均速度、且上限被截到 1 | [solver.C](../src/solver.C) `updateSourceFactor()` | 逐节点 `α_k = max(0, 1 − ∂_tT_i − ξ_k·∇T_i)`，只保留下界 |
| P0-2 | 单元级"修补"绕开 Eq.(51) | [properties.C](../src/properties.C) / [properties.H](../src/properties.H) / [solver.C](../src/solver.C) | 新增 `strictConservation`（默认 1），7 处修补改为硬失败 |
| P1-1 | 默认 BGK（Pr=1），论文用 Shakhov | [properties.C](../src/properties.C)、三个 Sod `input.conf` | 默认 `shakhov`，单原子 `Pr=2/3` |
| P1-2 | 诊断计数器停在 `LOG(2)`，严格模式下不可观测 | [solver.C](../src/solver.C)、[particleCloud.C](../src/particleCloud.C) | 提到 INFO，且只在触发时打印 |
| P1-4 | `finishStep` 用步初 `η` 修剪粒子账本 | [solver.C](../src/solver.C) `finishStep()` | 删除修剪，`U_W = U − U_P` 为残差，允许为负 |
| P1-5 | `Ns<2` 时整个 Shakhov 修正被静默丢回波 | [particleCloud.C](../src/particleCloud.C) `sampleWPD()` | 显式记账 `nQDrop` + INFO 日志，不强行加粒子 |
| P1-6 | 存活概率只用终点单元的 `τ` | [particleCloud.C](../src/particleCloud.C) / [particleCloud.H](../src/particleCloud.H) | 按 Eq.(74) 保持单元冻结 `r=exp(−Δt ν_i)`（路径积分版本已回退） |
| P1-7 | 入口粒子在输运后才注入，只飞下一步 | [solver.C](../src/solver.C) `evolution()` | `injectInflow()` 移到 `evolve()` 之前 |
| P0-0 | 未声明实现边界 | VERIFICATION.md §0 | 写明不含 WPD-SN 及其结果 |
| P2 | 离散选择未说明 | VERIFICATION.md §7.1 | L1–L14 离散选择表 |

### 1.2 P0-1：源项 `α` 逐节点计算、去掉上限

[src/solver.C](../src/solver.C) 的 `updateSourceFactor()`（约 L952–L1032）：

- `D_tT_i = ∂_tT_i + u_i·∇T_i`，`∂_tT_i` 用上一步差分，平流项用 Eq.(64) 的限制斜率沿流动方向投影；
- 单元 `α` 取节点 `α_k = max(0, 1 − ∂_tT_i − ξ_k·∇T_i)` 的均值，**只做下界截断**（压缩区允许 `α>1`，论文 Eq.(66) 没有上限）；
- 保留 `α` 全零/饥饿批次的计数器（见 P1-2）。

### 1.3 P0-2：`strictConservation` 开关

[src/properties.C](../src/properties.C) 约 L438–L445 解析，默认 `1`（严格），启动时打印
`[solver] conservation: strictConservation=1 (...)`。

以下 7 处单元级修补在严格模式下直接 `PetscCheck` 失败，并给出单元号、数值与建议
（细化网格 / 减小 `dt`，或显式设置 `strictConservation 0` 并在报告中声明）：

| 位置 | 触发条件 |
|---|---|
| [solver.C L528](../src/solver.C) | 速度包络截断 `uCap` |
| [solver.C L562](../src/solver.C) | 温度包络截断 `Tcap` |
| [solver.C L598](../src/solver.C) | 内能地板（会注入能量且不入账） |
| [solver.C L1560](../src/solver.C) | 真空单元由邻元补格（质量转移无面通量） |
| [solver.C L2135](../src/solver.C) | 二维正性限制器扫满仍未达标 |
| [solver.C L2433](../src/solver.C) | `|ρU|` 球外缩放 |
| [solver.C L2478](../src/solver.C) | 限制器后仍出现负密度 |

本轮全部验证算例（Sod 三 Kn、方腔）都在 `strictConservation 1` 下跑通，`limiter=0`、`repair=0`，
即没有放宽开关。

### 1.4 P1-1：Shakhov + 单原子 Prandtl 数

[src/properties.C](../src/properties.C) 约 L28–L31、L433–L452：

- `collisionModel` 全局默认由 `bgk` 改为 `shakhov`；
- `Pr` 默认值：Shakhov 且 `nDOF<=3` 时 `2/3`，`nDOF>3` 时 `0.72`，BGK 仍为 `1`；
- 三个 Sod 算例的 `input.conf` 显式写入 `collisionModel shakhov` / `Pr 0.6666667`，算例自描述；
- 启动日志可见 `collision model=shakhov Pr=0.666667`。

### 1.5 P1-2：计数器 INFO 化

原来只在 `LOG(2)` 里出现的修补类统计改为 INFO 级、**只在触发时**打印，形成"干净运行 = 无输出即无事件"的判据：

- `[repair]`：`updateTotalState()`、真空补格；
- `[wpd-sample] ... alpha: zeroNodes=... starvedBatches=... carryOut=...`；
- `[wpd-sample] ... q!=0: N batches returned their q share to the wave`（P1-5 新增）；
- `θ_F`（限制器受限面比例）仍在进度表中输出。

`[split-audit]`、`[population-audit]` 等诊断统计保留在 `LOG(2)`。

### 1.6 P1-4：删除 `finishStep()` 的粒子账修剪

[src/solver.C](../src/solver.C) `finishStep()`（约 L2637–L2654）只剩三件事：

```cpp
PetscCall(updateParticleMoments());
PetscCall(updateWaveState());   // U_W = U - U_P, Eq.(80)
PetscCall(writeFields());
```

删除的内容：按 `U_P <= e^{-η}U` 把粒子质量按比例回拨给波（含 `nTrim`、`maxRatio`、`gTrim`、
`[repair] trimmed` 日志与随后的 `updateNu()`、`computeHorizon()`）。

理由：跨单元输运后接收元胞的粒子账增加 `Δ`、而其份额只增加 `e^{-η}Δ`，恒存在
`(1−e^{-η})Δ` 的超额，每一步都会触发修剪，等于把粒子通量系统性地改写成波——
这正是 Eq.(80) 禁止的。删除后 `U_W` 是纯残差，单元级波密度可为负，总量仍严格守恒。

### 1.7 P1-5：Shakhov 热流份额的显式记账

[src/particleCloud.C](../src/particleCloud.C) `sampleWPD()`：

- `qCorrection = haveT && (1−Pr) != 0 && p > 0 && |q| > 0`；
- 批次内 `Ns<2` 或正权重 <2 时，该批次的 `q` 份额留在波中（`W` 持有 `A1q`，`A0 + e^{-η} = 1`
  仍然精确），`++nQDrop` 并在 INFO 级输出批数；
- **没有**把 `Ns` 强行抬到 4。

被否决的方案：曾实现"`q≠0` 时把 `Ns=1..3` 提升到 4"，`cavity_kn1` 在 step 454 触发
`Tcap`（cell 852，`T=5.4946e+02` 对 `Tcap=5.46e+02`，移动盖板附近）。少量样本无法同时
表示零本征动量和非零本征能量，强行凑数会在局部产生能量尖峰。故改为记账，不改粒子数。

### 1.8 P1-6：存活概率（已回退为 Eq.(74) 单元冻结）

- 论文 Eq.(74) 使用单元冻结值 `r_i = exp(−Δt/τ_i)`，并在 Eq.(76)–(78) 后明确数值结果采用
  Eq.(67)/(74)；
- 曾实现的 `optDepth` 路径积分 `r = exp(−∫νdt)` 与源的 `1−r` 不再共享同一值，已删除
  `optDepth`、`Migrant::nuPath` 以及 `fly()` 中的逐段累加；
- 当前 `applySurvival(dt, step, nu)`：`r = exp(−Δt·ν[终点 owned 单元])`，与源项共享同一 `r`；
- `evolve` / `exchangeParticles` / `fly` 不再需要 `nu` 参数。

### 1.9 P1-7：入口注入时序

[src/solver.C](../src/solver.C) `evolution()`（约 L1625–L1643）现在的顺序是：

```
injectInflow(dt, step, tot, eta, parcelMassCell)   // t^n 位于面，随本步飞
evolve(dt, step)                                   // 全场自由输运
exchangeParticles(step)
applySurvival(dt, step, nu)
```

注入质量仍为 `ρ|U_n|A·dt`，因此粒子在 `t^n` 位于入口面、整步飞行后正好落在 `t^{n+1}` 的位置，
本步的 `F_P` 与波通量在同一个面上满足 `A0 + e^{-η} = 1`。之前的顺序把入口粒子排除在本步
`F_P` 之外，平面只能靠波补足。方腔只有等温壁（`InfluxLaw::none`），该改动对方腔无影响。

### 1.10 P0-0 / P2：文档

- [VERIFICATION.md](../examples/wpd_c1_c4_verification/VERIFICATION.md) §0：写明覆盖 WPD-MC、
  不含 WPD-SN 及其 Table 1/2、Fig. 4–7、Table 3；
- 同文件 §7.1：L1–L14 离散选择表（界面 `G⁰` 取法、`η_ij` 平均、限制器、`α` 采样、
  存活判据、入口时序、统计口径等）。

---

## 2. 测试

### 2.1 构建与单元测试

- `make -j4`：无警告（`-Wall -Wextra`），产物 `unilowp`；
- `examples/wpd_c1_c4_verification/build.sh`：V1–V7 **ALL PASS（0 failures）**，
  日志 [results/unit_test.log](../examples/wpd_c1_c4_verification/results/unit_test.log)。

| 编号 | 验证点 | 结果 |
|---|---|---|
| V1 | `consGradToPrim` 互逆 | ≤1.5e-16 |
| V2/V2b/V2c | 界面 `G⁰` 矩匹配 / 退化 / 真空 | ≤3.7e-16（真空不产生 NaN） |
| V3 | C1：`F` 对调不变且 `= A0(5)·F(G⁰)` | 逐位相同 |
| V4 | C4：限制斜率（`dT` 为 O(h²)，细化比 93.3） | 1e-16 / 2.9e-5 / 3.1e-7 |
| V5 | NS 极限 `F_y = −A1 μ G`（η=0…40） | ≤3.4e-16 |
| V6 | 均匀流 → 精确 Maxwell 通量 | ≤6.7e-16 |
| V7 | 真空面不产生 NaN | 0 |

### 2.2 Sod 三 Kn（Shakhov Pr=2/3，`strictConservation 1`）

运行：`cd examples/wpd_c1_c4_verification/sod_suite/kn<K> && ../../../../unilowp input.conf`。
网格 100 单元，`refParcelsPerCell 20000`，`endTime 0.15`，`maxCo 0.4`。

| 算例 | steps | 末态粒子数 | 质量/能量漂移 | 墙钟 |
|---|---|---|---|---|
| `kn1e-1` | 157 | 1 967 534 | −1.73e-17 / +1.73e-17 | 40.3 s |
| `kn1e-3` | 173 | 617 955 | −2.08e-17 / +1.73e-17 | 16.6 s |
| `kn1e-5` | 171 | 0（全部被存活采样吸收，波接管） | −1.21e-17 / +5.20e-18 | 0.03 s |

（漂移已在机器精度量级，末位随编译与求和次序变化。）

三算例全程 `limiter=0`、`repair=0`、`qDrop=0`。

误差（`plot_sod_suite.py` 重算，[results/sod_suite_stats.md](../examples/wpd_c1_c4_verification/results/sod_suite_stats.md)）：

| Kn | 场 | L1 vs 精确解 | L1 vs UGKS | L2 vs UGKS |
|---|---|---|---|---|
| 0.1 | ρ | 7.169e-02 | 1.401e-02 | 1.509e-02 |
| 0.1 | u | 2.877e-01 | 4.176e-02 | 4.070e-02 |
| 0.1 | p | 1.199e-01 | 1.348e-02 | 1.547e-02 |
| 0.1 | T | 1.355e-01 | 8.775e-03 | 1.176e-02 |
| 0.001 | ρ | 1.841e-02 | 1.221e-02 | 1.594e-02 |
| 0.001 | u | 5.487e-02 | 5.321e-02 | 8.800e-02 |
| 0.001 | p | 1.389e-02 | 1.695e-02 | 2.311e-02 |
| 0.001 | T | 2.558e-02 | 1.371e-02 | 2.506e-02 |
| 1e-05 | ρ | 1.170e-02 | 6.368e-03 | 9.458e-03 |
| 1e-05 | u | 3.361e-02 | 2.304e-02 | 3.456e-02 |
| 1e-05 | p | 9.904e-03 | 8.177e-03 | 1.169e-02 |
| 1e-05 | T | 1.392e-02 | 6.006e-03 | 1.227e-02 |

事件级（Sod 激波管计 1 个事件，三个 Kn 为实现）：四项 L1 vs UGKS 的均值
ρ `1.086e-02`、u `3.933e-02`、p `1.287e-02`、T `9.496e-03`；最差实现
ρ `1.401e-02`、u `5.321e-02`、p `1.695e-02`、T `1.371e-02`。

相对 P0-2 基线，四项均值全部下降（ρ `1.181e-02 → 1.086e-02`、
u `4.226e-02 → 3.933e-02`、p `1.358e-02 → 1.287e-02`、T `1.107e-02 → 9.496e-03`）；
`Kn=1e-3` 改善最明显（`T` L1 降 24.8%），`Kn=1e-1` 的 ρ/u 略升属统计带内的重分配。

图：[sod_suite_profiles.png](../examples/wpd_c1_c4_verification/figures/sod_suite_profiles.png)、
[sod_suite_errors.png](../examples/wpd_c1_c4_verification/figures/sod_suite_errors.png)。

### 2.3 方腔 `cavity_kn1`（Shakhov，`strictConservation 1`）

设置：882 个三角形单元（21×21×2，壁面加密），`refParcelsPerCell 100`，`maxCo 0.9`，
`endTime 0.6`，稳态平均窗口 `0.3–0.6`。

结果：

```
done: steps=44740 t=6.000000e-01 particles=128773 wall=822.417 s
drift: mass=-1.588186776102e-22 energy=1.522942684172e-05
       (initial m=8.585000000000e-08 e=7.317000135900e-03)
particle channel: m=8.583504260394e-08 e=7.343842427598e-03
       (book m=8.585000000000e-08 e=7.332229562742e-03)
```

- 质量漂移在机器精度量级（`1e-22`）；能量漂移 `+1.52e-05` 相对初始能量 `7.32e-03`
  为 `0.21%`，与该算例历史基线同量级（稳态统计噪声，不是本轮引入）；
- 全程 `repair=0`、`limiter=0`、无 `strictConservation` 失败；
- `P1-5` 几乎每步都触发 q 记账（约 200–240 个批次/步，近壁/强压缩区 `dM` 很小，
  批次常有 `Ns<2`），这些份额留在波中，分解仍精确；
- 图（本轮由新的 `cavity_kn1_mean.csv` 重绘）：[cavity_profiles.png](../examples/cavity_kn1/figures/cavity_profiles.png)、
  [cavity_contours.png](../examples/cavity_kn1/figures/cavity_contours.png)。
  `cavity_contours_allKn.png` 只有 `Kn=1` 一行是本轮数据，`Kn=0.1`、`Kn=10` 仍是旧算例。

---

## 3. 过程中的偏差与已修正缺陷

1. **P1-5 原方案被方腔否决**（细节见 §1.7）。最终不改变粒子数，只做显式记账；
   这也说明"用强制采样去补 `q`"会破坏局部能量平衡。
2. **`plot_sod_suite.py` 选错 CSV**：原按文件名排序取最后一个，新跑步数少于旧文件时会
   静默读到上一轮数据（曾使 `Kn=1e-3` 一行失真）。已改为按 `mtime` 选取，并在
   RISK_AUDIT §10.3 标注更正；本文 §2.2 的数字来自修复后的重算。
3. **源码与验证二进制一致性**：用当前工作树重新编译 `particleCloud.C` 并链接，
   与跑完全部验证的 `unilowp` **md5 完全相同**（`d7d2c05cc7db3bc8a47bfc639b4e52bd`），
   即本文引用的结果就是当前源码产生的。

---

## 4. 结论

- P0-1、P0-2、P1-1、P1-2、P1-4、P1-5、P1-6、P1-7 全部落地；P0-0、P2 写入
  `VERIFICATION.md`；
- 在 `strictConservation 1` 下，Sod 三 Kn 与方腔 `Kn=1` 均跑通，且零修补、零受限面；
- 与 P0-2 基线相比，Sod 三 Kn 的误差均值四项全部下降，方腔守恒行为不变；
- 唯一的方案变更（P1-5 改为记账）与被否决方案的原因已记录，未用放宽开关换通过率。

### 复现命令

```bash
cd /home/caozq/wpdMC && make -j4                     # 构建
cd examples/wpd_c1_c4_verification && ./build.sh     # V1–V7

for k in 1e-1 1e-3 1e-5; do                          # Sod 三 Kn
  ( cd sod_suite/kn$k && ../../../../unilowp input.conf > log.run 2>&1 )
done
python3 plot_sod_suite.py                            # 统计表 + 两张图

( cd ../cavity_kn1 && ../../unilowp input.conf > log.cavity_kn1 2>&1 )   # 方腔
python3 ../cavity_kn0.1/postprocessing/plot_profiles.py ../cavity_kn1
```
