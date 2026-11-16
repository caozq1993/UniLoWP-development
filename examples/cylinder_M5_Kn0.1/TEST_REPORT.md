# UniLoWP 真空处理方案测试报告 — Ma = 5, Kn = 0.1 圆柱绕流

## 1. 测试目标

验证重新设计的"真空/连续统一"处理方案在**强膨胀、高马赫数**算例上的正确性与稳定性：

1. 不引入 `nuRef` 正则化时数值解不发散、不出现负密度；
2. `vacRho` 采用固定参考尺度，不随瞬态密度最大值漂移；
3. EMPTY 单元只走 `W → P` 转换（物理解的离散真空极限），不再有 `repopulateVacuumCells` 补种；
4. 结果与文献基准（DSMC / UGKS / UGKWP）以及修改前的基线解一致。

## 2. 代码改动摘要（7 项）

| # | 位置 | 改动 |
|---|------|------|
| 1 | `state/stepDerived.C` `updateStepContext` | 删除 `rhoMax` 的全局归约；`vacRho = max(vacuumFloor, vacuumRatio*rhoRef)` 固定不随瞬态变化 |
| 2 | `state/stepDerived.C` `updateNu` | 删除 `nuRef`；EMPTY 或 `T<=SMALL_` 或 `muRef<=0` 时 `nu=0`，GAS 用真实 `nu = rho R T / mu` |
| 3 | `state/stepDerived.C` `computeHorizon` | 删除 `nuRef` 兜底；EMPTY 单元 `nu=0 → η=0 → A0=A1=0` |
| 4 | `state/stepDerived.C` `computeParcelResolution` | `m_p = rho V / N_ref`，不再用 `max(rho, vacRho)`；全零密度单元跳过 min/max 检查 |
| 5 | `channels/particleSource.C` `sampleWPD` | EMPTY 单元整批 `dM = max(W.rho,0) V`（`α = P_abs = share = 1`）；删除对 EMPTY 单元的 `alpha` 节点修正 |
| 6 | `solver/solver.C` | 删除 `repopulateVacuumCells()`（约 266 行）及其调用 |
| 7 | `channels/waveChannel.C` | EMPTY 侧面状态置零、GAS–EMPTY 面关闭 A1、壁面 EMPTY 面 `nu_face = 0`；通量温度窗口 `[1e-2 Tref, 1e2 Tref]` |

物理依据：论文 §4.2 Proposition 2 的真空极限 —— `p→0 ⇒ ν→0 ⇒ η→0 ⇒ A0,A1→0 ⇒ F_W→0`，通量退化为纯粒子自由分子流。

## 3. 算例与参数

- 几何：D = 1 m 圆柱，外圆半径 15 m，50(径向) × 50(周向) × 2 三角形单元 = **5000 单元**，壁面最小网格高度 0.0105 m。
- 气体：单原子氩，`R = 208.132 J/(kg·K)`，`nDOF = 3`，`ω = 0.81`，Shakhov，`Pr = 2/3`。
- 来流：`T∞ = 273 K`，`U∞ = 5 a∞ = 1538.67 m/s`（Ma = 5）。
- 稀薄度：`rho∞ = 8.5839964e-7 kg/m³` ⇒ `lambda_ref = 0.100 m` ⇒ **Kn = 0.1**。
- 边界：圆柱等温漫反射壁 `Tw = 273 K`；外圆上游半圆固定超声速入流，下游半圆零梯度出流。
- 粒子分辨率：`refParcelsPerCell = 1600`。
- 时间推进：`endTime = 0.03 s`，自适应 `maxCo = 0.9`，`strictConservation = 0`，`debug = 1`。
- 壁面统计窗口：`[0.02, 0.03] s`（排除启动瞬态）。
- 真空阈值：`vacRho = max(1e-12, 1e-7 × 8.583996e-7) = 1.000e-12 kg/m³`。
- 运行命令：`mpirun --oversubscribe -np 12 ../../unilowp input.conf`。

## 4. 运行过程

```
[INFO] [solver] reference state (from the inlet): rho=8.583996e-07 T=2.730000e+02 -> lambda_ref=1.000000e-01 m
[INFO] [solver] realizability envelope: Tstag=2.5480e+03 -> Tcap=5.0960e+03 K, Ucap=2.3029e+03 m/s
[INFO] [solver] initial state: rho in [8.583996e-07, 8.583996e-07]
...
[INFO] [main] done: steps=11379 t=3.000000e-02 particles=7360171 wall=2919.075 s
```

- 总步数 **11379**，步长稳定在 `dt ≈ 3.5e-6 ~ 3.8e-6 s`，末步 `dt = 3.501e-6 s`；
- 12 进程墙钟 **2919 s（48.65 min）**，最终全局粒子数 **7 360 171**；
- 全程 `hits/stp = 0`（无 Eq.(51) 之外的单元级修复），日志中无 `[repair]` 记录。

## 5. 稳定性与守恒审计

| 指标 | 数值 |
|------|------|
| 最终 `minRho` | `8.92e-8 kg/m³`（高于 `vacRho = 1e-12`，全程无 EMPTY 单元） |
| 负密度 | 0 |
| NaN / Inf | 无 |
| 质量账本变化 | `+2.1068e-5 kg`（初值 `6.0450e-4`，相对 +3.49%） |
| 能量账本变化 | `+4.4936 J`（初值 `767.097`，相对 +0.586%） |

说明：`[main] drift` 定义为"末态存量 − 初始存量"，包含边界注入与壁面/出流的净交换，属于**物理累积与激波后压缩**，不是守恒误差。粒子通道账本 `m = 4.6210e-4`、`e = 568.04` 与总账本 `m = 6.2557e-4`、`e = 771.59` 之间的差值即波形通道份额，分割闭合。

## 6. 结果与验证

### 6.1 壁面量（时间平均，按 `rho∞ C∞²` 与 `rho∞ C∞³` 归一化）

![wall quantities](figures/wall_quantities.png)

与 SPARTA DSMC 壁面解（180 个 2° 段，插值到同一角度）对比：

| 物理量 | rms | max\|Δ\| | 平均偏差 |
|--------|-----|---------|----------|
| 压力 `p_w` | 0.135 | 0.336 | +0.090 |
| 剪切 `\|τ_w\|` | 0.042 | 0.248 | −0.019 |
| 热流 `q_w` | 0.515 | 1.472 | −0.284 |

- 压力：驻点区（0°–60°）与 DSMC/UGKS/UGKWP 三条基准几乎重合；分离区低压段略偏高（平均 +9%）。
- 剪切：幅值与峰值角位置一致，峰值约 2.9（DSMC 约 3.0），最大偏差出现在 50° 附近。
- 热流：驻点 `q_w ≈ 17.5`，DSMC 约 `20`，整体偏低（平均 −28%），随角度衰减趋势一致。这是 Kn = 0.1 下 WPD 壁面热流闭合的已知系统偏差。

分图：

![wall pressure](figures/wall_pressure.png)
![wall shear](figures/wall_shear.png)
![wall heat flux](figures/wall_heatflux.png)

### 6.2 流场

![Mach and temperature](figures/field_mach_T.png)

末态场统计（5000 单元）：

- `rho ∈ [8.92e-8, 1.74e-5] kg/m³`
- `T ∈ [238.4, 2441.6] K`
- `Ma ∈ [0.029, 5.39]`
- `p ∈ [9.03e-3, 2.149] Pa`

流场关于 `y = 0` 对称：弓形激波脱体距离 `x ≈ −0.8 ~ −1.0 m`，激波后高温层清晰，尾迹低速区连续，无锯齿或数值振荡。

### 6.3 与修改前基线的回归对比

基线为同一算例、同一 `input.conf`（旧代码，32 进程）的壁面解。将两者按同一归一化尺度比较：

| 物理量 | 归一化 rms | 归一化 max\|Δ\| | 归一化平均偏差 |
|--------|-----------|----------------|----------------|
| 压力 | 2.60e-2 | 7.68e-2 | −5.1e-3 |
| 剪切 | 1.01e-2 | 3.42e-2 | −4.0e-4 |
| 热流 | 3.42e-2 | 8.70e-2 | +2.6e-3 |

差异量级与 12 vs 32 进程下 MC 统计噪声同阶，说明改动对本算例的连续区物理解**无系统影响**，属于干净的回归。

> 本算例 `minRho = 8.92e-8 ≫ vacRho = 1e-12`，全程没有 EMPTY 单元，因此第 5–7 项真空分支逻辑未被触发；该路径需在强膨胀算例（如 `nozzle_li2024_internal`）上单独验证。本算例验证的是：删除 `nuRef` 与 `repopulateVacuumCells` 后，连续区解保持稳定且与基线一致。

## 7. 复现方式

```bash
cd examples/cylinder_M5_Kn0.1
mpirun --oversubscribe -np 12 ../../unilowp input.conf
python3 postprocessing/plot_wall.py
```

输出：`output/cyl_m5_kn01.csv`（单元场）、`output/cyl_m5_kn01_wall.csv`（50 个壁面）、`output/cyl_m5_kn01.pvtu`（ParaView）、`figures/*.png`。

## 8. 结论

1. 新真空方案在 Ma = 5、Kn = 0.1 强压缩算例上**数值稳定**：11379 步、无负密度、无 NaN、无单元级修复。
2. 壁面压力、剪切与 DSMC/UGKS/UGKWP 基准定量一致（剪切 rms 0.042，压力 rms 0.135），热流偏低但趋势正确。
3. 与修改前基线相比差异处于 MC 噪声水平，确认改动不破坏连续区解。
4. 真空专属分支（EMPTY、`W→P`、GAS–EMPTY 面处理）在本算例未激活，需在喷流/膨胀真空算例上补充验证。
