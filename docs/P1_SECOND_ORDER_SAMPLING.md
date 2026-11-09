# P1 验证记录：二阶粒子采样与批次守恒修正

> **状态（2026-11-06）：已退役并删除。** 二阶粒子采样（`samplingOrder`、`limiterZeta`、
> 单元线性重构 Eq.18–21、Shakhov 热流拒绝采样、`nDraw<2 → 2` 提升）已从代码中移除，
> 求解器现在只实现论文 Liu & Xu, WPD I 的一阶采样（Eq.67/75，单元均值 Maxwellian +
> 整批低阶矩修正）。本文保留为历史记录，配置项已不可用；现行实现与验证见
> [examples/sodKn1e-1/TEST_SAMPLING_SEED_PPC.md](../examples/sodKn1e-1/TEST_SAMPLING_SEED_PPC.md)。

日期：2026-11-01
状态：**完成**（`samplingOrder=2` 已实现并通过验收；默认 `samplingOrder=1` 行为保持）

---

## 1. 目标

实现计划 P1：

- 二阶粒子采样（Eq.18–21）：粒子位置/质量/速度/内能取自单元线性重构场；
- 采样后守恒修正（Eq.22–23）：同一批粒子的质量、动量、总能量、转动能精确等于单元源矩；
- 开关 `samplingOrder=1|2`，默认 1，一阶路径不回归。

---

## 2. 实现摘要

| 文件 | 内容 |
|---|---|
| `src/reconstruction.H/.C` | 新增 `CellGrad`（`dRho/dU[3]/dT`）与 `computeCellGradients()`；`update(tot, cellGradients)` 仅在二阶模式构建梯度 |
| `src/particleCloud.H/.C` | `sampleWPD(..., grads=nullptr)`；二阶分支：密度加权质量、局部 Maxwellian、Eq.22–23 投影 |
| `src/properties.H/.C` | 新增 `samplingOrder`（默认 1，校验 1/2，打印 `order=`） |
| `src/solverEvolution.C` | 传 `recon.cellGradients()` 给两次 `sampleWPD` 调用 |

梯度细节：

- 用**本 rank 拥有**的面邻居做无权最小二乘；法方程经 Jacobi 旋转求伪逆
  （`relTol=1e-12`）。一维条带（邻居共线）只保留可确定的纵向梯度，不整格
  退回一阶。
- 顶点求值的 Barth-Jespersen 限幅，保证线性重构在单元内不越出邻居包络，
  密度重构恒正。
- 物理边界与 processor 面当前不进入拟合（P2 加壁面值与 halo 交换）。

二阶采样：

- 位置：单元内均匀采样；质量：`m_k = dM·ρ(x_k)/Σρ(x_k)`（Eq.19），
  故批次质量密度就是重构的 `ρ(x)`，无需拒绝采样；
- 速度：局部 `U(x_k)`、`T(x_k)` 的 Maxwellian；内能 `ei_k = ½ nRot R T(x_k)`；
- Eq.22–23（对**本次采样的整批粒子**）：先旋转能缩放，再动量平移，最后
  peculiar 速度统一缩放，使
  `(m, P, E, E_rot)` 精确等于 `(dM, dM U_c, dM(½|U_c|²+½ nDOF R T_c), dM·½ nRot R T_c)`。
- `Np=1` 无法同时匹配动量与能量，二阶模式自动提升为 2 个粒子；一阶模式保留
  原有单粒子处理。
- 不对持久粒子重投影：其矩由 `U_P` 账本实测，重投影会凭空改动粒子账。因此
  本阶段不需要 cell→particle CSR（保留给 P2/P3 的壁面诊断）。

---

## 3. 验证环境与命令

- 二进制：`./wpdSolver`（15:26 重建，6,550,832 bytes）
- 编译：`./compile.sh`
- 运行目录：各算例目录（全部测试在 `examples/` 下）

```bash
# M5 回归 / 二阶对照（8 rank）
cd examples/cylinder_M20_Kn1_refined
mpirun -np 8 ../../wpdSolver input_M5.conf       > log.M5_P1_order1
mpirun -np 8 ../../wpdSolver input_M5_order2.conf > log.M5_P1_order2

# M20 二阶（8 rank）
mpirun -np 8 ../../wpdSolver input_M20_order2.conf > log.M20_P1_order2

# Sod 串行 A/B（同一 seed，同一网格）
cd examples/sodKn1e-1
mpirun -np 1 ../../wpdSolver input_p1_order1.conf > log.p1_order1
mpirun -np 1 ../../wpdSolver input_p1_order2.conf > log.p1_order2

# 3-D nDOF=5 旋转自由度审计（8 rank）
cd examples/box3d_uniform
mpirun -np 8 ../../wpdSolver input_order2_nDOF5.conf > log.P1_order2_nDOF5
```

---

## 4. 算例参数

| 算例 | 网格 | 气体 | ppc | 采样阶 | 终止 | rank |
|---|---|---|---|---|---|---|
| M5 圆柱 | gmsh 100×150 | R=208.132, nDOF=3, Kn=1 | 100 | 1 / 2 | t=6.0e-6 | 8 |
| M20 圆柱 | gmsh 100×150 | R=208.132, nDOF=3, Kn=1, U∞=6155.17 | 100 | 2 | t=3.0e-5 | 8 |
| Sod | box 100×1 | R=1, nDOF=3, Kn=0.1 | 4000 | 1 / 2 | t=0.15 | 1（串行） |
| 3-D box | box 10×10×10 | R=208.13, **nDOF=5** | 100 | 2 | t=2.0e-7 | 8 |

新增配置文件：

- `examples/cylinder_M20_Kn1_refined/input_M5_order2.conf`
- `examples/cylinder_M20_Kn1_refined/input_M20_order2.conf`
- `examples/sodKn1e-1/input_p1_order1.conf` / `input_p1_order2.conf`
- `examples/box3d_uniform/input_order2_nDOF5.conf`

---

## 5. 结果

### 5.1 批次矩一致性（Eq.22–23）

日志行 `[wpd-sample-moments] ... maxCellRel(mass,mom,energy,rot)=...`，
下表为整个 run 内**逐单元、逐步的最大值**：

| 算例 | mass | momentum | total energy | rotational |
|---|---|---|---|---|
| M5，order 2 | 5.219e-15 | 1.249e-14 | 2.249e-14 | 0（nRot=0） |
| M20，order 2 | 5.199e-15 | 1.909e-14 | 3.806e-14 | 0（nRot=0） |
| Sod，order 2 | 7.374e-14 | 8.224e-16 | 6.859e-15 | 0（nRot=0） |
| 3-D box，nDOF=5 | 3.250e-15 | 7.058e-16 | 1.599e-15 | **3.999e-15** |

结论：全部 ≤ 1e-12（实际 ≤ 7.4e-14），含 3-D 旋转能。3-D 单步计算
`drift mass=0`、`energy=8.327e-17`。

### 5.2 M5 回归（8 rank）

| 指标 | order 1（`input_M5.conf`） | order 2（`input_M5_order2.conf`） |
|---|---|---|
| steps | 356 | 343 |
| 末步 `minRho` | 1.28e-10 | 1.26e-10 |
| `drift mass` | 8.7829e-10 | 8.7129e-10 |
| `drift energy` | -6.0626e-04 | -6.0730e-04 |
| 末态粒子数 | 168334 | 209517 |

二阶的漂移与一阶同量级（差异 ~1%），`minRho` 相同；粒子数增加来自低质量
尾迹单元的单粒子批次提升（见 2 节）。

> 注：8 rank 的 DMPlex 分块在两次启动间可能不同（本 run 与历史 run 的
> 本地单元数 2016 vs 2026），因此不能要求跨 run 逐位一致；漂移量级和
> `minRho` 才是回归判据。

### 5.3 M20 二阶稳定性（8 rank，t=3.0e-5，2033 步，148.7 s）

| step | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2033 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `minRho` | 1.16e-13 | 2.45e-13 | 2.25e-13 | 2.16e-13 | 4.72e-13 | 2.34e-13 | 2.99e-13 | 1.29e-12 | 1.29e-13 | 3.21e-13 | 1.25e-11 |

- 无 denormal、无负密度报警（`negative density` 计数 0）；
- `[repopulate]` 计数 0（P0-2 的补气机制在本 run 未被触发）；
- `noPack=0/0`，所有 processor 面均有 pack；
- `drift mass=9.1340e-08`，`energy=1.3735`（P0-2 一阶 run：`9.1505e-08/1.3771`）；
- 末步 `[split-audit] U_P/(e^{-eta}U) = 0.5162`；
- 快照：`output/cyl_m20_order2_002033.csv`。

### 5.4 Sod 串行 A/B（Kn=0.1，ppc=4000，同一 seed）

一阶与二阶最终解（t=0.15）相对差：

| 量 | rho | u | v | T | p |
|---|---|---|---|---|---|
| relL2(o1,o2) | 4.92e-3 | 1.43e-2 | 4.45e-1 | 5.42e-3 | 6.96e-3 |
| max absdiff | 1.19e-2 | 2.47e-2 | 3.39e-2 | 1.90e-2 | 1.37e-2 |

`v` 的 relL2 大是因为其量级接近 0（`max|v| ≈ 0.05`），绝对差 3.4e-2 与 MC
噪声同量级。与 UGKS REF 的 `relL2`：

| 量 | order 1 | order 2 |
|---|---|---|
| rho | 1.9342e-2 | **1.9208e-2** |
| u | 6.8829e-2 | 7.1236e-2 |
| T | 2.1163e-2 | 2.1708e-2 |
| p | 2.5540e-2 | **2.5257e-2** |

二阶不劣于一阶（rho/p 略好，u 在噪声内），且本次为串行同 seed 的严格 A/B。

> REF 温度表按 `R_ref=0.5 → R=1` 归一化（T/2）；比较使用
> `tools/normalize_sod_ref.py` 生成的 `temperature_*_R1.txt`，读取路径不做缩放。

### 5.5 3-D nDOF=5（旋转能）

`maxCellRel(mass,mom,energy,rot) = 3.250e-15 / 7.058e-16 / 1.599e-15 / 3.999e-15`，
旋转能投影精度与质量/动量/总能同量级，验证 Eq.22–23 的 `E_rot` 分支。

---

## 6. 图

Sod Kn=0.1 一阶/二阶与 UGKS REF 对比（串行、同 seed）：

`examples/sodKn1e-1/figures/p1_sod_order1_vs_order2.png`

---

## 7. 验收结论

| 验收项 | 目标 | 结果 |
|---|---|---|
| 批次质量误差 | ≤1e-12 | ≤7.4e-14 |
| 批次动量误差 | ≤1e-12 | ≤1.9e-14 |
| 批次总能量误差 | ≤1e-12 | ≤3.8e-14 |
| 批次转动能误差 | ≤1e-12 | ≤4.0e-15（3-D nDOF=5） |
| `U=U_W+U_P` | 闭合 | `finishStep` 按定义闭合；split-audit 与一阶一致 |
| 默认回归 | order 1 不回归 | 356 步 M5 漂移与历史 run 同量级，`minRho=1.28e-10` |
| 稳定性 | 无 denormal/负密度 | M20 2033 步稳定，`minRho ≥ 1.16e-13` |

P1 完成，可进入 P2（加权 LSQ + 壁面值 + 修正 Venkatakrishnan）。

---

## 8. 已知限制

1. 一阶 `Np=1` 的历史处理只保证能量、不保证动量（审计值 `maxCellRel(mom)
   ≈1.73`）；二阶模式通过 1→2 提升规避，但默认路径按计划保持原行为。
2. 梯度只用 owned 邻居：物理壁面与 processor 面暂不提供模板点；P2 增加
   壁面值 `W_w` 与 halo 交换后才消除分块相关的一阶退化。
3. 二阶采样把密度变化放进粒子质量，低密度尾迹中单个 parcel 质量可很小；
   未引入任何 floor（保持守恒）。
