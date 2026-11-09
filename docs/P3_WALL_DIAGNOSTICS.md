# P3 验证记录：壁面诊断与 CSV 输出

日期：2026-11-01
状态：**诊断/IO 完成**（`CP/CF/CQ` 已输出；论文 `CF/CQ`–网格收敛待 REF 与网格族）

---

## 1. 目标

实现计划 P3 的壁面诊断部分：

- 每个壁面记录 `p_w`、`tau`、`q_w`、面积、位置与法向；
- 由 `CP=(p_w-p∞)/q∞`、`CF=|tau|/q∞`、`CQ=q_w/(½ρ∞U∞³)` 得到系数；
- 每次快照输出伴随 CSV；
- 诊断值必须与单元更新实际使用的面通量一致（含限制器与粒子账）。

---

## 2. 实现摘要

| 文件 | 内容 |
|---|---|
| `src/macroSolver.H` | `WallDiag` 结构、`wallDiag` 向量、`writeWallDiag()`、来流参考成员 |
| `src/solverFlux.C` | `computeWaveFlux` 末尾填充壁面诊断（仅 `isothermalWall`/`adiabaticWall`） |
| `src/solverState.C` | 从 inlet patch 取 `(ρ∞,T∞,U∞)`，经 `MPI_MAX` 归约保证各 rank 一致 |
| `src/solverIO.C` | 每次 `writeState` 写 `<snapshot>_wall.csv`（`MPI_Gatherv`，按 x,y,z 排序） |

符号与约定：

- `n` 为壁面所属流体单元的**外法向**（指向壁面）；
- `p_w = (F_W+F_P)_n`：法向动量通量，即气体对壁面的压力；
- `tau = (F_W+F_P) − p_w n`：切向动量通量全局矢量；`CF` 取其模，带符号的
  切向分量可由 `tau_x/tau_y` 投影得到；
- `q_w = (F_W+F_P)_E`：指向壁面的能量通量（冷壁为正）；
- 粒子账在漫反射壁面存的是 `-dp/-de`（气体变化的反号），所以波与粒子两部
  分求和后符号天然是“流出气体”；
- 通量取 `thetaF` 限制后的值，与 `dw` 使用的通量完全一致。

CSV 列（13 列）：

```text
x,y,z,area,p_w,tau_x,tau_y,tau_z,tau,q_w,CP,CF,CQ
```

无壁面算例（全部为 symmetry/slipWall）不写文件，只记录
`[io] no wall faces, wall diagnostics skipped`。

来流参考：`mesh.patches` 只包含本 rank 拥有面的 patch，rank 0 可能没有
inlet；因此 `(ρ∞,T∞,|U∞|)` 经 `MPI_MAX` 归约（所有 inlet 面共享同一状态）。
无 inlet 时退回 `rhoRef/Tref`、`U∞=0`（此时 CF/CQ 为 0，CP 无意义）。

---

## 3. 环境与命令

- 二进制：`./wpdSolver`（16:02 重建，6,797,376 bytes）
- 全部在 `examples/` 下运行

```bash
cd examples/cylinder_M20_Kn1_refined
mpirun -np 8 ../../wpdSolver input_M5_order2.conf   > log.M5_P3_order2
mpirun -np 8 ../../wpdSolver input_M20_order2.conf  > log.M20_P3_order2

cd examples/sodKn1e-1
mpirun -np 1 ../../wpdSolver input_p1_order2.conf   > log.p3_order2
```

---

## 4. 结果

### 4.1 M5 圆柱（t=6.0e-6，351 步，8 rank）

- 快照：`output/cyl_M5_order2_000351.csv`
- 壁面 CSV：`output/cyl_M5_order2_000351_wall.csv`，**150 个壁面**（全局）
- 来流参考：`ρ∞=8.585e-6, U∞=1537.4, T∞=273`，`qRef=1.5598e4`
- 数值检查：无 NaN；`q_w ≥ 0`；`p_w` 有 8 个面为 ~−2.6e-6（数值零，
  近真空区）

| 量 | min | max | mean |
|---|---|---|---|
| `p_w` | −2.605e-06 | 8.125e+01 | 3.371e+00 |
| `|tau|` | 0 | 3.193e+01 | 1.620e+00 |
| `q_w` | 0 | 4.840e+04 | 2.288e+03 |
| `CP` | −0.048 | 7.960 | 0.284 |
| `CF` | 0 | 3.147 | 0.160 |
| `CQ` | 0 | 3.103 | 0.147 |

该状态是 Kn=1、t≈2 个声学时间的**瞬态**，系数只用于验证诊断/IO，不作精度
对比。背风面大量近真空单元的面通量为 0，因此 `CP` 出现 `−p∞/q∞=−0.048`
的基线。

### 4.2 M20 圆柱（t=3.0e-5，2063 步，147.5 s，8 rank）

- 快照：`output/cyl_m20_order2_002063.csv`
- 壁面 CSV：`output/cyl_m20_order2_002063_wall.csv`，150 个壁面
- 来流参考：`ρ∞=8.585e-6, U∞=6155.17, T∞=273`，`qRef≈1.000e6`
- `drift mass=9.1371e-08`，`energy=1.3751`；末步 `minRho=4.10e-13`；
  负密度 0；`noPack=0/0`
- 数值检查：无 NaN；1 个面 `p_w≈−6.8e-9`（数值零）

| 量 | min | max | mean |
|---|---|---|---|
| `p_w` | −6.849e-09 | 1.562e+03 | 4.643e+01 |
| `|tau|` | 0 | 1.251e+03 | 2.530e+01 |
| `q_w` | 0 | 5.644e+06 | 1.101e+05 |
| `CP` | −3.0e-3 | **9.601** | 0.283 |
| `CF` | 0 | **7.693** | 0.156 |
| `CQ` | 0 | **5.639** | 0.110 |

`CP` 峰值出现在 `(x/R, y/R)=(−0.97, 0.23)`，即前缘驻点附近，符合 M20 强
激波后的压力水平；`CF/CQ` 峰值同样位于迎风侧。分布见第 5 节图。

### 4.3 无壁面算例（Sod Kn=0.1，串行）

上下边界均为 `symmetry`，不属于 `isothermalWall/adiabaticWall`：

```text
[io] no wall faces, wall diagnostics skipped
```

解与 P2 串行基准逐位一致（`drift -1.821e-17 / 1.918e-10`），说明诊断路径
不改变状态。

---

## 5. 图

M20 壁面系数随周向角分布：

`examples/cylinder_M20_Kn1_refined/figures/m20_wall_coeffs_t3e-5.png`

（`theta = atan2(y,x)`；前缘驻点在 ±180°。）

---

## 6. 验收结论

| 验收项 | 目标 | 结果 |
|---|---|---|
| `WallDiag` 数据 | 面心/法向/面积/`p_w`/`tau`/`q_w` | 已实现 |
| `CP/CF/CQ` | 正确归一化 | 是（inlet 来流，MPI 一致） |
| 与更新通量一致 | 含 `thetaF` 与粒子账 | 是，直接取 `thetaF*(F_W+F_P)` |
| CSV 输出 | 每次快照伴随文件 | 是，13 列，rank 0 汇总排序 |
| 无壁面算例 | 不产生空文件、不改变解 | 是（Sod 跳过，漂移逐位一致） |
| 数值健全 | 无 NaN、`q_w≥0` | 是（M5/M20 均通过） |
| `CF/CQ`–`h` 收敛 | 论文量级 | **未做**：缺 Ma=5/Kn=0.01 网格族与 REF |

P3 的诊断与 IO 层已完成；论文级网格收敛验证需要在具备
Ma=5、Kn=0.01 的多套网格和 REF 数据后进行。

---

## 7. 已知限制

1. `CF` 输出为切向通量的**模**；若需带符号的摩阻系数，用 `tau_x/tau_y` 与
   当地壁面切向投影。
2. `CQ` 采用 `q_w/(½ρ∞U∞³)`；部分文献用 `q_w/(ρ∞U∞³)`，比较前需确认系数。
3. 壁面诊断是**瞬时值**，未做时间平均（按约束明确排除）。
4. 近真空壁面单元可能因限制器 `thetaF` 很小而得到接近 0 的通量，此时
   `CP≈−p∞/q∞` 是“无通量”标记，不是物理负压。
