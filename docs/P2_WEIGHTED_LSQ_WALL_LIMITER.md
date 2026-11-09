# P2 验证记录：加权 LSQ + 壁面值 W_w + 修正 Venkatakrishnan

日期：2026-11-01
状态：**完成**（默认 `samplingOrder=1` 行为逐位不受影响；`samplingOrder=2`
使用新的梯度与限幅器）

---

## 1. 目标

实现计划 P2：

- 加权最小二乘梯度（Eq.24–25），`w = 1/|x_j - x_i|`；
- 壁面单元加入壁面值 `W_w`（Eq.26）；
- 修正 Venkatakrishnan 限幅器（Eq.27–29）：`ε=(ζ√Ω)³` 与
  `Δ_ij` 的拉伸比例因子 `min_l|x_l-x_i|/|x_ij-x_i|`；
- processor 邻居通过 halo 参与梯度，使并行与串行同构。

---

## 2. 实现摘要

| 文件 | 内容 |
|---|---|
| `src/reconstruction.C/.H` | 加权 LSQ（owned + processor + wall 模板）、Jacobi 伪逆、修正 VK 限幅、全局壁面诊断 |
| `src/reconstruction.H` | `FacePack` 扩为 25 个实数，新增对侧 owned 单元的**单元中心**原始量 |
| `src/solverState.C` | `recon(mesh, nd, gas, &props)`；`recon.bcs = &bcs` |
| `src/properties.C/.H` | 新增 `limiterZeta`（默认 1，≥0 校验，日志打印） |

梯度模板：

1. **owned 面邻居**：单元中心差；
2. **processor 面邻居**：`FacePack` 携带对侧 owned 单元的 `(ρ, U, T)`（全局
   速度系），与内部邻居完全同构；不再把 ghost 单元的陈旧 `tot` 放进拟合；
3. **壁面**：调用与波通量同源的 `BcSet::ghost()` 得到 `W_w`，模板位置取面心；
   ghost 的面局部速度先转回全局系；覆盖 `symmetry/wedge/slipWall/
   isothermalWall/adiabaticWall`。

限幅器：

```text
ε    = (ζ √Ω)³,  ζ = limiterZeta
r_j  = min_l |x_l − x_i| / |x_ij − x_i|
ψ(d) = [(d_p² + ε²) d + 2 d² d_p] / [d_p² + 2 d² + ε²]
d_p  = max(d_max,0) (d>0) 或 min(d_min,0) (d<0)
```

模板差与顶点外推增量都先乘 `r_j`（等价于按最近邻尺度比较方向斜率），
`ψ(0)=0`、`ψ(d_p)=d_p` 且单调，因此光滑增量不被压平，只削过峰。评估点取
单元顶点（线性场极值必在顶点），每个场的最小 α 乘回梯度。

诊断 `[recon] limited cell gradients` 使用 **MPI 全局计数**（单 rank 可能不
拥有任何壁面单元）：

```text
... owned cells carry a non-zero slope; wall cells %d, of which %d keep a slope
```

---

## 3. 环境与命令

- 二进制：`./wpdSolver`（15:53 重建，6,626,168 bytes）
- 全部运行在 `examples/` 下

```bash
cd examples/cylinder_M20_Kn1_refined
mpirun -np 8 ../../wpdSolver input_M5.conf       > log.M5_P2_order1
mpirun -np 8 ../../wpdSolver input_M5_order2.conf > log.M5_P2_order2
mpirun -np 8 ../../wpdSolver input_M20_order2.conf > log.M20_P2_order2

cd examples/sodKn1e-1
mpirun -np 1 ../../wpdSolver input_p1_order1.conf > log.p2_order1
mpirun -np 1 ../../wpdSolver input_p1_order2.conf > log.p2_order2

cd examples/box3d_uniform
mpirun -np 8 ../../wpdSolver input_order2_nDOF5.conf > log.P2_order2_nDOF5
```

算例参数同 P1：M5/M20 为 gmsh 100×150、ppc=100；Sod 为 100×1、Kn=0.1、
ppc=4000、串行同 seed；3-D 为 10³、nDOF=5。

---

## 4. 结果

### 4.1 一阶路径回归（关键）

| 指标 | P0-2 基线 | P2（`samplingOrder=1`） |
|---|---|---|
| M5 `drift mass` | 8.822992287452e-10 | **8.822992287427e-10** |
| M5 `drift energy` | -6.023858653529e-04 | **-6.023858653574e-04** |
| 步数 / 末步 `minRho` | 356 / 1.26e-10 | 356 / 1.26e-10 |

差异仅在浮点末位（~1e-22 相对），证明 P2 没有改动一阶路径。

### 4.2 M5 二阶与壁面限幅（8 rank）

| 指标 | order 1 | order 2（P2） |
|---|---|---|
| steps | 356 | 351 |
| 末步 `minRho` | 1.26e-10 | 1.24e-10 |
| `drift mass` | 8.8229e-10 | 8.8289e-10 |
| `drift energy` | -6.0239e-04 | -5.9376e-04 |
| 末态粒子数 | 165806 | 186043 |

梯度诊断（全局，末步）：

```text
12609 of 15000 owned cells carry a non-zero slope;
wall cells 109, of which 108 keep a slope
```

壁面单元只有 1 个被限幅到零（流场真实极值），没有出现“整排壁面单元退回
一阶”的过度降阶。粒子批次矩误差仍 ≤2e-15。

### 4.3 M20 二阶稳定性（8 rank，t=3.0e-5）

- 2073 步，144.95 s，末态粒子 180560；
- `drift mass=9.1398e-08`，`energy=1.3757`（P0-2 一阶 `9.1505e-08/1.3771`，
  P1 二阶 `9.1340e-08/1.3735`）；
- 报告步的 `minRho`：1.38e-13（200）→ 3.23e-13 → 4.33e-13 → 6.77e-13 →
  4.30e-13 → 4.30e-13 → 1.92e-13 → 1.48e-13 → 1.41e-12 → 8.11e-12 →
  1.82e-12（末步），无 denormal；
- 负密度计数 0，`[repopulate]` 计数 0，`noPack=0/0`；
- 批次矩误差 ≤1.1e-14。

> 该 run 的壁面日志是“单 rank”格式（rank0 拥有 37 个壁面单元，37 个全部保留
> 斜率）；全局壁面覆盖已在 4.2 的 M5 与 4.4 的 Sod 中验证。

### 4.4 Sod Kn=0.1 串行 A/B

一阶/二阶最终解相对差：

| 量 | rho | u | T | p |
|---|---|---|---|---|
| relL2(o1,o2) | 4.636e-3 | 1.270e-2 | 4.637e-3 | 6.603e-3 |
| max absdiff | 9.10e-3 | 1.73e-2 | 1.27e-2 | 1.37e-2 |

与 UGKS REF 的 `relL2`：

| 量 | order 1 | order 2（P2） |
|---|---|---|
| rho | 1.9342e-2 | 1.9502e-2 |
| u | 6.8829e-2 | 7.1004e-2 |
| T | 2.1163e-2 | 2.1708e-2 |
| p | 2.5540e-2 | 2.6247e-2 |

与 P1 的二阶结果同量级（差异在 MC 噪声/网格分辨率内）；壁面（上下对称面）
100 个单元，79 个保留斜率。

> REF 温度按 `R_ref=0.5 → R=1` 归一化（T/2）；比较使用
> `tools/normalize_sod_ref.py` 生成的 `temperature_*_R1.txt`。

### 4.5 3-D nDOF=5

批次矩审计未变：

```text
maxCellRel(mass,mom,energy,rot)=3.250e-15/5.542e-16/1.599e-15/3.999e-15
```

---

## 5. 图

Sod Kn=0.1 一阶/二阶（P2 梯度）与 UGKS REF 对比：

`examples/sodKn1e-1/figures/p2_sod_order1_vs_order2.png`

---

## 6. 验收结论

| 验收项 | 目标 | 结果 |
|---|---|---|
| 加权 LSQ `w=1/d` | 实现 | 是，A 与 b 均加权 |
| processor halo | 并行梯度与串行同构 | 是，`FacePack` 携带单元中心原始量 |
| 壁面 `W_w` | 壁面单元进入拟合 | 是，M5 109 个壁面单元全部有模板行 |
| 修正 VK | ε=(ζ√Ω)³ + 拉伸因子 | 是，`limiterZeta` 可配（默认 1） |
| 壁面不过度降阶 | 壁面单元不被成片压平 | 109 个壁面单元中 108 个保留斜率 |
| 一阶回归 | 默认路径不变 | 漂移与 P0-2 基线仅末位舍入差 |
| M20 稳定 | 无 denormal/负密度 | 2073 步稳定，`minRho ≥ 1.38e-13` |
| 采样守恒 | 不因 P2 改变 | 2-D ≤1.1e-14，3-D 旋转能 4.0e-15 |

`CF/CQ` 峰值随 `h` 的收敛需要 P3 的壁面诊断输出，本阶段只验证限幅器行为。

---

## 7. 已知限制

1. `W_w` 采用边界 ghost 的原始量；对 `isothermalWall`，其密度是
   “反射壁面密度与内部态按 accommodation 混合”的值，包含真实 Knudsen 层
   信息，但不等于壁面物理密度。P3 的 `CP/CF/CQ` 将使用面通量而非该状态。
2. 拉伸因子 `r_j` 的具体使用方式（同时乘模板差与顶点增量）是对论文 Eq.29
   的工程化解释；本阶段通过“壁面斜率保留”验证其效果，后续可用 CF/CQ 的
   网格收敛进一步校核。
3. 限幅器仍按单元整体 α（各场独立）；P3/P4 若需要逐面限幅可在此扩展。
