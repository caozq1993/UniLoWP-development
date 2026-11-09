# Cao 二阶 UGKWP 网格无关性增强：可行性评估与实施计划

状态：**P0–P3（诊断层）已完成；P3 网格收敛与 P4–P5 待做**。P1（二阶粒子
采样 + 批次守恒修正）与 P2（加权 LSQ + 壁面值 W_w + 修正 Venkatakrishnan）
已通过验收；P3 的 `WallDiag` 与 `CP/CF/CQ` CSV 已实现并验证，论文级
`CF/CQ`–`h` 收敛仍需 Ma=5/Kn=0.01 网格族与 REF。详见
`docs/P1_SECOND_ORDER_SAMPLING.md`、`P2_WEIGHTED_LSQ_WALL_LIMITER.md`
与 `P3_WALL_DIAGNOSTICS.md`。

参考：Cao et al., *A second-order unified gas-kinetic wave-particle method with
enhanced mesh independence for hypersonic flows* (arXiv:2606.29853v1)。

---

## 1. 补丁的五个组成部分与因果链

1. **二阶粒子采样（Eq.18–21）**：粒子位置、质量、速度、内能按单元线性重构，粒子云与二阶波重构同阶。
2. **采样后守恒修正（Eq.22–23）**：对单元内全部粒子做质量/动量/平动能/转动能的投影，保证采样矩等于目标矩。
3. **加权最小二乘梯度 + 壁面值（Eq.24–26）**：`w=1/|x_j-x_i|`，壁面单元把壁面值 `W_w` 作为额外模板点。
4. **修正 Venkatakrishnan 限幅器（Eq.27–29）**：`ε=(ζ√Ω)^3`，`Δ_ij` 带 `min|x_l-x_i|/|x_ij-x_i|` 的拉伸比例因子。
5. **自由输运波通量的首阶 Chapman–Enskog 修正 δf（Eq.30–31）**：只作用于 `W^h-W^hp` 的自由输运部分，不能与 `A1 F_NS` 重复计粘性。

因果链：二阶采样 → 粒子表示与二阶波重构匹配 → 壁面剪切/热流对 `h` 不敏感；
梯度/限幅/壁面值保证二阶在拉伸边界层和粗网格上不被粒子噪声破坏；δf 只在近连续区补充粘性通量。

---

## 2. 可行性分级

| 组件 | 可行性 | 说明 |
|---|---|---|
| 二阶粒子采样 | **可行** | `ParticleCloud::sampleWPD` 已有位置/速度/内能采样与批次矩修正，可扩展为线性重构采样 |
| 采样后全粒子守恒修正 | **可行** | 需新增 cell→particle 索引（CSR 或 `start/count`），两遍扫描；现有批次修正可复用 |
| 加权 LSQ 梯度 + 壁面值 | **可行** | `DmplexMesh` 已提供 cell 邻接/几何；`boundary` 已有壁面 ghost，可缓存 `W_w` |
| 修正 Venkatakrishnan 限幅 | **可行** | 现有 `reconstruction` 有 van Leer 与面增量，可并行保留旧路径作为 fallback |
| δf / `F_fr,wave` | **条件可行（高风险）** | 当前自由输运由粒子承担，没有显式 `F_fr,wave`；需拆分 `wpdFlux` 并验证单次计粘性 |
| 全局 Δt 分裂 + 逐粒子 tf + N_ref | **主干重构（暂缓）** | 与现有局部 horizon 设计冲突，必须独立分支、默认关闭 |

结论：前四项可落地，δf 需要先拆分波通量，最后一项暂不做。

---

## 3. 现有代码基础与缺口

已有基础：
- 网格几何/面 owner/neighbor/patch/ghost：`dmplexMesh.H/.C`
- 单元内采样点与凸单元判断：`dmplexMesh.C` 的 `sampleCellPoint/insideCell`
- 面重构/切向梯度/processor pack：`reconstruction.C/.H`
- 粒子 SoA、输运、生存、入流、迁移、矩统计：`particleCloud.C/.H`
- 波通量 A0/A1/NS/时间矩：`wpdFlux.H`
- 壁面 ghost：`boundary.C`
- 局部 horizon/nu/alpha/CFL：`solverState.C`
- 单步流程：`solverEvolution.C`

缺口：
- 没有 cell-centered 梯度，只有面增量与 `directionalSlope`。
- 没有壁面值缓存，壁面 ghost 只在通量循环内临时构造。
- 没有 cell 热流 `Q_i`，只有面 `qn/qShakhov`。
- 没有 cell→particle 索引，全粒子守恒修正需要两遍扫描或 CSR。
- 采样是一阶（单元常值），不是线性重构。
- 守恒修正只对新批次，不是单元全粒子投影。
- 没有显式 `F_fr,wave`，δf 无处直接挂接。
- processor pack 存在 `noPack`（8 rank 圆柱约 850 面），被跳过的波通量为零。**这是所有验证的硬前置条件。**

---

## 4. 新增数据结构与函数

### 4.1 数据结构

| 结构 | 内容 | 用途 |
|---|---|---|
| `CellGrad` | `dRho[3]`, `dU[3][3]`, `dT[3]`, `sigmaRho/sigmaT/sigmaU` | 二阶采样、限幅、壁面梯度 |
| `WallValue` | 每个壁面单元/壁面：`Ww`、patch 索引、face 索引 | LSQ 壁面模板、壁面 CF/CQ |
| `CellHeatFlux` | `Q[3]` per cell | Shakhov 粒子接受-拒绝 |
| `CellParticleRange` | cell→particle index（CSR 或 `start/count`） | 全粒子守恒修正、统计 |
| `WallDiag` | 每个 wall face 的 `p_w, τ_w, q_w`、面积、法向 | CP/CF/CQ 输出 |
| `SamplingOptions` | `order`, `NhpRef`, `shakhovOn`, `alphaOn`, `floorT`, `floorRho` | 采样模式与保护 |

### 4.2 函数

| 函数 | 所属模块 | 说明 |
|---|---|---|
| `buildCellGradients(tot, wallValues)` | `Reconstruction` 或新 `CellGradient` | 组装 `AᵀA`、壁面行、求解、限幅 |
| `solveSmallLSQ(A,b)` | 同上 | 2×2/3×3，带正则化/伪逆、最大迭代保护 |
| `wallStateMoment(face, Lstate)` | `Boundary`/`BcSet` | Eq.26 的 `W_w` |
| `cellHeatFlux(gradT, mu, tau)` | `MacroSolver`/`wpdFlux` | `Q=-κ∇T`，`κ=5/2 R p τ/Pr` |
| `buildCellParticleRanges()` | `ParticleCloud` | 采样/迁移后重建索引 |
| `correctCellParticleMoments()` | `ParticleCloud` | Eq.22–23 全粒子投影 |
| `sampleParticlePositionSecondOrder()` | `ParticleCloud` | `ρ_k,U_k,T_k`、质量 Eq.19 |
| `shakhovAcceptance(Q_i, c_k, T_k)` | `ParticleCloud` | Eq.21，带最大尝试次数保护 |
| `wallFluxDiagnostics()` | `MacroSolver`/`solverIO` | `p_w, τ_w, q_w` 与 CP/CF/CQ |
| `exchangeHaloGradients()` | `Reconstruction`/`Fields` | 并行梯度 halo（可复用 SF） |

---

## 5. 修改模块与接口

| 模块 | 修改范围 | 风险 |
|---|---|---|
| `reconstruction.C/.H` | cell 梯度、LSQ、壁面值、Venkatakrishnan；保留 van Leer fallback | 中 |
| `particleCloud.C/.H` | 二阶采样、Shakhov 采样、全粒子守恒修正、cell 索引 | 中 |
| `macroSolver.H` | 梯度/壁面/Q/诊断数组与访问器 | 低 |
| `solverEvolution.C` | 梯度必须在粒子采样前；调整次序 | 中 |
| `wpdFlux.H` | 拆分 `F_eq` 与 `F_fr,wave`，加 δf | 高 |
| `solverFlux.C` | 通量装配、侧向 τ/η 传入、δf 接入 | 中高 |
| `boundary.C/.H` | 壁面值缓存、壁面诊断 | 低 |
| `solverState.C` | 可选 CFL Eq.(33)、splitMode | 中 |
| `properties.H/.C` | 新参数解析/校验/打印 | 低 |
| `solverIO.C` | CF/CQ 输出、mesh-independence 汇总 | 低 |
| `reconstruction.C` processor pack | 确定性交换，消除 `noPack` | **前置 P0** |

---

## 6. 实施顺序与验收

### P0 前置修复（已完成）
- **P0-1 processor 面 pack**：根因不是中心匹配，而是 `MPI_Alltoallv` 发送缓冲区
  按 (face, destination) 交错打包，而 MPI 要求 **按 destination 分块的
  rank-major** 布局。已改为 rank-major 打包，8 rank 圆柱
  `matched=139, noPack=0/0`（M20 与 M5 均验证）。
- **P0-2 近真空死单元补气**（`solverEvolution.C: repopulateVacuumCells` +
  `reconstruction.C: Reconstruction::faceState`）：
  - 根因：死单元（如 `rho≈5e-15`）与其活邻居相差约 1e4 量级，van Leer 重构
    的面状态允许被抬到邻居量级（TVD 允许）。于是“从死单元流出”的波通量
    ≈ 1e4 倍自身质量，保正限制器每步只留 1e-4，单元按 1e-4 的几何级数衰减
    到 denormal，任何补气都在下一步被同一机制抽干。
  - **修复 1（根因，`faceState`）**：对 `rho <= rhoFloorFlux` 的单元直接返回
    该单元自身（一阶）状态，不做重构外推。真空侧的面值就是单元自身状态，
    没有放大项，限制器不再产生 1e-4 残留。
  - 触发与目标：`vacRefillFrac`（默认 0.01）、`vacRefillEvery`（默认 1，逐
    步）两个配置项；目标密度 = `vacRefillFrac` × **最近活单元**密度，活单元
    阈值 `rhoLive = max(stepRhoVac, 10*rhoFloorFlux)` 只用于识别，不做任何裁断。
  - 源与供体：两次多源 BFS（cell–face 邻接）。第一次从**所有**活单元（含
    ghost）出发，给每个死单元最近活单元密度；第二次只从**本 rank 拥有**的
    活单元出发，给出最近可拆分 owned 供体，解决“四邻全 processor 面”的角单元。
    供体按“可拆分粒子质量”与压力的较小者评分，而不是只看压力。
  - **修复 2（部分转移）**：每次转移
    `dm = min(needMass, 0.25*avail)`，`avail = tot[donor].rho*Vn`；粒子账本
    侧 `takeP = min(dm, 0.5*mOld)`，其余由供体平衡态余量转换，`U_W = U - U_P`
    在 `finishStep` 吸收。旧逻辑“整 deficit 一次转移 + 1.5× 上限保护”在供体
    密度恰在活阈值附近时要求其 ~100% 质量而被守卫拒绝，死单元永远补不上；
    部分转移每步必有进展，几步收敛到目标，且永不抽干供体（否则只是把死单元
    搬到隔壁面）。转移逐单元守恒质量/动量/能量，不做 floor；`waveMass` 账本
    与两个 1.5× 守卫已删除。
  - `applyIncrement` 兜底修复同时搬移 ρ、ρu、ρE 三本账（负密度单元清零后，
    其亏损按各单元质量份额从 owned 状态中扣回），不再只修质量。
  - 进度表的 `minRho` 改为**步末**值（补气之后）；`applyIncrement` 的 L1 行
    仍报告“通量后、补气前”的瞬态最小值，便于区分数值瞬态与真实状态。
  - 验收（8 rank）：
    - M5（`input_M5.conf`，356 步）：`minRho` 1.63e-10 → 1.26e-10（末步），
      `drift mass=8.822992287452e-10`、`energy=-6.023858653529e-04`，与修改前
      逐位一致，无回归。
    - M20（t=3.0e-5，2151 步，97.8 s）：步末 `minRho` 全程
      2.39e-13~1.01e-11（step 250–1700 无 1e-20 以下值），无 denormal；快照
      `examples/cylinder_M20_Kn1_refined/output/cyl_m20_plot_002151.csv`。

### P1 二阶采样 + 全粒子守恒修正（已完成）
- **梯度**：`reconstruction.H` 新增 `CellGrad`（`dRho/dU[3]/dT`）。由
  `Reconstruction::computeCellGradients` 用**本 rank 拥有**的面邻居做无权最小
  二乘，法方程经 Jacobi 旋转求伪逆（`relTol=1e-12`）：共线邻居（一维条带）
  自动只保留可确定的纵向梯度，而不是整格退回一阶。再用**顶点求值**的
  Barth-Jespersen 限幅，保证线性重构在单元内不越出邻域包络、密度恒正。
  仅在 `samplingOrder=2` 时构建，一阶路径零开销。
- **采样（Eq.18–21）**：位置仍在单元内均匀采样；粒子质量按 `m_k ∝ ρ(x_k)`
  归一化到 `dM`（Eq.19，密度变化进入质量而不是拒绝采样，故无拒绝循环、无
  上限风险），速度按局部 `U(x_k)`、`T(x_k)` 的 Maxwellian 采样，内能
  `ei_k = ½ nRot R T(x_k)`。
- **守恒修正（Eq.22–23）**：对**本次采样的整批粒子**依次做旋转能缩放、
  动量平移、peculiar 速度统一缩放，使批次质量/动量/总能量/旋转能与单元
  源矩 `(dM, dM U_c, dM(½|U_c|²+½ nDOF R T_c))` 精确一致；Np=1 的批次
  无法同时满足动量与能量，二阶模式下自动提升为 2 个粒子（这是唯一的
  parcel 数正则化，仅影响低质量尾迹）。一阶 `Np=1` 的历史处理保留不变。
- **范围说明**：投影对象是“本步新采样的源批次”，不对持久粒子重投影——后
  者的矩由 `U_P` 账本实测，重投影会凭空改动粒子账。因此不需要
  cell→particle CSR（该结构留给后续壁面/全粒子诊断）。
- **开关**：`samplingOrder = 1|2`，默认 1；非法值在 `readProperties` 报错。
  一阶分支代码保持原样（仅外层加了 `if`），保证默认行为不回归。
- **验收**（8 rank，最终二进制）：
  - 批次矩误差（`[wpd-sample-moments]` 的 `maxCellRel`）：
    2-D M5/M20 与 3-D nDOF=5 均为 mass ≤3.3e-15、moment ≤6e-16、
    energy ≤3.2e-15、rot ≤4.0e-15，全部 ≤1e-12。
  - M5（356 步）：一阶 drift `mass=8.7829e-10, energy=-6.0626e-04`；
    二阶 `mass=8.7129e-10, energy=-6.0730e-04`，同一量级。
  - M20（t=3.0e-5，2033 步，148.7 s）：二阶步末 `minRho`
    1.16e-13~1.29e-11（末步 1.25e-11），无 denormal/负密度，无
    `[repopulate]`；`drift mass=9.1340e-08, energy=1.3735`，与 P0-2 一阶
    run 的 `9.1505e-08/1.3771` 同量级。
  - Sod Kn=0.1（串行、同一 seed、ppc=4000）一阶/二阶解相对差
    rho 4.9e-3、u 1.4e-2、T 5.4e-3；对 UGKS REF 的 `relL2` 不劣于一阶。
  - `U = U_W + U_P` 在 `finishStep` 按定义闭合；`[split-audit]` 报告
    `U_P/(e^{-eta}U)` 在 M20 末步为 0.5162。

### P2 加权 LSQ + 壁面值 + 修正 Venkatakrishnan（已完成）
- **加权 LSQ（Eq.24–25）**：模板点覆盖
  (1) owned 面邻居；(2) processor 面邻居——`FacePack` 扩为 25 个实数，额外
  携带对侧 owned 单元的**单元中心**原始量（不是面重构值），使并行梯度与串行
  同构；(3) 壁面。权重 `w = 1/|x_j - x_i|` 同时乘入 `A` 与 `b`。法方程仍用
  Jacobi 伪逆（`relTol=1e-12`），共线邻居只保留可确定方向。
- **壁面值 W_w（Eq.26）**：壁面单元把 `MeshPatch` 的边界 ghost 状态
  （`BcSet::ghost()`，与波通量完全同源）作为额外模板点，位置取面心；ghost 的
  面局部速度先转回全局系。`symmetry/wedge/slipWall/isothermalWall/
  adiabaticWall` 全部覆盖。`adiabaticWall` 的面心 `TwSolved` 由该调用给出。
- **修正 Venkatakrishnan（Eq.27–29）**：
  - `ε = (ζ√Ω)³`，`ζ = limiterZeta`（新配置项，默认 1，≥0 校验）；
  - 拉伸比例因子 `r_j = min_l|x_l−x_i| / |x_ij−x_i|` 同时作用于模板差与顶点
    外推增量（等价于按最近邻尺度比较方向斜率），避免远邻居在拉伸单元中
    主导或过度压扁薄壁单元；
  - 限幅函数 `ψ(d)=[(d_p²+ε²)d+2d²d_p]/[d_p²+2d²+ε²]`，`d_p` 取正/负包络，
    `ψ(0)=0`、`ψ(d_p)=d_p`、单调，因此保留光滑增量、只削过冲；
  - 评估点仍取单元顶点（线性场极值必在顶点），得到每个场的最小 α 并乘回梯度。
- **诊断**：`[recon] limited cell gradients` 改为 **MPI 全局计数**：
  有斜率单元数 / 全局 owned 单元数、壁面单元数、其中仍保留斜率的壁面单元数
  （某 rank 可能不拥有任何壁面，单 rank 数字无意义）。
- **验收**（8 rank / 串行，最终二进制）：
  - 一阶回归：M5 `drift mass=8.822992287427e-10, energy=-6.023858653574e-04`，
    与 P0-2 基线 `8.822992287452e-10 / -6.023858653529e-04` 仅末位舍入差，
    证明默认路径未被 P2 改动。
  - M5 二阶：`drift 8.8289e-10/-5.9376e-04`，末步 `minRho=1.24e-10`；
    全局 12609/15000 个 owned 单元保留斜率，**壁面单元 109 个，108 个保留
    斜率**（只有流场真实极值处被压平）。
  - M20 二阶（t=3.0e-5，2073 步，144.95 s）：`minRho` 1.38e-13~8.11e-12
    （末步 1.82e-12），无 denormal/负密度/`[repopulate]`；
    `drift 9.1398e-08/1.3757`，与 P0-2/P1 同量级；`noPack=0/0`；
    rank0 的 37 个壁面单元全部保留斜率。
  - Sod Kn=0.1 串行 A/B：一阶/二阶解差 rho 4.64e-3、u 1.27e-2、T 4.64e-3；
    100 个壁面单元（对称面）中 79 个保留斜率；对 UGKS REF 的 `relL2` 与 P1
    同量级（rho 1.95e-2、p 2.62e-2），无退化。
  - 3-D nDOF=5：批次矩误差不因 P2 改变（mass 3.25e-15、mom 5.5e-16、
    energy 1.6e-15、rot 4.0e-15）。
- **遗留**：`CF/CQ` 峰值随 `h` 的收敛属于 P3（壁面诊断列尚未输出），本阶段
  只验证限幅器不把壁面单元降为零阶。

### P3 壁面诊断 CF/CQ（诊断输出已完成；网格收敛待 REF）
- **`WallDiag`**：每个 owned 壁面（`isothermalWall`/`adiabaticWall`）记录
  面心、法向、面积、`p_w`（法向动量通量 = 气体对壁面的压力）、`tau`
  （切向动量通量全局矢量）、`q_w`（指向壁面的能量通量），以及
  `CP=(p_w-p∞)/q∞`、`CF=|tau|/q∞`、`CQ=q_w/(½ρ∞U∞³)`。
- **数据来源**：`computeWaveFlux` 末尾，使用**限制器作用后、总账
  （波 + 粒子）**的面通量 `thetaF*(F_W+F_P)`，因此诊断与单元更新完全一致；
  粒子账在壁面存的是气体的 `-dp/-de`，符号天然为“流出气体”。
- **来流归一化**：取 inlet patch 状态；`mesh.patches` 只含本 rank 拥有的
  面，故 `(ρ∞,T∞,|U∞|)` 经 `MPI_MAX` 归约，保证所有 rank 使用同一参考
  （无 inlet 时退回 `rhoRef/Tref`，`U∞=0`）。
- **CSV**：每次 `writeState` 同时写 `<snapshot>_wall.csv`（13 列：
  x,y,z,area,p_w,tau_x,tau_y,tau_z,|tau|,q_w,CP,CF,CQ）；`MPI_Gatherv` 到
  rank 0，按 (x,y,z) 排序；无壁面算例跳过并记录。
- **验收（诊断层）**：
  - M5（8 rank，351 步）：150 个壁面，CSV 无 NaN；`q_w ≥ 0`；
    `CP∈[-0.048, 7.96]`、`CF∈[0,3.15]`、`CQ∈[0,3.10]`（t=6e-6 的瞬态值）。
  - M20（t=3e-5）：150 个壁面诊断正常输出（见验证记录）。
  - 以上均为瞬态、Kn=1 的算例，仅验证诊断/IO 正确性，不用于论文系数对比。
- **遗留**：论文的 `CF/CQ` 峰值–`h` 收敛需要 Ma=5、Kn=0.01 的多套网格
  与 REF（当前工作区没有该网格族/REF 数据）；诊断列与数据结构已就绪。

### P4 δf（条件项）
- 先拆分 `F_fr,wave`，再挂 `δf=-τ²(1-e^{-Δt/τ})` 项；只作用于自由输运。
- 验收：同一算例 `A1 F_NS` 与 δf 不重复计粘性（对照 `A1=1` 的粘性通量）。

### P5 全局 Δt 分裂（暂缓）
- 需要独立分支，默认关闭；不与现有局部 horizon 混用。

---

## 7. 验证矩阵

| 用例 | 目的 | 关键指标 |
|---|---|---|
| Sod Kn=1e-3, 1e-5 | 回归/守恒/一维二阶 | L1/L2、质量/能量漂移 |
| 圆柱 Ma=5, Kn=0.01 | 论文主验证 | `CF, CQ, CP` vs `h`；峰值偏差 |
| 圆柱 Ma=5, Kn=0.1 | 稀薄端一致性 | 同上 |
| 圆柱 Ma=20, Kn=1（现有） | 回归/真空修复 | `minRho>0`、无 `repaired`、质量漂移 |
| `N_hp_ref` 100/200/400 | 采样数独立性 | `CF/CQ` 差异 ≤5% |
| CFL 0.5/1.0 | 时间步敏感性 | 收敛单调 |
| 1/8/16/32 rank | 并行一致性 | 结果在噪声内一致；`noPack=0` |

评估指标：
- 壁面 `CP, CF, CQ` 峰值与分布；
- 峰值相对最细网格的偏差；
- 随 `h` 单调收敛；
- `N_hp_ref=100 vs 200` 的 `CF/CQ` 差异 ≤5%；
- 全局质量/能量漂移 ≤1e-10；
- `minRho > 0`、无真空/负密度；
- 步耗时增加 ≤20%，内存增加 ≤5%，并行效率 ≥90% 基线。

---

## 8. 约束与回退

- 所有新功能由配置开关控制，默认保持现有行为。
- 保留 van Leer/一阶采样作为 fallback。
- `sampleWPD` 扩展参数提供默认值，旧调用不破坏。
- 所有循环有最大迭代保护（LSQ、Shakhov 拒绝采样、粒子飞行）。
- 任何 `A1` 与 δf 的粘性重复计都是不可接受的；必须用对照算例验证。
- 若 P1/P2 在 M20 上引入新的负密度或真空，立即回退到当前保守面通量修复版本。

---

## 9. 当前状态

- P0 processor 面 pack 交换已修复：rank-major 发送缓冲区消除交错打包，
  M20/M5 8 rank 均为 `noPack=0/0`。
- 真空/保正修复已全部落地：保守面通量限制器、去除真空清零、低密度传输正则化、
  重构面真空一阶回退（`faceState`）、补气部分转移。M20 近真空尾迹步末 `minRho`
  稳定在 ~2e-13（无 denormal、无 floor），残余是真实稀薄区而非数值陷阱；
  M5 回归漂移逐位不变。P0-2 已关闭。
- P1 已完成：受限单元梯度（owned 邻居 LSQ + Jacobi 伪逆 + 顶点 BJ 限幅）、
  二阶采样（密度加权质量 / 局部 Maxwellian）、批次 Eq.22–23 投影与
  `samplingOrder` 开关；批次矩误差 ≤7.4e-14（含 3-D 旋转能），M5/M20/Sod
  均通过验收。详见 `docs/P1_SECOND_ORDER_SAMPLING.md`。
- P2 已完成：加权 LSQ（含 processor 单元中心 halo 与壁面 W_w）、修正
  Venkatakrishnan（ε=(ζ√Ω)³ + 拉伸比例因子）、全局壁面限幅诊断；
  M5 壁面单元 109 个中 108 个保留斜率，M20 稳定且一阶路径无回归。
  详见 `docs/P2_WEIGHTED_LSQ_WALL_LIMITER.md`。
- P3 诊断层已完成：`WallDiag`（`p_w/tau/q_w`）、`CP/CF/CQ` 归一化、
  每次快照的 `<name>_wall.csv`（MPI 汇总排序）、全局一致的 inlet 来流参考；
  M5/M20 各 150 个壁面输出正常，Sod 无壁面时正确跳过。
  详见 `docs/P3_WALL_DIAGNOSTICS.md`。
- 剩余：P3 的 `CF/CQ`–`h` 收敛（需 Ma=5/Kn=0.01 网格族与 REF），随后 P4
  （δf，条件项）；时间平均明确排除。
