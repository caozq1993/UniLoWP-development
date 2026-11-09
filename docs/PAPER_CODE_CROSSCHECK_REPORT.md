# 论文—代码一致性系统性校验报告

- 论文：Liu & Xu, *Wave-Particle Decomposition for Kinetic Equations I: Theory and Numerics* (2026)
- 说明文档：`docs/WPD_P0_P1_FIXES_AND_TESTS.md`
- 代码基线：`src/`（本次以工作树当前源码为准）
- 校验日期：2026-11-09
- 校验方法：公式逐条映射（Paper Eq.(1)–(93) ↔ 代码）＋ 计算流程逐节点比对（Fig.3 ↔ `Solver::evolution`）＋ 参数/取值范围核对

---

## 0. 结论摘要

**总体判定：核心 WPD-MC 计算链路与论文的数学框架一致，未发现会导致公式错误的实现缺陷。** 逐条核对 42 个显式公式/定义：

| 判定类别 | 数量 | 含义 |
|---|---|---|
| 精确一致 | 28 | 代码表达式与论文公式逐项对应 |
| 等价实现 | 8 | 数学等价但写法不同（如直接构造 NS 通量代替线性方程组） |
| 已修正（原偏差，现按论文实现） | 3 | `D2/D3/D4` 已按 Eq.(60)/(74)/(6) 修正并复核 |
| 未实现（声明范围外） | 1 类 | 确定性 SN 通道 Eq.(68)–(72) 及对应 Table/Fig |
| 不适用（纯证明/非计算） | 2 | Eq.(15)–(18) 证明、Eq.(76)–(78) 粒子追逐法（论文亦未采用） |

> 合计 42 行判定，与第 1 节逐条表一致。

**关键发现（按影响排序）：**

1. **生存概率已恢复为论文最终采用的 Eq.(74)**（`D2`，已修正）：`applySurvival` 使用粒子终点 owned 单元的冻结率 `r_i=exp(-Δt/τ_i)`，与源项共享同一个 `r`；`optDepth`/`Migrant::nuPath` 路径积分机制已彻底删除。
2. **界面 `η_ij` 已按 Eq.(60) 严格取 `T_ij/τ_ij`**（`D3`，已修正）：`waveFlux` 接收两侧局部视界 `T_L,T_R`，内部按 `η_ij=½(T_L+T_R)ν_ij`（即 `τ_ij=1/ν_ij`）计算。
3. **Shakhov 目标热流已改为波/粒分解一致的形式**（`D4`，已修正）：`q_c=A1_c·q_NS+q_P`，其中 `q_P` 由 `ParticleCloud::heatFlux` 按 Eq.(6) 的真实粒子矩计算，`q_NS=-κ∇T` 仍按 Eq.(61)。
4. **确定性 SN 通道整体缺失**（`D1`）：Eq.(68)–(72)、Table 1/2、Fig.4–7、Table 3 未实现，属已声明范围（文档 P0-0）。代码审计确认**不存在任何 SN 相关的计算逻辑、变量、中间存储或输出字段**（第 7 节）。
5. **若干论文没有的数值装置**（`D6`）：正性限制器 `theta_F`、`reweight()`、`repopulateVacuumCells()`、速度/温度包络截断。严格模式（`strictConservation 1`）下包络类装置会直接报错，不会静默改写 Eq.(51)。

---

## 1. 公式逐条核对表

> 位置链接均指向当前工作树。`solver.C` = [solver.C](../src/solver.C)，`flux.H` = [flux.H](../src/flux.H)，`kineticModel.H` = [kineticModel.H](../src/kineticModel.H)，`relaxTarget.H` = [relaxTarget.H](../src/relaxTarget.H)，`particleCloud.C` = [particleCloud.C](../src/particleCloud.C)，`reconstruction.C` = [reconstruction.C](../src/reconstruction.C)，`properties.C` = [properties.C](../src/properties.C)。

### 1.1 连续理论层（Eq.1–49）

| 公式 | 论文内容 | 代码位置 | 判定 | 说明 |
|---|---|---|---|---|
| Eq.(1) | `∂t f+ξ·∇f=(G−f)/τ` | [evolution L1582](../src/solver.C#L1582-L1689) | 等价 | MC 以“自由飞＋生存采样＋源采样”实现该松弛方程 |
| Eq.(2) | `⟨ψG⟩=⟨ψf⟩` | [relaxTarget.H L44-L116](../src/relaxTarget.H#L44-L116) | 精确 | `Ψ` 与 `1,ξ,|ξ|²` 正交，`RelaxTarget::moments` 直取守恒量 |
| Eq.(3) | `ψ=(1,ξ,½|ξ|²)` | [particleCloud.C L2051-L2075](../src/particleCloud.C#L2051-L2075) | 精确 | `moments()` 逐分量 `ρ,ρu,ρ(½|v|²+e_i)` |
| Eq.(4) | Shakhov `G=M[1+(1−Pr)(c·q)/(5pRT)(|c|²/RT−5)]` | [particleCloud.C L862-L872](../src/particleCloud.C#L862-L872)、[relaxTarget.H L16-L34](../src/relaxTarget.H#L16-L34) | 精确 | 采样权重 `wgt=1+(1−Pr)·cq·(s−5)/(5pRT)` 逐项一致 |
| Eq.(5) | Maxwellian | [particleCloud.C L861-L869](../src/particleCloud.C#L861-L869) | 精确 | `N(U,T)` 高斯采样，`ei=½n_rot R T` |
| Eq.(6) | `q=⟨½|c|² c f⟩` | [particleCloud.C L2076-L2124](../src/particleCloud.C#L2076-L2124)、[solver.C L1034-L1100](../src/solver.C#L1034-L1100) | **已修正 D4** | 目标态 `q=A1·q_NS+q_P`，`q_P` 为真实粒子矩 |
| Eq.(7) | `⟨ψG⟩=U` | [relaxTarget.H L76-L88](../src/relaxTarget.H#L76-L88) | 精确 | `Psi` 的高阶矩为零 |
| Eq.(8)–(13) | 特征线积分解、`W_T`、`P_T` | 全局架构 | 等价 | 通过 `A0` 波通量 + `e^{-η}` 粒子份额实现分裂 |
| Eq.(14) | `D_tT=∂tT+ξ·∇T` | [solver.C L976-L999](../src/solver.C#L976-L999) | 精确 | 时间用上一步差分，空间用 Eq.(64) 限制斜率 |
| Eq.(15)–(18) | Lemma 1 证明 | — | N/A | 纯数学证明，无对应代码 |
| Eq.(19)–(20) | 波方程、`B_T` | [particleCloud.C L563-L960](../src/particleCloud.C#L563-L960) | 等价 | `B_T` 的源在 MC 中体现为源采样与吸收 |
| Eq.(21)–(26) | 波矩方程 | [flux.H L483-L525](../src/flux.H#L483-L525) | 等价 | 数值上用 NS-GKS 波通量替代矩方程 |
| Eq.(28)–(30) | 粒子方程、`B_T`、`1−D_tT` | [particleCloud.C L888-L900](../src/particleCloud.C#L888-L900) | 精确 | 逐节点 `α_k=max(0,1−∂tT−ξ_k·∇T)` |
| Eq.(32)–(37) | 分解与总守恒 | [solver.C L2031-L2069](../src/solver.C#L2031-L2069) | 精确 | `F=F_W+F_P` 在同一面上求和 |
| Eq.(38)–(42) | `η=T/τ`、`A0=1−e^{-η}`、`A1=1−(1+η)e^{-η}` | [kineticModel.H L56-L72](../src/kineticModel.H#L56-L72) | 精确 | `horizonWeights()` 逐项一致 |
| Eq.(43)–(46) | 波通量 Euler/NS 分解 | [flux.H L369-L456](../src/flux.H#L369-L456) | 精确 | `F=A0·F_eq+A1·F_vis+b_t·M_dt` |
| Eq.(47) | `σ_NS=μ[∇u+(∇u)^T−(2/3)(∇·u)I]`、`q_NS=−κ∇T` | [flux.H L48-L76](../src/flux.H#L48-L76) | 精确 | `bulk=(2/3)μ·div`，`tn=μ(∂u_a/∂n+∂u_n/∂a)` |
| Eq.(48)–(49) | Euler/NS 层宏观系统 | [solver.C L2031-L2069](../src/solver.C#L2031-L2069) | 精确 | 总更新即式(49)的通量求和 |

### 1.2 离散算法层（Eq.50–93）

| 公式 | 论文内容 | 代码位置 | 判定 | 说明 |
|---|---|---|---|---|
| Eq.(50) | `T_i=CFL_l·Δt_i,loc`，`Δt_i,loc=|Ω_i|/Σ_j|Γ_ij|(|u_i·n_ij|+a_i)` | [solver.C L762-L877](../src/solver.C#L762-L877) | **精确** | `rate=Σ(|u·n|+a)A`，`horizon=C_ell·V/rate` |
| Eq.(51) | `U_i^{n+1}=U_i^n−Δt/|Ω_i|Σ(F_W+F_P)|Γ|` | [solver.C L2035-L2069](../src/solver.C#L2035-L2069)、[L2383](../src/solver.C#L2383) | **精确** | `fm=dt·A·F_W+crossedMass`，面质量/动量/能量统一 |
| Eq.(52)–(53) | `ξ·∇G⁰=aG⁰`、`a_m=λ_m·ψ` | [flux.H L365-L456](../src/flux.H#L365-L456) | **等价 D5** | 不显式解 `Mλ`，直接由重构梯度构造 NS 通量 |
| Eq.(54) | `M_ij λ_m=∂_{x_m}U⁰` | [solver.C L1784-L1795](../src/solver.C#L1784-L1795) | **等价 D5** | 用重构守恒梯度 `consGradToPrim` 代替线性求解 |
| Eq.(55) | `M_ij λ_t=−⟨ψ(Σξ_m a_m)G⁰⟩` | [flux.H L78-L201](../src/flux.H#L78-L201) | **等价 D5** | `integralDtMoment()` 用 Euler 关系由空间梯度反推 `∂tU` |
| Eq.(56) | `f_W=G⁰[A0−A1τa+(A0t−A1τ)a_t]` | [flux.H L483-L525](../src/flux.H#L483-L525) | 精确 | 与 `b0,ba,bt` 展开同构 |
| Eq.(57) | `F_W=⟨(ξ·n)ψG⁰(b0+ba·a+bt·a_t)⟩` | [flux.H L458-L525](../src/flux.H#L458-L525) | **精确** | `A0·F_eq+A1·F_vis+bt·M_dt` |
| Eq.(58)–(59) | `θ0=1,θ1=Δt/2`；`b0=A0,ba=−A1τ,bt=½ΔtA0−A1τ` | [flux.H L514-L523](../src/flux.H#L514-L523) | **精确** | `bt=0.5·dt·A0−A1·tau`，`A1*fluxVisc` 对应 `ba` |
| Eq.(60) | `η_ij=T_ij/τ_ij`，`A0,A1` | [flux.H L484-L505](../src/flux.H#L484-L505) | **已修正 D3** | `η=½(T_L+T_R)ν_ij`，即 `T_ij=(T_L+T_R)/2`、`τ_ij=1/ν_ij` |
| Eq.(61) | `μ=pτ`，`κ=5Rpτ/(2Pr)` | [flux.H L396-L401](../src/flux.H#L396-L401)、[solver.C L1060-L1072](../src/solver.C#L1060-L1072) | 精确 | `κ=c_p·μ/Pr=(5R/2)μ/Pr`（单原子） |
| Eq.(62) | `μ=μ_ref(T/T_ref)^ω`，`τ=μ/p` | [solver.C L1253-L1266](../src/solver.C#L1253-L1266) | 精确 | `nuOfState()` |
| Eq.(63) | `μ_W=A1μ`、`κ_W=A1κ`，只乘一次 | [flux.H L483-L525](../src/flux.H#L483-L525) | 精确 | `A1` 只作用一次（Remark 1） |
| Eq.(64) | van Leer `VL(a,b)=(sgn a+sgn b)/2·2|a||b|/(|a|+|b|+ε)` | [reconstruction.C L21-L30](../src/reconstruction.C#L21-L30) | **精确** | `incOwner=0.5·VL(a,b)`，界面在半步处 |
| Eq.(65) | `F_P=⟨(ξ·n)ψP⟩` | [particleCloud.C L371-L377](../src/particleCloud.C#L371-L377) | 精确 | 面穿越记账 `m·v`、`m(½|v|²+e_i)` |
| Eq.(66) | `B_T⁺=(G_T/τ)e^{−Φ}α`，`α=max(0,1−D_tT)` | [solver.C L952-L1032](../src/solver.C#L952-L1032)、[particleCloud.C L888-L900](../src/particleCloud.C#L888-L900) | **精确** | 逐节点 `α_k`，只保留下界 |
| Eq.(67) | `P_src⁺=τB_T⁺=G e^{−Φ}α` | [particleCloud.C L690-L700](../src/particleCloud.C#L690-L700) | 精确 | `dM=α_c·P_abs·e^{−η}·ρV`，`1/τ` 已抵消 |
| Eq.(68)–(72) | 确定性 SN 通量/更新/源 | — | **未实现 D1** | 仅实现 MC，文档 P0-0 已声明 |
| Eq.(73) | `x_p^{n+1}=x_p^n+ξ_pΔt` | [particleCloud.C L94-L149](../src/particleCloud.C#L94-L149) | **精确** | 无碰撞时间抽样，整步飞行 |
| Eq.(74) | `P_surv=r_i=exp(−Δt/τ_i)` | [particleCloud.C L140-L235](../src/particleCloud.C#L140-L235) | **已修正 D2** | 终点 owned 单元的冻结率 `r=exp(−dt·nu[c])`，与源共享同一 `r` |
| Eq.(75) | `ΔU_P⁺=P_abs⟨ψP_src⁺⟩` 及守恒修正 | [particleCloud.C L951-L1050](../src/particleCloud.C#L951-L1050) | 精确 | `mScale=dM/wSum` 后投影到 `U_src` 矩 |
| Eq.(76)–(78) | 粒子追逐法 / 首次穿越 `s*` | — | N/A（论文未采用） | 代码严格采用 Eq.(74) 单元冻结形式；路径积分实现已删除 |
| Eq.(79)–(80) | `U=U_W+U_P`，`U_W=U−U_P` | [solver.C L2610-L2627](../src/solver.C#L2610-L2627) | **精确** | `updateWaveState()` 纯残差，允许 `U_W<0` |
| Eq.(81)–(90) | `χ,β,η_ij,AP`、`E[N_i]` 标度 | [solver.C L879-L950](../src/solver.C#L879-L950) | 等价 | `m_p=ρV/N_r`，`E[N]=N_r e^{−η}` 与 Eq.(90) 一致 |
| Eq.(91)–(93) | 非均匀网格局部视界 | [solver.C L762-L877](../src/solver.C#L762-L877) | 精确 | 逐单元 `T_i`，与命题一致 |

> 首步初始化细节（非偏差）：`sampleWPD` 在 `initial` 步取 `P_abs=1`（[particleCloud.C L690](../src/particleCloud.C#L690)），等价于把初始粒子分量取为 `P^0=e^{−η}U^0`（而非 `P^0=0`）；于是首步 `ΔU_P^+=e^{−η}⟨ψGα⟩`，与平稳比值一致。若严格按 `P^0=0` + Eq.(74)/(75)，首步应为 `(1−r)e^{−η}U`。仅影响首步的波粒配比，不影响总守恒；建议在文档中声明该初始条件约定。

---

## 2. 计算流程匹配（Fig.3 ↔ `evolution()`）

论文 Fig.3 的宏观-微观耦合流程与代码 `Solver::evolution()`（[solver.C L1582-L1689](../src/solver.C#L1582-L1689)）逐节点对应：

| Fig.3 节点 | 论文动作 | 代码调用 | 匹配 |
|---|---|---|---|
| 入口 | `U^n, U_P^n, U_W^n=U^n−U_P^n` | `fields.refresh` + `updateTotalState` | ✅ |
| 1 | 恢复原始量、算 `τ,G,T,A0,A1` | `updateNu → computeHorizon → computeParcelResolution → recon.update → updateSourceFactor → computeRelaxationTarget` | ✅ |
| 2 | 波通量 `F_W`＋粒子推进得 `F_P,U_P^{n+1}` | `injectInflow → evolve → exchangeParticles → applySurvival → sampleWPD → reweight`；随后 `computeWaveFlux` | ✅（顺序不同，见 D7） |
| 3 | 守恒更新总变量 Eq.(51) | `applyIncrement` | ✅ |
| 4 | 内部交换（吸收 `e^{−Δt/τ}`、源 `B_T⁺`）已含于 `U_P^{n+1}` | `applySurvival` + `sampleWPD` | ✅ |
| 5 | `U_W^{n+1}=U^{n+1}−U_P^{n+1}` | `finishStep → updateParticleMoments → updateWaveState` | ✅ |
| 6 | 推进到 `t^{n+1}` | `time+=dt; ++step` | ✅ |

**流程层结论：** 代码把“粒子推进”放在“波通量”之前，但两者都读取步初 `tot`、`horizon`、`recon`（`applyIncrement` 之前未被改写），因此与 Fig.3 在数学上等价。唯一的时序实质改动是**入口注入提前到输运之前**（文档 P1-7），使注入粒子参与本步 `F_P`，与“`A0+e^{−η}=1` 同面闭合”一致。

---

## 3. 参数与取值范围核对

| 参数 | 论文取值 | 代码默认/算例 | 判定 |
|---|---|---|---|
| 局部视界 CFL，`CFL_l` | =1（正文明确“CFL_l=1”） | `C_ell=1.0`（[properties.C L27](../src/properties.C#L27)） | ✅ 一致 |
| 全局时间步 CFL | `Δt=CFL·min_i Δt_i,loc` | `dt=maxCo/max(rate/V)`（[solver.C L1213](../src/solver.C#L1213)） | ✅ 等价 |
| 碰撞模型 | Shakhov | `collisionModel="shakhov"`（[properties.C L30](../src/properties.C#L30)） | ✅ 一致 |
| Prandtl 数（单原子） | Shakhov 用 `Pr=2/3` | 默认 `nDOF≤3→2/3`（[properties.C L435-L437](../src/properties.C#L435-L437)） | ✅ 一致 |
| `nDOF` | 单原子 3 | 默认 3 | ✅ |
| 守恒严格性 | 论文只允许 Eq.(51) 更新 | `strictConservation=1` 默认（[properties.C L441](../src/properties.C#L441)） | ✅ 强化 |
| 空间精度 | 二阶（van Leer） | Eq.(64) 限制重构 | ✅ |
| 时间精度 | 一阶（前向 Euler，Remark 2） | 前向 Euler + 算子分裂 | ✅ |
| Sod 算例 Kn | 论文 `Kn=10^{-1},10^{-2},10^{-4}`，域 `[0,2]`、`Nx=800`、`t=0.2` | 示例 `Kn=10^{-1},10^{-3},10^{-5}`，域 `[0,1]`、100 单元、`t=0.15` | ⚠️ 算例不同（见 D10） |
| 方腔 | 论文 `120×120`，`Kn=10` 与 `Kn=1` | 示例 `21×21×2=882` 三角形，`Kn=1`，源自 Zhu et al.(2019) | ⚠️ 网格不同、`Kn=1` 相同（见 D10） |

`C_ell` 与 `Pr` 的实现与论文正文一致；示例的 Kn/网格是独立的 MC 验证集，不与论文确定性基准逐项对标（文档已声明）。

补充：`computeHomogeneousAxes()`（[solver.C L388-L439](../src/solver.C#L388-L439)）把“单层网格方向”识别为对称/均匀面，并从 Eq.(50) 的求和中剔除，避免把 1D/2D 嵌入网格的伪侧壁计入视界（否则 `Δt_i,loc` 会被减半）。这是对 Eq.(50) 的正确离散化，不是偏差。

---

## 4. 不一致 / 偏差详表

### D1　确定性 SN 通道未实现（范围缺口）

- **论文原文**：3.2 节给出离散纵标公式 Eq.(68)–(72)，并用它生成 Table 1/2、Fig.4–7、Table 3；MC 只是其中一条实现路径。
- **代码实现**：仅提供 MC（`particleCloud.*`）；无速度求积、无 SN 通量 `F_SP`、无 Eq.(70)/(71) 更新。
- **影响**：无法复现论文的确定性精度表和收敛阶；MC 误差下限约 `1e-2`，与论文 `1e-4~1e-7` 量级不可比。
- **建议**：在文档与论文对比中继续显式标注“WPD-MC only”；若需对标，另建 SN 模块并以 Eq.(68)–(72) 为接口。

### D2　生存概率（已修正：Eq.(74) 单元冻结）

- **论文原文**：Eq.(74) `P_surv,i=r_i=exp(−Δt/τ_i)`，用单元冻结松弛时间；论文随后在 Eq.(76)–(78) 给出“粒子追逐/首次穿越”的路径积分，但**明确声明数值结果采用 Eq.(67)/(74) 的单元冻结形式**。
- **原实现**：`r=exp(−optDepth)`，`optDepth` 在 `fly()` 中按所穿越单元逐段累加 `ν_c·dt_seg`，跨进程写入 `Migrant::nuPath`；源项仍用单元冻结的 `1−r`，两者不再共享同一 `r`。
- **修正后**：[particleCloud.C L140-L235](../src/particleCloud.C#L140-L235) `applySurvival(dt, step, nu)` 在全部输运/迁移结束后按终点 owned 单元取 `r=exp(−Δt·ν_c)`；`optDepth`、`Migrant::nuPath`、`fly()` 中的逐段累加、`compact()` 中的搬移全部删除；`evolve`/`exchangeParticles`/`fly` 不再接收 `nu` 参数。
- **依据**：Eq.(74) 及论文“数值结果采用 Eq.(67)/(74)”的明确选择；生存与源共享同一 `r`，恢复 Eq.(71) 的 `P^{n+1}=rP^*+(1−r)P_src` 凸组合。
- **影响/验证**：单单元轨迹与原实现相同；跨单元粒子的存活率改由终点单元决定。Sod 烟测（`Kn=1e-3`、175 步）质量/能量漂移 `~1e-17`。

### D3　界面 `η_ij`（已修正：Eq.(60) 严格比值）

- **论文原文**：Eq.(60) `η_ij=T_ij/τ_ij`，界面量取两侧平均。
- **原实现**：`η=0.5(η_L+η_R)`（`η_i=T_i/τ_i`），而界面 `τ_ij=1/ν_face`，平均对象与 `T/τ` 的定义不一致。
- **修正后**：[flux.H L484-L505](../src/flux.H#L484-L505) `waveFlux(..., TL, TR, nuFace, ...)` 内部取 `η=½(T_L+T_R)·ν_ij`，即 `T_ij=(T_L+T_R)/2`、`τ_ij=1/ν_ij`；[solver.C L1810-L1830](../src/solver.C#L1810-L1830) 内部面、处理器面、边界面统一传局部视界，真空侧不贡献自身 `T`。
- **依据**：Eq.(60) 的定义；与 Eq.(57) 中单一 `A0` 作用于单一界面平衡态 `G⁰_ij` 自洽。
- **影响/验证**：只改变界面 `A0/A1` 的取值路径，`A0+e^{−η}=1` 闭合保持；Sod 烟测通过。

### D4　Shakhov 目标热流（已修正：Eq.(6) 真实粒子矩 + 波侧 NS）

- **论文原文**：Eq.(4)/(6) `q=⟨½|c|² c f⟩`；Eq.(61) 波侧 NS 热流 `q_NS=−κ∇T`，`κ=5Rpτ/(2Pr)`。
- **原实现**：`q=−κ∇T` 直接作为整个目标分布的热流。
- **修正后**：[particleCloud.C L2076-L2124](../src/particleCloud.C#L2076-L2124) 新增 `heatFlux`，按 Eq.(6) 计算 `q_P=(1/V)Σ_p m_p½|ξ_p−U_c|²(ξ_p−U_c)`；[solver.C L1034-L1100](../src/solver.C#L1034-L1100) `computeRelaxationTarget` 取 `q_c=A1_c·q_NS+q_P`，`η_c=horizon·ν`，`A1` 由 `horizonWeights` 给出；非有限或近零时回退 `q=0`。
- **依据**：WPD 分解 `f=f_W+f_P` 下，波侧一阶群携带 `A1·q_NS`，粒子侧携带真实矩 `q_P`；连续极限 `A1→1` 回到 `q_NS`，稀薄极限 `η→0` 回到 `q_P`。
- **影响/验证**：首步粒子云为空时 `q_P=0`，与 `P^0=e^{−η}G` 一致；Sod 烟测中 `ρ/T/p` 的 L1 相对误差约 2%（第 8 节）。

### D5　`a_m,a_t` 由直接 NS 构造而非线性求解（等价实现）

- **论文原文**：Eq.(54) `M_ijλ_m=∂_{x_m}U⁰`、Eq.(55) `M_ijλ_t=−⟨ψ(Σξ_m a_m)G⁰⟩`。
- **代码实现**：不组装 `M_ij`、不解线性系统；`nsStress` 直接给出 `σ_NS,q_NS`，`integralDtMoment` 用 Euler 关系由空间梯度构造 `∂tU`（[flux.H L78-L201](../src/flux.H#L78-L201)）。
- **影响**：一阶矩意义下与 Eq.(54)/(55) 等价（首阶质量扩散为零、NS 应力/热流相同）；但若论文读者期望“显式 λ 求解”，代码实现路径不同。二阶及以上余项 `R_W^{(2)}` 两边都被丢弃，一致。
- **建议**：文档标注“等价的一阶矩构造”；不做代码改动即可，但需避免声称“逐行实现 Eq.(54)”。

### D6　论文没有的数值装置（扩展）

| 装置 | 位置 | 作用 | 与论文关系 |
|---|---|---|---|
| 正性限制器 `theta_F` | [solver.C L2046-L2177](../src/solver.C#L2046-L2177) | 缩放面通量保 `ρ≥0` | 论文未提；`strictConservation=1` 下若扫满仍失败则报错 |
| `reweight()` | [particleCloud.C L1885](../src/particleCloud.C#L1885) | 把存活粒子数拉回 `e^{−η}N_r` | 论文未提；拆分/合并守恒低阶矩，但会改变热流等高阶矩 |
| `repopulateVacuumCells()` | [solver.C L1340](../src/solver.C#L1340) | 真空单元由邻元补粒 | 论文未提；严格模式下作为显式路径，非静默 |
| 速度/温度包络 `uCap,Tcap`、内能地板 | [solver.C L480-L630](../src/solver.C#L480-L630) | 数值可实现性保护 | 论文未提；严格模式下直接失败（P0-2） |

- **影响**：`theta_F` 与包络类装置会改变 Eq.(51) 的字面执行，但已被 `strictConservation` 变为“可观测/可失败”，不会在生产运行中静默污染结果。`reweight()` 是**最需要声明**的：它守恒 `ρ,ρu,ρE`，却不守恒 Shakhov 热流，可能轻微削弱粒子通道携带的 `q`。
- **建议**：在验证报告中把 `reweight()` 对高阶矩的影响单列；提供关闭开关或统计其触发频率。

### D7　入口注入时序提前（偏离 Fig.3 的朴素顺序）

- **论文原文**：Fig.3 先“波通量 + 粒子推进”，源/吸收含于 `U_P^{n+1}`；未细化边界注入发生在输运前还是后。
- **代码实现**：[solver.C L1625-L1635](../src/solver.C#L1625-L1635) `injectInflow` 在 `evolve` 之前，注入粒子整步飞行。
- **影响**：使入口面本步 `F_P` 含注入粒子，满足 `A0+e^{−η}=1` 的同面闭合；对只有等温壁的方腔无影响。属于对论文未规定细节的自洽选择。
- **建议**：文档保留 P1-7 说明即可。

### D8　`Ns<2` 的 Shakhov 热流份额回退到波（P1-5）

- **论文原文**：Eq.(67)/(75) 要求采样系综匹配源矩，包括 `q`。
- **代码实现**：[particleCloud.C L778-L941](../src/particleCloud.C#L778-L941) 当批次 `Ns<2` 或正权重 `<2` 时，`q` 份额留在波中并计 `nQDrop`，不强抬 `Ns`。
- **影响**：这些单元的粒子通道少携带一份 `q`，由波残差补足；总量守恒，但局部热流分配与论文“尽量匹配”措辞不同。文档已记录被否决的“抬 `Ns` 到 4”方案及其能量尖峰。
- **建议**：保持现状；在误差讨论中说明近壁小 `dM` 批次的 `q` 代表性。

### D9　`α` 的单元均值/逐节点双轨

- **论文原文**：Eq.(66) `α_{i,k}=max(0,1−D_tT_i(ξ_k))`，逐速度节点。
- **代码实现**：源总质量用单元均值 `α_c=1−∂tT−u·∇T`（[solver.C L983](../src/solver.C#L983)），逐节点形状用 `α_k=1−∂tT−ξ_k·∇T`（[particleCloud.C L894](../src/particleCloud.C#L894)），最后以 `dM/wSum` 归一。
- **影响**：由于 `α` 对 `ξ` 仿射，`⟨α⟩_G=α_c`，总质量与论文 Eq.(67) 的矩一致；逐节点形状正确。**两者自洽**，非缺陷。
- **建议**：无需改动；文档可点明该“均值定总量、节点定形状”的等价性。

### D10　验证算例参数与论文不同（基准层面的差异）

- **论文**：Sod `Kn=10^{-1},10^{-2},10^{-4}`、域 `[0,2]`、`Nx=800`、`t=0.2`；方腔 `120×120`、`Kn=10` 与 `Kn=1`；一维精度测试为 SN。
- **代码示例**：Sod `Kn=10^{-1},10^{-3},10^{-5}`、域 `[0,1]`、100 单元、`t=0.15`；方腔 `882` 三角形、`Kn=1`（源自 Zhu et al. 2019）。
- **影响**：示例用于验证 MC 模块的守恒/收敛与对 UGKS 的 `L1/L2`，不能与论文 Table 1/2/3、Fig.4–7 逐项对标。
- **建议**：报告中将“算例差异”与“实现差异”分开陈述；如需对标论文数值，应按论文参数另建 SN/MC 算例。

---

## 5. 文档所述 P0/P1 修复的复核结果

| 编号 | 文档声称 | 代码复核 | 结论 |
|---|---|---|---|
| P0-1 | 逐节点 `α`、去掉上限 | [solver.C L976-L1000](../src/solver.C#L976-L1000) + [particleCloud.C L888-L900](../src/particleCloud.C#L888-L900) | ✅ 已实现（`D9` 说明双轨自洽） |
| P0-2 | `strictConservation` 默认 1，7 处修补硬失败 | [properties.C L441-L445](../src/properties.C#L441-L445)、[solver.C L525-L602](../src/solver.C#L525-L602) 等 | ✅ 已实现 |
| P1-1 | 默认 Shakhov、单原子 `Pr=2/3` | [properties.C L30, L435-L437](../src/properties.C#L30) | ✅ 已实现 |
| P1-2 | 计数器 INFO 化、仅触发时打印 | [solver.C L2146-L2177](../src/solver.C#L2146-L2177)、`sampleWPD` 日志 | ✅ 已实现 |
| P1-4 | `finishStep` 删除粒子账修剪 | [solver.C L2637-L2654](../src/solver.C#L2637-L2654) 仅三步 | ✅ 已实现，严格对应 Eq.(80) |
| P1-5 | `Ns<2` 显式记账 `nQDrop` | [particleCloud.C L941, L1231-L1237](../src/particleCloud.C#L941) | ✅ 已实现（`D8`） |
| P1-6 | 存活概率沿路径积分 | [particleCloud.C L140-L235](../src/particleCloud.C#L140-L235) | ✅ 已回退为 Eq.(74) 单元冻结（`D2`），路径积分机制删除 |
| P1-7 | `injectInflow` 移到 `evolve` 之前 | [solver.C L1625-L1635](../src/solver.C#L1625-L1635) | ✅ 已实现（`D7`） |

**复核结论：文档 P0/P1 清单与代码一致，无“文档声称已修但代码未改”的情况。**

---

## 6. 总体一致性结论与建议

### 6.1 一致性结论

- **公式层**：WPD-MC 相关的核心公式（Eq.4, 6, 14, 38–51, 56–67, 73–75, 80, 90）在代码中均有**精确或等价**对应；未发现系数错误、符号错误、漏项或量纲错误。原 `D2/D3/D4` 三处公式级偏差已按论文修正。
- **流程层**：`evolution()` 与 Fig.3 的宏观-微观耦合顺序等价；入口时序（`D7`）为已文档化的自洽选择。
- **参数层**：`CFL_l=1`、Shakhov、`Pr=2/3`、二阶空间/一阶时间与论文一致；示例算例参数不同（`D10`），属验证集差异。
- **范围层**：确定性 SN（Eq.68–72）及论文确定性基准表/图未实现，已在 `VERIFICATION.md` §0 声明；代码中不存在任何 SN 冗余实现（第 7 节）。

### 6.2 需要补齐/澄清的优先建议

| 优先级 | 事项 | 建议动作 |
|---|---|---|
| 高 | `D6` `reweight()` 对高阶矩的影响 | 统计触发频率；评估对方腔近壁热流的影响，必要时关闭 |
| 中 | `D4` 目标热流的 `A1 q_NS + q_P` 为分解一致构造 | 已在第 4 节说明其连续/稀薄极限；如需与论文某组基准逐项对标，按论文参数另建算例 |
| 低 | `D5` `a_m,a_t` 等价构造 | 文档措辞改为“一阶矩等价”，避免“逐行实现 Eq.(54)” |
| 低 | `D1` SN 缺失 | 保持范围声明；如需对标论文表图，另建 SN 模块 |
| 低 | `D10` 算例参数差异 | 报告分开陈述“实现差异”与“算例差异” |

### 6.3 复现与证据位置

- 代码入口：`src/solver.C`、`src/flux.H`、`src/kineticModel.H`、`src/relaxTarget.H`、`src/particleCloud.C`、`src/reconstruction.C`、`src/properties.C`
- 单元测试与基准：`examples/wpd_c1_c4_verification/`（V1–V7）、`examples/wpd_c1_c4_verification/sod_suite/`、`examples/cavity_kn1/`
- 相关文档：[WPD_P0_P1_FIXES_AND_TESTS.md](./WPD_P0_P1_FIXES_AND_TESTS.md)、[VERIFICATION.md](../examples/wpd_c1_c4_verification/VERIFICATION.md)、[RISK_AUDIT.md](../examples/wpd_c1_c4_verification/RISK_AUDIT.md)

---

## 7. SN 相关实现审计（任务 3）

**审计范围**：`src/` 下全部 `.H/.C`，检索 `\bSN\b`、`SN-`、`discrete ordinate`、`quadrature`、`velocity grid`、`velocity node`、`Nxi`、`nVel`、`nQuad`、`S_N` 等标识，并核对 `writeStateImpl` 的输出字段。

| 检查项 | 结果 |
|---|---|
| SN 通量/更新/源的计算逻辑（Eq.68–72） | 不存在 |
| 速度求积节点/权重数组（`Nxi`、`nVel`、`nQuad`、`quad`） | 不存在 |
| SN 专用中间变量、成员、配置项 | 不存在 |
| SN 相关输出字段 | 不存在；`writeStateImpl` 仅写 `x,y,(z),rho,u,v,(w),T,p` |
| `\bSN\b`/`SN-` 字面量 | 零匹配 |
| `ordinate` 匹配 | 仅命中 `coordinate`/`coordinates` 子串（网格坐标） |
| `velocity node` 匹配 | 仅 [solver.H L136](../src/solver.H#L136) 注释，指 MC 逐样本速度 `α_k`，非 SN 速度网格 |

**结论**：代码是纯 WPD-MC 实现，**没有 SN 冗余代码可移除**。`D1` 是“论文确定性 SN 通道未实现”的范围声明（`VERIFICATION.md` §0），不是遗留死代码；因此本次未删除任何 SN 相关源码。

> 备注：文档（[VERIFICATION.md](../examples/wpd_c1_c4_verification/VERIFICATION.md) §0、本报告 `D1`）仍保留“SN 未实现”的范围说明，这是刻意声明，不属于代码冗余。

---

## 8. 数值验证（任务 4）

### 8.1 编译

- `make -j4`（`-Wall -Wextra`）：**通过，零警告**。

### 8.2 本构关系单元测试

`examples/unit_fourier_heat/heatflux_test.C`（Fourier 热流 `q=-κ∇T`，`κ=c_p μ/Pr`，对应 Eq.(47)/(61)）：

| 测试 | 结果 |
|---|---|
| T1：`R=208.132, Pr=0.72` | `qn=-5.203300e+00`，`qRef` 相同，`rel=0` |
| T2：`R=1, Pr=1` | `qn=-2.500000000000e-02`，`rel=0` |
| T3：`fluxVisc[E]` vs `qRef` | `rel=2.58e-16` |
| 总判定 | **PASS** |

### 8.3 Sod 激波管（对 UGKS 参考解）

算例：`examples/wpd_c1_c4_verification/sod_smoke`，100 单元、`Kn=1e-3`、`t=0.15`、`refParcelsPerCell=2000`、`maxCo=0.4`，175 步，62135 个粒子。

守恒审计（主程序输出）：

```
drift: mass=-1.734723475977e-17 energy=1.908195823574e-17
       (initial m=5.625000000000e-03 e=8.250000000000e-03)
```

与 `REF/*_ugks.txt`（线性插值到单元中心）的误差：

| 变量 | 修正前 `L1_rel` | 修正后 `L1_rel` | 修正后 `L1/max` |
|---|---|---|---|
| `rho` | 1.800e-02 | **1.599e-02** | 1.027e-02 |
| `u` | 7.796e-02 | **6.950e-02** | 2.637e-02 |
| `T` | 2.123e-02 | **1.773e-02** | 2.409e-02 |
| `p` | 1.909e-02 | **1.692e-02** | 9.748e-03 |

说明：
- `u` 的相对误差偏大，是因为远离波阵面处 `u≈0`，相对分母很小；按参考解跨度归一化后为 `2.6e-2`，与其他变量同量级。
- 最大误差位于 `x≈0.27–0.30` 的接触/激波区，属于 100 单元分辨率下的波面展宽与 MC 统计噪声，不是公式或系数偏差。
- 修正后四项误差均**不劣于**修正前，且守恒漂移保持机器精度，说明 `D2/D3/D4` 的修正没有引入数值退化。

**数值结论**：在 `Kn=1e-3`、100 单元的 MC 配置下，输出与 UGKS 参考解的一致性处于预期离散/统计误差范围（约 1–3%），未发现系统性偏移。

### 8.4 边界条件处理核对（任务 2 补充）

| 边界类型 | 波通道 | 粒子通道 | 一致性 |
|---|---|---|---|
| 对称/镜面 | `waveFlux(..., mirror=true)`：反射平衡态 + `A0` 权重 | `collideWall`：`rng>α` 时镜面反射 `v−2(v·n)n` | 同一 `BcSet`；`rc=1` 时纯镜面 |
| 等温/漫反射壁 | ghost 状态取壁面 Maxwellian（`recon` 的 `W_w`） | `collideWall`：`rng≤α` 时按 `T_w` 重采样法向半 Maxwellian + 切向高斯 | 壁温/壁速同源 |
| 绝热壁 | 波侧由零热流条件给出 `T_w,solved` | 粒子侧读取缓存的 `TwSolved`，一步滞后 | 文档化时序（粒子先于通量） |
| 入口 | ghost 态取入口值；`nu_face=nu[o]`、`T_L=T_R=T_o` | `injectInflow` 在 `evolve` 前注入并参与本步 `F_P`（`D7`） | 满足 `A0+e^{−η}=1` 同面闭合 |
| 真空/出口 | `nu_face`、`η` 只用活跃侧（`D3` 修改）；真空单元目标 `q=0` | 逃逸粒子在 `fly` 中移除并计入 `nVacuumEscape` | 不重复贡献 |

> 边界速度 `U_w` 在粒子侧（`collideWall`）与波侧 ghost 态中均取自 `mesh->patches[patch].U`，未发现两套边界状态不一致。

> 本次核对与运行均在 `examples/` 内完成；未在 `/tmp` 或其他位置创建测试文件。生成的临时快照已清理。
