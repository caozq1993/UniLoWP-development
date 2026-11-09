# wpdMC 代码 ↔ WPD-I 论文对照表

论文：*Wave-Particle Decomposition for Kinetic Equations I: Theory and Numerics*
代码：`src/`（PETSc / DMPlex，BGK-Shakhov，Pr = 2/3）

阅读建议：先看 §2 的单步流水线，知道每一步"算什么"；再用 §3 的对照表
查"这一行代码对应哪个方程"。论文里 **Eq. (68)–(72) 是确定性 SN 路径，
本代码未实现**（纯 Monte Carlo），可以跳过。

---

## 1. 三个入口

| 内容 | 位置 |
|---|---|
| 主循环（步长 → 推进 → 输出） | [main.C#L124-L137](file:///home/spl/LHWP/wpdMC/src/main.C#L124-L137) |
| 单步推进 `Solver::evolution` | [solver.C#L1596](file:///home/spl/LHWP/wpdMC/src/solver.C#L1596) |
| 初始化（常数、包络、首步状态） | [solver.C#L44](file:///home/spl/LHWP/wpdMC/src/solver.C#L44) |

---

## 2. 单步执行流水线（`evolution` 内部顺序）

```
computeDeltaT            Eq.(50)   全局 Δt 由声学 CFL 与局部视界时间决定
  ↓
updateStepContext        Eq.(34)   tot ← 上一步的 U（f = W + P）
updateNu                 Eq.(61)   τ = μ/p，ν = 1/τ
computeCellWidths        Eq.(50)   单元宽度 h_i
computeHorizon           Eq.(50)(60)  T_i = CFL_l·Δt_i,loc，η_i = T_i/τ_i，A0/A1
updateSourceFactor       Eq.(66)   α_i = max(0, 1 − D_t T_i)
computeRelaxationTarget  Eq.(41)(46) 弛豫目标 G（含 (1−Pr)q 与 NS 梯度）
computeParcelResolution   —        N_r、m_p,i = ρ_i V_i / N_r、期望存活数 e^{−η}N_r
updateGradients          Eq.(64)   van Leer 受限梯度（重构）
  ↓  ── 波通道 ─────────────────────────────────────────────
computeWaveFlux          Eq.(57)   F_W = A0 F(G0) + A1 F_NS + b_t M_Δt
  ↓  ── 粒子通道 ───────────────────────────────────────────
cloud.resetLedger                  清空本步面台账（必须在注入之前）
cloud.injectInflow       Eq.(65)   入流边界的粒子注入并记账
cloud.evolve             Eq.(73)   x^{n+1} = x^n + ξΔt（整步自由飞行）
cloud.exchangeParticles            跨 rank 迁移
cloud.applySurvival      Eq.(74)   r_i = e^{−Δt/τ_i}，未存活质量退回波
cloud.sampleWPD          Eq.(66)(67)(75)  源态采样，补足粒子通道
cloud.reweight                     粒子数控制（实现细节，非论文）
cloud.moments            Eq.(31)(72) U_P = Σ m_p ψ
  ↓  ── 总更新 ─────────────────────────────────────────────
applyIncrement           Eq.(51)   U^{n+1} = U^n − Δt/V Σ(F_W+F_P)|Γ|
updateTotalState         Eq.(34)   f = W + P，可实现性包络钳制
updateWaveState          Eq.(34)   W = tot − P
```

---

## 3. 逐条对照

### 3.1 宏观量、波/粒子分解

| 论文 | 代码 | 说明 |
|---|---|---|
| Eq. (24) `U_W=⟨ψW⟩, F_W=⟨ξψW⟩` | `solver.C` `totalsWave` [L2695](file:///home/spl/LHWP/wpdMC/src/solver.C#L2695) | 波通道守恒量诊断 |
| Eq. (31) `U_P=⟨ψP⟩, F_P=⟨ξψP⟩` | `particleCloud.C` `moments` [L2084](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L2084) | 粒子矩由 `mass/ρu/ρE` 求和 |
| Eq. (34) `f = W + P` | `solver.C` `updateWaveState` [L2634](file:///home/spl/LHWP/wpdMC/src/solver.C#L2634) | 代码反着用：`wave = tot − wp` |
| Eq. (39)/(60) `η = T/τ` | `computeHorizon` [L762](file:///home/spl/LHWP/wpdMC/src/solver.C#L762) | `T_i = CFL_l·Δt_i,loc`，逐胞冻结 |
| Eq. (42)/(60) `A0=1−e^{−η}, A1=1−(1+η)e^{−η}` | `flux.H` `horizonWeights`（`waveFlux` 内调用，[L504-L505](file:///home/spl/LHWP/wpdMC/src/flux.H#L504-L505)） | 恒等式 `A0 + e^{−η} = 1` |

### 3.2 波通道（GKS）

| 论文 | 代码 | 说明 |
|---|---|---|
| Eq. (41) `W = A0 G0 − A1 τ D_t G0` | `computeRelaxationTarget` [L1034](file:///home/spl/LHWP/wpdMC/src/solver.C#L1034) | 构造面心 `G0`、`∂G0` |
| Eq. (44) `F_E=⟨ξψM⟩` | `flux.H` `fluxEquil`（[L320](file:///home/spl/LHWP/wpdMC/src/flux.H#L320)） | 平衡部分 |
| Eq. (46)(47) `σ_NS, q_NS` | `flux.H` `fluxVisc` / `computeTangentialGradients` [reconstruction.C#L376](file:///home/spl/LHWP/wpdMC/src/reconstruction.C#L376) | `Pr=2/3` 的 Shakhov 修正 |
| Eq. (54) 面法向守恒导数 | `flux.H` [L270](file:///home/spl/LHWP/wpdMC/src/flux.H#L270) | 解 `M λ_m = ∂_x U0` |
| Eq. (56) `f_W = G0[A0 − A1τa + (A0 t − A1τ)a_t]` | `flux.H` 注释 [L16-L38](file:///home/spl/LHWP/wpdMC/src/flux.H#L16-L38) | 时间平均的出发点 |
| Eq. (57)(58)(59) 时间平均 | `waveFlux` [flux.H#L484-L530](file:///home/spl/LHWP/wpdMC/src/flux.H#L484-L530) | `F = A0 F_eq + A1 F_vis + b_t M_Δt`，`b_t = Δt/2·A0 − A1 τ` |
| Eq. (60) 面 `η_ij` | `waveFlux` 内 `eta = (T_i+T_j)ν_ij/2` | 两面共享一个 `A0_ij` |
| Eq. (63) `μ_W=A1μ, κ_W=A1κ` | 同上 `A1` 只乘一次 | 注释强调不可重复乘 |

### 3.3 粒子通道

| 论文 | 代码 | 说明 |
|---|---|---|
| Eq. (64) van Leer | `reconstruction.C` `update` [L86](file:///home/spl/LHWP/wpdMC/src/reconstruction.C#L86)、`computeFaceIncrements` [L135](file:///home/spl/LHWP/wpdMC/src/reconstruction.C#L135)、`cellGradient` [L324](file:///home/spl/LHWP/wpdMC/src/reconstruction.C#L324) | 波、粒子共用同一限制器（论文 L980） |
| Eq. (65) `F_P,ij=⟨(ξ·n)ψP⟩` | `particleCloud.C` `fly` [L240](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L240) + 面台账 `crossedMass/Energy/Momentum` | 穿面时按精确交点记账 |
| Eq. (66) `α=max(0,1−D_tT)` | `updateSourceFactor` [L952](file:///home/spl/LHWP/wpdMC/src/solver.C#L952) | 注意 `T` 是**局部视界时间**，不是温度 |
| Eq. (67) `P⁺_src=G_T e^{−Φ}α` | `sampleWPD` [L554](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L554) | `e^{−Φ}=e^{−η}=share` |
| Eq. (73) `x^{n+1}=x^n+ξΔt` | `evolve` [L93](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L93) → `fly` | 整步飞行，不截断轨迹 |
| Eq. (74) `r_i=e^{−Δt/τ_i}` | `applySurvival` [L143](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L143) | 未存活质量退回 `wave = tot − wp` |
| Eq. (75) `ΔU⁺_P=P_abs⟨ψP⁺_src⟩` | `sampleWPD`：`dMstep` [L683](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L683) + 矩投影 [L937-L960](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L937-L960) | `dM = α(1−e^{−νΔt})e^{−η}ρV` |
| Eq. (76) 粒子追击穿入时刻 | 未使用 | 代码按单元面精确求交（`fly` 内最小正 t），不做视界根搜索 |

### 3.4 总更新与边界

| 论文 | 代码 | 说明 |
|---|---|---|
| Eq. (50) `T_in=C_LΔt_loc` | `computeDeltaT` [L1121](file:///home/spl/LHWP/wpdMC/src/solver.C#L1121) | 声学 CFL + 局部视界 |
| Eq. (51) 总更新 | `applyIncrement` [L2407](file:///home/spl/LHWP/wpdMC/src/solver.C#L2407) | `U^{n+1}=U^n + dw/V`，`dw` 含波+粒子 |
| Eq. (61) `μ=pτ` | `updateNu` [L644](file:///home/spl/LHWP/wpdMC/src/solver.C#L644) | `ν = ρRT/μ` |
| Eq. (62) `μ(T)` | 同上 | 变硬球幂律 |
| 边界条件（论文 §BC） | `injectInflow` [L1436](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L1436)、`collideWall` [L1367](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L1367) | 入流按 `t^n` 状态注入；壁面为等温扩散反射 |

---

## 4. 论文里没有、属于本实现的数值装置

这些量出现在代码里但**没有方程编号**，读论文时可以当作"离散化实现细节"：

| 装置 | 位置 | 作用 |
|---|---|---|
| `sourceCarry` / `dMtotal` / `dM` | `sampleWPD` [L699-L709](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L699-L709) | 随机取整无偏化，保证 `E[交付]=Eq.(75)` |
| `dMcap` 夹紧 | 同函数 [L763-L769](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L763-L769) | 衰减胞交付量不得超过当前质量 |
| 矩投影 | 同函数 [L937-L960](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L937-L960) | 使批次低阶矩精确等于 Eq.(75) |
| `reweight` | [L1902](file:///home/spl/LHWP/wpdMC/src/particleCloud.C#L1902) | 粒子数维持在 `e^{−η}N_r` 附近 |
| `repopulateVacuumCells` | [L1354](file:///home/spl/LHWP/wpdMC/src/solver.C#L1354) | 真空胞重构，防止断流 |
| `tCap/uCap` 包络 | `initialize` [L44](file:///home/spl/LHWP/wpdMC/src/solver.C#L44) | 冻结可实现性上界 |
| `thetaF` 正性限制 | `computeWaveFlux` [L1753](file:///home/spl/LHWP/wpdMC/src/solver.C#L1753) | 保证面通量不产生负密度 |
| `strictConservation` | `applyIncrement` [L2407](file:///home/spl/LHWP/wpdMC/src/solver.C#L2407) | 单元级修复是否致命 |

---

## 5. 最容易读错的五个点

1. **`T` 有两种含义**：约化分布/温度是 `T`（K），局部视界 `horizon[c]`
   是**时间**（s）。Eq. (66)/(76) 里的 `T` 是后者，代码变量名 `horizon`。
2. **`η = T/τ` 随 Kn 增大而减小**：Kn 大 → 粒子份额 `e^{−η}` 大 → 粒子通道主导；
   Kn 小 → `η→∞`、`A0→1`、`e^{−η}→0`，全部走波通道（Eq. 42 的连续极限）。
3. **`A0 + e^{−η} = 1`** 是波/粒子份额之和，边界注入必须与 `F_W` 用同一个
   `A0`，否则开路边界会漏质量（本轮修复的正是这一点）。
4. **`wave` 不是独立演化的**：代码里 `wave = tot − wp`（Eq. 34），
   所以粒子矩一改，波量自动吸收差额，总更新仍走 Eq. (51)。
5. **SN 的 Eq. (68)–(72) 不在代码里**：本求解器只有 Monte Carlo 路径，
   Eq. (71) 的指数凸组合不出现；MC 对应 Eq. (73)–(75)。

---

## 6. 建议的阅读顺序

1. `main.C` 主循环（10 行）→ 知道一步是什么。
2. `solver.C::evolution`（§2 流水线）→ 知道一步里有哪些阶段。
3. `flux.H` 头注释 + `waveFlux` → 对照 Eqs. (41)–(63)，这是波通道的核心。
4. `particleCloud.C::sampleWPD` → 对照 Eqs. (66)(67)(75)，这是粒子通道的核心。
5. `particleCloud.C::fly` + `applySurvival` → 对照 Eqs. (65)(73)(74)。
6. `solver.C::applyIncrement` → 对照 Eq. (51)，确认总账闭合。
