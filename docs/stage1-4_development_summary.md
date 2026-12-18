# UniLoWP-redesign 阶段 1–4 开发总结

## 1. 文档范围

本文总结 UniLoWP-redesign 在完成 WPD-I 波通道对齐后，围绕“非结构网格重构、WPD-II 界面 horizon 闭合、输运系数统一和接口清理”开展的阶段 1–4 开发工作。

本阶段只进行代码开发与编译验证，**未执行任何算例测试**。后续集成验证清单中不包含 cavity。

现阶段核心决策如下：

1. 非结构网格重构采用 **方案 B**：原始变量 `(ρ, u_x, u_y, u_z, T)` 的 Green-Gauss 梯度 + 面 skew correction + Barth-Jespersen 限制。
2. 采用 Green-Gauss + Barth-Jespersen 场重构，不使用虚拟对侧邻点/几何负权重方案。
3. WPD-I 波通量主公式保持不变：

   \[
   F_W = A_0 F_E(G_0) + A_1 F_{NS} + \frac{1}{2}\Delta t A_0 M_{dt}
   \]

4. both-live 界面 horizon 的生产口径采用 WPD-II 闭合：
   - 距离加权 horizon；
   - face-state relaxation time。
5. `isothermalWall` 保持原有 ghost-cell 壁面构造，补充其与 WPD-I Eq.(57)–(59) 的对应关系说明。
6. 真空保护层保留，并按单侧真空语义重新统一了波通量路径。

---

## 2. 阶段 1：方案 B 非结构网格 primitive 重构

### 2.1 重构变量

重构变量统一为 cell primitive：

\[
\phi \in \{\rho, u_x, u_y, u_z, T\}
\]

最终面状态再转回守恒量 `(ρ, ρu, ρE)` 供有限体积更新和波通量使用。

真空/不可实现单元通过 `pValid` 标记：

- `pValid=false` 的单元不参与 Green-Gauss 面值插值；
- 不进入局部极值统计；
- 不进入限制因子计算；
- `faceState()` 对无效单元回退一阶 cell 状态；
- 真空侧的 `T=0` 占位值不会进入任何斜率或界面目标态。

### 2.2 Green-Gauss 梯度

在 `src/numerics/reconstruction.C` 的 `Reconstruction::computeCellGradients()` 中实现：

1. 对每个 primitive 分量计算 Green-Gauss 体积分梯度：

   \[
   G_i = \frac{1}{V_i}\sum_f \phi_f A_f \mathbf{n}_{i,f}
   \]

2. 面值沿两侧 cell-centre 连线插值：

   \[
   \phi_f = (1-t_f)\phi_L + t_f \phi_R + \frac12 (G_L^{prev}+G_R^{prev})\cdot\delta_{skew}
   \]

   其中

   \[
   t_f = \frac{(\mathbf{x}_f-\mathbf{x}_L)\cdot\mathbf{n}}
                  {(\mathbf{x}_R-\mathbf{x}_L)\cdot\mathbf{n}}
   \]

   并限制在 `[0,1]`；`δ_skew` 为面心与 cell-centre 连线投影点之间的偏移。

3. 固定迭代 3 次，用于在斜交/非结构网格上修正 skewness。
4. 边界面采用 owner cell 值作为面值，避免引入未定义的 ghost 外部变量。
5. 真空侧无效时，有效侧采用零梯度面值；两侧均无效时跳过该面的梯度贡献。
6. 处理器面使用 ghost cell 的 primitive 值进行 owner 侧 Green-Gauss 梯度计算；ghost 单元自身不在此 rank 上积累梯度。
7. 只对 `mesh.owned(c)` 且 `pValid[c]` 的单元保存梯度。

### 2.3 Barth-Jespersen 限制

对每个 primitive 分量 `k`：

1. 取 cell 本身及所有 `pValid` 面邻居的局部极值：

   \[
   \phi_i^{min} = \min_{j\in \mathcal{N}(i)\cup\{i\}} \phi_j,
   \qquad
   \phi_i^{max} = \max_{j\in \mathcal{N}(i)\cup\{i\}} \phi_j
   \]

   真空邻居不参与 min/max。

2. 对各面外推增量

   \[
   \Delta_f = G_i \cdot (\mathbf{x}_f-\mathbf{x}_i)
   \]

   计算限制因子：

   - 若 `Δ_f > 0`：`r_f = (φ_i^max - φ_i)/Δ_f`；
   - 若 `Δ_f < 0`：`r_f = (φ_i^min - φ_i)/Δ_f`；
   - `θ_i = min(1, min_f r_f)`，并 clamp 到 `[0,1]`；
   - `limiter == none` 时令 `θ_i = 1`。

3. 限制后的梯度：

   \[
   G_i^{\lim} = \theta_i G_i
   \]

### 2.4 面增量与面状态

`Reconstruction::computeFaceIncrements()` 使用受限 primitive 梯度计算面增量：

- 内部 live-live 面：
  - `incOwner = G_o^lim · (x_f - x_o)`；
  - 邻侧 `incNbr = G_nb^lim · (x_f - x_nb)`；
  - 仍按 cell-pair `bJump` 做安全 clamp，保证面值不越过两侧单元范围；
- live-vacuum 内部/processor 面：
  - 两侧增量置零，活侧保持 cell 状态，死侧为零；
- 边界面：
  - 由 owner 受限梯度外推至面心，并 clamp 到局部 valid 邻居 primitive 极值；
- processor 面：
  - owner 侧由本地受限梯度计算，远端侧通过 processor face pack 交换。

`Reconstruction::faceState()`：

- 读取 cell primitive 与 primitive 增量；
- 在面坐标系 `e[]` 中旋转速度增量；
- 转回守恒量 `(ρ, ρu, ρE)`；
- 若 `ρ<=0`、`T<=0`、非有限或守恒不可实现，回退一阶 cell 状态。

### 2.5 切向梯度与 horizon 温度梯度

- `sideTangentialGrad()`：
  - 直接取受限 primitive Green-Gauss 梯度在面切向方向 `e[1]`、`e[2]` 上的投影；
  - 两侧平均后写入 `FaceTanGrad`；
  - 不再使用旧 `DirStencil` 方向配对。
- `cellGradient()`：
  - 直接返回受限 primitive 梯度 `gRho/gT/gU0/gU1/gU2`；
  - 供粒子源松弛目标 `q_NS` 使用。
- `directionalSlope()`：
  - 对任意标量场（horizon 温度场）使用局部 Green-Gauss 标量梯度投影；
  - 不再使用旧方向配对。

### 2.6 阶段 1 删除的旧路径

已删除：

- `DirStencil` 结构体；
- `Reconstruction::dirStencil()`；
- `Reconstruction::slopeFromStencil()`；
- `limitedSlope()`。

当前源码采用 Green-Gauss + Barth-Jespersen 重构，不再存在旧的方向对齐阈值 `|proj| >= 0.2` 逻辑。

### 2.7 阶段 1 已知限制

以下问题需在后续验证阶段确认：

1. Green-Gauss 在边界面使用零梯度面值，边界附近线性场精确性低于内部；后续可考虑边界梯度外推修正。
2. 局部极值只使用 cell 和面邻居，未加入顶点/二环邻居；四面体或强斜网格上极值范围可能偏紧。
3. 内部 live-live 面仍保留 cell-pair `bJump` clamp，这是稳定性安全措施，但可能降低个别斜交网格上的线性精确性。
4. `limiter=none` 会旁路 Barth-Jespersen，此时应视为高风险调试模式。

---

## 3. 阶段 2：horizon、边界与壁面闭合

### 3.1 单元 horizon 保持 WPD-I Eq.(50)

`Kinetics` 中单元 horizon 仍为：

\[
T_i = CFL_l \frac{V_i}{\sum_f A_f(|\mathbf{u}\cdot\mathbf{n}|+a)}
\]

默认 `CFL_l = 1.0`。单元级：

\[
\eta_i = T_i\nu_i,\qquad A_0=1-e^{-\eta},\qquad
A_1=1-(1+\eta)e^{-\eta}
\]

保持不变。未分辨/真空 cell 的 `aRef` 保护、homogeneous 方向跳过 rate 求和的降维策略保持不变。

### 3.2 both-live 界面采用 WPD-II 闭合

`KineticHorizon::internalFace()` 的新接口为：

```cpp
static FaceWeights internalFace(Real TL, Real TR, Real dL, Real dR, Real nuFace)
```

具体定义：

1. 距离加权 horizon：

   \[
   T_{ij} = \frac{d_R T_L + d_L T_R}{d_L+d_R}
   \]

   其中 `d_L`、`d_R` 为两侧 cell centre 到面的法向距离。

2. face-state relaxation time：

   \[
   \nu_{face} = \frac{p_{face}}{\mu(T_{face})}
   \]

   \[
   \tau_{ij} = \frac{1}{\nu_{face}}
   \]

   其中 `face state` 由 `interfaceState(0, nd, gas, totL, totR, nullptr)` 得到，`μ(T)=μ_ref(T/T_ref)^ω`。

3. 界面 η：

   \[
   \eta_{ij} = T_{ij}\nu_{face}
   \]

4. `A0/A1` 由 `horizonWeights(eta_ij)` 计算。

5. `waveOperator.C` 对内部面和 processor 面均使用上述 `internalFace()`；processor 面按 canonical 左右态和 `flip` 关系正确交换 `T_L/T_R` 及 `d_L/d_R`，并对 `interfaceState` 使用 canonical 左右态计算 `nu_face`。

### 3.3 单侧真空与壁面

- 单侧真空：`singleSidedFace(etaCellLive, nuLive)`，真空侧不参与平均；
- 壁面：`wallFace(etaCellOwner, nuOwner)`，保持 owner cell 的 η/ν；
- 所有路径继续使用统一的 `A0/A1` 单次计数逻辑。

### 3.4 统一波通量公式

`flux.H::waveFlux()` 的最终统一公式为：

\[
F_W[n] = A_0 F_E[n] +
\begin{cases}
A_1 F_{NS}[n] + \frac12 \Delta t A_0 M_{dt}[n], & !mirrorFace \\
0, & mirrorFace
\end{cases}
\]

其中：

- `F_E` 是界面兼容目标态 `G0` 的 Euler 通量；
- `F_NS` 是完整 NS + Shakhov 修正的黏性/热流通量；
- `M_dt` 是 Eq.(55) 对应的界面时间导数矩；
- both-live/单侧真空/legacy 边界共用此公式；
- 之前重复的 `−A1 τ M_dt` 不再出现。

### 3.5 `isothermalWall` 对应关系检查

按要求保持现有 `isothermalWall` ghost-cell 构造不变，并在 `waveOperator.C` 中注释记录其与 WPD-I Eq.(57)–(59) 的对应关系：

- `b0 = A0 F_E(G_wall)`；
- `A1` 乘完整 NS + Shakhov 通量；
- 时间项只保留 `0.5 Δt A0 M_dt`；
- `G_wall` 由 diffuse-wall 反射得到的半空间平衡态替代内部兼容目标态 `G0`；
- 壁面分支不再额外叠加 `−A1 τ M_dt`；
- `wallFace` 的 `M_dt` 仍走原有壁面法向压力时间导数分支。

### 3.6 真空波通道语义

单侧真空最终语义保持为：

- `G0`：由活性侧重构态的半空间保守兼容条件给出；
- `A0/A1`：使用活性侧 cell 的 `η`、`ν`；
- `fgrad = 0`；
- 由 Eq.(55) 得 `λ_t = 0`，因此 `M_dt = 0`；
- 波通量退化为：

  \[
  F_W = A_0^{live} F_E(G_0^{half})
  \]

真空边界 patch 继续跳过零 ghost 梯度，避免产生虚假 A1 黏性通量。

### 3.7 真空保护层

以下保护仍然保留：

- reconstruction 的 `pValid` 过滤；
- live-vacuum 面增量置零；
- `faceState()` 不可实现回退一阶；
- `interfaceState()` 双侧真空零态、单侧真空半空间兼容态、denormal 下限、极端情况 50/50 守恒混合回退；
- `waveOperator` 中 `isResolvable` 活侧判定；
- 真空边界负质量通量归零；
- 更新阶段 B3 质量限制、B4 正性回退、`applyIncrement` 真空投影、envelope clamp。

---

## 4. 阶段 3：输运系数、Shakhov 与矩匹配说明

### 4.1 热导率统一

在 `src/config/gasModel.H` 增加：

```cpp
Real thermalConductivity(const Real mu) const
{
    return cp()*mu/((Pr > 1.0e-30) ? Pr : Real(1.0e-30));
}
```

- `κ = cp μ / Pr`；
- nDOF=3 时 `cp = 5R/2`，与论文 Eq.(61) 的 `κ = 5 R p τ / (2 Pr)` 完全一致；
- nDOF>3 作为单温度推广，不再声称与论文单原子公式相同。

`flux.H::nsStress()` 保持基础 BGK 热流 `qn = -cp μ ∇T`，由 Shakhov 修正项给出总热流：

\[
q_{total} = q_n + \left(\frac{1}{Pr}-1\right)q_n = -\frac{cp\mu}{Pr}\nabla T
\]

`kinetics.C` 中粒子松弛目标热流计算已改用 `gas.thermalConductivity(mu)`，保证波通量与松弛目标使用同一个 κ。

### 4.2 Eq.(54)–(55) 矩匹配说明

代码没有显式组装：

\[
M_{ij}\lambda_m = \partial U_0,\qquad
M_{ij}\lambda_t = -\langle \psi \sum_m \xi_m a_m G_0\rangle
\]

但在 Maxwellian target 和 nDOF=3 条件下：

- `nsStress()` 给出的 NS 通量等价于完整一阶矩
  `−τ⟨ξ_n ψ(ξ·∇+∂t)G0⟩`；
- `integralDtMoment()` 给出的 `Mdt` 等价于 Eq.(55) 的时间矩；
- 该等价关系已通过独立矩积分检查到 round-off 级。

在 `flux.H` 中已补充注释说明：

- nDOF=3：代数等价有效；
- nDOF>3：超出论文五矩 Maxwellian 的 `M_ij` 框架，属于单温度推广；
- 若未来需要严格形式，可按 Eq.(54)–(55) 显式求解 `M_ij`，但当前生产路径保持闭式实现。

### 4.3 统一波通量中的 Shakhov 分组

- `F_NS` 中包含完整 NS 应力、Fourier 热流以及 Shakhov 修正；
- `A1` 只乘一次；
- 时间项只保留 `0.5 Δt A0 M_dt`；
- 不再额外乘以 `−A1 τ` 时间项，避免与完整 NS 通量中的时间部分重复计数。

---

## 5. 阶段 4：清理与接口收口

### 5.1 processor face pack 精简

- `FacePack` 删除已废弃的 `a0Cell` 字段；
- `recEl` 从 29 减为 28；
- `exchangeFacePacks()` 打包/解包不再传输 `a0Cell`；
- `reconstruction.update()` 删除 `a0Cell` 参数；
- `kinetics.C` 中调用同步更新。

### 5.2 旧重构代码清理

删除：

- `DirStencil` 及旧方向 stencil 选择逻辑；
- `limitedSlope()` 及相关 limiter 分支；
- 旧重构残留注释和引用。

### 5.3 保留但明确用途的代码

- `flux.H` 中 `hllcB0Flux`、`ausmPlusB0Flux`、`interfaceEulerFlux` 目前保留为明确标注的 reference implementation，不接入生产路径；
- `halfSpaceFlux` 保留，因为壁面粒子修正路径仍在使用；
- `characteristicWallCorrection` 保留为 standalone 参考函数，生产壁面路径不调用；
- `horizon.H` 中 `a0CellField()` 保留为诊断访问器，不再参与 processor communication。

### 5.4 注释收口

- `waveOperator.C` 中更新为：
  - 切向梯度来自 Scheme-B 受限 Green-Gauss 斜率；
  - both-live 界面 horizon 使用 WPD-II 距离加权 + face-state τ；
  - 壁面路径与 WPD-I Eq.(57)–(59) 的对应关系。
- `flux.H` 中更新为：
  - 热流 κ 的来源与 nDOF 适用范围；
  - `M_ij λ` 不显式求解的原因和代数等价范围；
  - `waveFlux` 的最终统一公式和去除重复 `−A1τMdt` 的原因。
- `gasModel.H` 中说明 `thermalConductivity()` 与 Eq.(61) 的关系。

---

## 6. 代码修改文件清单

| 文件 | 修改内容 |
|---|---|
| `src/numerics/reconstruction.H` | 增加受限 primitive Green-Gauss 梯度成员；移除 `DirStencil`；更新 `update()` 接口 |
| `src/numerics/reconstruction.C` | 实现 Green-Gauss + 3 次 skew correction + Barth-Jespersen；统一 primitive 面增量；切向梯度/`cellGradient`/`directionalSlope` 改为受限梯度；删除旧方向斜率；processor pack 精简 |
| `src/numerics/horizon.H` | both-live `internalFace()` 改为距离加权 `T_ij` + face-state `ν_face`；保留单侧真空/壁面工厂 |
| `src/numerics/horizon.C` | 实现 WPD-II distance-weighted horizon 与 face-state τ |
| `src/operators/wave/waveOperator.C` | 内部面/processor 面使用新 `internalFace()`；计算 face-state `ν_face`；注释壁面与 WPD-I 对应关系 |
| `src/numerics/flux.H` | 更新热流/矩匹配/波通量注释；统一 `waveFlux` 公式并移除重复时间矩项 |
| `src/config/gasModel.H` | 增加统一 `thermalConductivity()` |
| `src/step/kinetics.C` | 使用 `thermalConductivity()`；更新 `recon.update()` 参数；更新 Scheme-B 重构注释 |

---

## 7. 当前构建状态

- `make -j8` 编译通过；
- 无编译错误或未使用变量警告；
- 生产二进制 `unilowp` 已更新；
- 未运行任何算例测试。

---

## 8. 待验证与后续工作

以下测试在开发阶段结束后统一执行，且**不包含 cavity**：

1. Sod：Kn=1e-5、1e-3、1e-1，每算例 32 核；检查温度过冲、接触间断、守恒审计。
2. 四面体/六面体/楔形网格：
   - 均匀流零斜率；
   - 线性场梯度精确性；
   - 强斜/高长宽比网格稳定性；
   - 简单正性/真空测试。
3. 真空专用算例：vacuum patch 自由膨胀、高 Kn 单侧真空；检查 `pValid`、B3/B4、`interface fallback`、envelope clamp。
4. cylinder：M5 Kn=0.1、Kn=1，壁面热流/剪切应力、激波位置、上游预热。
5. axisymmetric_nozzle：Bykov 喷管，扩张段入口小激波、barrel 结构、壁面量。
6. nozzle_li2024_internal：150×50 单原子 N2/Ar，reservoir + isothermalWall + pressure outlet，对比 REF。
7. 统计收敛：高粒子数、长时间平均窗口下的 nozzle/cylinder 收敛性。

此外，以下代码层后续项仍可继续处理：

- `flux.H` 中 reference-only 的 HLLC/AUSM+ 代码是否彻底删除，或移入独立参考目录；
- `characteristicWallCorrection()` 是否删除或明确限定为仅供调试；
- Green-Gauss 边界面外推、顶点邻居极值范围和内部 `bJump` clamp 对高阶精度的影响需通过后续测试确认；
- 若后续要求严格形式化 Eq.(54)–(55)，可增加显式 `M_ij` 求解路径并与当前闭式实现做对照。
