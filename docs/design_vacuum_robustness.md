# 真空鲁棒性重构设计：波含量投影闭包（Wave-Projection Closure）

状态：设计提案（未实施）
日期：2026-12-03
依据：CPC 论文理论框架（`UniLoWP-CPC/cpc-cpip-template.tex`，式编号按该文）、
`UniLoWP-development/src` 现行实现、thruster 算例两次崩溃日志
（`Simulations/thruster_annular_8bar_p1e-3/log.annular_crash*`）。

---

## 1. 问题统一：三种真空场景是同一个数学极限

| 场景 | 物理图像 | 局域状态 |
|---|---|---|
| 初始真空（如 Sod 真空侧、喷管起动） | 全域 (near-)zero density，稀疏波前沿以 u_vac = 2c₀/(γ−1) 推进 | η→0 全域，纯自由分子 |
| cylinder 背部抽真空（w4_postfix） | 高超声速 base flow，背风回流区密度塌缩、肩部束流切入 | base 区 η→0，与来流 η≫1 共存 |
| 喷管羽流（thruster annular） | 环形射流会聚、尾迹激波聚焦、远场羽流膨胀 | 尾迹 η→0 与射流核 η≫1 **剧烈交变** |

三者的共同极限：局域 Knudsen 数（以网格尺度计）

$$
\mathrm{Kn}_{cell}=\frac{\lambda_c}{\Delta x_c}\sim\frac{\tau_c}{\mathcal T_c}=\frac{1}{\eta_c}\;\to\;\infty ,
\qquad
\eta_c=\frac{\mathcal T_c}{\tau_c},\quad \tau_c=\frac{\mu}{p}.
$$

WPD 框架对此的**理论答案已经存在且自洽**：η→0 时权重
$A_0=1-e^{-\eta}\to 0$、$A_1\to 0$、$\beta=e^{-\eta}\to1$——波通道自动失权，
全部内容交给粒子通道（论文 §2 末："as η→0 they vanish and the particles carry
the whole solution"）。崩溃不是理论失效，而是**实现没有贯彻这个极限行为**。

## 2. 病理定位：四个实现缺陷

### D2（要害）面 η 闭包偏离论文

论文规定（tex L288）：

$$
\mathcal T_{ij}=\tfrac12(\mathcal T_i+\mathcal T_j),\quad
\tau_{ij}=\tfrac12(\tau_i+\tau_j),\quad
\eta_{ij}=\mathcal T_{ij}/\tau_{ij}.
$$

代码（`kineticHorizon.C::internalFace`）：

```cpp
w.etaFace = 0.5*etaCellL + 0.5*etaCellR;   // 单元 eta 的平均 = T_i·nu_i 的平均
```

即代码取的是**乘积的平均** $\tfrac12(\mathcal T_i\nu_i+\mathcal T_j\nu_j)$，
论文取的是**平均的乘积** $\mathcal T_{ij}\nu_{ij}$。在稠密(η_L≈10)–真空(η_R≈0)
界面上：

- 代码闭包：η_ij ≈ η_L/2 = 5 → **A0_ij ≈ 1**，波通道全权激活；
- 论文闭包：τ_R→∞ ⇒ τ_ij→∞ ⇒ η_ij→0 → A0_ij→0，波通道静默。

崩溃机理链（两次运行同一物理时刻 t≈1.34 ms，与 dt 无关）：

1. 稠密侧 A0_ij≈1 激活界面通量，界面态 U_Γ 由**两侧重构**构造——真空侧
   Monte-Carlo 噪声（少包裹、速度无界）经 `interfaceState` 进入 U_Γ；
2. 噪声速度把 eint 打成负值 → `st.T = max(...,0)` 钳零 → U_Γ 成为**冷束流**
   （p=0 ⇒ 压力恢复力消失；μ=p/ν→0 ⇒ NS 耗散消失）；
3. 冷束流 Euler 通量 (ρu, ρu², ρu³/2) **不含内能**——受主单元 eInt 被单调
   侵蚀，B4 兜底投影到粒子矩（真空单元 P≈0 → 清零）→ 永远冷；
4. 增量形状恒为 (1,u,u²/2)，|Δρu| 每步 ×1.35 指数升级
   （日志实测 7.9e2 → 5.2e7 → … → 2.9e47），最终 B3/B4 全线失效。

这不是中心通量"选错了"：中心型是相容性条件 Eq.(57) 的必然（见 §3.1）。
失败在于**把噪声喂给了它**且**权重没有在真空极限消失**。

### D1 vacRho 密度阈值 ≠ 可分辨性

可分辨性是碰撞率概念（η 判据），不是密度概念。论文框架不需要任何密度阈值；
代码的 `vacRho = 1e-10·ρIn` + B3 离散投影制造出：

- 阈值带内（vacRho < ρ ≪ 物理量级）的单元被视为"全可分辨"，而其矩是噪声；
- B3 把单元状态离散地替换为粒子矩 P（冷态），构成第 3 步冷束流的供给源。

### D3 波含量 = U − P 的补集在真空单元退化为"波拥有全部噪声"

真空单元几乎没有包裹（P≈0），补集关系 U_W = U − P 使波通道"拥有"全部
真空噪声内容。论文 Step 3 的锚定（每单元 e^{-η_i}·N_ref 个包裹、
相对误差均匀 1/√N_ref）在代码里未完全落实：采样目标
`dMstep = (1−e^{−νΔt})·e^{−η}·ρV` 只补足被吸收份额，`empty` 单元改为采整个
wave 含量，且 massCap 以 ρV 封顶留下 "left in the wave" 残差——残差正是
D2 所需的噪声供给。

### D4 包络钳制是症状层补丁

`envelopeLimit`（2026-12-03 加入）钳制了波通量输入的动量，挡住了即期崩溃，
但没有关闭失稳机制本身：钳后的冷束流仍以 u=uEnv 持续输运无内能内容，
比量（u、T 对 ρ 的除法）仍可爆炸。它是安全网，不是修复。

---

## 3. 理论推导

### 3.1 出发点：轨迹分解在界面上的逐侧形式

论文核心恒等式（Eq. integral）对**任意历史长度 T** 精确成立：

$$
f(\mathbf x,\mathbf v,t)=\underbrace{\int_0^{\mathcal T}K(\sigma)\,\mathrm d\sigma}_{f_W:\ \text{水平线内累积弛豫}}
\;+\;\underbrace{e^{-\Phi(\mathcal T)}f(\mathbf x-\mathbf v\mathcal T,\mathbf v,t-\mathcal T)}_{f_P:\ \text{水平线外自由输运}} .
$$

考察界面 ij 上 v·n_ij>0（来自 L 侧）的分子。其反向轨迹**完全在 L 内**，
反向积累的碰撞率由 **L 自己的 τ_L** 决定，与 R 无关：

$$
w_L \equiv 1-e^{-\mathcal T_{ij}/\tau_L}
\quad(\text{L 侧分子的波份额}),\qquad
1-w_L=e^{-\mathcal T_{ij}/\tau_L}
\quad(\text{L 侧分子的粒子份额}).
$$

对 v·n_ij<0（来自 R）的分子对称地有 w_R = 1−e^{−T_ij/τ_R}。因此界面通量的
**诚实形式**（逐分子一次计数、双方同值、天然守恒）：

$$
\boxed{\;\mathbf F_{ij}
=\sum_{k\in\{L,R\}}\Big[w_k\,\mathbf F^{\mathrm{eq}}_{\mathrm{half},k}
+(1-w_k)\,\mathbf F^{\mathrm{full}}_{\mathrm{half},k}\Big]\;}
\tag{$\star$}
$$

其中 F^eq_half,k 是 k 侧平衡态的半空间 Euler 通量（波通道承担），
F^full_half,k 是 k 侧完整分布的半空间通量（= 包裹穿越通量 F_P，粒子通道承担）。

**两个极限检验**：
- 均匀连续流（τ_L≈τ_R=τ）：w_L=w_R=w，(⋆) 退化为 w·F^eq+(1−w)·F^full——
  与论文单态形式一致；
- 稠密 L → 真空 R（τ_L≪T_ij≪τ_R）：w_L≈1，w_R≈0，

$$
\mathbf F_{ij}\approx \underbrace{\mathbf F^{\mathrm{eq}}_{\mathrm{half},L}}_{\text{L 的自由发射，全强度}}
+\underbrace{\mathbf F^{\mathrm{full}}_{\mathrm{half},R}}_{\text{R 侧束流，由包裹承担}} .
$$

发射**不会被冻结**（对比论文 τ 算术平均闭包在此给 A0_ij→0、发射消失——
这就是为什么实现被改成了"单元 eta 平均"，用错误的方式解决了一个真问题），
真空侧噪声也**不进入**（w_R≈0 把它隔离在粒子通道）。

**单态形式与混合形式的关系**：现行 `waveFlux` 用相容性条件把两侧折叠成单一
界面态 U_Γ 再取 Euler 通量——这是 (⋆) 在 τ_L≈τ_R 时的 Galerkin 近似。
在 regime 界面上该近似系统性失效（D2 的失稳），必须放开为逐侧权重。

### 3.2 投影态定理：单态机制内精确实现混合形式

**引理 1（Euler 通量对 ρ 线性）**：固定 (U,T)，Euler 通量
F(ρ,U,T) = ρ·(1, U, U⊗U+RT·I, H) 是 ρ 的线性函数；半空间矩
(A,B,C,D) 在固定 (U_n,s) 下同样线性。

**引理 2（波含量的精确形状）**：均匀态 f=G 时，
f_W = ∫₀^T (G/τ)e^{−σ/τ}dσ = (1−e^{−T/τ})·G = **A0·G**——波分量是
平衡态的 A0 标度（只标度密度，不标度 U、T）。

**定理（投影态形式）**：把界面态构造的输入改为**波投影态**

$$
\widetilde W_k = A_{0,k}\,W^{\mathrm{recon}}_k\quad(\rho,\rho\mathbf U,\rho E\ \text{同乘}\ A_{0,k},\ U,T\ \text{不变}),
$$

并以权重 1 取投影界面态的 Euler 通量，则：

(i) **均匀面**（A0_L=A0_R=A0）：由引理 1，U_Γ(投影) = A0·U_Γ(全态)，
故 F = A0·F(U_Γ^full) ≡ 论文的 b0·F_eq 项**逐点相等**；

(ii) **异质面**：U_Γ(投影) 的半矩 = A0_L·(L 半矩) + A0_R·(R 半矩)，
其 Euler 通量 = 混合形式 (⋆) 的波份额（单态塌缩误差与现行相容性构造同阶，
s_Γ≠s_k 的 Galerkin 残差）；

(iii) **真空极限**：A0→0 ⇒ 输入→0 ⇒ F_W → 0，且因为 Euler 通量线性于 ρ，
消失是**一阶**的（输入噪声的绝对幅度 ~ m_p·√N_ref 有界，不放大）。

因此：**从 Euler 组中删除 A0_ij 乘子、代之以投影输入**，在均匀面与论文逐点
等价、在异质面实现轨迹诚实形式、在真空极限自动静默——三种失败模式
（冻结发射 / 噪声失稳 / 双重加权）同时消除。

### 3.3 其余权重组的闭包

**NS 组（b_a）**：波分量的 Chapman–Enskog 修正幅度为 A1（论文 Eq. coeffs）。
保持现行结构 `A1Face·fluxVisc`，但：
- `etaFace` 按论文闭包改为 $\eta_{ij}=\mathcal T_{ij}\nu_{ij}$（ν_ij 调和平均
  ⟺ τ_ij 算术平均——代码的 nuFace 已与论文一致，只有 etaFace 需改）；
- ν→0 的面上 A1Face→0，NS 组消失（自由发射是无粘的——物理正确）；
- μ = p_Γ/νFace 中 p_Γ 取**全态**界面压（输运系数是气体属性，不随波份额
  缩放），梯度用全态差——噪声由 A1Face 与 μ=p/ν 双重独立压制。

**时间矩组（b_t）**：bt = ½Δt − A1Face·τFace（½Δt 部分的权重随投影转移，
−A1τ 部分保持）；Mdt 在投影态上求值，真空极限随输入同消失。

**壁面**：壁面发射由壁温 Maxwellian 给出，入射态投影会连带缩放反射态；
壁面处 A0≈1（碰撞主导），Tier 1 保持壁面路径不变，Tier 2 再统一。

### 3.4 包裹锚定与采样残差消除

论文 Step 3/4 的锚定机制：粒子份额目标

$$
P_i^{\mathrm{target}} = e^{-\eta_i}\,\rho_i V_i,\qquad
N_i = e^{-\eta_i}N_{\mathrm{ref}}\ \text{个包裹},\quad m_p=\rho_iV_i/N_{\mathrm{ref}} .
$$

每单元（含真空单元）维持 e^{-η}·N_ref 个包裹，**相对统计误差全域均匀
1/√N_ref**。实施：

- 采样目标从"(1−e^{−νΔt})·e^{−η}·ρV（仅补足吸收）"改为
  **top-up：dM = max(0, e^{−η}·ρV − P·V)**，源为波含量 (U−P)；
- `empty` 单元不再"采整个 wave"而是同一 top-up 公式（e^{−η}→1 时自然
  采满）；
- 上限改为波含量 (ρ−P·ρ)·V——锚定目标 ≤ 全含量，**massCap 永不触发**，
  "left in the wave" 残差结构性消失；
- parcelCountTarget 已经是 β·N_ref（`computeParcelResolution`），质量维度
  对齐即可。

### 3.5 真空单元的状态归宿

锚定后真空单元（η→0，β→1）的总态由包裹承载：U = P ± O(m_p·√N_ref)。
包裹矩携带的 eInt = Σm_p·e_int,p **恒正**（包裹自带内能），因此：

- `temperatureResolvable(U_total)` 在真空单元恒真——**B4 结构性不再触发**；
- B3 的"投到 P"从损伤控制变为**正确的份额归属**（保留，触发即记账）；
- 包络钳制降级为 warn-only 诊断（理论上不再有非物理波态输入）；
- CFL 速率中真空单元的 U 来自包裹（物理束流速度，有界），aRef 兜底保留。

---

## 4. 实施方案

### Tier 1（最小改动，不动格式结构）

| # | 改动 | 文件 | 内容 |
|---|---|---|---|
| 1 | 投影 feed | `waveChannel.C` | 内部/processor 面：totL/totR 乘以各自单元 A0（ρ,ρU,ρE 同乘）；梯度 fgrad 保持全态 |
| 2 | Euler 权重 | `flux.H::waveFlux` | Euler 组乘子从 A0Face 改为 1；bt = ½Δt − A1Face·τFace；Mdt 在投影态求值 |
| 3 | eta 闭包 | `kineticHorizon.C` | `etaFace = 0.5(T_L+T_R)·nuFace`（ν 调和平均已有），A0Face/A1Face 从新 eta 求 |
| 4 | NS 组 | `flux.H` | μ 与梯度用全态界面量（投影只作用于 Euler 组输入） |
| 5 | 锚定采样 | `particleSource.C` | top-up 目标 e^{−η}·ρV−P·V；empty 单元同式；上限=波含量 |
| 6 | 降级 | `solver.C`/`stepDerived` | envelopeLimit → warn-only；B3/B4 保留但预期零触发 |

预估改动量：~150 行，不新增数据结构，processor 面的 FacePack 需附带邻居
A0（或直接传邻居投影态）。

### Tier 2（可选精化，若 Tier 1 基准仍有系统差）

双侧半矩形式：彻底放弃单态塌缩，`waveFlux` 直接实现 (⋆) 的波份额
Σ_k w_k·F^eq_half,k（含逐侧 b_a/b_t 时间矩）。适用场景：强温度跳跃界面
（s_L≠s_R 大），如壁面近旁 Kn~1 层。单态形式成为其 τ_L≈τ_R 特例。

### Tier 3（诊断与保障）

- 报告列增加 A0 直方图 / η 分布 / 波粒转换带单元数——regime 交变监控；
- 波增量审计：单步 |Δρu| 超过 ρ·uEnv 的面立即告警（崩溃前兆）；
- 并行 restart（当前 PETSc 二进制 restart 仅串行，已识别缺口）。

## 5. 三场景验收方案

| 场景 | 验收判据 |
|---|---|
| 初始真空 / Sod 真空侧 | 稀疏波前沿速度 = 2c₀/(γ−1) 精确解；真空区包裹数 ≈ N_ref/cell；B3 触发数 → 0 |
| cylinder base（w4_postfix） | 与现存 w4_RESULTS.md 对比 base 压力/温度剖面；base 区 A0≈0、包裹承载；与 SPARTA DSMC 对标 |
| thruster annular | 平稳越过 t≈1.34 ms 尾迹会聚；全程 maxDrhoU 保持 O(物理) 量级；massCap=0；与 Eilmer 环形算例轴对称剖面对标 |

## 6. 风险与回退

1. **过渡带输运精度**：投影形式在 A0~0.5 带的 Euler 通量 = A0·F（轨迹
   诚实值），论文单态形式 = A0_ij·F(full U_Γ)——两者在均匀面恒等，差异
   仅在异质面；若基准显示过渡带剖面对标偏差，走 Tier 2。
2. **锚定采样的成本**：真空单元包裹数 ≈ N_ref/cell——与现行
   parcelCountTarget 一致，无额外内存；top-up 采样频率与现行相同。
3. **回退**：Tier 1 各项独立成 commit；投影开关（`waveProjection 0/1`）
   可一键回到现行行为，崩溃算例可 A/B 复现。
