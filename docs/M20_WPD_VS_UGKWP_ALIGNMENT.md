# WPD+MC 与 UGKWP 三维度技术对齐分析

日期：2026-11-01
对象：`examples/cylinder_M20_Kn1_refined`

| 标记 | 代码库 | 路径 |
|---|---|---|
| A（WPD+MC） | 当前工作区 | `/home/caozq/ugkwp-PETSc` |
| B（UGKWP） | 参考版本 | `/home/caozq/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed(1)/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed` |

> 重要前提：A、B 不是同一套公式的两份实现，而是**两代波粒分解**：
> A 用 A0/A1 解析地平线权重（论文 Eq.41–60），B 用
> `theta_h = 1 - rho^p/rho` 波账本 + `nu*dt` 权重（Paper II 的 UGKWP 实现）。
> “与 UGKWP 完全一致”= 把 A 的三套子系统替换为 B 的公式，
> 属于**公式级回退**，会丢掉 A 的二阶采样、加权 LSQ、保守保正限制器。
> 本文给出两条路线：路线 I（严格 UGKWP 对齐）与路线 II（保留 WPD、只修不变量）。
> 本文只分析与给出方案，未改动求解器源码。

---

## 1. 波粒权重计算逻辑

### 1.1 差异对照

| 项 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 权重函数 | `A0=1-e^{-eta}`，`A1=1-(1+eta)e^{-eta}`（`src/kineticModel.H:56`） | `freeFraction(nu,dt)=(1-e^{-x})/x`、`emitWeight=e^{-x}`、`integralWeights`（`gksFlux.H:173-215`） |
| 特征时间 | `eta = T_i * nu_i`，`T_i = C_ell V_i / Σ_f(|u·n|+a)A_f`（`src/solverState.C:674-789`，`C_ell=1.0`） | `x = nu*dt`（时间步），无 C_ell |
| 波账本 | `wave = tot - wp`（残差，`src/solverIO.C:36-53`） | `theta_h = clamp(1-rho^p/rho,0,1)`，`wave = theta_h * tot`（`macroSolver.C:974-1135`） |
| 粒子源质量 | `dM = alpha*(1-e^{-dt nu})*e^{-eta}*rho*V`（`particleCloud.C:593`） | `rho^h = theta_h rho`；`rhoHp = e^{-nu dt} rho^h`；`m_p = rhoHp V/N_s`（`particle/particleCloud.C:430-600`） |
| 粒子数 | `E[N] = dM/m_r`，随机取整；二阶采样提升到 ≥2 | 对称对 `N_s = 2*floor(y/2+R)`，`y=rhoHp V/m_r` |
| 归一化 | 无“粒子质量超过 rho V”的封顶；`A0+e^{-eta}=1` 由公式保证 | 有封顶：`sum(m)>rho V` 时按 `rhoV/sum(m)` 缩放该单元所有粒子质量，`tot` 不动（`macroSolver.C:1000-1060`） |
| 边界入流 | `injectInflow(dt,step,tot,eta)`，`etaR=etaL`（`solverFlux.C:301`） | `injectInflow(dt,step,tot,wp,nu)`，`faceTheta=theta[o]` |
| 权重尺度 | 解析 `eta`（与 dt 无关） | 时间步 `nu*dt`（与 dt 强相关） |

数值对照（同一 `eta=nu*dt` 下）：

```text
eta=0.10  A0=0.0952  e^-eta=0.9048  freeFraction=0.9516  emit=0.9048
eta=1.00  A0=0.6321  e^-eta=0.3679  freeFraction=0.6321  emit=0.3679
eta=5.00  A0=0.9933  e^-eta=0.0067  freeFraction=0.1987  emit=0.0067
eta=1.00, nu*dt=0.01: A0=0.6321, freeFraction=0.9950, emit=0.9900
```

即使强制 `eta=nu*dt`，`A0` 与 `freeFraction` 在 `eta=0.1`/`5` 也不同；
两者不是同一函数，不能靠改一个常数对齐。

### 1.2 影响

| 差异 | 稳定性 | 守恒性 | 精度 |
|---|---|---|---|
| 解析 eta vs nu*dt | A 的 eta 由网格/声速决定，dt 突变时权重不跳变；B 的权重随 dt 变化，CFL 小时 `e^{-nu dt}≈1`，粒子份额接近 1 | 两者都靠 `tot` 更新守恒；B 的粒子质量封顶只改 MC 估计器，不改 tot | A 的 A0/A1 是 paper Eq.42 的渐近展开，Kn 极限正确；B 的权重注释自认“与论文不逐字符相同” |
| 残差波态 vs theta_h 缩放态 | A 的 `wave=tot-wp` 可能为负/病态（低 theta 时 U_W/T_W 是噪声商）；B 的 `theta_h*tot` 天然可实化 | 两者都满足 `U=U_W+U_P`；A 靠重建，B 靠构造 | B 的波态永远可实化，避免“负温/负波密度”；A 需要额外 sanitise |
| 无封顶 vs 有封顶 | A 在粒子跨入高密度邻居时可能 `sum(m)>rho V`，波账本为负；B 直接缩放到 rho V | B 的缩放不改 `tot`，物理守恒；A 无封顶时波账本只是诊断量，不影响通量 | B 的封顶去除了“通量泵”失控；A 的二阶采样更细但缺这一层保护 |
| 粒子源 e^{-eta}(1-e^{-dt nu}) vs e^{-nu dt}rho^h | A 的源质量 O(dt)，小 dt 稳定；B 每步发射自由飞行份额，粒子总数更大 | A 的源是增量，B 的发射是“替换波账本的自由飞行部分”；两者都靠 `finishStep` 回写 | A 的源项修正（Eq.75 批矩）逐格闭合到 1e-16；B 用对称对 + 精确批质量，噪声结构不同 |

---

## 2. 通量形式实现

### 2.1 差异对照

| 项 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 通量构造 | `waveFlux`：`F = A0L F_L^+ + A0R F_R^- + A1 F_NS + b_t M_dt`（`src/wpdFlux.H:406-448`） | `gksWaveFluxSplit`：T/W **双态**各算一次 `computeGksParts`，再组合 `c,cd,cdt,aG,aVw,aMw`（`gksFlux.H:559-615`） |
| 界面状态 | 只用 **total** 的 L/R 重构态（`src/solverFlux.C:1843` 段） | 同时用 `tot` 与 `wave` 的 L/R 重构态（`macroSolver.C:1843-2040`） |
| 波态梯度 | 无独立波梯度 | `gradWaveCons = theta_h * gradTotCons`（`macroSolver.C:803-820`） |
| 面缩放 | `A0L/A0R` 来自各自 eta；边界 `etaR=etaL` | `faceTheta = theta[o]`（内面按通量符号取 donor）`macroSolver.C:2369-2380` |
| 粘性/热流 | `A1` 乘 `F_NS`，Shakhov 修正折进同一组 | T 态 `cd*F_NS(T)` + W 态 `aVw*F_NS(W)` 两组 |
| 时间项 | `b_t = 0.5 dt A0 - A1 tau`，`M_dt` | T 态 `cdt*Mdt(T)` + W 态 `aMw*Mdt(W)` |
| 守恒离散 | 单值面通量 + `thetaF` 面因子（两侧同一因子）+ 全局亏量重分配（`src/solverFlux.C:328-470`） | 单值面通量 + `faceTheta` donor 因子；`applyIncrement` 对负密度做**单元级截断**（`rho=0`，非守恒，`macroSolver.C:1278-1395`） |
| 边界 | ghost + `etaR=etaL`；粒子注入 `e^{-eta}` | ghost + theta donor；粒子注入 `wp/nu` |

### 2.2 影响

| 差异 | 稳定性 | 守恒性 | 精度 |
|---|---|---|---|
| 单态 A0/A1 vs 双态 theta 缩放 | A 的半空间分裂保持迎风性；B 的 donor theta 缩放可让同一面的波份额偏向 donor | 两者面通量单值，内部面对称；A 的 `thetaF` 保正因子两侧共用，严格守恒；B 的负密度单元截断会丢质量 | A 是 Eq.57–59 的形式，Kn→0/∞ 极限正确；B 的 theta 缩放是 Paper II 的另一种闭合，对强梯度更耗散 |
| `M_dt` 一项 vs 两项 | A 的时间项只乘 `b_t`，系数可正可负；B 把 T/W 的时间项分开，符号更稳定 | 两者都进 `dw`，不单独破坏守恒 | A 的 `M_dt` 是 paper 的 `[0,dt]` 平均项；B 的 `cdt/aMw` 是 nu*dt 权重的积分项，含义不同 |
| 保守保正 vs 单元截断 | B 的截断更“硬”，能立即消除负密度；A 的面因子会轻微降通量 | A 严格守恒（含全局 repair）；B 的截断在非真空单元会丢质量，日志会警告 | A 的保正不影响光滑区；B 的截断在极端欠分辨时会改变局部解 |

---

## 3. 限制器实现细节

### 3.1 差异对照

| 项 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 梯度 | 加权 LSQ（`w=1/|x_j-x_i|`），含壁面 `W_w`，伪逆（`src/reconstruction.C:550-700`） | 无限制 Green-Gauss（`macroSolver.C:1429`） |
| 限制器函数 | 修正 Venkatakrishnan，`psi(d)=[(dp²+eps²)d+2d²dp]/[dp²+2d²+eps²]`（`src/reconstruction.C:81-100`） | 面 r 比值 + 经典函数：BJ/minmod、vanLeer、vanAlbada、MC、superbee、VK `(r²+2r)/(r²+r+2)`（`macroSolver.C:1520-1600`） |
| 阈值 | `eps=(zeta*sqrt(V))^3`（注释）；代码为 `zeta*(sqrt(V))^3`（`src/reconstruction.C:735` 附近） | 面无 `eps`；仅 `d>1e-30`/`d<-1e-30` 判零 |
| 包络 | 最近模板距离 `dNear`、`r=dNear/dist` 缩放增量；在**单元顶点**取最小 alpha，约束整个单元 | 面邻居 `mn/mx` 的单元值极值；只在**面中心**取 `phi` |
| 极值约束 | `psi(dp)=dp`，`psi` 单调，顶点包络；二阶采样共用同一梯度 | `phi=min(1,phiR)`，逐面取最小；`phiWav=phiTot` |
| 壁面 | 壁面状态进入 LSQ，壁面单元保持斜率 | 无壁面状态进入梯度；波梯度 = theta_h 总梯度 |

关键代码事实：

- A 的 `eps` 注释是 `eps = (zeta sqrt(Ω))^3`，代码是
  `zeta * (sqrt(V))^3`；`zeta≠1` 时两者差 `zeta²` 倍
  （`zeta=1` 时相同，所以当前默认参数下未暴露）。
- B 的 `venkatakrishnan` 是 r 形式，`phi(1)=0.75`，不是 1；
  A 的 d 形式 `psi(dp)=dp`。两者在“到达包络”时的行为不同。
- B 的面包络只用面中心，线性重构在单元内部可能超出单元极值；
  A 用顶点包络，约束更强。

### 3.2 影响

| 差异 | 稳定性 | 守恒性 | 精度 |
|---|---|---|---|
| LSQ vs Green-Gauss | LSQ 在 O-grid 拉伸/壁面附近更稳健；Green-Gauss 在边界需单侧处理 | 两者都不改面通量对称性，不影响守恒 | LSQ 对非结构/拉伸网格精度更高；Green-Gauss 更简单、更耗散 |
| 顶点包络 vs 面中心 | 顶点包络更严格，极端梯度更稳；面包络允许内部小过冲 | 不影响守恒 | 顶点包络保单调性更强；面包络在光滑区略高 |
| eps 阈值 | 有 eps 时光滑区不被误限，稳定性依赖 eps 尺度；当前 `zeta≠1` 时 eps 偏大（少限） | 不影响守恒 | eps 过大会让限制器“失效”，产生过冲；修正后回到 VK 设计值 |
| VK(d) vs VK(r) | B 的 r 形式在 r=1 已压到 0.75，更耗散、更稳；A 的 d 形式在包络处不压 | 不影响守恒 | A 在光滑区保留斜率，精度高；B 更稳但峰值/激波更钝 |

---

## 4. 可落地的修正方案

### 4.1 路线 I：严格 UGKWP 对齐（公式级回退）

按顺序替换三套子系统；每一步都可独立编译、回归。

#### P0-1 权重与粒子账本

| 修改位置 | 操作 |
|---|---|
| `src/kineticModel.H:56` | 保留 `horizonWeights` 仅作诊断；新增 B 的 `freeFraction`、`emitWeight`、`integralWeights`（`gksFlux.H:173-215` 原样） |
| `src/solverIO.C:36-53` | `updateWaveState` 由 `wave=tot-wp` 改为 `theta_h=clamp(1-wp.rho/tot.rho,0,1)`，`wave=theta_h*tot`（同一 U,T，仅密度缩放） |
| `src/solverIO.C:63-72` | `finishStep` 在 `updateWaveState` 前增加“粒子超重封顶”：`sumM>rhoV` 时按 `rhoV/sumM` 缩放该单元所有 `cloud.mass[ip]`，再 `cloud.moments(wp)`；`tot` 不动（照抄 `macroSolver.C:1000-1060`） |
| `src/particleCloud.C:485+` | `sampleWPD` 改为 B 的 `sample`：从 `wave` 取 `rhoHp=e^{-nu dt} rho^h`，对称对 `N_s=2*floor(y/2+R)`，`m_p=rhoHp V/N_s`；删除 `alpha`/`Pabs=e^{-dt nu}` 的源项公式 |
| `src/particleCloud.C:1264+` | `injectInflow` 入参改为 `(dt,step,tot,wp,nu)`，边界波份额用 `theta[o]` 而非 `e^{-eta}` |
| `src/solverState.C:674-789` | `computeHorizon` 不再决定通量权重；保留 `nu` 与诊断；`C_ell` 若保留仅作报告 |

参数：`ppc=500`（与 B 一致）、`samplingOrder=1`、`timeAverage=1`、
`timeAverageStart` 按 5 倍域穿越时间取整。

#### P0-2 通量

| 修改位置 | 操作 |
|---|---|
| `src/wpdFlux.H:406-448` | 用 B 的 `gksWaveFluxSplit` 替换 `waveFlux`（`gksFlux.H:559-615` 原样），保留 `computeGksParts` 与 `nsStress` |
| `src/solverFlux.C` 内面循环 | 同时构造 `totL/totR` 与 `waveL/waveR` 面状态；调用双态通量；`faceMass/Mom/Energy` 取返回的 `F` |
| `src/solverFlux.C:2369-2393` 对应段 | 增加 `faceTheta[f] = (F_rho>=0)? theta[o] : theta[nb]`（内面）；边界面 `(F_rho>0)? theta[o] : 1`；`dw` 用 `faceTheta*dt*A*F` |
| `src/solverFlux.C:301` | 边界的 `etaR=etaL` 删除；边界统一用 `theta[o]` |
| `src/solverFlux.C:328-470` | **建议保留 A 的 `thetaF` 保守保正 + 全局 repair**；若要求逐行对齐 B，则改为 B 的单元级负密度截断，但必须同时保留质量亏量审计（B 的截断不守恒） |

#### P0-3 限制器

| 修改位置 | 操作 |
|---|---|
| `src/reconstruction.C:550-700` | 用 B 的 Green-Gauss 梯度替换加权 LSQ（`macroSolver.C:1429-1490`）；删除壁面 `W_w` 进入 LSQ 的分支 |
| `src/reconstruction.C:700-805` | 用 B 的面邻居 `mn/mx` + `r` 比值 + `limiterType` 面限制器替换顶点 `alpha` 包络 |
| `src/properties.C:341` | 新增 `limiterType`（默认 `barthJespersen`），保留 `limiterZeta` 仅作 VK 的 eps |
| `src/properties.C` 校验段 | 允许 `barthJespersen/minmod/vanLeer/vanAlbada/mc/superbee/venkatakrishnan`（照抄 B 的 `properties.C:604-615`） |

### 4.2 路线 II：保留 WPD+MC，只修不变量（推荐）

如果目标仍是 WPD 论文而非回退到 UGKWP：

1. **修 `eps` 缩放**（`src/reconstruction.C:735`）：
   注释/设计是 `(zeta sqrt(Ω))^3`，代码是 `zeta*(sqrt(Ω))^3`。
   改为：
   ```cpp
   const Real eps = std::pow
   (
       zeta*std::sqrt(std::max(mesh.cellVolume[c], VSMALL_)), 3
   );
   ```
   影响：`zeta≠1` 时 eps 从“线性”回到“立方”，恢复 VK 设计的光滑区阈值。
2. **加粒子超重封顶**（`src/solverIO.C:63-72` 之前）：
   照抄 B 的 `theta/sumM` 逻辑，`tot` 不变，只缩放 `cloud.mass`。
   影响：消除 `sum(m)>rhoV` 导致的负波账本；不改变物理守恒。
3. **波账本输出改为缩放态**（可选）：
   `wave=theta_h*tot` 替代残差，仅当需要与 B 的诊断口径一致时使用。
   注意：A 的通量用的是 total + A0/A1，不读 `wave`，改输出不影响解。
4. **时间平均**：
   A 没有 `timeAverage`；若要与论文 REF（时间平均）对比，补
   `props.timeAverage/timeAverageStart` 与 `accumulateTimeAverage`，
   照抄 B（`macroSolver.C:928-972`）。
5. **不变量测试**：见第 5 节。

### 4.3 参数调整对照

| 参数 | A 当前 | 严格对齐 B | 说明 |
|---|---|---|---|
| `ppc` | 100 | 500 | 降低 MC 噪声；不影响几何 |
| `samplingOrder` | 2 | 1 | B 无二阶采样 |
| `limiterZeta` | 1.0 | — | 严格对齐改用 `limiterType` |
| `limiter` | 无（LSQ+VK） | `barthJespersen` | B 默认 |
| `timeAverage` | 无 | 1（`timeAverageStart` 可设） | 论文 REF 口径 |
| `C_ell` | 1.0 | 不使用 | B 用 `nu*dt` |
| `endTime` | 3e-4 | 1.6248e-4 | 与 B 的 M20 配置一致 |
| `ranks` | 8 | 16（B 日志实测） | 并行分解不同，不影响几何 |

---

## 5. 验证测试用例

### 5.1 代数不变量（已实现并运行）

脚本：`examples/cylinder_M20_Kn1_refined/verify_wpd_ugkwp_algebra.py`
（只实现公式，不依赖求解器；2026-11-01 运行 `RESULT: PASS`）

| 用例 | 断言 | 结果 |
|---|---|---|
| A0/A1 | `A0(η)+e^{-η}=1`（η=0…40）、`A0(0)=A1(0)=0`、`A0(40)=A1(40)=1`、A0 单调 | PASS |
| B 权重 | `freeFraction/emitWeight/integralWeights` 有限、`emit∈[0,1]`、`nu=0` 不除零 | PASS |
| VK(d) | `psi(0)=0`、`psi(dp)=dp`、符号与 `|psi|≤|dp|` | PASS |
| 面限制器 | BJ/vanLeer/vanAlbada/MC/superbee/VK-r 均在 `[0,1]`；`VK-r(1)=0.75` | PASS |
| theta 封顶 | `sum(m)>rhoV` 缩放后 `sum=rhoV`，因子 `=rhoV/sum` | PASS |

### 5.2 通量与守恒（求解器级）

| 用例 | 设置 | 期望 |
|---|---|---|
| 均匀面通量 | 均匀态、内部面、`A0/A1` 或 `theta` 任一 | `F_mass=F_mom=F_energy=0`（≤1e-13） |
| 面反对称 | 内部面 i-j | `F_ij = -F_ji`（≤1e-13） |
| 边界分割 | 入口/出口均匀来流 | `A0+e^{-η}=1`；入口/出口质量通量相对差 ≤1% |
| 全局守恒 | 无粒子注入/逃逸的一步 | `Σ_c dw_c V_c = Σ_boundary dt A F`（≤1e-12） |
| 保正 | M20 首步、Sod 激波 | 无负密度；`deficit(m,p,E)=0` |
| 质量账本 | M20 稳态 | `|drift|/M0 ≤ 0.1%`（500 步窗口） |

### 5.3 精度/一致性回归

| 用例 | 设置 | 期望 |
|---|---|---|
| 线性保持 | `q=a+bx` 均匀网格 | 两种限制器 `phi=1`，面值等于解析值（≤1e-12） |
| 局部极值 | `q` 有单峰 | 重构面值不越单元极值；`phi≤1` |
| Sod Kn=0.1 | 现有 `examples/sodKn1e-1` | L2 不劣于当前（rho 1.06e-2、u 4.46e-2、p 1.31e-2、T 9.40e-3） |
| M20 圆柱 | 同一 10R 网格、同一 REF | 远场 `rho*=1±2%`、`u*=18.26±1%`、`p*=0.5±2%`、`T*=1±2%` |
| B/A 统计对比 | 同网格、同 ppc、同时刻 | 外圈 `rho*` 差 ≤2%；峰值差 ≤5% |

---

## 6. 结论与建议

1. 三个维度的差异都不是“细节实现”，而是**公式级**：
   解析 eta 权重 vs `nu*dt` 权重、残差波态 vs theta 缩放态、
   单态 A0/A1 通量 vs 双态 theta 通量、LSQ+顶点 VK vs
   Green-Gauss+面 r 限制器。
2. **严格对齐 UGKWP** 需要按第 4.1 节替换权重、通量、限制器三套子系统，
   并接受 A 的二阶采样、加权 LSQ、保守保正被替换；建议作为独立分支，
   不要与当前 WPD 主线混改。
3. **低风险修正**（第 4.2 节）至少应做三件事：
   修 `eps` 缩放、加粒子超重封顶、补时间平均；
   它们直接对应稳定性与守恒性，不改变 WPD 的公式主体。
4. 无论走哪条路线，第 5 节的代数与守恒用例必须先全绿，
   再做 Sod/M20 回归；M20 的域尺寸/边界结论见
   `M20_BOUNDARY_CONDITION_AUDIT.md`。

---

## 7. 关键代码位置索引

| 主题 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| A0/A1 | `src/kineticModel.H:56-70` | — |
| 特征时间 | `src/solverState.C:674-789` | `nu*dt`（`gksFlux.H:173-215`） |
| 波账本 | `src/solverIO.C:36-53` | `macroSolver.C:974-1135` |
| 粒子源 | `src/particleCloud.C:485-760` | `particle/particleCloud.C:430-600` |
| 存活 | `src/particleCloud.C:139-232` | 无独立函数 |
| 通量 | `src/wpdFlux.H:406-448` | `gksFlux.H:559-615` |
| 面缩放 | `src/solverFlux.C:301`、`328-470` | `macroSolver.C:2369-2393` |
| 限制器 | `src/reconstruction.C:81-100`、`550-805` | `macroSolver.C:1400-1633` |
| 属性 | `src/properties.C:25-30`、`337-363` | `properties.C:30`、`387`、`604-615` |
| 主循环/时间平均 | `src/wpdSolver.C` | `ugkwpPetsc.C:119-156` |
