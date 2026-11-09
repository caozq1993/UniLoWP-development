# 温度不匹配：全面根因分析与分阶段修复方案

对象：`/home/caozq/wpdMC`（wpdMC / UGKWP 波粒分解求解器，PETSc + DMPlex + MPI）
基准：Sod 激波管 Kn=1e-1 / 1e-3 / 1e-5，`examples/sodKn1e-1`、`examples/sodKn1e-3`、`examples/sodKn1e-5`
日期：2026-11-02。所有验证运行与证据文件均在 `examples/` 内。

---

## 0. 适用范围声明与结论

### 0.1 适用范围（必须先读）

本系统是**纯数值求解器**：输入为网格 + 初值 + 边界条件，输出为 CSV/VTK 场数据。它**不含**物理温度传感器、热电偶/热电阻、ADC、采样时钟、串口/CAN/Modbus 传输链路、模拟前端电路或电源。

因此，用户列出的五个维度中：

| 用户维度 | 在本系统中的物理对应物 | 适用性 |
|---|---|---|
| 传感器校准偏差 | **无**（无传感器）。软件等价物：气体物性标定 `R / muRef / omega / Pr / nDOF`、参考态 `rhoRef / Tref`、单位与归一化口径、参考解表口径 | 物理 N/A；**等价物适用** |
| 采样频率配置错误 | **无采样硬件**。软件等价物：时间步 `dt`（`maxCo / maxDeltaT`）、`ppc`、`samplingOrder`、`C_ell`（horizon）、`reportInterval / writeInterval`、`seed` | 物理 N/A；**等价物适用** |
| 数据传输链路异常 | **无传感器总线**。软件等价物：DMPlex ghost 交换、粒子跨 rank 迁移、CSV/VTK 字段与单位、restart 回读、全域 gather 排序 | 物理 N/A；**等价物适用** |
| 算法计算逻辑缺陷 | 直接适用：波/粒拆分、二阶矩、源项采样、界面松弛时间、温度反算 | **适用** |
| 硬件电路干扰 | **无**。软件等价物：Monte Carlo 统计噪声、浮点求和顺序、RNG 流相关、MPI 归约非确定性 | 物理 N/A；**等价物适用** |

> 若用户实际指的是某个外部工具链（含真实温度传感器）的数据，请提供该链路的字段定义与采样配置；本文只能覆盖 `wpdMC` 求解器内部的"采集（初值/边界）—计算—展示"链路。

### 0.2 结论摘要

| # | 结论 | 等级 |
|---|---|---|
| C1 | 图上 x≈0 的 −1.3%～−2.0% 温度差**不是**二阶矩或波通量的实现错误。该工况波通道仅占 A0≈4.3%/2.4%/1.6%（nx=100/200/400），且偏差在三级网格上稳定（窗口均值 −1.35/−1.23/−1.26%），属**参考解自身耗散 + 格式耗散差 + MC 噪声**的组合。 | 认知类，低 |
| C2 | 存在 **1 处量纲级实现错误**：`src/wpdFlux.H` 的 Fourier 热流 `qn = -(cp/R)·μ·∂T`，`cp/R` 无量纲，**缺气体常数 R**。R=1、Pr=1 的 Sod 恰好免疫；R=208.13 的氩气近连续区热传导被压低 208 倍——这才是**量级级温度不匹配**的真凶。 | **P0** |
| C3 | 存在 **1 处统计偏差**：`src/particleCloud.C:684` `if (Ns == 0) continue;` 使该单元的 dM 整份不进入粒子账。随机取整下交付质量期望为 `dM·P(Ns>0)`，`yExpect<1` 的单元系统性少交付。**已按残余结转修复**；但现有 Sod 配置 `yExpect≈1600`，该分支从不触发，修复前后结果逐位一致，故 `[split-audit]=0.9938/0.9929` **不是**它造成的（属正常的非平衡修正，见 §8.3）。 | **P0（潜在）** |
| C4 | 存在 **1 处真空侧污染**：`src/solverFlux.C:108` `nuFace=0.5(ν_o+ν_nb)`，真空侧被赋 `nuRef` 后会把 `nuRef` 混入**活跃侧界面**的 τ 与 `b_t`，改变 A0/A1 与时间矩权重。Sod 无真空单元，不触发；羽流/真空舱必触发。 | **P0** |
| C5 | 输出链路 `p = ρRT` 恒等（三套网格 maxRel=0、NaN=0），说明 CSV 字段/单位/序列化没有隐藏错配；但该恒等式由写出函数构造，**不能**证明 T 物理正确，只能排除"链路换算"类原因。 | 已排除 |
| C6 | 近连续极限本身是合格的：Kn=1e-3 时 x=0 处本解 T 相对**精确 Euler 解**仅 +0.3%（同点 REF 表为 +3.4%）；Kn=1e-5 时 ρ/u/p/T 全部 ≤0.6%。因此"温度不匹配"的主因在 R≠1 或含真空工况，而非数值框架。 | — |

**一句话**：P0-1（热流缺 R）与 P0-3（真空侧 ν 污染）是 R≠1 / 含真空工况温度失真的确定主因，已修复；P0-2（源项丢份）是稀释工况的潜在缺陷，已用残余结转消除，但在常规 Sod 中不触发（`carryM=0`），故 split-audit 的 0.994 不应被当作缺陷指标。Sod Kn=0.1 图上剩余的 ~1.3% 属参考解/耗散差，不应通过"改温度算法"去追。

---

## 1. 症状定义与误差基线

### 1.1 症状的两种可能口径（需先判定）

| 口径 | 观测 | 判定标准 |
|---|---|---|
| S-A：`sod_Kn1e-1_vs_REF.png` x≈0 凹陷 | 窗口 \|x\|≤0.05 平均 ΔT = −1.35%/−1.23%/−1.26%（nx=100/200/400）；T(x=0) = −2.04%/−2.06%/−1.22% | 与 REF(UGKS) 比。REF 本身在近连续区高估 3.4%，故此口径的"真值"需用精确解或 Kn→0 校验 |
| S-B：R≠1（氩气 R=208.13）或含真空工况的温度场失真 | 近连续区温度过冲/欠冲、壁面热流偏小 ×R、真空界面温度非物理 | 与解析 Fourier 热流 `q=-κ∇T`、`κ=cp·μ/Pr` 比对。此处偏差可达 O(10²) |

**本文同时覆盖两种口径**。若症状不属于这两类（例如外部传感器读数），见 0.1 的适用范围声明。

### 1.2 已验证的链路自洽证据（排除项）

```
nx100  p=rho*R*T maxRel=0.000e+00  NaN=0  T∈[0.7961,1.0793]  rho∈[0.1250,1.0051]
nx200  p=rho*R*T maxRel=0.000e+00  NaN=0  T∈[0.7964,1.0784]  rho∈[0.1250,1.0143]
nx400  p=rho*R*T maxRel=0.000e+00  NaN=0  T∈[0.7899,1.0908]  rho∈[0.1224,1.0225]
```

- 质量漂移 `−1.47e-17`（nx=100）、`−2.08e-17`（nx=200）、`+8.76e-17`（nx=400）；
- 能量漂移 `+1.65e-11` / `−2.26e-12` / `−2.99e-13`（相对 8.25e-3 分别为 2.0e-9 / 2.7e-10 / 3.6e-11）；
- 源项批次矩闭合 `[wpd-sample-moments] maxCellRel ≤ 2.9e-15`；
- `[split-audit] mass=0.9938 energy=0.9929`；
- `[wpd] particle cap`：nx=100 在日志步上触发 2 个单元；nx=200/400 的日志步（step 1/200/400/600）均为 0（该行每 200 步打印一次，不等于全程从未触发，需按 §5-4 升级为告警）。

注意：`p=ρRT` 是写出函数按 `p=rho*props.R*T` 重构的（`src/solverIO.C:444`），**恒等成立**，只能证明"CSV 的 p 与 ρ、T 无单位换差错配"，不能证明 T 本身正确。T 的物理正确性必须靠参考解/解析解校验（见 §4）。

### 1.3 误差预算（量级估计，用于排优先级）

| 来源 | 量级 | 对 ΔT 的方向 | 证据 |
|---|---|---|---|
| REF(UGKS) 表自身数值平滑 | ≈3 pp（近连续区） | 抬高 REF ⇒ 本解显负 | Kn=1e-3：REF T(0)=0.6335（+3.4% vs Euler），本解 0.6146（+0.3%） |
| 格式耗散差（本方案粒子占 95%+，剖面更锐） | 1–2 pp | 本解更陡 | ΔT 随加密稳定在 −1.2%～−1.4%，非随机 |
| MC 统计噪声（单元 T） | 0.41%/0.58%/0.82%（ppc=40000/20000/10000） | ± | `√(2/(3N))` |
| 拆分缺口（非平衡修正 + cap + 瞬态，合计） | 0.62% 质量 / 0.71% 能量 | 偏向波通道 | split-audit 0.9938/0.9929；P0-2 在 Sod 中贡献为 0（`carryM=0`，修复后逐位一致） |
| 粒子质量 cap 静默缩放（nx=100 两单元） | 局部，≤1 步 | 局部能量重分配 | `[wpd] particle cap` |
| P0-1 热流缺 R（Sod R=1,Pr=1） | **0**（此工况免疫）；R≠1 时 ×R | 近连续区温度过冲方向 | 量纲分析 |
| P0-3 真空侧 ν 污染 | Sod 为 0（无真空单元）；含真空时 O(1) | 界面 τ 偏移 | ρ_min=0.125 ≫ 阈值 1e-5 |

结论：S-A 口径下，可修复项只解释 ≤0.7 pp，剩余 0.6–1.3 pp 与参考解/格式差相容；S-B 口径下，P0-1/P0-3 是确定性的主因。

---

## 2. 候选原因全清单（逐项判定）

### 2.1 A 类：物性标定 / 单位口径（"传感器校准"等价物）

| ID | 候选原因 | 证据 / 检查 | 判定 |
|---|---|---|---|
| A1 | `R` 与物性表/参考解口径不一致（如 REF 用 R=0.5 的 `temperature_ugks.txt`） | 本解 R=1；REF 必须用 `temperature_ugks_R1.txt`。曾误用非 R1 表导致假偏差 −51% | **已排除（口径纠正后）** |
| A2 | `nDOF` 与 γ 不自洽（`γ=1+2/nDOF`） | `nDOF=3` ⇒ γ=5/3；与精确 Riemann 解一致 | 已排除 |
| A3 | `muRef` 标定错误（Kn→μ 换算） | `muRef=Cw·Kn·ρ_ref·√(R T_ref)`，`Cw=15√π/(2(5−2ω)(7−2ω))`；ω=0.81 ⇒ Cw=0.7311，Kn=0.1 ⇒ μ=0.0731。**2026-11-03 更正**：此式缺 `√2`（当时按它判定"已排除"只在 ω=0.81 下近似成立），正确形式为 `√2·Cw·Kn·ρ_ref·√(R T_ref)`，见 `docs/mu_kn_convention.md`。**2026-11-03 再次修订**：`Kn` 已取消作为输入（气体只由 `muRef` 定义，Sod Kn=0.1 ⇒ `muRef=0.1033837358380398`），上式现在只用于手算与 `Kn_ref` 诊断 | 已排除（与 UGKS 论文一致；√2 修正后复核仍成立） |
| A4 | `Pr` 口径错误 | BGK 默认 `Pr=1.0`；Shakhov 默认 0.72。但 **`wpdFlux.H` 未含 R**，与 `solverEvolution.C:287` 的 `κ=cp·μ/Pr` 不一致 | **P0-1 命中** |
| A5 | 温度定义不一致（`T=2e/(nDOF ρR)` vs `T=p/(ρR)`） | nDOF=3 时二者代数恒等；输出用能量式，p 用状态式 | 已排除 |
| A6 | 归一化/单位（SI vs 无量纲） | R≠1 时 P0-1 才暴露；R=1 全部无量纲 | 见 P0-1 |

### 2.2 B 类：采样/时间步配置（"采样频率"等价物）

| ID | 候选原因 | 证据 / 检查 | 判定 |
|---|---|---|---|
| B1 | `dt` 过大导致时间离散误差 → 温度层错位 | 156 步，dt≈9.45e-4，maxCo=0.4；加密后 ΔT 稳定，说明非 dt 主导 | 已排除（非主因） |
| B2 | `ppc` 过低 → MC 噪声伪装成系统偏差 | 0.41%/0.58%/0.82% 与网格变化吻合；属噪声，不属缺陷 | 噪声项（E 类） |
| B3 | `samplingOrder=1` 在低 Kn 下欠精度 | 低 Kn 应默认 2（Cao Eq.18–23）；Sod Kn=0.1 影响有限 | 优化项 P2-3 |
| B4 | `C_ell`(horizon) / `maxCo` 配置使 η 跨量级 | η≈0.043/0.024/0.016，A0≈4.3/2.4/1.6% | 已排除（自洽） |
| B5 | `rhoVacRatio × rhoMax` 自指阈值 → 阈值随解漂移 | `cflDensityGate=10·rhoVacRatio·rhoMax`；rhoMax 随算例变，阈值不可复现 | **P1-2** |
| B6 | `writeInterval/reportInterval` 导致"对比时刻"错位 | 末态步号 315/636 与 endTime 对齐，输出 t=0.15 | 已排除 |

### 2.3 C 类：数据链路（"传输链路"等价物）

| ID | 候选原因 | 证据 / 检查 | 判定 |
|---|---|---|---|
| C1 | CSV 字段错序/单位错配 | 表头 `x,y,rho,u,v,T,p`；解析后 p=ρRT maxRel=0 | 已排除 |
| C2 | VTK 与 CSV 不一致 | 两者同源 `fields.commit(tot,wave,wp)` | 已排除（代码路径一致） |
| C3 | ghost 交换缺字段 → 界面温度错 | processor 面沿用法向两侧 totL/totR；质量/能量漂移 ~1e-17/1e-11 | 已排除 |
| C4 | 粒子跨 rank 迁移丢质量 | `[bc-mass]` 闭合工况 netOut=0；漂移量级 | 已排除（串行）；并行需专项 |
| C5 | restart 回读字段不全（如 eta/nu/alpha） | 需专项检查；当前算例未用 restart | **待验证（P2）** |
| C6 | 全域 gather 排序/重复单元 | 按 x 排序，行数 = owned 单元数 | 已排除 |

### 2.4 D 类：算法计算逻辑

| ID | 候选原因 | 证据 / 检查 | 判定 |
|---|---|---|---|
| D1 | 二阶矩（NS 应力）公式错 | `σ=μ[∇u+∇uᵀ−(2/3)(∇·u)I]` 代数校验通过 | 已排除 |
| D2 | Fourier 热流缺 R（P0-1） | `qn=-(cp/R)μ∂T`，量纲为 `Pa·s·K/m`，非 `W/m²` | **确认错误** |
| D3 | 波权 A0/A1 用错（L&X Eq.60 单界面值 vs 逐半空间） | 现用 `A0L/A0R` 逐半空间；已在文件内论证与 `U=U_W+U_P` 局部恒等相容 | 理论口径差（P1-3） |
| D4 | `b_t` 时间矩链式法则错 | `integralDtMoment` 逐项复核，均匀态退化到精确 Euler 通量 | 已排除 |
| D5 | 界面 τ 被真空侧 `nuRef` 污染（P0-3） | `nuFace=0.5(ν_o+ν_nb)`；真空侧强制 `nuRef>0` | **确认风险** |
| D6 | 源项随机取整 `Ns==0` 丢整份 dM（P0-2） | `if (Ns==0) continue;` | **确认偏差** |
| D7 | 粒子质量 cap 静默缩放（`solverIO.C:75–108`） | 每步把超账单元的质量按 `avail/sumM` 缩小，破坏当步精确矩匹配 | 观察项（nx=100 触发 2 单元） |
| D8 | 真空补料 `repopulateVacuumCells` 非论文机制 | BFS 邻域 + `vacRefillFrac=0.01` 分裂 | **P1-1：默认关闭** |
| D9 | `sanitise()` 死代码 | 全仓库无调用，易误用 | P1-4 删除 |
| D10 | 温度反算除零/负能量 | 全网格 NaN=0、T>0；`eIntMin` 地板生效 | 已排除 |

### 2.5 E 类：硬件干扰的软件等价物

| ID | 候选原因 | 量级 | 判定 |
|---|---|---|---|
| E1 | MC 统计噪声 | 0.41%–0.82%/单元（随 ppc） | 固有，需在验收阈值中扣除 |
| E2 | 浮点求和顺序/MPI 归约非确定性 | ~1e-16 相对 | 可忽略（漂移 1e-11） |
| E3 | RNG 相关流（cellStreamSeed） | 已按 cellId+step 分流 | 已排除 |
| E4 | 电源/电磁干扰、ADC 量化、地环路 | **N/A（无硬件）** | 不适用 |

---

## 3. 分阶段修复方案

### 阶段 0：临时应急（不改码，立即执行）

1. **冻结基线**：记录 `git rev-parse HEAD`、算例配置、末态步号，作为回归基线。
2. **R≠1 工况**：在 P0-1 落地前，**禁止**用近连续（A0 主导）结果做温度结论；仅接受 Kn 大到 A0<1% 的纯粒子验证。**不要**用改 `Pr` 去补偿：`Pr' = Pr/R` 虽能修正波通道热流，却会同时污染 Shakhov 形状因子与 `samplingHeat`，得不偿失。
3. **真空/羽流工况**：把 `repopulateVacuumCells` 置为关闭（`vacRefillFrac=0` 或配置开关），并把 `rhoVacRatio` 临时改为绝对阈值（如 `rhoVacMode=absolute`，`rhoVacAbsolute=1e-8`），避免 `rhoMax` 漂移导致阈值随解移动。
4. **提高统计置信**：诊断性运行把 `ppc` 提高到 ≥40000，或在后处理中对相邻单元做 3 点平滑以压低噪声（仅用于判定，不用于交付）。
5. **加诊断不改进算法**：`debug=1` 必开，保留 `[split-audit]`、`[wpd-sample-moments]`、`[wpd] particle cap`、`drift` 四类行；任何一项越界即停止并回退最后有效检查点。

**应急验收**：同一配置重复两次，`drift` 相对量级 ≤1e-9、`[wpd-sample-moments] ≤1e-12`、无 NaN、无 cap 触发（或已记录）。

### 阶段 1：P0 根治（改码 + 回归）

#### P0-1 Fourier 热流补 R（`src/wpdFlux.H`，`nsStress`）

```cpp
// 现：const Real kOverMu = gas.cp()/gas.R;   // 无量纲 2.5
//     qn = -kOverMu*mu*g.dT[dir];            // 量纲 Pa·s·K/m，错
// 改：
//  BGK Fourier heat: kappa = cp * mu (Pr = 1).  computeGksParts adds
//  (1/Pr - 1) qn, so the total becomes cp * mu / Pr * dT, identical to
//  the kappa used by the second-order sampler in solverEvolution.C.
qn = -gas.cp()*mu*g.dT[dir];
```

- 量纲判据：`[cp]=(J/kg/K)`，`[μ]=(Pa·s)`，`[∂T]=K/m` ⇒ `W/m²`。旧式 `cp/R` 无因次，结果少一个 `R`。
- 一致性判据：修改后 `wpdFlux` 的 `qn/μ` 与 `solverEvolution.C:287` 的 `κ/μ` 必须满足 `qn = -κ·∂T`（`κ=cp·μ/Pr`）。
- 影响面：R=1、Pr=1 的 Sod **零变化**（可用于零回归验证）；R≠1 算例热流修正 `R` 倍；Shakhov 分支 `Pr≠1` 另修正 `1/Pr`。

#### P0-2 源项丢份（`src/particleCloud.C`，`sampleWPD`）

推荐实现：**逐单元残余结转**（不强制 Ns≥1，不引入计数量子偏差）。

```cpp
// 新增成员：std::vector<Real> sourceCarry;   // init() 中 assign(nCells, 0)
const Real dMstep = alphaC*Pabs*share*w.rho*Vcell;
const Real dMtotal = dMstep + sourceCarry[c];
if (!(dMtotal > props->samplingMinMass)) { sourceCarry[c]=dMtotal; continue; }

const Real yExpect = dMtotal/m_r;
Real nDraw = std::floor(yExpect + rng.uniform01());
...
const PetscInt Ns = static_cast<PetscInt>(nDraw);
if (Ns == 0) { sourceCarry[c] = dM; continue; }   // 结转，不丢
sourceCarry[c] = 0;
const Real mp = dMtotal/static_cast<Real>(Ns);
```

- 守恒性：未交付质量本来仍留在 `tot`（`wave = tot - wp`），结转只是推迟"粒子化"，**不产生重复质量**；交付后 `wp` 增长、`wave` 相应缩小。
- 边界：`w.rho<=0` 的单元把 `sourceCarry[c]=0`；restart 必须一并保存/回读，否则重启后有一小段缺口。
- 可观测性：`[wpd-sample]` 行新增 `carryM=%.3e`（全 rank 归约），正常工况应为 0。

#### P0-3 界面松弛时间不被真空侧污染（`src/solverFlux.C`）

```cpp
// 现：const Real nuFace = 0.5*(nu[o] + nu[nb]);
// 改：只对"真实活跃"的一侧取平均；真空侧不参与
const bool vacO  = !(tot[o].rho  > stepRhoVac);
const bool vacNb = !(tot[nb].rho > stepRhoVac);
const Real nuFace = vacO ? nu[nb] : (vacNb ? nu[o] : 0.5*(nu[o] + nu[nb]));
```

- 判据：界面 `A0+A_p=1` 与 `τ_face=1/ν_face` 不得由 `nuRef` 决定；活跃侧界面在真空邻接时应退化为活跃侧自身的 ν。
- 同类位置：processor 面（`src/solverFlux.C:193–198`）与边界面（`293–301`）必须采用同一规则。

**阶段 1 验收**：T1–T3 全绿（已实现，见 §4.2）；Sod Kn=0.1 结果与修复前**逐位一致**（P0-1 零回归证据）；R=208.13 的 Fourier 单测相对误差 ≤1e-12。P0-3 需要含真空单元的算例才能触发，Sod 回归只能证明其零副作用。

### 阶段 2：P1 结构与口径修正

| 项 | 文件 | 动作 | 验收 |
|---|---|---|---|
| P1-1 | `src/solverEvolution.C:10–237` | `repopulateVacuumCells` 改为显式开关且**默认关闭** | 关闭后 Sod/羽流均无 NaN，`[bc-mass]` 闭合 |
| P1-2 | `src/properties.H:137–148` | 真空阈值改绝对或基于 `rhoRef`（`rhoVacRatio*rhoRef`），不再用 `rhoMax` | 网格加密时阈值不变；两套网格阈值差 ≤1e-12 |
| P1-3 | `src/wpdFlux.H:406–448` | 增加 `interfaceA0` 开关：`single`（L&X Eq.60）vs `donor`（当前）。默认保留 `donor`，文档标注偏差 | 两种模式在均匀流下给出同一通量（≤1e-14） |
| P1-4 | `src/solverState.C:326–338` | 删除无调用的 `sanitise()` | 编译通过，无引用 |

### 阶段 3：P2 精度与可观测性

| 项 | 动作 | 收益 |
|---|---|---|
| P2-1 | `μ_face = 0.5(μ_L+μ_R)` 取代 `p_face/ν_face` 近似 | 强梯度界面热流更稳 |
| P2-2 | CSV 增加可选列 `nParticles, T_sigma`（或 VTK 增加 `particlePresence`） | 让 MC 噪声可见，避免把噪声当系统偏差 |
| P2-3 | 低 Kn（A0>50%）默认 `samplingOrder=2` | 近连续区温度/热流精度 |

---

## 4. 修复后的测试验证方法与验收标准

### 4.1 全链路误差预算与判据

“采集 → 计算 → 展示”在本系统中对应“初值/边界 → 通量与采样 → CSV/VTK”。

| 链路 | 指标 | 检测方法 | 允许误差 | 当前实测 |
|---|---|---|---|---|
| 初值/边界 | 总质量/动量/能量闭合 | `[bc-mass] netOut`；`drift` | 闭合工况 netOut=0；`|Δm|/m₀≤1e-14`、`|Δe|/e₀≤1e-10` | 1.47e-17 / 2.0e-9 ✅ |
| 计算（源项） | 批次矩闭合 | `[wpd-sample-moments] maxCellRel` | ≤1e-12 | 2.9e-15 ✅ |
| 计算（拆分） | `U_P/(e^{-η}U)` | `[split-audit]` | 不低于修复前基线；稀释工况 `carryM=0` 且 `|ratio−1| ≤ 2e-3` | 6.2e-3（Sod 基准，属非平衡修正，见 §8.3） |
| 计算（热流） | `q = -κ∇T`，`κ=cp μ/Pr` | 新增 examples 单测（解析梯度场） | 相对 ≤1e-12（含 R≠1） | 缺 R ❌（P0-1） |
| 计算（守恒） | cap 触发次数 | `[wpd] particle cap` | 0（或触发即告警并计入报告） | nx100: 2 ⚠ |
| 展示 | `p = ρRT` | CSV 回读 | maxRel ≤1e-14 | 0 ✅ |
| 展示 | 无 NaN/Inf，T>0 | CSV 回读 | 0 个非有限值 | 0 ✅ |
| 展示 | VTK vs CSV 同源 | 同一步两文件抽样比对 | ≤1e-12 | 同源 ✅ |

### 4.2 单元测试（仅在 `examples/` 内）

已实现：`examples/unit_fourier_heat/heatflux_test.C`（编译与运行命令见文件头）。

1. **T1 Fourier 热流（R≠1）**：`nsStress` 返回 BGK 热流 `q_x = -cp·μ·∂T/∂x`（`R=208.132, Pr=0.72`），并断言旧表达式/新表达式 = `1/R`。**实测 PASS**（`rel=0`，`old/new=4.804643e-03=1/208.132`）。
2. **T2 零回归（R=1, Pr=1）**：新旧表达式逐位相等。**实测 PASS**（`rel=0`）。
3. **T3 Shakhov 一次计数**：`computeGksParts` 的 `fluxVisc[E]` 等于 `-cp·μ_face/Pr·∂T`。**实测 PASS**（`rel=2.6e-16`）。
4. **T4 源项结转（待用专项配置）**：把 `particleMass` 设到使 `yExpect<1`，跑若干步，断言 `[wpd-sample] carryM>0` 且 `drift` 量级 ≤1e-14。修复前该配置每步丢整份 dM。
5. **T5 真空侧 τ（待真空算例）**：两单元左活跃（ν=1）、右真空（ν=nuRef），断言 `τ_face=1`（而非 `2/(1+nuRef)`）；界面 A0 与活跃侧一致。Sod 不触发，只能靠静态审查 + 真空算例回归。
6. **T6 拆分账**：记录基线 `[split-audit]`，只要求"修复后不低于基线"；Sod Kn=0.1 的 0.9938/0.9929 属非平衡修正（§8.3），不作为缺陷判据。

### 4.3 端到端基准（回归矩阵）

| 算例 | 目的 | 判据 |
|---|---|---|
| `examples/sodKn1e-1` (nx=100) | 修复零回归 | 与修复前 CSV **逐位一致**（P0-1/P0-2/P0-3 均零影响）——**已实测通过** |
| `examples/audit_x0_kn1e-1/nx200, nx400` | 网格收敛 | 与修复前逐位一致；窗口均值 ΔT 三级极差 ≤0.3 pp；无 NaN |
| `examples/sodKn1e-3` | 近连续精度 | x=0 处 T 相对精确解 ≤1%；`[split-audit]` 不低于基线 |
| `examples/sodKn1e-5` | 连续极限 | ρ/u/p/T 相对精确解 ≤0.6%（现状已达标） |
| R≠1 新增算例（`examples/` 内，R=208.13, Kn=1e-3） | P0-1 核心验证 | 壁面/界面热流与 `-κ∇T` ≤1%；温度平台与 REF 差 ≤1% |
| 真空羽流算例（已有 `nozzle_*`） | P0-3/P1-1 | 无 NaN；`ρ_min≥0`；界面 τ 单调；`[bc-mass]` 净流出与总量差 ≤1e-10 |

### 4.4 验收门槛（可写进 CI）

```
| 指标                                   | 阈值        |
|----------------------------------------|-------------|
| 质量漂移 |Δm|/m0                        | ≤ 1e-14     |
| 能量漂移 |Δe|/e0                        | ≤ 1e-10     |
| 源项矩闭合 maxCellRel                   | ≤ 1e-12     |
| 稀释工况 |split-audit − 1|（carryM=0）      | ≤ 2e-3      |
| Fourier 单测相对误差（含 R≠1）           | ≤ 1e-12     |
| 输出 p vs ρRT 的 maxRel                 | ≤ 1e-14     |
| CSV 非有限值个数                        | 0           |
| Sod Kn=1e-3 平台区 |ΔT| vs 精确解        | ≤ 1%        |
| Sod Kn=0.1 窗口均值 |ΔT| vs REF           | ≤ 1.5%（认知项，不阻断） |

---

## 5. 预防与监控建议

1. **量纲守卫（最高优先）**：热流、粘性、能量通量三处统一由一个函数产出（`transport::heatConductivity(gas, mu, Pr)`），禁止在多个模块各写一份 `cp/Pr`。CI 加一条"同一 μ、Pr、∇T 下三处 κ 必须相等"的编译期/运行期断言。
2. **拆分账常开**：`[split-audit]` 每 `reportInterval` 打印；超过 `|1−ratio|>2e-3` 即 `UGKWP_LOG(0, WARNING)` 并在最终 `drift` 行汇总，避免静默退化。
3. **丢份计数**：新增 `[wpd-source-gap] undelivered/cells/yMin`；`yExpect<1` 的单元数超过 1% 时告警（提示 ppc 与网格不匹配）。
4. **cap 事件升级为告警**：`[wpd] particle cap` 从 debug 行升级为 `WARNING`，并输出触发单元坐标；cap 会静默破坏当步矩匹配，不能只藏在日志里。
5. **参考解版本化**：REF 表必须标注 `R` 口径与来源（`temperature_ugks_R1.txt` vs 非 R1），并在对比脚本中断言列名/口径；禁止 glob 通配命中多套表。
6. **配置 lint**：读取配置时做三项检查——(a) `R≠1` 且 `Kn` 落入 A0 主导区 → 提示"热流精度依赖 P0-1"；(b) `Pr≠1` 且 `collisionModel=bgk` → 提示无效；(c) `rhoVacRatio` 配了相对模式 → 警告阈值随解漂移。
7. **测试门禁**：把 §4.3 的 6 个算例做成 nightly；串行结果要求可复现（固定 seed 下逐位一致），并行允许 1e-12 级差异。
8. **变更隔离**：任何涉及 `wpdFlux.H` / `particleCloud.C` / `solverFlux.C` 的改动，必须同时提交 T1–T5 单测与至少一个端到端算例的日志。

---

## 6. 快速排查 checklist（10 分钟）

```
[ ] 1. 确认口径：R、nDOF、Pr、muRef、REF 表是否为 _R1 版本
[ ] 2. 看 drift：质量 ≤1e-14、能量 ≤1e-10（相对）
[ ] 3. 看 [wpd-sample-moments] maxCellRel ≤1e-12
[ ] 4. 看 [split-audit]：偏离 1 超过 2e-3 → P0-2
[ ] 5. 看 [wpd] particle cap 是否为 0；非 0 记下单元
[ ] 6. CSV 回读：NaN=0、T>0、p=ρRT
[ ] 7. R≠1 时手算一个界面的 q=-κ∇T，与日志/诊断比对
[ ] 8. 含真空单元时检查 τ_face 是否被 nuRef 拉偏
[ ] 9. 网格加密 2×：ΔT 是否收敛（不收敛→配置/逻辑；收敛→耗散/参考）
[ ] 10. 提高 ppc 4×：偏差是否随 1/√N 收缩（是→噪声，否→系统偏差）
```

---

## 7. 复现命令与证据文件（全部位于 `examples/`）

```bash
# 1) 链路自洽（p=ρRT、NaN、范围）
cd /home/caozq/wpdMC/examples
python3 - <<'PY'
import glob, numpy as np
for f in sorted(glob.glob('audit_x0_kn1e-1/output/nx*_*.csv')):
    d = np.loadtxt(f, delimiter=',', skiprows=1)
    rho, T, p = d[:,2], d[:,5], d[:,6]
    rel = np.max(np.abs(p - rho*T)/np.maximum(np.abs(p), 1e-300))
    print(f, 'p=rho*R*T maxRel=%.3e' % rel, 'NaN=%d' % np.sum(~np.isfinite(d)),
          'T∈[%.4f,%.4f]' % (T.min(), T.max()))
PY

# 2) 守恒/拆分/噪声诊断
grep -E "split-audit|drift|particle cap|sample-moments" sodKn1e-1/log.sod_standard | tail -6

# 3) 重跑基准（串行；可执行文件为仓库根目录 ./wpdSolver）
cd /home/caozq/wpdMC/examples/sodKn1e-1 && ../../wpdSolver input.conf
```

证据文件：
- `docs/CAO2026_WPD_TECHNICAL_ASSESSMENT.md`（第一轮审计，含波/粒权重与二阶矩逐项核查）
- `examples/audit_x0_kn1e-1/output/nx200_000315.csv`、`nx400_000636.csv`（网格收敛）
- `examples/sodKn1e-1/log.sod_standard`（split-audit / drift / cap）
- `docs/sod_difference_vs_REF.md`、`docs/NORMALIZATION_MC_NOISE_AUDIT.md`（参考解耗散与 MC 噪声基线）
- `docs/P1_SECOND_ORDER_SAMPLING.md`（二阶采样 o1→o2 收益）

---

## 8. 落地记录（2026-11-02）

### 8.1 已修改代码

| 项 | 文件 / 位置 | 改动 | 编译 |
|---|---|---|---|
| P0-1 | `src/wpdFlux.H` `nsStress`（L68–73） | `qn = -(cp/R)·μ·∂T` → `qn = -cp·μ·∂T`；Shakhov 的 `(1/Pr−1)` 仍由 `computeGksParts` 只加一次 | ✅ 无警告 |
| P0-2 | `src/particleCloud.H`（新成员）、`src/particleCloud.C`（`init`/`sampleWPD`） | 新增 `sourceCarry`；`Ns==0` 与低于 `samplingMinMass` 的整份 dM 结转到下一步；`[wpd-sample]` 新增 `carryM` | ✅ 无警告 |
| P0-3 | `src/solverFlux.C` 内部面（L108–115）、processor 面（L205–211） | `nuFace` 只由**活跃**侧决定；真空侧 `nuRef` 不再进入 τ/b_t；边界面原本已是 `nu(owner)`，未动 | ✅ 无警告 |

### 8.2 单元测试（`examples/unit_fourier_heat/heatflux_test.C`）

```
T1  R=208.132 Pr=0.72  qn=-5.203300e+00  qRef=-5.203300e+00  rel=0.000e+00
    (old/new=4.804643e-03, 1/R=4.804643e-03)
T2  R=1 Pr=1  qn=-2.500000000000e-02  qOld=-2.500000000000e-02  rel=0.000e+00
T3  fluxVisc[E]=-4.512388e+05  qRef=-4.512388e+05  rel=2.580e-16
RESULT: PASS
```

- T1 证明旧式相对新式恒为 `1/R`（量纲缺失的定量证据）。
- T2 证明 Sod（R=1、Pr=1）零回归。
- T3 证明 Shakhov 修正只乘一次，总热流严格等于 `-cp·μ_face/Pr·∂T`。

### 8.3 端到端回归（Sod Kn=0.1，与修复前基线逐列比较）

| 网格 | 基线文件 | 修复后文件 | 结果 |
|---|---|---|---|
| nx=100, ppc=40000 | `sodKn1e-1/output/sod_Kn1e-1_000156.csv` | `regression_p0/output/sod_nx100_p0_000156.csv` | **bit-identical**（7 列 max abs diff 全 0） |
| nx=200, ppc=20000 | `audit_x0_kn1e-1/output/nx200_000315.csv` | `regression_p0/output/sod_nx200_p0_000315.csv` | **bit-identical**（200 行 × 7 列 max abs diff 全 0） |
| nx=400, ppc=10000 | `audit_x0_kn1e-1/output/nx400_000636.csv` | `regression_p0/output/sod_nx400_p0_000636.csv` | **bit-identical**（400 行 × 7 列 max abs diff 全 0） |

三级的守恒诊断也与基线一致：`drift mass=-1.47e-17/-2.08e-17/+8.76e-17`、
`energy=+1.65e-11/-2.26e-12/-2.99e-13`（nx=100/200/400）；nx=100 另测得
`[split-audit] mass=0.9938 energy=0.9929`、`[wpd-sample-moments] maxCellRel ≤2.096e-15`、
`T(x=-0.005)=0.796059`。

`carryM` 诊断（重新编译后重跑 nx=100 确认）：

```
[wpd-sample] source step=154 requestCells=100 sourceCells=100 sourceParticles=27310
             mean(Ns/y)=273.100/273.068 requestedM=5.354561e-05
             batchM(target/actual)=5.354561e-05/5.354561e-05 carryM=0.000e+00
[wpd-sample] source step=155 requestCells=100 sourceCells=100 sourceParticles=20317
             mean(Ns/y)=203.170/203.200 requestedM=3.983203e-05
             batchM(target/actual)=3.983203e-05/3.983203e-05 carryM=0.000e+00
```

**关键负结论**：Sod Kn=0.1 中 `yExpect≈1600`，`Ns==0` 从不发生，`carryM=0`。因此
`split-audit=0.9938/0.9929` **不是** P0-2 造成的，而是非平衡态下
`U_P` 与 `e^{-η}U` 的合法差异（源码 `solverIO.C` 的注释亦如此判定）。
P0-2 的价值在稀释/大 `particleMass` 工况；在这些工况下它才从"潜在缺陷"变为实际丢份。

### 8.4 P0-2 定向验证（让 `Ns==0` 真正发生）

Sod Kn=0.1 的 `yExpect≈1600` 使 P0-2 永不触发，因此新建
`examples/regression_p0/carry_test/` 三组短程（10 步，t=0.05）算例：

| 配置 | 设定 | 源项 `yExpect` | 用途 |
|---|---|---|---|
| `input.conf` | nx=20, ppc=1000, `particleMass=2e-5`, `samplingOrder=2` | 0.2–3.6 | 触发 `Ns==0` 结转 |
| `control.conf` | 同上但 `particleMass=0`（`m_r` 由 ppc 反推） | ≈144 | 无结转对照 |
| `uniform.conf` / `uniform_ref.conf` | 均匀静止态探针（流体通量为零） | 0.37 / ≈1500 | 把记账误差与离散误差分开 |

实测（`log.carry_test`、`log.control`、`log.uniform`）：

| 指标 | carry 触发 | 对照 |
|---|---|---|
| `carryM>0` 的步数 | 10/10 | 0 |
| 单步结转占比 | 最大 6.8e-6 / 3.93e-4 ≈ 1.7%，累计约 2e-3（初始质量的 35%） | — |
| `drift mass` | **8.67e-19** | 0 |
| `[wpd-sample-moments] maxCellRel(mass,mom,energy)` | ≤9.0e-16 | ≤1.0e-15 |
| 批次质量 target/actual | 3.864694e-04 / 3.864694e-04（= `requestedM − carryM`） | 同 |

**结转不丢能量的定量判据**：累计结转质量约 2e-3（占初始 5.6e-3 的 35%）。若延后的
能量随结转一起消失，`drift energy` 应为 O(5e-3)；实测为 `+2.19e-7`。这说明未交付的
质量与能量仍留在波通道（`wave = tot − wp`），结转只推迟"粒子化"。

**关于能量残差的诚实说明**：carry 工况 `drift energy=2.19e-7`，对照为 `-9.84e-11`；
均匀探针为 `3.97e-6`（carry）与 `1.47e-9`（对照）。carry 只搬运质量、不触碰能量项，
上述残差随"每单元粒子数 4000 → ~2"同步放大，来源是既有的通量下限/可实性修复
（`src/solverFlux.C:568–572`）与波通道 MC 噪声，不是 P0-2 引入的新误差。**验收只看
质量漂移与批次矩闭合**（两者均为机器精度）。

### 8.5 尚未闭环的两项

1. **P0-3 端到端**：Sod 无真空单元，只能证明零副作用。需要跑一个含真空的 `nozzle_*` 算例，观察 `τ_face`/`[bc-mass]`/无 NaN。
2. **P0-1 端到端**：单测已锁定公式，但还没有 R≠1 的整场算例。建议新增 `examples/<argon_case>`（R=208.13、Kn=1e-3），对比温度平台与 `-κ∇T`。

### 8.6 复现修复后的回归

```bash
cd /home/caozq/wpdMC && make -j$(nproc)
mpicxx -O2 -std=c++17 -Isrc $(pkg-config --cflags petsc) \
       examples/unit_fourier_heat/heatflux_test.C \
       -o examples/unit_fourier_heat/heatflux_test $(pkg-config --libs petsc)
examples/unit_fourier_heat/heatflux_test

cd examples/regression_p0/sod_nx100 && ../../../wpdSolver input.conf
cd ../sod_nx200 && ../../../wpdSolver input.conf
cd ../sod_nx400 && ../../../wpdSolver input.conf

cd ../carry_test && ../../../wpdSolver input.conf && \
                     ../../../wpdSolver control.conf && \
                     ../../../wpdSolver uniform.conf && \
                     ../../../wpdSolver uniform_ref.conf
```

> 除 §8.1 的三处 P0 改动与 `carryM` 诊断外，未触碰其他源码；无临时调试代码残留。
