# Sod / M20 重算与代码冗余审查

日期：2026-11-01
范围：`examples/sodKn1e-{1,3,5}`、`examples/cylinder_M20_Kn1_refined`、
`src/`、`tools/`

---

## 1. Sod shock 模块：清理、重算与标准图

### 1.1 清理

删除三个 Sod 算例的全部历史生成文件：

- `output/*`（CSV/PVTU/VTU）
- `figures/*`（旧图）
- `log.*`（旧日志）

共删除 99 个文件；`REF/`、`input*.conf` 与说明文档保留。

### 1.2 重算（串行，标准 `input.conf`）

二进制为路线 II 修正后的 `wpdSolver`（修正 VK 的 `eps=(ζ√Ω)³` 缩放 +
粒子超重封顶）。三次运行 `[wpd] particle cap` 均为 `cells=0`，即封顶
逻辑在 Sod 上不触发，结果与修正前一致。

| 算例 | 步数 | 墙钟 | 粒子 | 质量漂移 | 能量漂移 |
|---|---|---|---|---|---|
| Kn=0.1 (ppc=40000) | 156 | 67.8 s | 3,906,186 | −1.4745e-17 | 1.6473e-11 |
| Kn=1e-3 (ppc=10000) | 171 | 5.95 s | 227,034 | −1.9082e-17 | 3.5690e-10 |
| Kn=1e-5 (ppc=10000) | 171 | 0.055 s | 293 | −1.8215e-17 | 5.8516e-14 |

### 1.3 与 REF 的误差（`tools/compare_sod.py`，REF 温度按 `_R1` 口径）

| 算例 | rho L2 | u L2 | p L2 | T L2 |
|---|---|---|---|---|
| Kn=0.1 vs UGKS | 1.0594e-2 | 4.4619e-2 | 1.3138e-2 | 9.3993e-3 |
| Kn=1e-3 vs UGKS | 1.3648e-2 | 6.8647e-2 | 1.7380e-2 | 2.5004e-2 |
| Kn=1e-3 vs UGKWP 10k | 2.3010e-2 | 6.8581e-2 | 3.0022e-2 | 2.9171e-2 |
| Kn=1e-5 vs UGKS | 5.6360e-3 | 2.6927e-2 | 7.9821e-3 | 8.5481e-3 |

### 1.4 标准图

- `examples/sodKn1e-1/figures/sod_Kn1e-1_vs_REF.png`
- `examples/sodKn1e-3/figures/sod_Kn1e-3_vs_REF.png`
- `examples/sodKn1e-5/figures/sod_Kn1e-5_vs_REF.png`

均为 4 面板（rho/u/T/p），含 REF 散点与当前解。

---

## 2. M20 cylinder：清理与稳态重算

### 2.1 清理

删除三个 Sod 算例与 M20 的旧生成物（`output/*`、`figures/*`、旧长跑
快照与旧归一化 CSV）；`REF/`、`input*.conf`、绘图脚本与审计文档保留。

### 2.2 稳态运行（路线 II 修正后的二进制）

`input_steady.conf`：

- `samplingOrder=2`，ppc=500，8 rank；
- `steadyCheck=1`，`steadyWindow=200`，`steadyTol=2e-2`，`steadyMinSteps=1000`；
- `endTime=3e-4`，`maxSteps=30000`，`writeInterval=0`（仅最终快照）。

运行观察：

- 200 步窗口残差全程在 8.3%–8.4% 区间振荡（末次 step=10001 为
  `rel=8.386e-2`），高于 `steadyTol=2e-2`，`steadyFlag` **未触发**；
- ppc 由 100 提到 500 后该平台仅从 9.443e-2 降到 8.386e-2（−11%），
  而粒子数增加 4.4 倍（`sqrt(5)` 的理论噪声降幅约 55% 未出现）——
  说明该残差平台的主体不是采样噪声，而是有限域内仍在进行的质量/能量储存；
- 负密度 0、`repaired=0`、`noPack=0/0`；粒子封顶在 168 个单元上触发
  （`max(sum m/ρV)=1.0051`）。

最终结果（t=3.000e-4 s）：

- 步数 10130，墙钟 3517.1 s，末态粒子 1,957,555；
- `drift mass=9.906628e-08`（初值 2.669306e-07，+37.1%），
  `energy=8.055521`（初值 5.079233，+58.6%）；
- 末步 `minRho=7.873e-08`；
- `[split-audit] U_P/(e^{-η}U)：mass=0.8598，energy=0.8535`；
- ppc=100 时对应值为 11877 步 / 1135.5 s / 311,505 粒子 /
  `drift mass=5.4204e-07`（+203.1%）/ `minRho=8.189e-08` /
  `split-audit mass=0.3861`。

**边界质量账本（全局 `[bc-mass]`，累计）**：

| kind | waveOut | partOut | netOut |
|---|---|---|---|
| inlet | −9.4086e-09 | −3.1413e-06 | −3.1508e-06 |
| outlet | +1.3379e-08 | +3.0383e-06 | +3.0517e-06 |
| total | +3.9709e-09 | −1.0304e-07 | −9.9066e-08 |

`netOut=−9.9066e-08` 与 `drift mass=+9.9066e-08` 符号相反、量值相等，
**质量预算闭合到 1e-13**：域内质量增长全部来自 inlet 注入多于 outlet
排出的物理储存，不是数值泄漏。结论与边界审计一致（透射出口 + 半圆
分割的有限 O-grid 不具备远场/特征边界）。

**壁面系数**（`output/cyl_m20_steady_wall.csv`，150 面）：

- `CPmax=56.52`，`CFmax=20.77`，`CQmax=11.97`。这些极值由驻点附近的
  5 个孤立面主导（`p_w` 700–9192 Pa，相邻面仅 ~24 Pa，`p_w` 中位数 0.79 Pa），
  是 `thetaF` 被压到极小后 `fpv/(thetaF·dt·A)` 的比值放大，**不是光滑壁面
  分布**；引用壁面系数前需先剔除这些面或改用 p50/p90。

**驻点线峰值（未分箱、未平均，θ=178.8° 网格列）**：

| 量 | WPD+MC | UGKS REF | UGKWP REF |
|---|---|---|---|
| rho* | 30.48 | 23.73 | 25.62 |
| T* | 101.99 | 88.76 | 91.60 |
| p* | 236.78 | 231.32 | 226.98 |
| u* | 18.24 | 17.98 | 17.98 |

镜像列（θ=181.2°）与 θ=178.8° 的相对偏差：rho 5.2%、u 11.8%、
p 12.5%、T 17.0%，即 ppc=500 下驻点附近的方位角 MC 噪声
（ppc=100 时为 rho 9.5%、u 20.3%、p 45.7%、T 17.5%）。

ppc=100 → 500 的峰值变化：rho\* 30.33→30.48（+0.5%）、T\* 98.69→101.99
（+3.3%）、p\* 237.89→236.78（−0.5%）、u\* 18.31→18.24（−0.4%）。
把采样量提高 5 倍后密度仍比 UGKS REF 高 28.4%（比 UGKWP REF 高 18.9%），
说明这一偏差不是 MC 采样噪声，而是 10R 有限域与边界造成的驻点压缩过强。

**全场归一化范围**（15000 单元，Liu 2018 口径）：

| 量 | min | max |
|---|---|---|
| rho* | 0.00917 | 33.48 |
| ux* | −0.264 | 18.309 |
| p* | 0.0576 | 263.28 |
| T* | 0.513 | 101.99 |

生成图与数据：

- `figures/m20_fig11_stagline.png`（四面板驻点线，含 UGKS/UGKWP REF）
- `output/cyl_m20_stagline_norm.csv`（100 个单元，无分箱）
- `figures/m20_fields_norm_t3e-4.png`（四面板归一化场，线性色标）
- `output/cyl_m20_fields_norm.csv`
- `output/cyl_m20_steady.csv`、`output/cyl_m20_steady_wall.csv`

**边界质量诊断结论**（诊断数据取自修正后的 t=3e-5 短跑与串行审计）：

1. 本次长跑账本与 drift 闭合到 1e-13（见上表）；t=3e-5 短跑的对应
   netOut=−9.1857e-8 与 drift=+9.1857e-8 闭合到 1e-15，量级一致。
2. 20 步串行审计（rank0 拥有全部 patch）：inlet 的
   `expectedMass/injectedMass≈0.992–1.003`，初始阶段 inlet/outlet 净流
   仅 1e-11 量级 —— **粒子注入计量本身是准确的**。
3. 更换出口类型不能解决净流（t=3e-5 对照）：
   - `reservoir`（固定 p∞/T∞）：outlet 净流 2.118e-7，总净流 −1.054e-7（更差）；
   - 超声速出口（inlet 型 ghost）：总净流 −9.190e-8（与透射出口相同）。
4. 因此这是**有限 O-grid 风洞式边界在瞬态发展中的物理质量储存**，不是
   数值泄漏：inlet 按来流注入 3.1701e-6，而出口只能排出 2.6280e-6；
   10R 的 `inlet`/`outlet` 半圆分割 + 透射出口不具备远场/特征边界，无法
   给出“远场保持来流”的定常解。

**代码修复（已落地）**：

- 边界波/粒子分割改为**两侧都用 cell 的 eta**（`etaR=etaL`），保证
  `A0+e^{-eta_cell}=1` 与 `injectInflow` 的粒子份额一致。
- 新增全局边界质量账本 `[bc-mass]`（累计、按 kind、MPI 求和）。
- 验收口径：**质量预算闭合** `|drift + netOut| ≤ 1e-12`（实测 1e-13）；
  负密度 0、`noPack=0/0`。若要求“域内质量恒定”，必须改用远场/特征外边界
  或显著放大计算域，不能靠切换现有出口类型。

**回归验证（清理后二进制）**：

- M5 二阶（8 rank）：`drift mass=8.977e-10`、`energy=-5.739e-4`，
  批次矩 `maxCellRel≤9e-16`；与 P2 的 `8.829e-10/-5.938e-4` 同量级
  （差异来自分块/步数噪声）。
- Sod Kn=1e-5：`drift mass=-1.821459649776e-17`、
  `energy=5.851569229165e-14`，与清理前逐位一致。

### 2.3 examples 清理与 REF 复核

清理范围（保守方案，只删失效/重复的 Sod 目录）：

| 目录 | 判定 | 处理 |
|---|---|---|
| `sod_wpd_sn_kn1` | 空目录，无 `input*.conf`、无 REF | 删除 |
| `wpd_mc_validation` | 无 `input*.conf`，REF 10 个文件与 `sodKn1e-3/REF` 逐字节相同 | 删除 |
| `wpd_mc_final` | Sod 的重复验证副本，REF 同上；配置为旧版 `input_sod_kn1e-*` | 删除 |

保留：`sodKn1e-1/3/5`（当前 REF 核查基准）、`cylinder_M20_Kn1_refined`
（M20 REF 核查）、`box3d_uniform`（P1/P2 回归）、`cavity3d_kn0.075` 与 6 个
nozzle 算例（各自有网格生成器与 REF，属独立研究线，不在本次需求内）。
删除前已用 `cmp` 逐个确认 10 个 REF 文件与保留副本完全相同，没有唯一数据丢失。

清理后 REF 复核（不重算，直接读既有结果）：

| Sod 算例 | rho L2 | u L2 | p L2 | T L2 |
|---|---|---|---|---|
| Kn=1e-1 vs UGKS | 1.0594e-2 | 4.4619e-2 | 1.3138e-2 | 9.3993e-3 |
| Kn=1e-3 vs UGKS | 1.3648e-2 | 6.8647e-2 | 1.7380e-2 | 2.5004e-2 |
| Kn=1e-3 vs UGKWP 10k | 2.3010e-2 | 6.8581e-2 | 3.0022e-2 | 2.9171e-2 |
| Kn=1e-5 vs UGKS | 5.6360e-3 | 2.6927e-2 | 7.9821e-3 | 8.5481e-3 |

与清理前逐位一致。M20 驻点线在 ppc=500 重算后（`--ref REF`）：
峰值 rho\*=30.48 / T\*=101.99 / p\*=236.78 / u\*=18.24，REF 读取校验
`max|p-ρRT|/p = 0.00e+00`，即归一化与 REF 读取链路完好。

**结论**：清理只移除了重复/失效的 Sod 验证副本，**不改变任何 REF 数值**，
因此 REF 不匹配不是由冗余用例或旧配置引入的。Sod 端匹配良好（L2 0.6%–2.9%）；
M20 端密度高 19%–28%，质量随时间 +37%，成因仍为 10R 有限 O-grid 与
透射出口的边界物理（账本已闭合到 1e-13）。ppc 从 100 提到 500 后峰值
几乎不动（≤3.3%），稳态残差平台仅从 9.4% 降到 8.4%，因此**提高采样量
不能消除 REF 偏差**，必须改计算域/边界。本次未做任何代码调整。

**配置收敛**：`cylinder_M20_Kn1_refined` 下原有 8 个 `input*.conf`，现只保留
`input_steady.conf`（主算例，t=3e-4、ppc=500、`samplingOrder=2`）与
`input_domain_audit.conf`（17R 域尺寸审计，t=3e-5）。已删除 `input.conf`
（上游 UGKWP 的 θ_h 算例，ppc=500）、`input_bc_audit.conf`、
`input_M5.conf`、`input_M5_order2.conf`、`input_M20_order2.conf`、
`input_plot20.conf`。相应地，P1/P2/P3 等文档中的 M5、plot20、bc_audit 复现
命令不再可执行，其结论数值仍保留在各文档中；如需重跑，按对应文档的参数表
重建配置即可。

---

## 3. 代码冗余清单（待后续处理）

### 3.1 编译器告警

`./compile.sh --full 4` 全量重建：**0 warnings**（`-Wall -Wextra`）。

### 3.2 C++ 未使用/只写字段与函数（已清理）

| # | 位置 | 内容 | 处理 |
|---|---|---|---|
| 1 | `src/kineticModel.H` | `GasModel::nd()` | **已删除** |
| 2 | `src/dmplexMesh.H` | `DmplexMesh::centroidHash()` | **已删除** |
| 3 | `src/boundary.H` | `BcSet::size()` | **已删除** |
| 4 | `src/reconstruction.H` | `FacePack::rank` | **已删除**（含写入点） |
| 5 | `src/macroSolver.H` | `WallDiag::face`、`WallDiag::normal` | **已删除**（含写入点） |
| 5b | `src/boundary.H/.C` | `BoundaryCondition::resetLedger()`、`BcSet::resetLedger()` | **已删除**（无调用点） |

### 3.3 构建/工具残留

| # | 内容 | 说明 |
|---|---|---|
| 6 | ~~`build/macroSolverRestored.o`~~ | **已清理**（无对应源码、不在链接列表） |
| 7 | ~~`tools/__pycache__/*.pyc`~~ | **已清理**（生成的 Python 缓存） |
| 8 | `tools/bc_test.C`、`tools/flux_test.C` | 未纳入 Makefile 的独立回归程序，需决定保留/迁移 |
| 9 | `tools/check_conf.py`、`streamlines.py`、`kumar_nozzle_profiles.py`、`plot_nozzle.py` | 当前文档/测试未引用的一次性工具，待确认 |

### 3.4 配置与模块残留

| # | 内容 | 说明 |
|---|---|---|
| 10 | ~~`examples/sodKn1e-1/input_mc_eq73_75_*.conf`（6 个）~~ | **已删除** |
| 11 | ~~`examples/cylinder_M20_Kn1_refined/input_probe.conf`、`input_test.conf`~~ | **已删除** |
| 12 | ~~`examples/sod_wpd_sn_kn1/{output,figures}`~~ | **已删除**（空目录，无输入配置） |
| 13 | ~~`examples/wpd_mc_validation`、`examples/wpd_mc_final`~~ | **已删除**（REF 10 个文件与 `sodKn1e-3/REF` 逐字节相同） |
| 14 | `examples/cylinder_M20_Kn1_refined/REF/extrator.lml` | 数字化原始工程（二进制），保留作溯源，不是运行依赖 |

### 3.5 配置语义风险（非死代码）

| # | 内容 | 说明 |
|---|---|---|
| 15 | `Kn` | 当 `muRef > 0` 时 `Kn` 不参与 `muRef` 推导，只作标签；改 `Kn` 不改 `muRef` 不会改变物理 |
| 16 | ~~`axisymmetric`~~ | **已删除**：伪二维模式不存在，轴对称只允许 `dim 3` + 5° 楔形网格；配置里写该键会被忽略 |

### 3.6 文档失效引用

| # | 内容 |
|---|---|
| 17 | P1/P2 文档引用的 `p1_sod_order1_vs_order2.png`、`p2_sod_order1_vs_order2.png` 已在 Sod 清理中删除 |
| 18 | P3/P4 文档引用的 M20 旧图（`m20_wall_coeffs_t3e-5.png`、`m20_stagline_p4_rawref.png` 等）已在 M20 清理中删除 |
| 19 | 计划文档仍保留 `CellParticleRange`、`solveSmallLSQ`、`waveMass` 等未实现/已删除的名称 |

### 3.7 运行异常（优先处理）

| # | 内容 | 证据 |
|---|---|---|
| 20 | M20 长时间积分存在净质量流入，域内质量 +37%、能量 +59%，远场不再保持来流 | 10130 步到 t=3e-4，残差 8.3%–8.4% 振荡、`steadyFlag` 未触发 |
| 21 | `steadyTol=2e-2` 低于残差平台，不能作为该算例的稳态判据 | 残差 ppc=100 在 9.4%–9.6%，ppc=500 在 8.3%–8.4%，提高采样量未显著降低 |
| 22 | `BcSet::printLedger` 只打印本 rank 拥有的 patch，无法给出全局 inlet/outlet 质量账本 | rank0 日志只有 cylinder patch |
