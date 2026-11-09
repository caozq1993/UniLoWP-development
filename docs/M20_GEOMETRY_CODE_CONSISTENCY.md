# M20 圆柱几何一致性与 WPD+MC / UGKWP 代码差异核查

日期：2026-11-01
对象：`cylinder_M20_Kn1_refined`（M=20，Kn=1，R_cyl=0.01 m，Tw=273 K）

两个版本：

| 标记 | 代码库 | 路径 | 可执行文件 |
|---|---|---|---|
| A（WPD+MC） | 当前工作区 | `/home/caozq/ugkwp-PETSc` | `wpdSolver` |
| B（UGKWP） | 参考版本 | `/home/caozq/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed(1)/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed` | `ugkwpPetsc` |

本文只核查，不修改代码。

---

## 1. 几何参数与尺寸规格

| 项目 | A（WPD+MC） | B（UGKWP） | 判定 |
|---|---|---|---|
| 网格文件 | `cylinder_100x150.msh` | `cylinder_100x150.msh` | 同名 |
| 网格文件 MD5 | `ea5ee97056da7007ebf973a14af7b7fc` | `ea5ee97056da7007ebf973a14af7b7fc` | **逐字节一致** |
| 网格生成器 MD5 | `e1e1b333527fe97817b09ffedd0baea1` | `e1e1b333527fe97817b09ffedd0baea1` | **逐字节一致** |
| 节点 / 四边形 / 边界边 | 15150 / 15000 / 300 | 15150 / 15000 / 300 | 一致 |
| 内半径 / 外半径 | 0.01 m / 0.1 m（1R–10R） | 0.01 m / 0.1 m | 一致 |
| 径向 / 周向单元 | 100 / 150 | 100 / 150 | 一致 |
| 径向步长 / 周向步长 | 0.0009 m / 2.4°（均匀，β=0） | 同 | 一致 |
| 物理组 | 1 cylinder、2 inlet、3 outlet | 同 | 一致 |
| 边界边归属 | 壁 150；inlet 92.4–267.6°（74）；outlet 其余（76） | 同一文件 | 一致 |
| `input.conf` 几何段 | `mesh.file`、R、nDOF、Kn、muRef、ρ∞、U∞、T∞、Tw、适应系数 | 同 | 一致 |
| REF 8 个文件 | 见下节 | 见下节 | **逐字节一致** |

REF 逐个 `cmp`：

```text
density_norm_UGKS.txt      identical
density_norm_UGKWP.txt     identical
pressure_norm_UGKS.txt     identical
pressure_norm_UGKWP.txt    identical
temperature_norm_UGKS.txt  identical
temperature_norm_UGKWP.txt identical
vx_norm_UGKS.txt           identical
vx_norm_UGKWP.txt          identical
```

结论：**几何参数、特征结构、尺寸规格完全一致，匹配是文件级的精确匹配，不是容差拟合。**
节点坐标以同一份文本、同一双精度数值给出；四边形连接关系、物理组编号/名称、
内外半径、径向/周向分辨率均来自同一个 `.msh` 文件，因此不存在坐标变换、
缩放、旋转或单位换算。

---

## 2. 为什么能“吻合”：匹配点与公差

### 2.1 匹配点

- **同一份网格文件**：A、B 的 `cylinder_100x150.msh` MD5 完全相同
  （`ea5ee97056da7007ebf973a14af7b7fc`），不是“重新生成后相似”，而是同一文件。
- **同一份生成器**：`tools/make_cylinder_mesh.py` MD5 完全相同
  （`e1e1b333527fe97817b09ffedd0baea1`）。即使重新生成，节点顺序、
  角度起点（首列单元中心 θ=1.2°）、内外环坐标也完全一样。
- **同一份 REF**：8 个 REF 表全部逐字节一致，比较目标没有差异。
- **同一套无量纲参数**：`Lref=R_cyl=0.01`、`Uref=sqrt(2RT∞)`、
  `ρref=ρ∞=8.585e-6`、`Tref=273` 在两个版本的 `input.conf` 与
  `plot_cylinder_stagline.py` 默认参数中均为同一数值。
- **同一组边界 patch**：壁面内圆、上游半圆 inlet、下游半圆 outlet，
  由同一物理组 1/2/3 划分。

### 2.2 公差

- 这里没有 CAD 装配公差或接触容差；几何“吻合”是**零公差**的文件同一性。
- 求解器内部唯一的几何容差是网格层用于并行面匹配的
  **坐标量化量子**（A：`identity quantum 1.000000e-06 m`，
  由网格尺度推导；B 的网格层为同一代码谱系）。
  它只影响 MPI 面身份匹配，不影响节点坐标、单元面积或物理组划分。
- 两版本的 `make_cylinder_mesh.py` 均为确定性输出，不含随机扰动，
  因此不存在“生成公差”。

---

## 3. 关键几何要素与“未标注调整”核查

### 3.1 一致的几何要素

| 要素 | 是否一致 | 说明 |
|---|---|---|
| 内圆半径 R_cyl | 是 | 0.01 m，壁面 150 条边 |
| 外圆半径 R_out | 是 | 0.1 m（10R） |
| 径向/周向分辨率 | 是 | 100×150 |
| 径向渐变 | 是 | β=0，均匀 |
| 周向起点/缝线 | 是 | 首列中心 1.2°，驻点列 178.8° |
| 物理组编号/名称 | 是 | cylinder/inlet/outlet/domain |
| 边界分区 | 是 | 上游半圆 inlet，下游半圆 outlet |
| REF 数据 | 是 | 8 文件逐字节一致 |
| 绘图 R 默认值 | 是 | `--R 0.01`，两版一致 |

### 3.2 已存在的“未标注/新增”几何与展示项

| 项 | 位置 | 性质 | 影响 |
|---|---|---|---|
| `cylinder_paper_64x110_r17.msh` | A 新增 | **新增几何**：R_out=0.17（17R）、110×64、径向渐变 β=3 | 仅用于边界/域尺寸审计；B 没有此网格；不影响原 10R 算例 |
| `input_domain_audit.conf` | A 新增 | 引用 17R 网格的审计配置 | 审计专用 |
| `plot_m20_fields.py` | A 新增 | 场图脚本，`R_CYL=0.01`、`xlim/ylim=±0.06`（6R） | 只影响显示取景，不改数据 |
| `plot_cylinder_stagline.py` | A/B 不同 | A 删除 `--units pinf`，固定 `p/(ρ∞U_ref²)`；A 用网格列原始值 | 只影响后处理，不改几何 |
| `input.conf` 的 `--units pinf` 注释 | A 修改 | 注释同步 | 无数值影响 |
| `limiter barthJespersen` | B 有，A 删除 | 数值格式差异（非几何） | 影响解，不影响网格 |

关键：**原始 10R 网格、REF、生成器、几何参数在两版之间没有任何改动。**
A 的 17R 网格是本次审计新增的“候选几何”，已在该审计文档中说明；
它不是对原算例的静默替换。

---

## 4. 几何一致但结果不同：同一网格的直接对比

A、B 使用同一份网格、同一 REF，但运行设置与代码不同：

| 项 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 配置 | `input_steady.conf` | `ugkwp.conf` / `input.conf` |
| ppc | 100 | 500（日志实测） |
| ranks | 8 | 16（`log.v2`；注释写 32） |
| endTime | 3e-4 s | 1.6248e-4 s |
| 输出时刻 | t=3e-4 | t=1.6248e-4 |
| 时间平均 | 无 | 有开关，本次为 0 |
| 限制器 | 加权 LSQ + 修正 Venkatakrishnan | `barthJespersen` |

同一外圈单元（r=9.95R，x=-0.0995 m，y=±0.00208 m，两列单元）：

| 版本/时刻 | rho*（两列） | T* | p* |
|---|---|---|---|
| B（UGKWP, t=1.6248e-4） | 0.995 / 1.017 | 1.71 / 4.62 | 0.85 / 2.35 |
| A（WPD+MC, t=3e-5） | 1.608 / 1.789 | 1.05 / 0.85 | 0.84 / 0.76 |
| A（WPD+MC, t=3e-4） | 1.663 / 1.828 | 1.73 / 0.92 | 1.44 / 0.84 |

整个外圈平均：

| 量 | B（t=1.6248e-4） | A（t=3e-5） | A（t=3e-4） |
|---|---|---|---|
| rho*（全圈） | 1.050 | — | 2.490 |
| rho* 上游 / 下游 | 1.025 / 1.076 | 1.677 / 1.091 | 2.038 / 2.942 |
| T* 上游 / 下游 | 5.64 / 17.89 | 1.00 / 1.21 | 1.76 / 18.60 |
| p* 上游 / 下游 | 2.89 / 9.31 | 0.84 / 0.65 | 1.83 / 25.70 |

结论：**几何完全一致并不保证解一致。** 同一网格下 B 的外圈密度保持在
1.0 附近（t=1.6248e-4）；A 在更早的 t=3e-5 外圈上游已是 1.677，
到 t=3e-4 抬到 2.038。边界单元的密度差是代码（波粒分解、边界分割、
粒子采样、限制器）与运行设置（ppc/ranks/endTime）的差异，不是几何差异。
A 的边界/域尺寸审计见 `M20_BOUNDARY_CONDITION_AUDIT.md`。

---

## 5. WPD+MC（A）与 UGKWP（B）代码差异

### 5.1 工程结构

| 维度 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 可执行文件 | `wpdSolver` | `ugkwpPetsc` |
| 源码布局 | `src/*.C`、`src/*.H`（模块化） | 根目录平铺 + `mesh/`、`particle/`、`field/` |
| 主程序 | `src/wpdSolver.C`（210 行） | `ugkwpPetsc.C`（220 行） |
| 求解器 | `solverState.C` 1077、`solverFlux.C` 674、`solverEvolution.C` 349、`solverIO.C` 974 | `macroSolver.C` 3323（单体） |
| 重构 | `reconstruction.C` 1057 + `.H` | 在 `macroSolver.C` 内 |
| 通量 | `wpdFlux.H` 452 | `gksFlux.H` 713 |
| 粒子 | `particleCloud.C` 1801 | `particle/particleCloud.C` |
| 网格 | `dmplexMesh.C` 1249 | `mesh/dmplexMesh.C` |

### 5.2 波粒分解与通量

| 项 | A（WPD+MC） | B（UGKWP） |
|---|---|---|
| 分解权重 | `A0=1-e^{-eta}`，`A1=1-(1+eta)e^{-eta}`，`eta=horizon*nu`（Eq.42） | 波账本 `theta_h=1-rho^p/rho`，`w^h=theta_h W` |
| 通量形式 | `waveFlux`：单态 L/R 半空间 `A0L F_L^+ + A0R F_R^- + A1 F_NS + b_t M_dt` | `gksWaveFluxSplit`：T/W 双态两次 `computeGksParts` + `freeFraction/emitWeight/integralWeights` |
| 权重来源 | 单元局部 `horizon*nu` | `nu*dt` 的 `freeFraction/emitWeight`（注释明言与论文不逐字符相同） |
| 边界分割 | `etaR=etaL`（保证 A0+e^{-eta}=1） | `theta_h` 波账本 |
| 粒子通量 | `crossedMass` + `sampleWPD`/`applySurvival` | `cloud.sample` + `cloud.evolve`（从 wave/wp 采样） |

### 5.3 重构与限制器

| 项 | A | B |
|---|---|---|
| 梯度 | 加权 LSQ，`w=1/|x_j-x_i|` | 无限制 Green-Gauss（`macroSolver.C:1429`） |
| 限制器 | 修正 Venkatakrishnan（`limiterZeta`） | `barthJespersen`/minmod/vanLeer/vanAlbada/mc/superbee/venkatakrishnan |
| 二阶采样 | `samplingOrder=2`，采样用同一套单元梯度 | 无 `samplingOrder` 开关 |
| 面状态 | `reconstruction.C` 的 `faceState`/`FacePack` | `macroSolver.C` 内 `exchangeFaceStates` |

### 5.4 粒子与边界

| 项 | A | B |
|---|---|---|
| 源项采样 | `sampleWPD(eta,nu,alpha,tot,...)`（Eq.67/75） | `sample(dt,step,wave,wp,nu)`（wave/wp 态） |
| 存活 | 独立 `applySurvival`（Eq.74） | 无独立函数（并入采样/通量权重） |
| 边界入流 | `injectInflow(dt,step,tot,eta)` | `injectInflow(dt,step,tot,wp,nu)` |
| 边界种类 | 增加 `periodic` | 无 `periodic` |
| 边界账本 | `bcWaveOut/bcPartOut` + `[bc-mass]` | 无 |
| 壁面诊断 | `WallDiag` + `_wall.csv`（CP/CF/CQ） | 无 |
| 真空/保正 | `repopulateVacuumCells`、`faceState` 真空回退、`thetaF` | `sanitise`/`vacuum` 分支，无独立回填函数 |

### 5.5 时间平均与输出

| 项 | A | B |
|---|---|---|
| 时间平均 | **无**（`macroSolver.H:142` 明确“not a time average”） | **有**：`timeAverage`、`timeAverageStart`、`accumulateTimeAverage`、`writeTimeAveragedState` |
| 稳态监控 | `checkSteady` | `checkSteady` |
| 输出 | 瞬时 `writeState`/`writeVTK`/`writeWallDiag` | 瞬时或时间平均 `writeState`/`writeVTK` |

这是与 Liu 2018 REF 对比口径最直接的差异：论文 REF 是时间平均定常解，
B 具备该能力，A 当前只输出瞬时场。

### 5.6 M20 配置差异

| 键 | A `input_steady.conf` | B `input.conf` |
|---|---|---|
| ppc | 100 | 500 |
| endTime | 3.0e-4 | 1.6248e-4 |
| writeInterval | 0 | 1.6248e-4 |
| steadyCheck/Tol | 1 / 2e-2 | 0 / 1e-4 |
| limiter | 无（默认加权 LSQ+VK） | `barthJespersen` |
| timeAverage | 无 | 0 |
| 输出 | `output/cyl_m20_steady.csv` | `output/cylinder_M20.csv` |

### 5.7 网格层差异

`mesh/dmplexMesh.C/.H`（B）与 `src/dmplexMesh.C/.H`（A）差异很小：

- A 删除了 `faceHashMap`/`centroidHash` 并行面哈希；
- 其余网格读取、几何量、物理组分类逻辑相同（diff 19/33 行）。

因此**几何解释不受影响**；差异只在并行面匹配实现。

---

## 6. 结论

1. **几何一致性：完全一致。** 10R 的 `cylinder_100x150.msh`、网格生成器、
   8 个 REF 文件均逐字节相同（MD5 已核对），R_cyl/R_out/100×150/
   物理组/边界分区/REF 均一致；无缩放、旋转、坐标变换或单位换算。
2. **匹配原因：同文件、同生成器、同 REF、同无量纲参数，公差为零。**
   求解器内部 1e-6 m 的面身份量子只用于并行匹配，不影响几何。
3. **未标注调整：** A 新增了 17R/64×110/β=3 的审计网格
   `cylinder_paper_64x110_r17.msh` 与对应配置；A 的场图取景 6R、
   后处理删除 `--units pinf`。原 10R 算例的几何没有被静默替换。
4. **几何一致不等于解一致。** 同一网格下 B（UGKWP）外圈 rho*≈1.05，
   A（WPD+MC）≈2.49（不同时刻/设置）；差异来自波粒分解、限制器、
   边界分割、粒子采样、时间平均与 ppc/ranks/endTime，需按
   `M20_BOUNDARY_CONDITION_AUDIT.md` 的口径继续验证。
5. **代码差异清单**见第 5 节；最关键的三个是：
   - 波粒权重：`theta_h`+双态通量（B） vs `A0/A1`+单态半空间（A）；
   - 重构：Green-Gauss+`barthJespersen`（B） vs 加权 LSQ+修正 VK（A）；
   - 时间平均：B 有、A 无。

---

## 7. 复核命令

```bash
A=/home/caozq/ugkwp-PETSc
B="/home/caozq/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed(1)/ugkwp-PETSc-5dd06c6aafa3b95ffcdb86b360b2896f19eef4ed"

cmp "$A/examples/cylinder_M20_Kn1_refined/cylinder_100x150.msh" \
    "$B/examples/cylinder_M20_Kn1_refined/cylinder_100x150.msh"
md5sum "$A/examples/cylinder_M20_Kn1_refined/REF/"*.txt \
       "$B/examples/cylinder_M20_Kn1_refined/REF/"*.txt
md5sum "$A/tools/make_cylinder_mesh.py" "$B/tools/make_cylinder_mesh.py"

diff -u "$B/input.conf" \
        "$A/examples/cylinder_M20_Kn1_refined/input.conf"
diff -u "$B/gksFlux.H" "$A/src/wpdFlux.H" | grep -c '^[-+]'
diff -u "$B/macroSolver.C" "$A/src/solverFlux.C" | grep -c '^[-+]'
```
