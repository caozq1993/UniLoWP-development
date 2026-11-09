# M20 驻点线空间分箱与 REF 偏差专项核对

日期：2026-11-01
REF 来源：Liu, Zhu & Xu, *Unified Gas-kinetic Wave-Particle methods I*,
arXiv/Phys. Fluids 2018，Fig. 11（M=20, Kn=1）与第 4.3 节。

状态：第 1–4 节为核对与方案（未改动代码）；第 5 节的修正已于
2026-11-01 实施，实施内容与验证见第 7 节。

---

## 1. 空间分箱平均：定义、原理与标准表述

### 1.1 定义

空间分箱平均（spatial bin averaging / binned averaging）是把一条线、一个
平面或一个区域划分为若干 bin，把落在同一 bin 内的样本（单元中心值或
模拟粒子）做加权平均，得到该 bin 的代表值：

```text
q̄_b = Σ_{i∈b} w_i q_i / Σ_{i∈b} w_i
N_b  = Σ_{i∈b} w_i
se_b = s_b / sqrt(N_eff)
```

- `w_i`：单元面积/体积、粒子数、或样本数；对单元中心数据，面积/体积
  加权可消除拉伸网格的偏置；
- `N_b`：有效样本数；必须随曲线一起报告，否则无法判断噪声；
- 空 bin：跳过或标记，不应在无样本区间内插出“假平滑”；
- bin 坐标：应使用样本的实际线坐标（如 x 或 s）的加权均值，而不是
  用 bin 索引反推；
- 标准误差 `se_b` 用于判断 bin 平均是否真的降低了噪声。

### 1.2 标准表述与应用场景

- DSMC/粒子方法文献中常称 **binning / sampling bins / binned averages**；
  沿线的剖面提取称 **line binning / profile averaging**；
  轴对称流中按周向平均称 **azimuthal (circumferential) averaging**。
- 与 **time averaging / ensemble averaging** 不同：空间分箱降低的是
  空间样本噪声；时间平均降低的是时间统计噪声。两者不能互相替代。
- 在 UGKS/UGKWP 类论文中，定常剖面的标准做法是**时间平均**：
  Liu 2018 第 4.3 节明确写 “including the averaging procedure”，
  Fig. 14 给出 “averaged number of simulation particle per cell”。
  因此该文的 REF 曲线是**时间平均后的定常剖面**，不是空间分箱平均。
- 空间分箱常见于：DSMC 剖面提取、粒子云统计、轴对称流周向平均、
  实验/数值数据的等宽 bin 比较；它适合“从噪声样本估计平滑剖面”，
  但会改变激波/峰值附近的形状，必须报告 bin 宽度与样本数。

---

## 2. Liu 2018 Fig. 11 的 REF 事实

第 4.3 节（PDF 第 22 页）与 Fig. 11（PDF 第 35 页）：

页面截图：`figures/liu2018_Fig11_p35.png`（用于逐面板核对）。

- 算例：M=20, Kn=1（相对圆柱半径）；
- 物理网格：**64 cells azimuth × 110 cells radial**；
- 无量纲化：`Lref=R`，`Uref=sqrt(2 R T∞)`，`tref=Lref/Uref`，
  `ρref=ρ∞`，`Tref=T∞`；
- UGKWP 解为**时间平均**后的定常解（“including the averaging procedure”）；
- Fig. 11 四个面板：Density、X velocity、Pressure、Temperature，
  横轴 x（x/R），density 面板为 −4..−1，其余为 −10..0；
- 远场应为：`ρ*=1`、`u*=U∞/sqrt(2RT∞)=18.26`、`T*=1`、
  `p*=p/(ρ∞U_ref²)=0.5`（由壁面 `p*/(ρ*T*)=0.489/0.497≈0.5` 判定）。

> 关键：仓库的 `cylinder_100x150.msh` 是论文中 **Kn=10^-4** 算例的网格；
> Kn=1 的 REF 来自 64×110 网格。当前 M20/Kn=1 算例用 100×150 网格，
> 与 REF 的物理离散不一致。

### 2.1 仓库 REF 文件与论文的对比

| 量 | 论文远场 | UGKS 文件远场 | UGKWP 文件远场 | 偏差（文件−论文） |
|---|---|---|---|---|
| ρ/ρ∞ | 1 | 0.872 | 0.873 | −0.127 |
| u/U_ref | 18.26 | 17.978 | 17.978 | −0.28 |
| p/(ρ∞U_ref²) | 0.5 | 3.273 | 3.032 | +2.77 / +2.53 |
| T/T∞ | 1 | 6.120 | 5.937 | +5.12 / +4.94 |

| 量 | 论文峰值 | UGKS 峰值 | UGKWP 峰值 |
|---|---|---|---|
| ρ/ρ∞ | ≈25 | 23.73 | 25.62 |
| p* | ≈230 | 231.32 | 226.98 |
| T/T∞ | ≈90 | 88.76 | 91.60 |
| u* | 18.26（远场） | 17.98 | 17.98 |

- 峰值与论文 Fig. 11 基本一致；**远场存在面板相关的基线偏移**，
  尤其 p 与 T。这不是归一化公式差异，而是**数字化基线/坐标校准误差**。
- 壁面 `p*/(ρ*T*)=0.489/0.497` 证明压力轴就是 `p/(ρ∞U_ref²)`；
  P4 工具的压力基准**是正确的**，不需要改成 `p/p∞`。
- density 文件的 x 范围 −3.95..−1.07 与论文 density 面板 −4..−1 一致，
  不是“代码截断”。

---

## 3. 代码分箱环节逐项核对（以下为修改前实现）

### 3.1 `plot_cylinder_stagline.py`

| 环节 | 当前实现 | 问题 | 影响 |
|---|---|---|---|
| 分箱边界 | `nbin=30`，`dr=(r_out-R)/30`；`key=round(r/(0.5*dr))` | 实际 bin 数约 **61**，bin 宽是 `0.5*dr`；名义 `nbin` 与实际不符 | 图例/文档误标；bin 宽偏小 |
| 样本归属 | 按 `r=sqrt(x²+y²)` 归入径向 bin | 沿角向带 `|theta-pi|<0.06` 选样本；不是按 x 归箱 | 与 REF 的 x 坐标口径不同 |
| 坐标投影 | `xx=-ks*0.5*dr/R`，即用 **径向 bin 索引**反推 x/R | 忽略样本的 `x=-r cos(delta_theta)`；最大偏差约 0.018R | 激波梯度处曲线左/右移 |
| 加权平均 | `yy=mean(pr[k])`，等权 | O-grid 单元面积随 r 变化；未按面积/体积加权 | 偏向内侧样本，峰值/梯度偏移 |
| 角度带 | 固定 **0.06 rad** | 物理带宽随 r 增大（r=0.1 时 ±0.006 m=±0.6R） | 远场/激波曲率被过度平滑 |
| 空箱 | 只取 `ks` 中出现的 bin | 无空箱，但单样本 bin 也进入曲线；无样本数 | 噪声被误认为数据 |
| REF 重叠 | 每字段各自 x 范围，重叠区算 dev | rho 只有 19/61 个重叠点 | rho 的 66%/73% dev 不代表全曲线 |
| 压力基准 | `p/(rho_inf U_ref^2)` | 与论文一致（壁面比 0.5 验证） | 正确 |

### 3.2 `plot_m20_fields.py`（驻点线）

| 环节 | 当前实现 | 问题 |
|---|---|---|
| 分箱边界 | `bins=linspace(xr.min(),xr.max(),90)`，`digitize` | `idx==len(bins)` 的最后一个 bin 未被 `range(1,len(bins))` 收录（off-by-one） |
| 样本归属 | `|y|<2e-3, x<0, x>-0.08` | 恒定物理带宽；但 **x>-0.08 截掉 8R–9.5R 的 12%** |
| 加权 | `mean`，等权；`mm.sum()<2` 跳过 | 无面积权重；单/双样本 bin 噪声大 |
| 坐标 | 直接用 `x/R` | 正确，无投影问题 |
| 场图 | `tricontourf` 插值 | 插值平滑，不是原始单元值 |
| 色标 | p `0..80`、T `1..60` | 当前长时场 p 42% 超上限、T 9.6% 超上限（显示截断，非数据错误） |

### 3.3 `compare_sod.py`

- 不做分箱，直接 `ax.plot(x, val)`；无时间/空间平均；正确。
- Sod 噪声代理 0.62%，与 `1/sqrt(40000)=0.50%` 一致。

---

## 4. M20 与 REF 不匹配的偏差归因

按贡献排序：

1. **REF 数字化基线偏移（首要）**
   - p 远场 3.03/3.27 vs 0.5；T 6.12/5.94 vs 1；rho 0.87 vs 1；
     u 17.98 vs 18.26。峰值却与论文一致，说明是面板基线校准问题。
   - 这会让 T/p 在全曲线上的相对偏差被远场放大（尤其 T 差 5 个单位）。

2. **当前解本身不是定常/来流状态**
   - t=3e-4 快照：`rho*` 中位数 3.05、`p*` 中位数 74.4、`T*` 中位数 29.7；
     远场已明显增压，不是 REF 的来流。
   - 该长时状态受有限 O-grid 边界质量储存影响（见 `[bc-mass]` 账本），
     不能作为定常解与 REF 对比。

3. **时间平均 vs 瞬时**
   - 论文 UGKWP 曲线是**时间平均**的定常解；当前解是瞬时快照，
     且按要求不做时间平均。空间分箱只能压低部分噪声，不能替代时间平均。

4. **网格不一致**
   - 论文 Kn=1 用 64×110；当前用 100×150（论文 Kn=1e-4 的网格）。
     会改变激波/温度峰值与分辨率。

5. **分箱/投影/加权问题（次要但可修）**
   - 名义 30 bin 实际 ~61；按 r 而非 x；用 bin 索引反推 x；
     等权而非面积权重；固定角向带；rho REF 只在 −4..−1；
     `plot_m20_fields` 的 x>-0.08 截断与最后一箱 off-by-one。

---

## 5. 可落地修正方案（分箱部分已于 2026-11-01 实施）

### 5.1 REF 数据

1. **优先重新数字化 Fig. 11**：按四个面板各自的坐标轴做轴校准，
   写入前验证远场 `ρ*=1`、`u*=18.26`、`p*=0.5`、`T*=1`，
   并与峰值（ρ≈25、p≈230、T≈90）对齐；壁面 `p*/(ρ*T*)=0.5`。
2. 若暂时不能重数字化，可在**副本**上使用面板常数偏移：
   `p−2.53~2.77`、`T−4.94~5.12`、`ρ+0.127`、`u+0.28`；
   原始文件不改，偏移表写入 manifest，绘图工具读取 manifest。
3. 不要改 P4 工具的压力基准：`p/(ρ∞U_ref²)` 已被壁面 0.5 验证为正确。

### 5.2 物理算例

1. 用论文的 **64×110** 网格重跑 Kn=1（`make_cylinder_mesh.py` 生成
   nr=110, nt=64），或明确记录 100×150 与 REF 网格不同。
2. 稳态对比前先解决有限域增压：改用远场/特征外边界或显著放大计算域；
   确认远场 `ρ*≈1`、`p*≈0.5`、`T*≈1` 后再与 REF 比较。
3. 时间平均：若允许，按论文做法在定常后做时间平均；若坚持不平均，
   则改用“瞬时曲线 + 噪声带”与 REF 比较，不要求逐点重合。

### 5.3 分箱实现

1. 采用**恒定物理 y 带**（如 `|y| ≤ 0.5 Δy`）或单列单元，而不是固定
   角度带；沿 x 直接分箱。
2. bin 边界用 `linspace(R, r_max, nbin+1)`；`key=floor((r-R)/dr)`；
   实际 bin 数 = `nbin`；最后一箱包含右边界。
3. 使用**面积/体积加权**：`q̄_b=Σ A_i q_i / Σ A_i`；同时输出 `N_b`。
4. 横坐标用样本实际 `x`（或加权 `x`），不要用 `-r_bin` 反推。
5. 跳过空箱；单样本箱标记；不做跨空箱的假插值。
6. 曲线扩展到 −10R；`plot_m20_fields` 去掉 `x>-0.08` 截断，修正
   `digitize` 的最后一箱。
7. 色标按数据分位数自动设置（当前 p 至少到 600、T 到 110），
   或明确标注 clipping。

---

## 6. 校验方法

1. **均匀来流测试**：对均匀场做同样分箱，所有 bin 必须返回
   `ρ*=1`、`u*=18.26`、`p*=0.5`、`T*=1`（零误差）。
2. **线性剖面测试**：构造 `q(x)=a+bx`，面积加权 bin 均值应等于
   箱中心线值；对比等权平均，量化 O-grid 偏置。
3. **REF 自检**：远场、峰值、壁面 `p*/(ρ*T*)=0.5`；
   与 Fig. 11 逐面板目视/数字化对齐。
4. **网格/时间一致性**：64×110 vs 100×150 的剖面差异；
   瞬时 vs 时间平均的噪声带；确认差异在可解释范围内。
5. **守恒/热力学**：`p=ρRT`、质量/动量/能量账本、`[bc-mass]` 闭合。
6. **样本数**：每个 bin 的 `N_b` 与 `se_b`；确认 bin 平均的降噪倍数
   与 `sqrt(N_eff)` 一致。

**复现命令**：

```bash
# 论文页面
pdftoppm -f 35 -l 35 -r 200 -png "<Liu2018.pdf>" /tmp/liu_fig35
# 分箱对比
python3 examples/cylinder_M20_Kn1_refined/plot_m20_fields.py \
  examples/cylinder_M20_Kn1_refined/output/cyl_m20_steady.csv t3e-4
```

---

## 7. 实施与验证记录（2026-11-01）

### 7.1 删除的手动分箱设置

| 位置 | 删除项 |
|---|---|
| `tools/plot_cylinder_stagline.py` | `nbin=30`、`halfwidth=0.06`、径向 `dr`、`key=round(r/(0.5*dr))`、`np.mean(pr[k])`、`xx=-ks*0.5*dr` |
| `examples/cylinder_M20_Kn1_refined/plot_m20_fields.py` | `bins=linspace(xr.min(),xr.max(),90)`、`np.digitize`、`idx==k` 均值、`|y|<2e-3`、`x>-0.08` 窗口 |

`plot_m20_fields.py` 的驻点线面板整体删除，改由
`tools/plot_cylinder_stagline.py` 输出论文 Fig. 11 形式的四面板；
`plot_m20_fields.py` 只保留场图。

### 7.2 替换后的采样方式

- 驻点线 = **网格方位角最接近 180° 的那一列单元**（本网格 178.800°），
  每个径向层取 1 个单元中心值，共 **100 个样本**；
- 不做分箱、不做平均、不做插值、不做平滑；
- 横坐标用单元实际 `x/R_cyl`，不用 bin 索引反推；
- 镜像列（181.200°，同一 `x`）只用于校验，不参与绘图。

### 7.3 归一化（严格按 Liu 2018 第 4.3 节）

```text
x* = x/R_cyl,  y* = y/R_cyl
rho* = rho/rho_inf
T*   = T/T_inf
u*   = u_x/U_ref,          U_ref = sqrt(2 R_gas T_inf)
p*   = p/(rho_inf U_ref^2)
```

常数：`R_gas=208.132`、`T_inf=273`、`rho_inf=8.585e-6`、`U_inf=6155.17`，
得到 `U_ref=337.105432`、`U_inf/U_ref=18.258887`、
`p_inf/(rho_inf U_ref^2)=0.500000`。
均匀来流代入上式得到 `rho*=1`、`u*=18.258887`、`p*=0.5`、`T*=1`（精确）。

坐标范围与 Fig. 11 一致：Density `x∈[-4,-1]、y∈[0,25]`；
X velocity `x∈[-10,0]、y∈[0,20]`；Pressure `x∈[-10,0]、y∈[0,250]`；
Temperature `x∈[-10,0]、y∈[0,100]`。

REF 仍按 P4 策略**原始读取**，不做任何换算；运行前后
`REF/*.txt` 的 md5 完全一致（8 个文件）。

### 7.4 重新生成的数据与图

| 文件 | 内容 |
|---|---|
| `output/cyl_m20_stagline_norm.csv` | 100 行，`x_over_R,rho_star,ux_star,p_star,T_star` |
| `output/cyl_m20_fields_norm.csv` | 15000 行，`x_over_R,y_over_R,rho_star,ux_star,p_star,T_star` |
| `figures/m20_fig11_stagline.png` | Fig. 11 形式四面板（当前解 + UGKS/UGKWP 原始 REF） |
| `figures/m20_fields_norm_t3e-4.png` | 场图（论文单位；色标取数据最小/最大，无手动截断） |

旧的分箱产物 `m20_fields_t3e-4.png`、`m20_stagline_t3e-4.png`、
`m20_stagline_t3e-4_rawref.png`、`m20_stagline_raw_vs_binned.png`、
`m20_stagline_band_sensitivity.png` 已删除。

### 7.5 验证结果

```text
profile rows 100, fields 5, NaN 0, x/R monotone True, x/R [-9.951,-1.045]
p-rhoRT max rel (15000 cells) = 0.0

panel pts  min      max     超出论文轴范围
rho  33   2.579    30.873   1 点 (3.0%)
u   100  -0.227    18.324   2 点 (2.0%)
p   100   1.363    255.133  2 点 (2.0%)
T   100   0.844    103.251  2 点 (2.0%)

镜像列 max|q-q_mirror|/max|q|:
rho 0.1401  u 0.1969  p 0.1928  T 0.1615

与原始 REF 的重叠区平均相对偏差：
rho 0.628/0.632 (n=32/31)   u 0.0548/0.0561 (n=99/98)
p   0.513/0.485 (n=98)      T 0.326/0.312 (n=98)
```

判定：

1. 归一化与坐标格式**正确**：均匀来流精确返回论文值，`p=rhoRT` 误差 0，
   轴范围与 Fig. 11 一致。
2. 图像不再含任何分箱平滑：曲线保留了 ppc=100 的单元级 MC 噪声，
   镜像列 14%–20% 的差异即噪声/非对称性的量级。
3. 仍存在的偏差**不是分箱或归一化造成**：
   - 当前快照远场 `rho*=1.66–3.05`、`p*=1.36–1.83`、`T*=1.45–1.73`，
     不是来流值 `1/0.5/1`，属有限 O-grid 边界的域内增压（第 4 节第 2 条）；
   - REF 文件自身的数字化基线偏移（p 远场 3.03/3.27、T 5.94/6.12）；
   - 论文 Kn=1 用 64×110 网格，当前 100×150；论文 REF 为时间平均。
4. 超出论文纵轴范围的点只有 1–2 个（约 2%–3%），来自同一增压/峰值偏高；
   按“坐标轴与论文完全一致”的要求未放大轴范围，峰值数值见上表。

### 7.6 复现命令

```bash
cd examples/cylinder_M20_Kn1_refined
python3 ../../tools/plot_cylinder_stagline.py output/cyl_m20_steady.csv \
  --labels "WPD+MC (current)" --ref REF \
  --out figures/m20_fig11_stagline.png \
  --profile-csv output/cyl_m20_stagline_norm.csv
python3 plot_m20_fields.py output/cyl_m20_steady.csv t3e-4
```

说明：bin 只影响后处理，求解器数据与配置均未改动，因此没有重跑 PDE；
用同一 `input_steady.conf`（ppc=100、seed=12345）重跑会重现同一快照。
若需要消除远场增压，必须先改外边界（远场/特征边界）或用更大计算域重跑。
