# MC 噪声与归一化专项核对记录

日期：2026-11-01
范围：`tools/compare_sod.py`、`tools/plot_cylinder_stagline.py`、
`examples/cylinder_M20_Kn1_refined/plot_m20_fields.py`、
M20/Sod 的 REF 数据与当前快照。仅核对，未改动代码。

---

## 1. MC 噪声处理与接收标准

**处理逻辑**：

- 源项采样逐批守恒修正：`[wpd-sample-moments]` 的
  `maxCellRel(mass,mom,energy,rot)` 在 M20/M5 为 2e-16–5e-15；
- 无时间平均、无空间滤波、无平滑；输出为瞬时场；
- ppc=100、seed=12345，未做参数调整。

**稳态残差（M20，`log.M20_steady`）**：

- 71 个 200 步窗口，残差 min=6.2%，max=80.9%（早期），
  末段 9.4%–9.9%，final=9.6%；
- 残差在 t≈1e-4 后不再下降，围绕 6%–10% 振荡。

**结论**：MC 处理逻辑本身正确（源项矩逐格闭合、无平滑），
但**接收判据 `steadyTol=2e-2` 低于 ppc=100 的统计噪声底**，
两者不一致。按用户要求不调整 ppc/seed 等 MC 参数；需要修改的是
“稳态接收口径”（例如改为残差平台判据或提高 ppc），不是 MC 算法。

---

## 2. 绘图归一化核对

### 2.1 `plot_m20_fields.py`（场图）

| 环节 | 实现 | 核对结果 |
|---|---|---|
| 基准 | `rho/rho_inf`、`p/p_inf`、`T/T_inf`、`|u|/U_inf` | 基准正确；求解器 `p=rho R T` 偏差 0 |
| 区间 | rho LogNorm `1e-4..10`；p `0..80`；T `1..60`；|u| `0..1.2` | **区间过窄**：p 有 42.1%、T 有 9.6%、rho 有 0.7% 的单元被色标截断 |
| 坐标 | `xlim/ylim = ±0.06 m`（6R） | 网格外半径 0.1 m（10R），**外侧 6R–10R 被裁掉** |
| 驻点线 | `|y|<2e-3, x<0, x>-0.08`（8R） | 全 `x<0` 带到 9.5R；**12% 的线被截断** |

当前 M20 快照的归一化统计（15000 单元，无 NaN）：

```text
rho/rho_inf   min 0.0082  max 35.48  p50 3.05  p95 3.92  >10: 0.7%
p/p_inf       min 0.214   max 585.9  p50 74.42 p95 295.8 >80: 42.1%
T/T_inf       min 0.383   max 103.3  p50 29.66 p95 74.62 >60: 9.6%
|u|/U_inf     min 0.0057  max 1.009  p50 0.841 p95 0.996 >1.2: 0%
```

判定：**归一化算术正确，显示区间/取景错误**。压力面板几乎全程饱和，
温度面板的热区饱和，不能据此判断“分布形状”；数据文件本身未改。

### 2.2 `plot_cylinder_stagline.py`（P4 驻点线，修改前实现）

| 环节 | 实现 | 核对结果 |
|---|---|---|
| 基准 | `rho/rho_inf`、`T/T_inf`、`vx/sqrt(2RT_inf)`、`p/(rho_inf U_ref²)` | 基准与论文入口规则一致；求解器 `p=rhoRT` 自检通过 |
| REF | 两套 raw（UGKS/UGKWP），无缩放 | 读取/绘图逻辑正确 |
| 区间 | 每套 REF 各自 x 范围；重叠区计算 dev | 无强制重采样；rho REF 仅覆盖 −3.95..−1.07 |

当前 M20 快照与 REF 的重叠与偏差：

```text
rho  solver x=[-10.00,-1.04] n=61  UGKS x=[-3.95,-1.07] overlap=19 dev=0.660
                                   UGKWP x=[-3.92,-1.07] overlap=19 dev=0.730
T    solver x=[-10.00,-1.04] n=61  UGKS x=[-9.89,-1.07] overlap=59 dev=0.322
                                   UGKWP x=[-9.91,-1.08] overlap=59 dev=0.306
p    solver x=[-10.00,-1.04] n=61  UGKS x=[-9.91,-1.08] overlap=59 dev=0.513
                                   UGKWP x=[-9.91,-1.07] overlap=59 dev=0.484
u    solver x=[-10.00,-1.04] n=61  UGKS x=[-10.00,-1.08] overlap=60 dev=0.054
                                   UGKWP x=[-9.92,-1.07] overlap=59 dev=0.055
```

判定：

- **rho 的 REF 数据源被截断**（只到 −3.95），重叠仅 19/61，rho 的
  66%/73% 偏差不能用来说明全驻点线；
- **p 偏差 48%–51%** 的主因是 REF 压力列与求解器基准不一致：
  REF 远场 `p*=3.03`，按 `p/(rho_inf U_ref²)` 应为 0.5、按 `p/p_inf`
  应为 1，两者都不满足；REF 的 `R_ref=median(p/(rho T))` 为
  0.597/0.602（范围 0.42–0.69），不是单一常数；
- T 偏差 30%–32% 同样受 REF 远场 `T*=6.12`（应为 1）影响；
- **u 的 5.4%–5.5% 偏差是唯一在归一化上自洽、且量级合理的通道**。

### 2.3 `compare_sod.py`

- 求解器场为 raw（rho/u/p/T），REF T 读 `_R1`（R_ref=0.5→R=1）；
- 读取路径无缩放；每个 REF 集加载后断言 `0.95 ≤ p/(rho T) ≤ 1.05`；
- Sod REF 的 T `_R1` 文件点数 37–59，x 覆盖 −0.48..0.51，无 NaN；
- 图轴 `xlim` 使用求解器全域，无额外裁剪；
- 当前 Sod 对 UGKS 的 L2：rho 1.06e-2、u 4.46e-2、p 1.31e-2、
  T 9.40e-3（Kn=0.1），归一化路径完全正确。

---

## 3. 输入数据完整性

| 数据 | 点数/范围 | NaN | 结论 |
|---|---|---|---|
| M20 求解器 CSV | 15000 单元，7 列 | 无 | 完整；`p=rhoRT` 偏差 0 |
| M20 REF rho | 22–28 点，x −3.95..−1.07 | 无 | **范围截断**，仅近壁/激波区 |
| M20 REF T/p/u | 29–45 点，x −9.9..−1.07 | 无 | 范围完整 |
| Sod REF `_R1` T | 37–59 点，x −0.48..0.51 | 无 | 完整 |

---

## 4. 结论与后续

**归一化逻辑判定**：

1. 求解器侧的归一化基准和算术**正确**（`p=rhoRT` 自检为 0，
   Sod 与 REF 的 `_R1` 口径一致）。
2. M20 的**显示区间/取景错误**：p 色标截断 42%、T 截断 9.6%、
   xlim 只显示 6R、驻点线截断 12%；这些不影响数据，但会让图片
   误读（尤其“全场均匀高压”的外观）。
3. M20 的**REF 数据本身不自洽**：R_ref 0.42–0.69，远场 p/T 不是
   1 或 0.5，rho 列范围截断；这不是绘图归一化的算术错误，而是
   REF 来源/数字化口径问题。
4. **MC 噪声与接收标准不一致**：算法正确，2% 阈值低于 ppc=100
   的 6%–10% 噪声底；不调整 MC 参数，需改接收口径。

**后续方向**：

- 先修 M20 REF：统一 UGKWP/UGKS 来源，确认 R=1、远场 `rho*=T*=1`、
  `p*/p_inf=1` 或明确的动态压口径；补全 rho 的远场数据。
- 修绘图：色标范围用数据分位数（p 至少到 600、T 到 110），
  `xlim` 覆盖 10R 或明确标注 zoom；驻点线 band 扩展到 −10R。
- 稳态对比必须在远场/特征外边界或更大计算域下重跑；当前有限
  O-grid 的域内增压不是归一化问题。
- MC 接收口径改为残差平台判据或提高 ppc；按要求不改 MC 参数。

## 5. 瞬态/平均核对（补充）

用户观察到 Sod 图与 M20 驻点线图“像被平均过、没有 MC 噪声”。逐项核对：

### 5.1 Sod 图（`sod_Kn1e-1_vs_REF.png`）

- `compare_sod.py` 直接读取 CSV 的单元值并逐点连线，**没有时间平均、没有
  空间平均、没有卷积/滤波**（绘制段只有 `ax.plot(x, val[key])`）。
- 原始数据本身含 MC 噪声：平滑区二阶差分代理
  `sigma/mean = 0.0062`，与 `1/sqrt(ppc)=1/sqrt(40000)=0.0050` 一致。
- 因此图“看起来平滑”是因为 ppc=40000 噪声仅 ~0.6%，且纵轴跨度大；
  不是被平均。原始点图见
  `figures/sod_Kn1e-1_raw_points.png`，0.6% 抖动在
  `figures/sod_Kn1e-1_noise_zoom.png` 中清晰可见。

### 5.2 M20 驻点线图（`m20_stagline_t3e-4_rawref.png`）

- `plot_cylinder_stagline.py` 的 `stagnation_line()` 做了**空间分箱平均**：
  先按 `|theta-pi|<0.06` 选带，再按径向 bin 汇总，
  `yy = mean(pr[k])`（第 127–130 行）。这是空间平均，不是时间平均。
- 200 个带内单元、约 61 个径向 bin；bin 内相对标准差中位数：

  ```text
  rho 4.2%   T 19.2%   p 17.2%   u 0.9%
  ```

  bin 平均把 T/p 的 17%–19% 原始抖动压到图上的平滑曲线。
- `plot_m20_fields.py` 的驻点线也按 x 分箱取均值（90 bins），场图
  `tricontourf` 还做了插值；两者都会削弱单元级 MC 噪声。
- 求解器 `writeState` 写的是当前 `tot`，源码中无时间平均；steady monitor
  只做残差比较，不是时间平均。

原始单元 vs bin 平均对比图：
`figures/m20_stagline_raw_vs_binned.png`。蓝色空心点为 raw，红色为当前
工具的 bin 平均；T/p 在激波附近的原始散点明显更噪。

### 5.3 结论

- Sod 图：**瞬时、未平均**；平滑是 ppc=40000 的低噪声。
- M20 驻点线图：**瞬时快照 + 空间分箱平均**；不是时间平均，但确实
  不是逐单元的瞬态值。若要看 MC 噪声，应使用 raw 点图，或把
  分箱/角度带宽收窄到单列单元。

**更新（2026-11-01）**：上述手动分箱已全部删除。
`tools/plot_cylinder_stagline.py` 改为取方位角最接近 180° 的网格列
（100 个单元，逐个取值，无平均），`plot_m20_fields.py` 的 90-bin
驻点线面板已删除。新的数据、图与验证记录见
`M20_REF_BINNING_AUDIT.md` 第 7 节。本节描述的是修改前的实现。

**复现**：

```bash
python3 tools/compare_sod.py examples/sodKn1e-1/output/sod_Kn1e-1_000156.csv --t 0.15
python3 tools/plot_cylinder_stagline.py examples/cylinder_M20_Kn1_refined/output/cyl_m20_steady.csv --ref examples/cylinder_M20_Kn1_refined/REF --out /tmp/stag.png
python3 examples/cylinder_M20_Kn1_refined/plot_m20_fields.py examples/cylinder_M20_Kn1_refined/output/cyl_m20_steady.csv t3e-4
```

上述统计使用的 Python 片段（与本次核对一致）：

```python
a = np.loadtxt(csv, delimiter=",", skiprows=1)
rho, T, p = a[:,2]/8.585e-6, a[:,5]/273.0, a[:,6]/(8.585e-6*208.132*273)
sp = np.hypot(a[:,3], a[:,4])/6155.17
```

```python
# REF 自洽性
rref = np.median(p_ref/(rho_ref*T_ref))   # UGKS 0.597, UGKWP 0.602
```
