# 黏度 – 平均自由程 – Knudsen 数换算规范（VHS / VSS）

适用范围：`src/properties.C` 的 `dRef`/`muRef` 读取与 `lambda_ref` 诊断、
`src/solverState.C::updateNu` 的碰撞频率，以及所有算例配置。
最后修订：2026-11-03（`Kn` 不再作为输入；气体改由 `dRef`（DSMC 口径）或
`muRef`（CFD 口径）二选一定义；新增 `alpha`（VSS 散射指数，1 = VHS），
它只作用于 λ 诊断，不进入 μ）。

## 0 输入原则

气体算例的输入只分三类，互不越界：

| 类别 | 输入项 | 说明 |
|---|---|---|
| 气体物性 | `R`（或分子质量）、`omega`、`alpha`、`dRef`、`Pr` | 与流动、几何无关；`dRef` 是 DSMC 口径，`alpha` 默认 1 = VHS |
| 参考态 | `Tref`、`muRef`（Pa·s at `Tref`） | `muRef` 由 `dRef` 导出，或直接给（CFD 口径） |
| 几何 | 网格边界 `xmin..zmax` / `mesh.file`；可选 `Lref` | `Lref` 是画网格时选定的特征尺寸 |
| 派生（只输出） | `lambda_ref`、`Kn_ref`、`nu`、局部 `Kn` | 由前三类算出，从不回读 |

`readProperties` 强制执行三条规则：

1. **`dRef` 与 `muRef` 恰好给一个**（都 > 0）。`dRef`（Tref 下的分子直径，m）
   是 DSMC 口径、首选；`muRef`（Pa·s）是 CFD 口径，供只给黏度的文献用。给了
   `dRef` 时 μ_ref、λ_ref、Kn_ref 全部由它推出。`alpha`（VSS 散射指数，缺省
   1 = VHS）只把 λ_ref 乘上 `(alpha+1)/2`，**不改变 μ_ref**。
2. **`Kn` 不接受**：配置里出现 `Kn` 直接报错
   （`'Kn' is not an input -- it follows from the reference state and the geometry`）。
3. **`rhoRef` 可选**。给了才推算并打印 `lambda_ref`、`Kn_ref`；它同时是真空
   碰撞频率下限的基准，所以物理算例不应随手填。

运行时黏度始终按当地状态计算（[solverState.C](../src/solverState.C)）：

```
mu(T) = mu_ref (T/Tref)^omega,    nu = p/mu = rho R T / mu
```

`Lref` 不进入这条链路，`Kn` 也不进入。

### 0.1 一个算例如何"复原" Kn

1. 定气：`R`、`omega`、`Tref`，以及 `dRef`（氩气 273 K 取 `4.17e-10` m，
   等价于 `muRef 2.115e-5`）。
2. 定来流：边界或初值给 `rho`、`T`、`U`。
3. 手算 `lambda_ref`：已知 `dRef` 时为 `(alpha+1)/2 · 1/(√2 n_ref π dRef²)`
   （`n_ref = ρ_ref R/k_B`，`alpha` 缺省 1 即去掉该系数）；只给 `muRef` 时用
   `(alpha+1)/2 · mu_ref/(√2 Cw rho_ref √(R T_ref))`。
4. 画网格时选定特征尺寸：圆柱半径、喷管喉道直径、单位域长度 1。
5. 手算 `Kn = lambda_ref/Lref`——这就是"Kn 由几何复原"。
6. 想让程序回算核对：conf 里给 `rhoRef` 与 `Lref`，启动日志打印同一对数。

## 1 符号

| 符号 | 含义 | 单位 |
|---|---|---|
| μ | 动力黏度（剪切黏度） | Pa·s |
| τ | 平均碰撞时间，τ = μ/p | s |
| ν | 碰撞频率，ν = p/μ = ρRT/μ | s⁻¹ |
| λ | 分子平均自由程 | m |
| Kn | Knudsen 数，Kn = λ/Lref | — |
| Lref | 与网格一起选定的特征长度 | m |
| d, d_ref | 分子有效直径（参考态） | m |
| σ_T | 总碰撞截面，VHS/VSS 均为 πd² | m² |
| σ_M | 动量输运截面，VSS 为 `2/(α+1)·σ_T` | m² |
| ω | VHS/VSS 温度指数（代码 `omega`，默认 0.81） | — |
| α | VSS 散射指数（代码 `alpha`，默认 1 = VHS；只进 λ 诊断） | — |
| c̄ | 平均热运动速率，√(8RT/π) | m/s |
| m | 分子质量 | kg |
| R | 气体常数 k/m | J/(kg·K) |

## 2 标准关系

### 2.1 VHS 黏度（Chapman–Enskog）

Bird 的 VHS 黏度为

```
μ_ref = Cw · √(m k T_ref) / (π d_ref²)
Cw    = 15√π / [2 (5 − 2ω)(7 − 2ω)]
```

ω = 0.5 时 `Cw = 15√π/48 = 0.553892`，而 `15/(2·24) = 5/16`，正好回到
硬球解析值 `μ = (5/16)·√(mkT/π)/d²`（氩气 d=3.66 Å、273 K 代入得
2.081e-5 Pa·s，与实测 2.115e-5 一致）。这说明 `Cw` 的 ω 依赖是 VHS
正确结构。输入 `dRef` 时程序就用此式算 μ_ref，不再需要其他常数。

### 2.2 平均自由程（VHS / VSS 通用式）

碰撞率由**平均相对速率**控制，总截面与散射律无关（σ_T = πd²）：

```
λ_T = 1 / (√2 · n · σ_T)              # 碰撞自由程（α 无关）
```

VSS 与 VHS 的 σ_T 相同，只改变散射角分布（`cosθ = 2U^(1/α) − 1`，U 为
[0,1] 均匀），于是动量输运截面（每次碰撞平均交出的动量份额）变成

```
σ_M = ⟨1 − cosθ⟩ σ_T = [2/(α+1)] π d²
λ_M = 1/(√2 n σ_M) = [(α+1)/2] · 1/(√2 n π d²)
```

程序打印的 `lambda_ref` 用 **λ_M**：α = 1 时系数正好为 1，回到 VHS 的
`λ_T`；α > 1 表示前向散射更强、每次碰撞交换的动量更少，动量自由程变长。
所以"VHS 是 VSS 的 α = 1 特例"在这里体现为这个系数，而 α **不进 μ**（见
§4），因此同一个 `dRef`/`muRef` 下流场逐位不变。

### 2.3 Kn 定义

```
Kn = λ / Lref
```

### 2.4 由气体参数得到 λ 与 Kn（两种输入方向）

已知 `dRef`（DSMC 口径，程序首选）：

```
m           = k_B / R
mu_ref      = Cw · sqrt(m k_B T_ref) / (π d_ref²)          # 与 alpha 无关
lambda_ref  = (alpha+1)/2 · 1/(sqrt(2) n_ref π d_ref²),   n_ref = rho_ref R / k_B
Kn_ref      = lambda_ref / Lref
```

已知 `muRef`（CFD 口径，消去 d）：

```
lambda_ref  = (alpha+1)/2 · mu_ref / (sqrt(2) · Cw · rho_ref · √(R T_ref))
Kn_ref      = lambda_ref / Lref
```

两式在同一个物理气体上完全等价（消去 d² 即得第二式），程序按给出的那个
参数选分支，不需要用户同时提供两者。

`Lref = 1` 即单位域约定（Sod、回归算例），此时 λ 数值等于 Kn。
同一个 `dRef = 4.17e-10 m` 配 1 cm 圆柱得 Kn ≈ 1，配 1 m 的默认长度得
Kn ≈ 0.01：Kn 随几何走，这正是它不能当输入的原因。

### 2.5 常数一致性校验

定义 `A = λ ρ √(RT) / μ`，由 2.4 得 `A = (α+1)/(2√2 Cw)`。α = 1、硬球
（ω=0.5）下独立算得 `A = 16/(5√(2π)) = 1.276615`，而
`1/(√2·0.553892) = 1.276615`，两者相等。这是 √2 因子的精确解析证明。

## 3 √2 修正的历史（2026-11-03 之前 Kn 还是输入）

那段时期的换算方向是 Kn → μ，实现为

```
props.muRef = Cw * Kn * rhoRef * sqrt(R*Tref);      ← 缺 √2
```

该式等价于取 `λ = 1/(n π d²)`（少掉相对速率的 √2），于是同一个 Kn 标签下
μ 比标准约定小 √2 = 1.414 倍，真实 Kn 只有标签值的 1/√2。修正后为

```
props.muRef = sqrt(2)*Cw*Kn*rhoRef*sqrt(R*Tref)*Lref;
```

数值影响：`Kn = 0.1, ω = 0.81` 时

| 量 | 修正前 | 修正后 |
|---|---|---|
| `Cw` | 0.731033 | 0.731033（不变） |
| 换算系数 `√2·Cw` | — | 1.033837 |
| μ_ref | 7.3103e-2 | 1.03384e-1 |

独立证据（Sod Kn=1e-1，与 UGKS 参考解对比）：扫描 `muRef` 倍数时，
激波后温度峰值在 ×1.4–1.5 与 REF 对齐、u_max 在 ×1.7 对齐，最佳区间正好
覆盖 √2 = 1.414；修正后 T_max = 1.0720 对 REF 1.0719（误差 3 位以内）。

如今 Kn 不再是输入、气体由 `dRef`（或 `muRef`）定义，这条 √2 的遗产只剩
§2.4 里由 μ 反推 λ 的那一支：删掉 √2 会让打印出的 λ 大 √2、Kn 虚高 √2，
但**不影响解**（`dRef` 分支用 `λ = 1/(√2 n π d²)`，本来就不经过 Cw）。

## 4 α（VSS）的落点

`alpha` 是 VSS 散射指数，缺省 1 = VHS。它**只**改变打印的 λ：

```
μ        : 不变（Cw 仍是 VHS 的 15√π/[2(5−2ω)(7−2ω)]）
λ_ref    : ×(α+1)/2      （σ_T → σ_M，见 §2.2）
Kn_ref   : 与 λ_ref 同比例
```

原因：本求解器粒子侧是 BGK/Shakhov 松弛、没有 DSMC 碰撞对，α 无法作为散射律
生效；若把 α 塞进 μ，就会经 ν = p/μ 改变流场，而 α 是气体定义常数、不是流动
参数，必须留在诊断侧。α = 1 时系数恰为 1.0，所有结果逐位不变（T6.1）。

## 5 参数说明（配置项 → 物理量）

| 配置项 | 物理含义 | 单位 | 约定/约束 |
|---|---|---|---|
| `dRef` | 参考态分子直径（VHS 等价直径） | m | 与 `muRef` **二选一**；DSMC 口径，首选 |
| `muRef` | 参考态动力黏度 μ(T_ref) | Pa·s | 与 `dRef` **二选一**；CFD 口径，只在文献只给 μ 时用 |
| `Tref` | 参考态温度 | K | 黏度幂律的基准；λ 诊断也用它 |
| `Lref` | 画网格时选定的特征长度（半径、喉道直径、域长） | m | 默认 1（单位域约定）；只用于 λ→Kn 诊断，不进方程 |
| `rhoRef` | 参考态密度 | kg/m³ | 可选；λ/Kn 诊断与真空碰撞频率下限的基准 |
| `omega` | VHS 温度指数 | — | 同时进入 `Cw` 与 `μ(T)=μ_ref(T/Tref)^ω` |
| `alpha` | VSS 散射指数 | — | 默认 1 = VHS；只把 λ_ref 乘 `(α+1)/2`，不进 μ |
| `R` | 气体常数 k/m | J/(kg·K) | 单原子取真实值，无量纲算例取 1 |
| `Pr` | Prandtl 数 | — | 只影响热传导 κ = cp·μ/Pr，不影响 μ |
| ~~`Kn`~~ | — | — | **不是输入**，出现即报错；由 §2.4 复原 |

启动日志固定打印两条：

```
[properties] gas R=... nDOF=... omega=... alpha=... muRef=...
[properties] lambda_ref=... Lref=... Kn_ref=lambda/Lref=...
```

第二条只在显式给了 `rhoRef` 时打印（`rhoRef` 同时决定真空碰撞频率下限）。
`Kn_ref` 应与手算值一致，这是换算链路最省事的自检。

### 5.1 算例对照

| 算例 | 气体输入 | `rhoRef` | λ_ref | `Lref` | 复原的 `Kn_ref` |
|---|---|---|---|---|---|
| Sod Kn=0.1（无量纲） | `muRef 1.033837358380398e-1` | 1 | 0.1 | 1 | 0.1 |
| Sod Kn=1e-3 | `muRef 1.033837358380398e-3` | 1 | 1e-3 | 1 | 1e-3 |
| Sod Kn=1e-5 | `muRef 1.033837358380398e-5` | 1 | 1e-5 | 1 | 1e-5 |
| cylinder M=20 | `dRef 4.170566e-10` | 8.585e-6 | 9.9988e-3 m | 9.98e-3 m（半径） | 1.002 |
| nozzle Bykov（氩） | `dRef 4.170152e-10` | 未给 | — | — | 不打印 |

无量纲算例没有真实分子，`R = 1` 时由 μ 反推的 `dRef` 只是数值占位，因此那 12
个 Sod/回归配置仍写 `muRef`；所有物理算例统一写 `dRef`。所有算例都未写
`alpha`，即取缺省 1（VHS），表中 λ 不受影响。

cylinder 的论文标签 Kn=1 以**半径**为长度；若改用直径 2R，同一流动记作
Kn=0.50。nozzle 沿程 Kn(dp) 跨 4 个量级，没有唯一值，所以既不输入也不打印。

## 6 验证用例

Sod 基准：nx=100，ppc=80000（1e-1）/ 10000（1e-3、1e-5），t=0.15，seed=12345。

### T1 解析校验（不需运行求解器）

硬球极限与 A 常数相等性、氩气 μ/λ 反算，见 §2.5。

### T2 路径等效性（2026-11-03 执行，Kn 仍可输入的版本）

同一算例用 `Kn 0.1`（程序内部换算得到 μ）与显式
`muRef 1.0338373583803978e-1` 各跑一次：156 步、7,863,531 粒子包，输出
100×7 全列 `max|A−B| = 0`（逐位相同），说明 Kn→μ 链路无隐藏二次因子。
这条结论正是今天删除 `Kn` 输入的依据：既然换算只产生一个 μ_ref 常数，
就该直接把那个常数写进 conf。

### T5 dRef 分支端到端（2026-11-03 执行）

复制 Sod Kn=1e-5 配置，把 `muRef 1.033837358380398e-5` 换成
`dRef 5.574542182e-10`（R=1、Tref=1 下的数值占位直径）：启动日志为
`d_ref=5.574542e-10 m Tref=1 -> muRef=1.033837e-05`、
`lambda_ref=1.000000e-05 Lref=1 Kn_ref=1e-05`，171 步输出 100×7 全列与
muRef 口径 `max|A−B| = 6.3e-14`。同一套规则也在 cylinder（gmsh，64×110
O 网格）上核对：日志 `alpha=1 d_ref=4.170566e-10 m Tref=273 ->
muRef=2.115400e-05`、`lambda_ref=9.998832e-03 Kn_ref=1.00189`，与原 muRef
口径逐位一致。

### T6 alpha（VSS）的落点（2026-11-03 执行）

| 子项 | 配置 | 结果 |
|---|---|---|
| T6.1 回归 | Sod Kn=1e-3，不写 `alpha` | 171 步输出 100×7 全列与改造前 `max\|A−B\| = 0` |
| T6.2 λ 只受 α 影响 | `alpha 1.40`（同一 `muRef`） | 日志 `alpha=1.4 muRef=1.033837e-03`；`lambda_ref=1.200000e-03`（Kn_ref 1.2e-3）；流场 CSV 与 α=1 逐位相同（`max\|A−B\| = 0`） |
| T6.3 dRef 分支 | `dRef 5.574542182e-10`，α 取 1 / 1.4 | μ 都是 `1.033837e-05`；λ 由 `1.0e-5` 变为 `1.2e-5`；两版输出逐位相同 |
| T6.4 非法值 | `alpha 0.0` | `alpha=0 must be positive (alpha = 1 is the VHS limit)`，退出码 62 |

结论：α 是气体定义常数、只进 λ 诊断；μ 与流场与 α 无关。

### T3 物理一致性（vs UGKS 参考解）

| 量 | 修正前 RMS/scale | 修正后 | 变化 |
|---|---|---|---|
| ρ | 6.304e-3 | 6.628e-3 | +5%（max\|Δ\| 1.61e-2→1.35e-2 改善） |
| u | 2.508e-2 | 2.333e-2 | −7% |
| T | 8.814e-3 | 7.233e-3 | **−18%** |
| p | 7.382e-3 | 6.239e-3 | **−15%** |

特征量：T_min 0.8040（REF 0.8122）、**T_max 1.0720（REF 1.0719）**、
u_max 0.8560（REF 0.8536）。守恒漂移 1.7e-17。

### T4 生产结果（2026-11-03，`muRef` 口径）

| 算例 | 步数 | 墙钟 | 粒子包 | T_min | T_max | u_max |
|---|---|---|---|---|---|---|
| Kn=1e-1（nx=100, ppc=80000） | 156 | 139.1 s | 7,863,531 | 0.8040 | 1.0720 | 0.8560 |
| Kn=1e-3（nx=100, ppc=10000） | 171 | 6.7 s | 306,484 | 0.6132 | 1.2950 | 0.8659 |
| Kn=1e-5（nx=100, ppc=10000） | 171 | 0.03 s | 0 | 0.6089 | 1.3145 | 0.8496 |

改用 `muRef` 输入后三者与上一轮结果一致（质量/能量漂移 ≤ 2.6e-17）；
启动日志分别为 `Kn_ref = 0.1 / 1e-3 / 1e-5`，与手算值逐位对应。
与 UGKS 参考解的 L1 相对误差（`tools/compare_sod.py`）：

| 算例 | ρ | u | p | T |
|---|---|---|---|---|
| Kn=1e-3 | 8.57e-3 | 4.02e-2 | 1.17e-2 | 9.50e-3 |
| Kn=1e-5 | 3.53e-3 | 1.23e-2 | 4.91e-3 | 3.78e-3 |

Kn=1e-5 时碰撞频率极高、`e^{-η} → 0`，粒子通道为空，解完全由波通量给出。
这是 WPD 的连续极限（`A0 → 1`）而非粒子丢失；若需验证粒子通道在近连续区
仍工作，应改用更大的 `muRef`。

## 7 影响范围与复现

2026-11-03 统一输入的迁移，12 个原本写 `Kn` 的 conf 全部改为 `muRef`
（保留 `rhoRef`、`Tref`、`Lref`，因此日志里的 `Kn_ref` 与原标签相同）：

```
examples/sodKn1e-1/input_reg_homog.conf              Kn 0.1    → muRef 1.033837358380398e-1
examples/sodKn1e-3/input.conf                        Kn 0.001  → muRef 1.033837358380398e-3
examples/sodKn1e-5/input.conf                        Kn 1e-5   → muRef 1.033837358380398e-5
examples/audit_x0_kn1e-1/nx200|400/input.conf        Kn 0.1    → muRef 1.033837358380398e-1
examples/regression_p0/sod_nx100|200|400/input.conf  Kn 0.1    → 同上
examples/regression_p0/carry_test/{control,input,uniform,uniform_ref}.conf  同上
```

同日把 7 个物理算例从 `muRef` 改为 `dRef`（直径由原 μ 反算，保持同一气体）：

```
examples/cylinder_M20_Kn1_refined/input_cylinder_M20.conf   dRef 4.170566e-10
examples/nozzle_bykov2023_argon/input_nf_fp12fan.conf       dRef 4.170152e-10
examples/kumar2024_nozzle_ar_2d/input.conf                  dRef 4.170152e-10
examples/cavity3d_kn0.075/input.conf                        dRef 4.166049e-10
examples/box3d_uniform/input_order2_nDOF5.conf              dRef 4.166049e-10
examples/nozzle_li2024_internal/input.conf                  dRef 4.180485e-10
examples/nozzle_george1999_co2/input.conf                   dRef 4.974537e-10
```

换算回的 μ 与原值相对差 < 1e-6（氩气 4.17e-10 m 与 Bird 表中 4.17 Å 一致）。
其余 12 个无量纲 Sod/回归算例仍是 `muRef` 口径，不受影响（无量纲域里没有真实
分子）。cylinder 早期残留的 `Kn 1.0` 与 cavity3d 的 `Kn 0.075` 已在上一轮删除。

注意 `examples/sodKn1e-5` 的目录名与输出名一直是 1e-5，但旧 `input.conf`
写的是 `Kn 0.0001`（1e-4）；该值已在上一轮改为 1e-5，故该算例的 μ 相对更早
的结果变化 `10√2 ≈ 14.14` 倍。

复现：

```bash
make -j4
cd examples/sodKn1e-1 && mpirun -np 1 ../../wpdSolver input_reg_homog.conf > log.reg_homog
cd ../sodKn1e-3      && mpirun -np 1 ../../wpdSolver input.conf           > log.sod_standard
cd ../sodKn1e-5      && mpirun -np 1 ../../wpdSolver input.conf           > log.sod_standard

python3 examples/sodKn1e-1/plot_sod_vs_ref.py
python3 tools/compare_sod.py examples/sodKn1e-3/output/sod_Kn1e-3_000171.csv \
        --plot examples/sodKn1e-3/figures/sod_Kn1e-3_vs_REF.png
python3 tools/compare_sod.py examples/sodKn1e-5/output/sod_Kn1e-5_000171.csv \
        --plot examples/sodKn1e-5/figures/sod_Kn1e-5_vs_REF.png
```

## 8 已知限制

1. 物理算例若想打印 `Kn_ref`，必须显式给 `rhoRef`；nozzle 未设 `rhoRef`
   （它同时决定真空碰撞频率下限），因此只打印 `muRef`。
2. VSS 已支持 `alpha`（只进 λ 诊断，见 §2.2/§4）；DSMC 的散射律本身未实现
   （BGK/Shakhov 无碰撞对），因此 α 不产生流场差异。
3. 面黏度取 `p_face/ν_face`（p 加权调和平均），与文献常用的算术平均
   相差 O(1%)。
4. 体积黏度取 0（Stokes 假设），对 nDOF=3 单原子气体成立，双原子气体
   应补体积黏度。
5. `λ` 的常数取决于碰撞模型约定（VHS/VSS 的 √2·Cw，或文献中把 O(1)
   常数吸收进 Kn 定义的写法）。程序采用 VHS 口径（α=1）；给 `alpha` 时
   只把 λ 乘 `(α+1)/2`，μ 不变。与外部论文对比 Kn 时必须同时对齐
   (μ_ref, ρ_ref, T_ref, Lref, λ 定义)，只比 Kn 数值可能差 20%–40%。
6. `dRef` 是与所选 `(omega, Tref)` 绑定的“VHS 等价直径”，不等于 Lennard-Jones
   的 σ，也不等于文献里按另一种 λ 约定反算出的 d；换模型时不要直接搬用。
   与外部 DSMC 参数比对时以 μ(T) 曲线为准，而不是比 d 的数值。
