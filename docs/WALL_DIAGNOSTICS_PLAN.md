# 壁面物理量（压力 / 剪切应力 / 热流）开发方案

目标：在 WPD+MC 有限体积框架内，用**壁面数值通量**直接给出 `p_w`、`tau_w`、`q_w`，
不引入额外的粒子统计或梯度差分，瞬态不做时间平均。
现状基线：`src/solver.C:1773-1802`（`WallDiag` 填充）、`src/solver.C:2587`（CSV 输出）。

---

## 0. 已有能力与差距

已经实现（与"方法一"一致）：

| 项 | 位置 | 说明 |
|---|---|---|
| 统一面通量 `fm/fpv/fe` | [solver.C](../src/solver.C#L1612-L1621) | `s(faceFlux) + cloud.crossed*`，`s = dt*A` |
| `p_w = n·F_mom` | [solver.C](../src/solver.C#L1795) | `n` 为 owner 外法向 = 流体指向壁面 |
| `tau_w = F_mom - p_w n` | [solver.C](../src/solver.C#L1796) | 同时输出矢量与模长 |
| `q_w = F_E` | [solver.C](../src/solver.C#L1797) | 仅静止壁面成立 |
| 波/粒子两通道自动合并 | — | 波通道 `faceMom/faceEnergy` + 粒子 `crossed*` |
| 每面 CSV | [solver.C](../src/solver.C#L2587) | 13 列，含 `CP/CF/CQ` |

差距（本方案要补的）：

1. `q_w` 缺**运动壁面做功项**；
2. 没有波/粒子**分量输出**，无法判断噪声来源与连续极限下 `F_W` 是否主导；
3. 只统计 `isothermalWall/adiabaticWall`，`slipWall/symmetry` 上没有 `p_w`；
4. 缺**非穿透审计** `F_rho ≈ 0`；
5. 只有"最后一步瞬时值"，稳态算例噪声大；缺可选的稳态平均；
6. 缺与 NS 梯度法、与 `REF` 的定量交叉验证。

---

## 1. 通量与提取公式（实现口径）

符号：`n = mesh.faceNormal[f]`（owner 外法向，边界面上由流体指向壁面），
`A = mesh.faceArea[f]`，`dt` 为时间步，`θ = thetaF[f]`（正性限制因子）。

```
F_mom  = faceMom[f]    + crossedMomentum[f]/(dt A)
F_E    = faceEnergy[f] + crossedEnergy[f]  /(dt A)
F_rho  = faceMass[f]   + crossedMass[f]    /(dt A)
```

注意：`fm/fpv/fe` 是**未乘 θ** 的原始量（θ 在 `rebuildDw` 里才乘上），因此诊断必须除以
`dt*A` 而不是 `θ*dt*A`。现有代码用 `s = thetaF[f]*dt*A` 归一，θ<1 时会把 `p/tau/q`
放大 `1/θ` 倍（壁面 `F_rho≈0`，实际几乎不会触发，但属原理性错误，S2 一并修正）。
θ 只作为一列输出，供检查限制器是否在壁面上动作。

```
p_w      = F_mom · n
tau_vec  = F_mom - p_w n ,   tau_w = |tau_vec|
q_w      = F_E - U_w·F_mom - 0.5|U_w|^2 F_rho
```

`U_w = mesh.patches[pk].U`（`isothermalWall` 支持运动壁面，波通道
[boundary.C:157](../src/boundary.C#L157-L176) 与粒子通道
[particleCloud.C:1038](../src/particleCloud.C#L1038-L1085) 都已在壁面系中处理 `Uw`）。
`Uw=0` 时退化为 `q_w = F_E`，与现有行为一致。

---

## 2. 开发步骤

### S1 — `WallDiag` 扩展（`solver.H`）

```cpp
struct WallDiag
{
    Vec3  centre; Real area; PetscInt kind;   // 新增 kind
    Real  Frho;                               // 新增：非穿透审计
    Real  pW, pP;                             // 波/粒子分量
    Vec3  tauW, tauP;
    Real  qW, qP, q;                          // q 已含 Uw 做功修正
    Vec3  tau; Real p;                        // 保留
    Real  CP, CF, CQ, theta;                  // theta 新增
    Real  Tw;                                 // 新增：绝热壁解出的壁温
};
```

### S2 — 填充（`solver.C` 壁面循环）

1. 把 `kind` 过滤条件从"仅两种无滑移壁"放宽到
   `{isothermalWall, adiabaticWall, slipWall, symmetry, wedge, periodic?}`；
   `slipWall/symmetry/wedge` 理论 `tau=q=0`，输出它们即可自检。
2. 波/粒子分量（`A = mesh.faceArea[f]`，`dt*A` 只用于把粒子账本换算成通量）：
   ```
   FmW = faceMom[f];                 FmP = crossedMomentum[f]/(dt A)
   FeW = faceEnergy[f];              FeP = crossedEnergy[f]/(dt A)
   FrhoW = faceMass[f];              FrhoP = crossedMass[f]/(dt A)
   ```
   总通量 `Fm = FmW + FmP`，不再引入 `thetaF`。
3. `Fr = FrhoW + FrhoP`，`Fm = FmW + FmP`，`Fe = FeW + FeP`；
   按 §1 计算 `p_w, tau_vec, q_w`。
4. `d.theta = thetaF[f]`；`d.Tw = mesh.patches[pk].TwSolved`。
5. 每步清空 `wallDiag`（保持"瞬态用当前步"），平均模式见 S4。

### S3 — 非穿透审计

壁面理论上 `∫(u·n)f = 0`（`isothermalWall` 用 `reflectedWallDensity` 反解密度，
`adiabaticWall/slipWall` 用镜像/等温 Laurent 条件，均满足）。数值上：

- 每面输出 `Frho`；
- 每个 `report` 周期做一次按 patch 的面积加权审计：

```
audit_pk = Σ_f |Frho_f| A_f / ( Σ_f (p_w,f/sqrt(R T_cell)) A_f )
```

  连续区应 `< 1e-2`（`Frho` 由 `A0 p` 的半空间对称性保证为零，残差来自
  限制器和粒子通道）。超阈值打印 `[wall-audit]` 并给出最大面编号。
  **这是检验壁面 ghost/粒子反射实现是否正确的最廉价指标**。

### S4 — 瞬态 / 稳态输出策略

- 默认 `wallDiag` 为当前步瞬时值（符合"瞬态不做时间平均"）。
- 新增 `wallAverageSteps`（默认 0 = 关闭）。>0 时维护面积加权累加器
  `pAcc/tauAcc/qAcc/qWAcc/qPAcc` 与 `nAcc`，在 `step % wallAverageSteps == 0`
  时把窗口平均值写入 CSV 并清零。`CQ` 的三阶矩噪声 ~`1/sqrt(N_cross)`
  （`N_cross` 为窗口内穿壁面粒子数），稳态算例建议 `wallAverageSteps ~ 50–200`。
- 每个 step 都写 CSV 只在 `writeEverySteps` 打开时发生，行为不变。

### S5 — 输出与后处理

CSV 列（`output/wall_*.csv`），在现有 13 列后追加：

```
kind,Frho,theta,Tw,pW,pP,qW,qP,q,tauW_x,tauW_y,tauW_z,tauP_x,tauP_y,tauP_z
```

后处理（`postprocessing/plot_wall.py`，各壁面算例复用）：

1. 按 `kind` 分组；
2. 2-D 圆柱/叶型：由 `centre - axis` 求角度 `θ`，按角度分箱做**面积加权**平均；
   2-D 的 `area` 是单位展长长度，因此 `p·area` 单位为 N/m（方案里统一注明）；
3. 同时画 `p_w`（或 `Cp`）、`tau_w`（`Cf`）、`q_w`（`Cq`）与 REF 曲线；
4. 额外画 `pW/(pW+pP)`、`qW/(qW+qP)`，用于确认连续区波通道主导。

### S6 — 量纲与归一化

`CP = (p_w - p_inf)/q_inf`，`q_inf = 0.5 rho_inf U_inf^2`（已有 `fsRho/fsU/fsP`，
[solver.C:88](../src/solver.C#L88)）。`CF = |tau_w|/q_inf`，
`CQ = q_w/q_ref`，`q_ref = q_inf U_inf`（已有 `fsQref`）。运动壁面时 `CQ`
使用修正后的 `q_w`，否则会把壁面做功算成热流。

---

## 3. 验证计划（全部在 `examples/` 下）

| 编号 | 算例 | 检查 | 判据 |
|---|---|---|---|
| W1 | `sodKn1e-5`（`slipWall`） | `Frho≈0`、`tau=0`、`q=0`、`p_w` 沿壁面均匀 | `|Frho|` 审计 <1e-2；`|tau|/q_inf < 1e-6` |
| W2 | `cylinder_M20_Kn1e-4`（等温壁，近连续） | `Cp(θ)` 对 `REF/p_ugkwp.txt`、`REF/p_NS.txt` | 与 REF 偏差 ≤ 5%（与现有场量偏差同量级） |
| W3 | 同上 | 通量法 vs 单侧梯度法：`tau_w ≈ mu_w (du_t/dn)_w`，`q_w ≈ -k_w (dT/dn)_w` | 相对差 ≤ 20%（`A1` 很小时两者应贴近） |
| W4 | 同上 | 全局力平衡：`Σ A p_w n + Σ A tau_w` vs 动量收支账本 | 相对差 ≤ 1e-8（同一批通量，属代数恒等式） |
| W5 | 绝热壁算例 | `q_w` 是否 ≈0 | 预期**不为 0**：`adiabaticWallT` 只让半空间平衡部分为零，`A1` 组黏性热流与粒子非弹性反射仍贡献 `O(η²)`。若 >5% 需在 S7 处理 |

W4 需要在现有 `bcWaveOut/bcPartOut`（仅质量）之外补 `bcMomOut/bcEnergyOut` 账本，
代价很小，同时可做能量守恒的边界审计。

## 4. 风险与已识别问题

1. **绝热壁 `q_w ≠ 0`**（W5）：`adiabaticWallT` 用 Euler 半空间能量平衡解 `Tw`，
   未包含 `A1` 黏性热流项。两种处理：
   - 保守：把 `q_w` 作为诊断暴露出来，在文档中说明其为 `O(η²)` 截断；
   - 严格：把 `Tw` 的求解改成"总热流为零"（`E_out(Tw) - E_in + q_NS(Tw) = 0`，
     `adiabaticWallT` 内多一次标量求根，仍是 40 步二分，成本可忽略）。
   建议先做诊断（不改 BC），用 W5 数据决定是否采用严格版。
2. **`θ` 限制器**：诊断用 `fpv/s` 已与 `θ` 无关；但 `crossed*` 在更新里被 `θ` 缩放，
   即**粒子通道在受限面上实际被削弱**。`theta` 列用于暴露该情况（正常情况下 `θ=1`）。
3. **角点/多面**：一个面只属于一个 patch，圆柱 `isothermalWall` 与 `inlet` 交界处的
   通量混合属几何事实，后处理按 patch 分组即可。
4. **噪声**：`q_w` 是三阶矩，瞬时值噪声最大；先看 `qP/qW` 比例，若 `qP` 主导则说明
   壁面附近粒子数不足（可通过 `ppc` 或壁面局部加密改善），而不是实现错误。

## 5. 工作量拆分（按可独立提交的顺序）

1. S1+S2（结构体 + 分量与 `Uw` 修正）→ 单测 `W1`；
2. S3（非穿透审计）→ `W1`；
3. S5+S6（CSV 列 + 后处理脚本）→ `W2`；
4. S4（可选平均）→ `W2` 稳态；
5. W3/W4 + `bcMomOut/bcEnergyOut` 账本 → 交叉验证；
6. W5 结论决定是否改 `adiabaticWallT`。
