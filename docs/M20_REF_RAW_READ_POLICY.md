# M20 REF 数据读取策略（P4 修订）

日期：2026-11-01
范围：`examples/cylinder_M20_Kn1_refined/REF/` 与
`tools/plot_cylinder_stagline.py`

---

## 1. 数据源

M20 的 REF 目录包含两套**独立原始数据**：

- `density_norm_UGKS.txt`、`temperature_norm_UGKS.txt`、
  `pressure_norm_UGKS.txt`、`vx_norm_UGKS.txt`
- `density_norm_UGKWP.txt`、`temperature_norm_UGKWP.txt`、
  `pressure_norm_UGKWP.txt`、`vx_norm_UGKWP.txt`

文件名中的 `_norm_` 表示这些列已按论文入口规则归一化；工具**不得**再次
归一化、缩放或改写它们。

---

## 2. 读取与对比规则（P4）

1. REF 文件只读：`np.loadtxt(..., comments='"')`，按 x 排序，取最后一列；
   不做任何 `*c`、`/c`、加减、重采样后写回等操作。
2. 工具不向 REF 目录写入任何文件。
3. 所有单位换算只作用于**仿真数据**，使用 REF 的入口规则：

   ```text
   rho* = rho / rho_inf
   T*   = T   / T_inf
   vx*  = vx  / sqrt(2 R_gas T_inf)
   p*   = p   / (rho_inf U_ref^2),   U_ref = sqrt(2 R_gas T_inf)
   ```

4. 压力面板固定使用交付单位 `p/(rho_inf U_ref^2)`。
   `p/p_inf = 2 p*` 需要把 REF 乘 2，P4 策略禁止，因此不提供该单位。
5. 每个 REF 集独立加载、独立绘图、独立给出点对点相对偏差；不完整的集
   （缺任一字段）跳过并告警。

---

## 3. 代码修改

`tools/plot_cylinder_stagline.py`：

- `REF_STEMS` + `load_ref()`：自动发现 `UGKS`、`UGKWP` 等**所有完整集**，
  不再硬编码单套 UGKS 文件；
- 新增 `report_raw()`：只打印每套原始列的点数、x/y 范围与首尾值，
  作为“原始数据未被转换”的现场记录；
- 删除 `--units`、`fac=2.0` 以及 `check_ref_scaling` 中的 `2p/(rho T)`
  计算：REF 不再被任何因子作用；
- 保留 `check_my_state()`：只校验**仿真** CSV 的 `p = rho R T`；
- 图题、图例与轴标签标明 `REF (raw)` 和交付单位。

同时更新 `input.conf`、`input_probe.conf`、`input_test.conf` 中的复现命令，
移除已删除的 `--units pinf` 选项。

---

## 4. 验证

### 4.1 原始数据未被修改

运行前后对 8 个 REF 文件做 SHA256：

```bash
sha256sum examples/cylinder_M20_Kn1_refined/REF/*.txt > /tmp/before.txt
python3 tools/plot_cylinder_stagline.py ... --ref .../REF --out ...
sha256sum examples/cylinder_M20_Kn1_refined/REF/*.txt > /tmp/after.txt
diff /tmp/before.txt /tmp/after.txt   # 无差异
```

结果：**REF unchanged**（无差异），工具无写入。

### 4.2 两套 REF 均正常加载、读取与对比

```text
[ref ] set 'UGKS':  raw columns, no conversion
        rho: 28 pts  y=[0.872386, 23.7328]   first=0.872386 last=23.7328
        T  : 45 pts  y=[6.11997, 88.7644]    first=6.11997  last=19.6429
        p  : 38 pts  y=[3.27302, 231.321]    first=3.27302  last=231.321
        u  : 29 pts  y=[0.827548, 17.9777]   first=17.9777  last=0.827548
[ref ] set 'UGKWP': raw columns, no conversion
        rho: 22 pts  y=[0.872985, 25.6212]
        T  : 40 pts  y=[5.93707, 91.5955]
        p  : 37 pts  y=[3.03161, 226.975]
        u  : 43 pts  y=[0.569656, 17.9781]
[check] cyl_m20_order2_002063.csv: max|p - rho R T|/p = 0.00e+00
```

无异常；两套集均参与绘图与偏差统计。

### 4.3 压力单位修正后的真实对比

| 量 | WPD（动态压单位） | UGKS REF | UGKWP REF |
|---|---|---|---|
| `rho*` 峰值 | 19.57 | 23.73 | 25.62 |
| `T*` 峰值 | 95.65 | 88.76 | 91.60 |
| `p*` 峰值 | **220.11** | 231.32 | 226.98 |
| `u*` 峰值 | 18.32 | 17.98 | 17.98 |

旧的“p 峰值 483 vs 231”是 WPD 用 `p/p_inf`、REF 用 `p/(rhoU_ref^2)`
混用造成的 ×2 假差异；P4 工具统一到 REF 交付单位后，峰值为 220 vs 231/227
（约 −5% / −3%），不再有因子 2。

图：`examples/cylinder_M20_Kn1_refined/figures/m20_stagline_p4_rawref.png`

---

## 5. 数据本身的已知不一致（不由代码修正）

两套 REF 的远场值与互相之间的热力学关系并不一致：

- 远场：`rho*≈0.872`、`p*≈3.03`、`T*≈6.12`、`u*≈17.98`；
- `R_ref = median(p/(rho T))`：UGKS 0.597、UGKWP 0.602，范围 0.42–0.69。

这不是“差一个 2”的统一换算，P4 工具遂**原样展示**，不做任何修补。定量
对比前需要重新数字化/统一 REF 来源与归一化（见 REF 目录的
`extrator.lml` 原始工程）。
