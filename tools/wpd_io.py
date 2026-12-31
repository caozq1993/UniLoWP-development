#!/usr/bin/env python3
"""wpdMC 输出读取器。

求解器现在只写并行 HDF5 + XDMF：

    <stem>.h5         一个快照（节点、单元中心、六个单元场、壁面诊断）
    <stem>.xdmf       时间序列索引，ParaView 直接打开
    <stem>_mean.h5    在线时均场（onlineAverage），含 cell 与 wall，独立一份

本模块给绘图脚本提供统一入口，同时兼容旧的 .csv 输出：

    load_fields(path)   -> 结构化数组，字段 x,y,z,rho,u,v,w,T,p（单元中心）
    load_matrix(path)   -> 二维数组，列顺序与旧 CSV 完全一致（按 dim 决定）
    load_wall(path)     -> 壁面诊断结构化数组，或 None
    latest(dir)         -> 目录下最新的 .xdmf / .h5 / .csv

path 可以是 .xdmf（按 time 选帧）、.h5 或 .csv。
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


#- 壁面诊断列顺序，与求解器 /Wall/data 的 26 列一致（当前布局：几何、总量
#- p/tau/q、壁面态 Tw/Tghost/rhoGhost/滑移速度 uGx..uGz、准入指标）。历史
#- 布局按写入顺序前缀兼容，load_wall 按文件实际列宽截取/补零。
WALL_COLUMNS = [
    "x", "y", "z", "nx", "ny", "nz", "theta_deg", "area",
    "p_w",
    "tau_x", "tau_y", "tau_z", "tau",
    "q_w",
    "Tw", "Tghost", "rhoGhost", "uGx", "uGy", "uGz",
    "eta", "a0",
    "h_n",
    "aspect",
    "lambda_w",
    "r_over_lambda",
]

#- 旧布局（读取旧数据时按其列数映射的列名表；29 列为 channel 拆分未瘦身版）
WALL_COLUMNS_LEGACY = {
    29: [
        "x", "y", "z", "nx", "ny", "nz", "theta_deg", "area",
        "p_w", "p_w_wave", "p_w_part",
        "tau_x", "tau_y", "tau_z", "tau", "tau_wave", "tau_part",
        "q_w", "q_w_wave", "q_w_part",
        "Tw", "Tghost", "rhoGhost", "eta", "a0",
        "h_n", "aspect", "lambda_w", "r_over_lambda",
    ],
}

_FIELD_NAMES = ["x", "y", "z", "rho", "u", "v", "w", "T", "p"]


def _h5py():
    try:
        import h5py
    except ImportError:
        raise SystemExit(
            "需要 h5py 读取 HDF5 输出：\n"
            "    python3 -m pip install --user --break-system-packages h5py")
    return h5py


def _resolve_xdmf(path, time):
    """从 .xdmf 里选出网格，返回其 .h5 绝对路径。"""
    root = ET.parse(path).getroot()
    grids = root.findall(".//Grid[@GridType='Uniform']")
    if not grids:
        raise SystemExit(f"{path}: 没有 Uniform Grid")

    if time is None:
        grid = grids[-1]
    else:
        def key(g):
            t = g.find("Time")
            return abs(float(t.get("Value")) - time) if t is not None else 1e300
        grid = min(grids, key=key)

    item = grid.find("Geometry/DataItem")
    if item is None or not item.text:
        raise SystemExit(f"{path}: 该 Grid 没有 HDF Geometry")
    href = item.text.split(":")[0].strip()
    return os.path.join(os.path.dirname(os.path.abspath(path)), href)


def resolve(path, time=None):
    """返回 (实际数据文件路径, 类型)。类型为 'csv' 或 'h5'。"""
    p = str(path)
    low = p.lower()
    if low.endswith(".xdmf"):
        return _resolve_xdmf(p, time), "h5"
    if low.endswith(".h5") or low.endswith(".hdf5"):
        return p, "h5"
    if low.endswith(".csv"):
        return p, "csv"
    raise SystemExit(f"不支持的输入 '{p}'（请用 .xdmf/.h5/.csv）")


def dim_of(path, time=None):
    """返回 2 或 3（求解器写出的维度）。"""
    hp, kind = resolve(path, time)
    if kind == "csv":
        with open(hp) as f:
            header = f.readline()
        return 3 if ("w" in header and "z" in header) else 2
    h5py = _h5py()
    with h5py.File(hp, "r") as f:
        return int(f["Info/dim"][0])


def load_fields(path, time=None):
    """单元中心场，返回结构化数组，字段 x,y,z,rho,u,v,w,T,p。"""
    hp, kind = resolve(path, time)
    if kind == "csv":
        return np.genfromtxt(hp, delimiter=",", names=True)

    h5py = _h5py()
    with h5py.File(hp, "r") as f:
        c = np.asarray(f["Cells/Centers"][()], dtype=float)
        names = ("rho", "u", "v", "w", "T", "p")
        vals = {k: np.asarray(f["Fields"][k][()], dtype=float)
                for k in names}

    field_names = list(_FIELD_NAMES)
    dtype = np.dtype([(n, "f8") for n in field_names])
    out = np.empty(c.shape[0], dtype=dtype)
    out["x"], out["y"], out["z"] = c[:, 0], c[:, 1], c[:, 2]
    for k in field_names[3:]:
        out[k] = vals[k]
    return out


def paraview_line(path, x0, x1, y=0.0, z=0.0, n=400, x=None, y1=None):
    """从原始 HDF5 网格数据复刻 ParaView plot-over-line 的完整管线：

    1) CellDatatoPointData：共享每个网格节点的全部单元值求平均，得到
       节点值（ParaView 的默认平均模式）；
    2) vtkProbe：对线上每个采样点，在单元内用形函数插值节点值
       （quad 双线性 / hex8 三线性逆映射 Newton 迭代定位）。

    水平线：x0..x1 变化，y 固定；垂直线：传 x=x0=y0 的横坐标与
    y1=纵坐标终点（采样线 (x, y0..y1)，n 个点沿 y 变化）。

    hex8（轴对称楔形网格，phi=±2.5° 两层单胞厚）按标准 vtk 节点排序做
    三线性插值；轴线 r=0 落在网格内侧之外时（内层单元中心 r~1.8e-5 m），
    按 vtkProbe 的容差语义取参数坐标最小越界单元并钳位到 [-1,1] 外插，
    与 ParaView 的 FindAndGetCell 容差行为一致。

    这样不再依赖 ParaView 导出的 CSV，直接读求解器输出即可得到与
    ParaView 一致的光滑剖面（已对 cylinder Kn1 验证：与
    results_paraview.csv 平均偏差 ~1.4 K）。"""
    h5py = _h5py()
    hp, _ = resolve(path)
    with h5py.File(hp, "r") as f:
        pts = np.asarray(f["Points/XYZ"][()], dtype=float)
        conn = np.asarray(f["Cells/Connectivity"][()], dtype=int)
        cells = load_fields(hp)

    nn = conn.shape[1]

    #- step 1: cell -> point (average of all cells sharing the node)
    vals = {k: cells[k] for k in cells.dtype.names
            if k not in ("x", "y", "z")}
    pvals = {}
    for k, v in vals.items():
        wsum = np.zeros(len(pts))
        vsum = np.zeros(len(pts))
        np.add.at(wsum, conn.ravel(), 1.0)
        np.add.at(vsum, conn.ravel(), np.repeat(v, nn))
        pvals[k] = vsum/np.maximum(wsum, 1.0)

    #- step 2: probe the line with the element shape functions
    from scipy.spatial import cKDTree
    ccent = pts[conn].mean(axis=1)
    tree = cKDTree(ccent if nn == 8 else ccent[:, :2])

    def hex_params(quad3, xq):
        #- invert the trilinear hex map by Newton iteration.
        s, t, u = 0.0, 0.0, 0.0
        for _ in range(30):
            N = 0.125*np.array([
                (1-s)*(1-t)*(1-u), (1+s)*(1-t)*(1-u),
                (1+s)*(1+t)*(1-u), (1-s)*(1+t)*(1-u),
                (1-s)*(1-t)*(1+u), (1+s)*(1-t)*(1+u),
                (1+s)*(1+t)*(1+u), (1-s)*(1+t)*(1+u)])
            dN = 0.125*np.array([
                [-(1-t)*(1-u), -(1-s)*(1-u), -(1-s)*(1-t)],
                [ (1-t)*(1-u), -(1+s)*(1-u), -(1+s)*(1-t)],
                [ (1+t)*(1-u),  (1+s)*(1-u), -(1+s)*(1+t)],
                [-(1+t)*(1-u),  (1-s)*(1-u),  (1-s)*(1+t)],
                [-(1-t)*(1+u), -(1-s)*(1+u),  (1-s)*(1-t)],
                [ (1-t)*(1+u), -(1+s)*(1+u),  (1+s)*(1-t)],
                [ (1+t)*(1+u),  (1+s)*(1+u),  (1+s)*(1+t)],
                [-(1+t)*(1+u),  (1-s)*(1+u),  (1-s)*(1+t)]])
            J = dN.T@quad3
            try:
                d = np.linalg.solve(J, xq - N@quad3)
            except np.linalg.LinAlgError:
                return None
            s += d[0]; t += d[1]; u += d[2]
            if abs(d).max() < 1.0e-13:
                break
        return s, t, u

    def probe(xq):
        best = {}
        bestScore = np.inf
        for c in tree.query(xq if nn == 8 else xq[:2], k=10)[1]:
            quad = pts[conn[c]]
            if nn == 4:
                #- bilinear quad: invert the map by Newton iteration.
                p = quad[:, :2]
                s, t = 0.0, 0.0
                for _ in range(30):
                    N = 0.25*np.array([(1-s)*(1-t), (1+s)*(1-t),
                                       (1+s)*(1+t), (1-s)*(1+t)])
                    dN = 0.25*np.array([[-(1-t), -(1-s)],
                                        [ (1-t), -(1+s)],
                                        [ (1+t),  (1+s)],
                                        [-(1+t),  (1-s)]])
                    J = dN.T@p
                    ds, dt = np.linalg.solve(J, xq[:2] - N@p)
                    s += ds; t += dt
                    if abs(ds) < 1.0e-13 and abs(dt) < 1.0e-13:
                        break
                inside = (-1-1e-9 <= s <= 1+1e-9) and (-1-1e-9 <= t <= 1+1e-9)
                N = 0.25*np.array([(1-s)*(1-t), (1+s)*(1-t),
                                   (1+s)*(1+t), (1-s)*(1+t)])
                score = max(abs(s), abs(t))
            elif nn == 8:
                #- trilinear hex (standard vtk node ordering).
                res = hex_params(quad, xq)
                if res is None:
                    continue
                s, t, u = res
                score = max(abs(s), abs(t), abs(u))
                inside = score <= 1 + 1e-6
                s, t, u = (np.clip(v, -1, 1) for v in (s, t, u))
                N = 0.125*np.array([
                    (1-s)*(1-t)*(1-u), (1+s)*(1-t)*(1-u),
                    (1+s)*(1+t)*(1-u), (1-s)*(1+t)*(1-u),
                    (1-s)*(1-t)*(1+u), (1+s)*(1-t)*(1+u),
                    (1+s)*(1+t)*(1+u), (1-s)*(1+t)*(1+u)])
            else:
                #- linear triangle: barycentric coordinates.
                p = quad[:, :2]
                x1, x2, x3 = p
                den = ((x2[1]-x3[1])*(x1[0]-x3[0])
                       + (x3[0]-x2[0])*(x1[1]-x3[1]))
                if abs(den) < 1.0e-30:
                    continue
                a = ((x2[1]-x3[1])*(xq[0]-x3[0])
                     + (x3[0]-x2[0])*(xq[1]-x3[1]))/den
                b = ((x3[1]-x1[1])*(xq[0]-x3[0])
                     + (x1[0]-x3[0])*(xq[1]-x3[1]))/den
                N = np.array([a, b, 1.0-a-b])
                inside = (N >= -1e-9).all()
                score = 1.0 + (max(0.0, -N.min()) if N.min() < 0 else 0.0)
            if inside:
                for k in vals:
                    best[k] = N@pvals[k][conn[c]]
                return best
            if score < bestScore:
                bestScore = score
                best = {k: N@pvals[k][conn[c]] for k in vals}
        return best

    xs = np.linspace(x0, x1, n)
    vertical = (x is not None and y1 is not None)
    out = np.empty(n, dtype=[("x", "f8")] + [(k, "f8") for k in vals])
    for i in range(n):
        if vertical:
            #- vertical line: fixed abscissa x, ordinate sweeps y0..y1;
            #- the returned "x" column carries the ordinate value.
            q = np.array([x, xs[i], z])
        else:
            q = np.array([xs[i], y, z])
        got = probe(q)
        for k in vals:
            out[k][i] = got.get(k, np.nan)
    #- horizontal line: "x" carries the abscissa; vertical line: the
    #- ordinate along the line.  (Always set: leaving the field untouched
    #- would expose np.empty garbage to the caller.)
    out["x"] = xs
    return out


def sample_line(fields, x0, x1, y=0.0, z=0.0, n=400, point_data=True):
    """沿直线 (x0..x1, y, z) 对单元中心场做线性插值（ParaView plot-over-line
    的等价物）。旧脚本用 |y|<带宽 挑单元再按 x 排序，在法向梯度大的驻点区
    会把同一 x 处不同 y 的单元串成锯齿；这里用 Delaunay 线性插值精确落在
    指定线上，返回结构化数组（含插值出的全部场）。

    point_data=True（默认）先做一次 Cell-to-Point 等效平均——k=6 近邻单元
    反距离加权，逼近 ParaView 里 CellDatatoPointData（共享节点的全部单元
    求平均）的平滑强度；point_data=False 则保留原始单元值线性插值。
    优先使用 paraview_line()：它读网格本体做真正的形函数插值。"""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    pts = np.column_stack([fields["x"], fields["y"],
                           fields["z"] if "z" in fields.dtype.names
                           else np.zeros(len(fields))])
    vals = {k: fields[k] for k in fields.dtype.names if k not in ("x", "y", "z")}
    tri = Delaunay(pts[:, :2])
    xs = np.linspace(x0, x1, n)
    q = np.column_stack([xs, np.full(n, y)])
    out = np.empty(n, dtype=[("x", "f8")] + [(k, "f8") for k in vals])
    out["x"] = xs
    if point_data:
        #- Cell-to-Point 等效：k=6 近邻单元反距离平方加权平均，逼近
        #- ParaView 对共享网格节点的全部单元求平均的平滑强度
        #-（与 ParaView 导出的 results_paraview.csv 平均偏差 < 5 K）。
        from scipy.spatial import cKDTree
        tree = cKDTree(pts[:, :2])
        dist, idx = tree.query(q, k=6)
        w = 1.0/np.maximum(dist, 1.0e-9)**2
        for k, v in vals.items():
            out[k] = np.sum(v[idx]*w, axis=1)/np.sum(w, axis=1)
    else:
        for k, v in vals.items():
            out[k] = LinearNDInterpolator(tri, v)(q)
    return out


def speed(fields):
    """速度模长 |U| = hypot(u, v, w)。

    一切壁面伪速度的判据都必须用这个量，不能只看某个分量。在等温壁附近
    伪速度可能完全长在横向分量上：沿 x 流动、沿 y 加密的网格，其失稳表现
    为 |v| 增长而 |u| 基本不变，只看 max|u| 会把失稳误判为稳定。
    """
    return np.sqrt(fields["u"]**2 + fields["v"]**2 + fields["w"]**2)


def max_speed(path, time=None):
    """max|U|，壁面伪速度的统一判据。"""
    return float(speed(load_fields(path, time)).max())


def load_matrix(path, time=None):
    """二维数组，列顺序与旧求解器 CSV 相同。

    2-D: x,y,rho,u,v,T,p
    3-D: x,y,z,rho,u,v,w,T,p
    """
    d = load_fields(path, time)
    if dim_of(path, time) == 3:
        cols = ["x", "y", "z", "rho", "u", "v", "w", "T", "p"]
    else:
        cols = ["x", "y", "rho", "u", "v", "T", "p"]
    return np.column_stack([d[c] for c in cols])


def load_wall(path, time=None):
    """壁面诊断结构化数组（字段见 WALL_COLUMNS）；没有壁面数据返回 None。"""
    hp, kind = resolve(path, time)
    if kind == "csv":
        return np.genfromtxt(hp, delimiter=",", names=True)

    h5py = _h5py()
    with h5py.File(hp, "r") as f:
        if "Wall/data" not in f:
            return None
        a = np.asarray(f["Wall/data"][()], dtype=float)

    #- 列名按文件实际列宽选择：当前 26 列布局或历史布局；未知宽度按当前
    #- 表前缀截取（缺失的尾部列补零）。
    n = a.shape[1]
    names = (WALL_COLUMNS_LEGACY.get(n, WALL_COLUMNS)
             if n != len(WALL_COLUMNS) else WALL_COLUMNS)
    #- dtype 覆盖当前与历史布局的全字段并集并预零：当前布局没有、历史布局
    #- 有（或反之）的字段统一补零，调用方无需分支。numpy 结构化数组不能
    #- 事后补字段，必须在构造时一次定齐。
    all_names = list(WALL_COLUMNS)
    for v in WALL_COLUMNS_LEGACY.values():
        for name in v:
            if name not in all_names:
                all_names.append(name)
    dtype = np.dtype([(name, "f8") for name in all_names])
    out = np.zeros(a.shape[0], dtype=dtype)
    for i, name in enumerate(names):
        out[name] = a[:, i]
    return out


def _grid_count(path):
    try:
        root = ET.parse(path).getroot()
        return len(root.findall(".//Grid[@GridType='Uniform']"))
    except Exception:
        return 0


def latest(directory, exclude_mean=True):
    """目录下最新的输出路径：优先 .xdmf 时间序列，其次 .h5，再次 .csv。"""
    d = Path(directory)

    def keep(p):
        return not (exclude_mean and p.stem.endswith("_mean"))

    xdmf = [p for p in d.glob("*.xdmf") if keep(p)]
    if xdmf:
        #- 时间步最多的集合就是正式快照序列。
        return str(max(xdmf, key=lambda p: (_grid_count(p),
                                            os.path.getmtime(p))))
    h5 = [p for p in d.glob("*.h5") if keep(p)]
    if h5:
        return str(max(h5, key=os.path.getmtime))
    csv = [p for p in d.glob("*.csv")
           if keep(p) and not p.stem.endswith("_wall")]
    if csv:
        return str(max(csv, key=os.path.getmtime))
    raise SystemExit(f"{d}: 没有 .xdmf/.h5/.csv 输出")
