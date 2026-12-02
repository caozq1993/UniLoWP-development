#!/usr/bin/env python3
"""wpdMC 输出读取器。

求解器现在只写并行 HDF5 + XDMF：

    <stem>.h5         一个快照（节点、单元中心、六个单元场、壁面诊断）
    <stem>.xdmf       时间序列索引，ParaView 直接打开
    <stem>_mean.h5    时均场（steadyAverage），独立一份

本模块给绘图脚本提供统一入口，同时兼容旧的 .csv 输出：

    load_fields(path)   -> 结构化数组，字段 x,y,z,rho,u,v,w,T,p（单元中心）
    load_wall(path)     -> 壁面诊断结构化数组，或 None
    latest(dir)         -> 目录下最新的 .xdmf / .h5 / .csv

path 可以是 .xdmf（按 time 选帧）、.h5 或 .csv。
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


#- 壁面诊断列顺序，与求解器 /Wall/data 的 33 列、旧 *_wall.csv 表头一致。
WALL_COLUMNS = [
    "x", "y", "z", "nx", "ny", "nz", "theta_deg", "area",
    "p_w", "p_w_wave", "p_w_part",
    "tau_x", "tau_y", "tau_z", "tau", "tau_wave", "tau_part",
    "q_w", "q_w_wave", "q_w_part",
    "Tw", "Tghost", "rhoGhost", "eta", "a0",
    "q_w_wave_thr", "q_w_corr", "q_w_cross", "q_w_throttle",
    "dut_dn_ghost", "dut_dn_gas", "dT_dn_ghost", "dT_dn_gas", "p_corr",
    "mp_frac",
    "h_n",
    "aspect",
    "lambda_w",
    "r_over_lambda",
]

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
        vals = {k: np.asarray(f["Fields"][k][()], dtype=float)
                for k in ("rho", "u", "v", "w", "T", "p")}

    dtype = np.dtype([(n, "f8") for n in _FIELD_NAMES])
    out = np.empty(c.shape[0], dtype=dtype)
    out["x"], out["y"], out["z"] = c[:, 0], c[:, 1], c[:, 2]
    for k in ("rho", "u", "v", "w", "T", "p"):
        out[k] = vals[k]
    return out


def speed(fields):
    """速度模长 |U| = hypot(u, v, w)。

    一切壁面伪速度的判据都必须用这个量，不能只看某个分量。在等温壁附近
    伪速度可能完全长在横向分量上：沿 x 流动、沿 y 加密的网格，其失稳表现
    为 |v| 增长而 |u| 基本不变，只看 max|u| 会把失稳误判为稳定。
    """
    return np.sqrt(fields["u"]**2 + fields["v"]**2 + fields["w"]**2)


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

    dtype = np.dtype([(n, "f8") for n in WALL_COLUMNS])
    out = np.empty(a.shape[0], dtype=dtype)
    #- Older runs predate the trailing diagnostic columns; leave them zero.
    for i, n in enumerate(WALL_COLUMNS):
        out[n] = a[:, i] if i < a.shape[1] else 0.0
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
