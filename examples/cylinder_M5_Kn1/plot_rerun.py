"""Quad-mesh rerun: one figure per quantity against DUGKS/DSMC REF.

Usage: python3 plot_rerun.py [kn01|kn1]
Writes LaTeX-ready cylinder_stagline_<case>_{rho,u,T}.png,
cylinder_wall_<case>_{p,tau,q}.png and the shared cylinder_mesh.png.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import wpd_io  # noqa: E402

FIG = os.path.join(HERE, "figures")
GAMMA = 1.4
GAS_R = 208.132
R0 = 0.01

#- per-case: h5, mesh, DUGKS ref naming, heat-flux ref naming
CASES = {
    "kn01": dict(
        h5="output/cyl_m5_r0p01_kn01_quad.h5",
        mesh="cylinder_M5_r0p01_h0216_h2p4_bl6_quad80x60.msh",
        dugks="_dugks", dsmc="_dsmc", heat="heatFlux"),
    "kn1": dict(
        h5="output/cyl_m5_r0p01_kn1_quad.h5",
        mesh="cylinder_M5_r0p01_quad80x60.msh",
        dugks="", dsmc="_dsmc", heat="heatflux"),
}
STYLE = dict(mesh=12, label=14, tick=10, legend=12)


def load_cmap(name):
    with open(os.path.join(HERE, name)) as f:
        pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
    return LinearSegmentedColormap.from_list(name[:-5], pts[:, 1:], N=256)


def load_quad_edges(name):
    """Node coordinates and quad-edge segments (type 3 elements)."""
    nodes, quads = {}, []
    sec = None
    nm = None
    with open(os.path.join(HERE, name)) as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$Nodes":
            sec = "n"
            nm = None
            i += 1
            continue
        if s == "$Elements":
            sec = "e"
            nm = None
            i += 1
            continue
        if s.startswith("$End"):
            sec = None
            i += 1
            continue
        if sec not in ("n", "e"):
            i += 1
            continue
        if nm is None:
            nm = int(s)
            i += 1
            continue
        p = s.split()
        nm -= 1
        if sec == "n":
            nodes[int(p[0])] = (float(p[1]), float(p[2]))
        elif int(p[1]) == 3:
            quads.append([int(k) for k in p[3+int(p[2]):]])
        i += 1
    seg = set()
    for q in quads:
        for k in range(4):
            a, b = q[k], q[(k+1) % 4]
            seg.add((min(a, b), max(a, b)))
    return nodes, seg


def one_fig(xs, ys, refs, xlabel, ylabel, out):
    """refs: list of (x, y, marker kwargs); UniLoWP drawn first."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(xs, ys, "-", lw=1.6, color="C3", label="UniLoWP")
    for rx, ry, kw in refs:
        ax.plot(rx, ry, **kw)
    ax.set_xlabel(xlabel, fontsize=STYLE["label"])
    ax.set_ylabel(ylabel, fontsize=STYLE["label"])
    ax.tick_params(labelsize=STYLE["tick"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=STYLE["legend"])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "kn1"
    cfg = CASES[tag]
    d = wpd_io.load_fields(os.path.join(HERE, cfg["h5"]))
    os.makedirs(FIG, exist_ok=True)
    ref = lambda base, kind: "%s%s.txt" % (
        base, cfg["dugks"] if kind == "dugks" else cfg["dsmc"])
    stag_names = {"density": "rho", "temperature": "T", "velocity": "u"}
    wall_names = {"pressure": "p", "shearstress": "tau", "heatflux": "q"}

    #- Mesh alone: black quad edges on white.
    nodes, seg = load_quad_edges(cfg["mesh"])
    fig, ax = plt.subplots(figsize=(8, 8))
    for a, b in seg:
        ax.plot([nodes[a][0], nodes[b][0]],
                [nodes[a][1], nodes[b][1]], color="k", lw=0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]", fontsize=STYLE["mesh"])
    ax.set_ylabel("y [m]", fontsize=STYLE["mesh"])
    ax.tick_params(labelsize=STYLE["mesh"])
    fig.savefig(os.path.join(FIG, "cylinder_mesh.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    #- Stagnation-line profiles (front stagnation at x = -R0).
    m = (np.abs(d["y"]) < 0.005) & (d["x"] <= -R0)
    o = np.argsort(d["x"][m])
    xs = d["x"][m][o]
    spd = wpd_io.speed(d)
    specs = (
        ("density", d["rho"], "Density $(\\mathrm{kg/m^3})$"),
        ("temperature", d["T"], "Temperature $(\\mathrm{K})$"),
        ("velocity", spd, "velocity $(\\mathrm{m/s})$"),
    )
    for base, val, ylab in specs:
        r_d = np.loadtxt(os.path.join(HERE, "REF", ref(base, "dugks")),
                         skiprows=1)
        r_s = np.loadtxt(os.path.join(HERE, "REF", ref(base, "dsmc")),
                         skiprows=1)
        one_fig(xs, val[m][o],
                [(r_d[:, 0], r_d[:, 1],
                  dict(marker="s", color="k", mfc="none", ms=5,
                       ls="none", label="DUGKS")),
                 (r_s[:, 0], r_s[:, 1],
                  dict(marker="^", color="C0", ms=5, ls="none",
                       label="DSMC"))],
                "$x\\ (\\mathrm{m})$", ylab,
                os.path.join(FIG, "cylinder_stagline_%s_%s.png"
                             % (tag, stag_names[base])))

    #- Wall coefficient distributions (stagnation at theta = 0).
    w = wpd_io.load_wall(os.path.join(HERE, cfg["h5"]))
    th = np.mod(w["theta_deg"] + 180.0, 360.0)
    o = np.argsort(th)
    th = th[o]
    refs = {"pressure": "pressure", "shearstress": "shearstress",
            "heatflux": cfg["heat"]}
    wspecs = (
        ("pressure", "p_w", "Pressure $(\\mathrm{Pa})$"),
        ("shearstress", "tau", "Shear stress $(\\mathrm{Pa})$"),
        ("heatflux", "q_w", "Heat flux $(\\mathrm{W/m^2})$"),
    )
    for base, wkey, ylab in wspecs:
        r_d = np.loadtxt(os.path.join(HERE, "REF", ref(refs[base], "dugks")),
                         skiprows=1)
        r_s = np.loadtxt(os.path.join(HERE, "REF", ref(refs[base], "dsmc")),
                         skiprows=1)
        one_fig(th, w[wkey][o],
                [(r_d[:, 0], r_d[:, 1],
                  dict(marker="s", color="k", mfc="none", ms=5,
                       ls="none", label="DUGKS")),
                 (r_s[:, 0], r_s[:, 1],
                  dict(marker="^", color="C0", ms=5, ls="none",
                       label="DSMC"))],
                "$\\theta\\ (^{\\circ})$", ylab,
                os.path.join(FIG, "cylinder_wall_%s_%s.png"
                             % (tag, wall_names[base])))

    print("%s: %d wall faces, Ma_max=%.2f -> figures written"
          % (tag, len(th), (spd/np.sqrt(GAMMA*GAS_R*d["T"])).max()))


if __name__ == "__main__":
    main()
