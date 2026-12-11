"""Quad-mesh rerun: per-field paper-style contours, mesh plot and
centreline comparison against the digitised UGKWP reference.

Usage: python3 plot_uni_rerun.py [kn01|kn1]
Writes figures/cavity_uni_rerun_<case>_<u|v|mach|T>.png,
figures/cavity_uni_rerun_<case>_mesh.png and
figures/cavity_uni_rerun_<case>_centerlines.png in this directory.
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
LID = 50.0
GAMMA = 1.4
GAS_R = 208.132
U_LEVELS = np.arange(-0.10, 0.601, 0.05)
V_LEVELS = np.arange(-0.16, 0.161, 0.02)
YLIM = {"kn01": 0.7, "kn1": 0.5}

RUNS = {
    "kn01": ("cavity_36x36_quad.msh", "output/cavity36_kn0.1_q36_mean.h5",
             os.path.join(HERE, "REF")),
    "kn1": ("cavity_36x36_quad.msh", "../cavity_kn1/output/cavity36_kn1_q36_mean.h5",
            os.path.join(HERE, "..", "cavity_kn1", "REF")),
}


def load_cmap(name):
    with open(os.path.join(HERE, name)) as f:
        pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
    return LinearSegmentedColormap.from_list(name[:-5], pts[:, 1:], N=256)


def load_nodes(name):
    nodes = []
    with open(os.path.join(HERE, name)) as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$Nodes":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                nodes.append((float(p[1]), float(p[2])))
            i += 2 + n
            continue
        i += 1
    return np.asarray(nodes)


def centerlines(d):
    #- Pick only the single nearest row/column of cell centres to the
    #- requested line; a band would mix two rows and draw a sawtooth.
    #- Wall values (coord 0 and 1) are one-sided two-cell extrapolations
    #- of the mean field: the solver stores no gas-side wall velocity, and
    #- the ghost state carries the WALL velocity, not the slip.
    xu = np.sort(np.unique(np.round(d["x"], 6)))
    yv = np.sort(np.unique(np.round(d["y"], 6)))
    iu = np.argmin(np.abs(xu - 0.5))
    m = np.isclose(np.round(d["x"], 6), xu[iu])
    o = np.argsort(d["y"][m])
    yu, uu = d["y"][m][o], d["u"][m][o]
    u_y0 = uu[0] + (uu[0] - uu[1])*0.5
    u_y1 = uu[-1] + (uu[-1] - uu[-2])*0.5
    jv = np.argmin(np.abs(yv - 0.5))
    m = np.isclose(np.round(d["y"], 6), yv[jv])
    o = np.argsort(d["x"][m])
    xv, vv = d["x"][m][o], d["v"][m][o]
    v_x0 = vv[0] + (vv[0] - vv[1])*0.5
    v_x1 = vv[-1] + (vv[-1] - vv[-2])*0.5
    return (yu, uu, u_y0, u_y1), (xv, vv, v_x0, v_x1)


def field_fig(xc, yc, f, levels, cmap, cbar_label, out):
    fig, ax = plt.subplots(figsize=(8, 7))
    cf = ax.contourf(xc, yc, f, levels=levels, cmap=cmap)
    ax.contour(xc, yc, f, levels=levels, colors="k", linewidths=0.5)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x", fontsize=14)
    ax.set_ylabel("y", fontsize=14)
    ax.tick_params(labelsize=10)
    fig.colorbar(cf, ax=ax, shrink=0.9, label=cbar_label)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "kn01"
    mesh_file, run, refdir = RUNS[tag]
    d = wpd_io.load_fields(os.path.join(HERE, run))
    os.makedirs(FIG, exist_ok=True)
    fast = load_cmap("fast_colorMap.json")
    c2w = load_cmap("coolToWarm_colorMap.json")

    nodes = load_nodes(mesh_file)
    xs = np.sort(np.unique(nodes[:, 0]))
    ys = np.sort(np.unique(nodes[:, 1]))
    nx, ny = len(xs), len(ys)
    dx, dy = xs[1]-xs[0], ys[1]-ys[0]
    xc = 0.5*(xs[:-1] + xs[1:])
    yc = 0.5*(ys[:-1] + ys[1:])

    def quad_field(f):
        i = np.clip(np.floor((d["x"] - xs[0])/dx).astype(int), 0, nx-2)
        j = np.clip(np.floor((d["y"] - ys[0])/dy).astype(int), 0, ny-2)
        m = np.full((ny-1, nx-1), np.nan)
        m[j, i] = f
        return m

    mach = wpd_io.speed(d)/np.sqrt(GAMMA*GAS_R*d["T"])
    fu = quad_field(d["u"])/LID
    fv = quad_field(d["v"])/LID
    fm = quad_field(mach)
    fT = quad_field(d["T"])
    mlev = np.linspace(0, np.nanmax(fm), 11)
    Tlev = np.linspace(np.nanmin(fT), np.nanmax(fT), 11)

    field_fig(xc, yc, fu, U_LEVELS, fast, "u/U_lid",
              os.path.join(FIG, "cavity_uni_rerun_%s_u.png" % tag))
    field_fig(xc, yc, fv, V_LEVELS, fast, "v/U_lid",
              os.path.join(FIG, "cavity_uni_rerun_%s_v.png" % tag))
    field_fig(xc, yc, fm, mlev, fast, "Ma",
              os.path.join(FIG, "cavity_uni_rerun_%s_mach.png" % tag))
    field_fig(xc, yc, fT, Tlev, c2w, "T [K]",
              os.path.join(FIG, "cavity_uni_rerun_%s_T.png" % tag))

    #- Mesh alone: black cell edges on white.
    fig, ax = plt.subplots(figsize=(8, 8))
    for xv in xs:
        ax.plot([xv, xv], [ys[0], ys[-1]], color="k", lw=0.5)
    for yv in ys:
        ax.plot([xs[0], xs[-1]], [yv, yv], color="k", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.tick_params(labelsize=12)
    fig.savefig(os.path.join(FIG, "cavity_uni_rerun_%s_mesh.png" % tag),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    #- Normalised centreline comparison, paper style.
    ru = np.loadtxt(os.path.join(refdir, "u_ugkwp.txt"), skiprows=1)
    rv = np.loadtxt(os.path.join(refdir, "v_ugkwp.txt"), skiprows=1)
    (yu, uu, u_y0, u_y1), (xv, vv, v_x0, v_x1) = centerlines(d)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(np.r_[0, yu, 1], np.r_[u_y0, uu, u_y1]/LID, "-", lw=1.6,
            color="C3", label="u")
    ax.plot(np.r_[0, xv, 1], np.r_[v_x0, vv, v_x1]/LID, "-", lw=1.6,
            color="C0", label="v")
    ax.plot(ru[:, 0], ru[:, 1], "o", color="k", ms=4, label="u, UGKWP")
    ax.plot(rv[:, 0], rv[:, 1], "s", color="0.45", ms=4, label="v, UGKWP")
    ax.set_xlabel("normalized coordinate", fontsize=14)
    ax.set_ylabel("normalized velocity", fontsize=14)
    ax.tick_params(labelsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.15, YLIM[tag])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=14, loc="lower right")
    fig.savefig(os.path.join(FIG,
                "cavity_uni_rerun_%s_centerlines.png" % tag),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("%s: u wall [%.3f, %.3f] v wall [%.3f, %.3f] (normalised)"
          % (tag, u_y0/LID, u_y1/LID, v_x0/LID, v_x1/LID))


if __name__ == "__main__":
    main()
