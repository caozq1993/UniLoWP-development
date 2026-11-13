#!/usr/bin/env python3
"""Filled contours of the lid-driven cavity (Zhu et al. 2019, cavity section).

For every case directory given on the command line (default: the three
cavity cases of examples/) this script draws, from the steady-window mean
output/<case>_mean.csv,

    (a) u/U_lid,  (b) v/U_lid,  (c) |u|/U_lid with streamlines

and writes figures/cavity_contours.png.  A 3 x 3 comparison figure
(rows = Kn, columns = the three fields) is written to
figures/cavity_contours_allKn.png of the first case and copied into the
figures/ directory of the other cases.

Cell values are moved to the mesh nodes by averaging all triangles that
share a node and are then contoured on the triangular mesh.  That node
averaging is purely a visual interpolation (what ParaView does for cell
data); it removes part of the cell-to-cell Monte Carlo jitter while leaving
the centreline profiles (plot_profiles.py) untouched.

Common style: axis titles 16 pt, tick labels 14 pt, no figure title.
"""
import glob
import os
import re
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.interpolate import LinearNDInterpolator

LABEL_FS = 16
TICK_FS = 14
U_LID = 50.0


def readGmsh(path):
    """Return (nodes, triangles) of a Gmsh 2.2 ASCII mesh."""
    nodes = {}
    tris = []
    section = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("$"):
                section = s[1:]
                if section == "Nodes":
                    f.readline()                      # node count
                elif section == "Elements":
                    f.readline()                      # element count
                continue
            if not s:
                continue
            if section == "Nodes":
                p = s.split()
                nodes[int(p[0])] = (float(p[1]), float(p[2]))
            elif section == "Elements":
                p = [int(v) for v in s.split()]
                if p[1] == 2:                         # 3-node triangle
                    ntag = p[2]
                    tris.append(tuple(p[3 + ntag:6 + ntag]))
    return nodes, np.array(tris, dtype=int)


def meanFile(case, outdir="output"):
    exact = os.path.join(case, outdir,
                         os.path.basename(case) + "_mean.csv")
    if os.path.isfile(exact):
        return exact
    hits = sorted(glob.glob(os.path.join(case, outdir, "*_mean.csv")))
    if hits:
        return hits[-1]
    #- A case may write into a variant directory (e.g. output_n100 for the
    #- Kn = 10 run); fall back to the newest mean file of any output* dir.
    hits = sorted(glob.glob(os.path.join(case, "output*", "*_mean.csv")),
                  key=os.path.getmtime)
    return hits[-1] if hits else None


def meshFile(case):
    """The mesh named by the deck, so a re-meshed case needs no edit here."""
    with open(os.path.join(case, "input.conf")) as f:
        for line in f:
            s = line.split("#")[0].split()
            if len(s) >= 2 and s[0] == "mesh.file":
                return os.path.join(case, s[1])
    sys.exit("no 'mesh.file' in %s/input.conf" % case)


def nodeValues(case, outdir="output"):
    """Attach the cell field of the mean CSV to the mesh nodes."""
    nodes, tris = readGmsh(meshFile(case))
    f = meanFile(case, outdir)
    if f is None:
        sys.exit("no *_mean.csv in %s/%s" % (case, outdir))
    d = np.genfromtxt(f, delimiter=",", names=True)

    keys = sorted(nodes)
    index = {k: i for i, k in enumerate(keys)}
    tri = np.vectorize(index.get)(tris)
    vx = np.array([nodes[k][0] for k in keys])
    vy = np.array([nodes[k][1] for k in keys])
    cen = np.column_stack([vx, vy])[tri].mean(axis=1)

    #- The cell order in the CSV is rank based, so every row is mapped to its
    #- triangle by the rank of its centre in x and in y.  A rank match stays
    #- exact for any monotone per-axis stretching, while a nearest-centre
    #- match breaks once the mesh file is re-generated as the paper's
    #- wall-clustered grid but the CSV still holds uniform-mesh centres.
    def rank(v):
        u = np.unique(np.round(v, 12))
        return np.searchsorted(u, np.round(v, 12)), len(u)
    mx, nux = rank(cen[:, 0])
    my, nuy = rank(cen[:, 1])
    dx, ndx = rank(d["x"])
    dy, ndy = rank(d["y"])
    if (nux, nuy) != (ndx, ndy):
        sys.exit("mesh grid %dx%d does not match data grid %dx%d in %s"
                 % (nux, nuy, ndx, ndy, case))
    lookup = {(a, b): t for t, (a, b) in enumerate(zip(mx, my))}
    try:
        idx = np.array([lookup[(a, b)] for a, b in zip(dx, dy)])
    except KeyError:
        sys.exit("cannot map the cells of %s onto the mesh" % case)
    if np.unique(idx).size != idx.size:
        sys.exit("non-unique cell mapping in %s" % case)
    tri = tri[idx]                       # triangles in CSV row order
    ccen = cen[idx]                      # their centres, CSV row order
    if np.abs(ccen - np.column_stack([d["x"], d["y"]])).max() > 1.0e-9:
        print("note    : %s data were produced on the original uniform mesh,"
              " mapped onto the current mesh by cell rank" % case)

    out = {}
    for q in ("u", "v", "T", "p"):
        s = np.zeros(len(keys))
        n = np.zeros(len(keys))
        for k in range(3):
            np.add.at(s, tri[:, k], d[q])
            np.add.at(n, tri[:, k], 1.0)
        out[q] = s/n
    return Triangulation(vx, vy, tri), out, ccen, d


def drawField(ax, tri, val, cbl, cmap, levels, cbar=True):
    cf = ax.tricontourf(tri, val, levels=levels, cmap=cmap, extend="both")
    ax.tricontour(tri, val, levels=levels, colors="k", linewidths=0.35,
                  alpha=0.45)
    ax.set_aspect("equal")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$x$", fontsize=LABEL_FS)
    ax.set_ylabel(r"$y$", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    if cbar:
        cb = plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.04,
                          format="%.2f")
        cb.set_label(cbl, fontsize=13)
        cb.ax.tick_params(labelsize=10)
    return cf


def drawStreamlines(ax, ccen, d):
    #- streamplot needs a structured grid: interpolate the cell velocities.
    g = np.linspace(0.0, 1.0, 81)
    X, Y = np.meshgrid(g, g)
    fu = LinearNDInterpolator(ccen, d["u"])
    fv = LinearNDInterpolator(ccen, d["v"])
    U = fu(X, Y)
    V = fv(X, Y)
    ax.streamplot(X, Y, U/U_LID, V/U_LID, color="k", linewidth=0.7,
                  density=1.15, arrowsize=0.7)


def caseKn(case):
    m = re.search(r"kn([0-9.]+)$", case)
    return m.group(1) if m else os.path.basename(case)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    argv = sys.argv[1:]
    outdir = "output"
    if "--outdir" in argv:
        i = argv.index("--outdir")
        outdir = argv[i + 1]
        del argv[i:i + 2]
    cases = (argv if argv else
             sorted(glob.glob(os.path.join(os.path.dirname(here),
                                           "cavity_kn*"))))

    data = [(case,) + nodeValues(case, outdir) for case in cases]

    #- Shared colour scales (one per field across all Kn), so both the
    #- per-case figures and the comparison figure are comparable.  41 levels
    #- keep the slow recirculation visible inside the u/v core.
    umax = max(np.abs(o["u"]).max() for _, _, o, _, _ in data)/U_LID
    vmax = max(np.abs(o["v"]).max() for _, _, o, _, _ in data)/U_LID
    smax = max(np.hypot(o["u"], o["v"]).max() for _, _, o, _, _ in data)/U_LID
    lu = np.linspace(-umax, umax, 41)
    lv = np.linspace(-vmax, vmax, 41)
    lsp = np.linspace(0.0, smax, 41)

    for case, tri, out, ccen, d in data:
        fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.6))
        drawField(axs[0], tri, out["u"]/U_LID,
                  r"$u/U_{lid}$", "RdBu_r", lu)
        drawField(axs[1], tri, out["v"]/U_LID,
                  r"$v/U_{lid}$", "RdBu_r", lv)
        sp = np.hypot(out["u"], out["v"])/U_LID
        drawField(axs[2], tri, sp, r"$|\mathbf{u}|/U_{lid}$", "viridis", lsp)
        drawStreamlines(axs[2], ccen, d)
        fig.tight_layout()
        fo = os.path.join(case, "figures", "cavity_contours.png")
        os.makedirs(os.path.dirname(fo), exist_ok=True)
        fig.savefig(fo, dpi=160)
        plt.close(fig)
        print("wrote    : %s" % fo)
        print("  u in [%.2f, %.2f] U_lid, |u| max %.2f U_lid"
              % ((out["u"].min()/U_LID, out["u"].max()/U_LID,
                  sp.max())))

    #- 3 x 3 comparison figure: rows = Kn, columns = u, v, |u|
    nr = len(data)
    fig, axs = plt.subplots(nr, 3, figsize=(13.5, 3.25*nr))
    axs = np.atleast_2d(axs)
    for r, (case, tri, out, ccen, d) in enumerate(data):
        top = (r == 0)
        drawField(axs[r, 0], tri, out["u"]/U_LID, r"$u/U_{lid}$", "RdBu_r",
                  lu, cbar=top)
        drawField(axs[r, 1], tri, out["v"]/U_LID, r"$v/U_{lid}$", "RdBu_r",
                  lv, cbar=top)
        sp = np.hypot(out["u"], out["v"])/U_LID
        drawField(axs[r, 2], tri, sp, r"$|\mathbf{u}|/U_{lid}$", "viridis",
                  lsp, cbar=top)
        drawStreamlines(axs[r, 2], ccen, d)
        axs[r, 0].text(0.03, 0.95, r"$Kn = %s$" % caseKn(case),
                       transform=axs[r, 0].transAxes, fontsize=13,
                       va="top", ha="left",
                       bbox=dict(fc="white", ec="none", alpha=0.75, pad=2))
    fig.tight_layout(pad=0.35, h_pad=0.15, w_pad=0.35)
    first = os.path.join(data[0][0], "figures", "cavity_contours_allKn.png")
    fig.savefig(first, dpi=160)
    plt.close(fig)
    print("wrote    : %s" % first)
    for case, *_ in data[1:]:
        dst = os.path.join(case, "figures", "cavity_contours_allKn.png")
        shutil.copyfile(first, dst)
        print("copied   : %s" % dst)


if __name__ == "__main__":
    main()
