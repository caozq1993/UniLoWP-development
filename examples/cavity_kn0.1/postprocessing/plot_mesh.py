#!/usr/bin/env python3
"""Draw the triangular mesh of a cavity case (wall clustering check).

    python3 plot_mesh.py [case]

Reads the mesh named by mesh.file in the case deck and writes
figures/cavity_mesh.png with the full 31 x 31 x 2 triangulation and a zoom on
the lower-left corner, plus the wall-normal spacing next to each wall in units
of the uniform spacing 1/31.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

LABEL_FS = 15
TICK_FS = 12
N = 31


def readGmsh(path):
    nodes = {}
    tris = []
    section = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("$"):
                section = s[1:]
                if section in ("Nodes", "Elements"):
                    f.readline()
                continue
            if not s:
                continue
            if section == "Nodes":
                p = s.split()
                nodes[int(p[0])] = (float(p[1]), float(p[2]))
            elif section == "Elements":
                p = [int(v) for v in s.split()]
                if p[1] == 2:
                    ntag = p[2]
                    tris.append(tuple(p[3 + ntag:6 + ntag]))
    return nodes, np.array(tris, dtype=int)


def meshFile(case):
    with open(os.path.join(case, "input.conf")) as f:
        for line in f:
            s = line.split("#")[0].split()
            if len(s) >= 2 and s[0] == "mesh.file":
                return os.path.join(case, s[1])
    sys.exit("no 'mesh.file' in %s/input.conf" % case)


def segments(nodes, tris):
    xy = np.array([nodes[k] for k in sorted(nodes)])
    index = {k: i for i, k in enumerate(sorted(nodes))}
    tri = np.vectorize(index.get)(tris)
    segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        segs.append(np.stack([xy[tri[:, a]], xy[tri[:, b]]], axis=1))
    return xy, np.concatenate(segs)


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    nodes, tris = readGmsh(meshFile(case))
    xy, seg = segments(nodes, tris)

    fig, axs = plt.subplots(1, 3, figsize=(16.0, 5.0))
    for ax, (x0, x1, y0, y1, ttl) in zip(axs, [
            (0.0, 1.0, 0.0, 1.0, "full cavity, 1922 triangles"),
            (0.0, 0.12, 0.0, 0.12, "lower-left corner")]):
        ax.add_collection(LineCollection(seg, colors="#1f4e79", linewidths=0.55))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$", fontsize=LABEL_FS)
        ax.set_ylabel(r"$y$", fontsize=LABEL_FS)
        ax.set_title(ttl, fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)

    #- Cell size in units of the uniform spacing 1/31, against the cell index
    #- from one wall to the centre: the tanh clustering in one plot.
    i = np.arange(N)
    for beta, style, col in ((0.6, ":", "#808080"), (1.0, "-", "#c00000")):
        s = np.arange(N + 1)/float(N)
        p = 0.5*(1.0 + np.tanh(beta*(2.0*s - 1.0))/np.tanh(beta))
        axs[2].plot(i + 0.5, np.diff(p)*N, style, lw=2.0, color=col,
                    label=r"$\beta = %g$" % beta)
    axs[2].set_xlabel("cell index from wall", fontsize=LABEL_FS)
    axs[2].set_ylabel(r"$\Delta x\,/\,(1/31)$", fontsize=LABEL_FS)
    axs[2].set_title("wall-normal spacing", fontsize=LABEL_FS)
    axs[2].set_ylim(0.0, 1.5)
    axs[2].grid(alpha=0.3)
    axs[2].legend(fontsize=13, frameon=False)
    axs[2].tick_params(axis="both", labelsize=TICK_FS)

    fig.tight_layout()
    out = os.path.join(case, "figures", "cavity_mesh.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)

    #- Wall-normal spacing of the first four layers, in units of 1/31.
    keys = sorted(nodes)
    p = np.array([nodes[k][0] for k in keys])
    q = np.unique(np.round(p, 12))
    d = np.diff(q)*N
    print("mesh      : %s" % meshFile(case))
    print("triangles : %d" % len(tris))
    print("first four wall layers (x, in 1/31 units): "
          + " ".join("%.3f" % v for v in d[:4]))
    print("first four centre layers (x, in 1/31 units): "
          + " ".join("%.3f" % v for v in d[N//2 - 2:N//2 + 2]))
    print("wrote     : %s" % out)


if __name__ == "__main__":
    main()
