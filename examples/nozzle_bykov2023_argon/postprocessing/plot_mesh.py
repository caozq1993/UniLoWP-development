#!/usr/bin/env python3
"""Draw the 2-D (x, r) quad mesh of the Bykov nozzle case.

    python3 postprocessing/plot_mesh.py

Reads the 2-D mesh named by the wedge source (nozzle_core22_2d.msh)
and writes figures/nozzle_mesh.png: the full domain and a zoom on the
expansion-section core x/dp in [0.4, 2.6], where the isotropic core box is
refined to H_CORE = 22 um on top of the 30 um wall band.  Also prints the edge
length statistics of the refined band.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

DP = 1.0e-3
LABEL_FS = 15
TICK_FS = 12


def readGmsh(path):
    nodes = {}
    quads = []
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
                if p[1] == 3:
                    ntag = p[2]
                    quads.append(tuple(p[3 + ntag:7 + ntag]))
    return nodes, np.array(quads, dtype=int)


def segments(xy, quads):
    segs = []
    for a in range(4):
        b = (a + 1) % 4
        segs.append(np.stack([xy[quads[:, a]], xy[quads[:, b]]], axis=1))
    return np.concatenate(segs)


def main():
    case = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    msh = os.path.join(case, "nozzle_core22_2d.msh")
    nodes, quads = readGmsh(msh)
    keys = sorted(nodes)
    xy = np.array([nodes[k] for k in keys])/DP
    index = {k: i for i, k in enumerate(keys)}
    q = np.vectorize(index.get)(quads)
    seg = segments(xy, q)

    fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.4))
    for ax, (x0, x1, y0, y1, ttl) in zip(axs, [
            (-2.0, 12.0, 0.0, 4.0, "full domain, %d quads" % len(quads)),
            (-0.2, 2.6, 0.0, 1.15, "expansion-section core (22 um)"),
            (0.8, 2.2, 0.0, 0.35, "near-axis core, 22 um")]):
        ax.add_collection(LineCollection(seg, colors="#1f4e79", linewidths=0.4))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x/d_p$", fontsize=LABEL_FS)
        ax.set_ylabel(r"$r/d_p$", fontsize=LABEL_FS)
        ax.set_title(ttl, fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)

    fig.tight_layout()
    out = os.path.join(case, "figures", "nozzle_mesh.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)

    h = np.zeros(len(q))
    for a in range(4):
        b = (a + 1) % 4
        h = np.maximum(h, np.linalg.norm(
            xy[q[:, a]] - xy[q[:, b]], axis=1))*DP
    c = xy[q].mean(axis=1)
    band = (c[:, 0] > 0.8) & (c[:, 0] < 2.2)
    core = band & (c[:, 1] < 0.35)
    print("2-D mesh  : %s" % msh)
    print("quads     : %d" % len(quads))
    print("min edge  : %.2f um" % (h.min()*1e6))
    print("x 0.8-2.2 : %d cells, min edge %.1f um, median %.1f um"
          % (band.sum(), h[band].min()*1e6, np.median(h[band])*1e6))
    print("  r <0.35 : %d cells, median edge %.1f um"
          % (core.sum(), np.median(h[core])*1e6))
    print("wrote     : %s" % out)


if __name__ == "__main__":
    main()
