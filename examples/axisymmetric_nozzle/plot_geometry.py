#!/usr/bin/env python3
"""CAD-style geometry drawing of the axisymmetric micro-nozzle.

Read:  axisymmetric_nozzle_2d.msh
Write: figures/axisymmetric_nozzle_geometry.png
"""
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
MESH_2D = HERE / "axisymmetric_nozzle_2d.msh"

DIM = "#1f4e79"


def read_mesh(path):
    with open(path) as f:
        lines = f.read().splitlines()
    names, nodes, lines_by_patch = {}, {}, {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$PhysicalNames":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                names[int(p[1])] = p[2].strip('"')
            i += n + 2
            continue
        if s == "$Nodes":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                nodes[int(p[0])] = (float(p[1]) * 1.0e3,
                                    float(p[2]) * 1.0e3)
            i += n + 2
            continue
        if s == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                etype, ntags, phys = int(p[1]), int(p[2]), int(p[3])
                nds = [int(v) for v in p[3 + ntags:]]
                if etype == 1:
                    key = names.get(phys, str(phys))
                    lines_by_patch.setdefault(key, []).append(
                        (nds[0], nds[1]))
            i += n + 2
            continue
        i += 1
    return nodes, lines_by_patch


def dim_h(ax, x1, x2, y, label, ext_from=0.0, text_offset=0.12):
    ax.annotate("", xy=(x1, y), xytext=(x2, y),
                arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0,
                                shrinkA=0, shrinkB=0))
    for x in (x1, x2):
        ax.plot([x, x], [ext_from, y], color=DIM, lw=0.65, ls="-")
    ax.text(0.5 * (x1 + x2), y + text_offset, label,
            ha="center", va="bottom", fontsize=15.0, color=DIM)


def dim_v(ax, x, y1, y2, label, ext_from=0.0, text_offset=0.10,
          rotate=True, side="right", label_y=None):
    ax.annotate("", xy=(x, y1), xytext=(x, y2),
                arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0,
                                shrinkA=0, shrinkB=0))
    for y in (y1, y2):
        ax.plot([ext_from, x], [y, y], color=DIM, lw=0.65, ls="-")
    mid = 0.5 * (y1 + y2) if label_y is None else label_y
    if rotate:
        ax.text(x + text_offset, mid, label, ha="left", va="center",
                rotation=90, fontsize=15.0, color=DIM)
    elif side == "right":
        ax.text(x + text_offset, mid, label, ha="left", va="center",
                fontsize=15.0, color=DIM)
    else:
        ax.text(x - text_offset, mid, label, ha="right", va="center",
                fontsize=15.0, color=DIM)


def main():
    nodes, patch_lines = read_mesh(MESH_2D)

    def segs(name):
        return [(nodes[a], nodes[b]) for a, b in patch_lines.get(name, [])]

    #- Geometry parameters from the mesh boundaries (mm).
    x_in, x_throat, x_exit, x_end = -2.0, 0.0, 6.0, 12.0
    r_chamber, r_step, r_exit, r_outer = 1.35, 0.50, 1.80, 4.0

    fig, ax = plt.subplots(figsize=(14.0, 5.2), dpi=160)
    ax.set_aspect("equal")

    #- Wall, inlet/reservoir, outlet and symmetry axis.
    wall_segs = (segs("chamberEndStep") + segs("coneWall")
                 + segs("exitPlate"))
    ax.add_collection(LineCollection(wall_segs, colors="#111111", lw=2.4,
                                     zorder=5))
    inlet_segs = segs("chamberInlet") + segs("chamberTop")
    ax.add_collection(LineCollection(inlet_segs, colors="#1f77b4", lw=2.4,
                                     zorder=5))
    outlet_segs = segs("ambientOuter") + segs("ambientEnd")
    ax.add_collection(LineCollection(outlet_segs, colors="#2ca02c", lw=2.4,
                                     zorder=5))
    ax.plot([x_in, x_end], [0.0, 0.0], color="#666666", lw=1.2,
            ls="-.", zorder=3)

    #- Geometry dimensions: horizontal lengths share one baseline.
    y_dim = -0.72
    dim_h(ax, x_in, x_throat, y_dim, "2.00 mm", ext_from=0.0)
    dim_h(ax, x_throat, x_exit, y_dim, "6.00 mm", ext_from=0.0)
    dim_h(ax, x_exit, x_end, y_dim, "6.00 mm", ext_from=0.0)

    dim_v(ax, x_in - 0.38, 0.0, r_chamber, "1.35 mm",
          ext_from=x_in, rotate=False, side="left")
    dim_v(ax, 0.55, 0.0, r_step, "0.50 mm",
          ext_from=x_throat, rotate=False, side="right")
    dim_v(ax, x_exit + 0.55, 0.0, r_exit, "1.80 mm",
          ext_from=x_exit, rotate=False, side="right")
    dim_v(ax, x_end + 0.45, 0.0, r_outer, "4.00 mm",
          ext_from=x_end)

    #- Cone half-angle relative to a horizontal reference.
    slope = (r_exit - r_step) / (x_exit - x_throat)
    ang = np.degrees(np.arctan(slope))
    xa = 3.0
    ya = r_step + slope * (xa - x_throat)
    ax.plot([xa, xa + 0.9], [ya, ya], color=DIM, lw=0.7, ls="--")
    ax.add_patch(Arc((xa, ya), 0.72, 0.72, theta1=0.0, theta2=ang,
                     color=DIM, lw=1.1, zorder=6))
    ax.text(xa + 0.55, ya + 0.20, f"{ang:.1f}°", ha="left", va="bottom",
            fontsize=14.0, color=DIM)

    #- Boundary and feature labels.
    ax.text(x_in, r_chamber + 0.10, "inlet plane", ha="center",
            va="bottom", fontsize=14.5, color="#1f77b4")
    ax.text(2.7, 0.58, "nozzle wall", ha="center", va="bottom",
            fontsize=14.5, color="#111111", rotation=ang)
    ax.text(x_exit + 0.12, 3.15, "exit plate", ha="left", va="center",
            fontsize=14.5, color="#333333")
    ax.text(9.0, r_outer + 0.10, "ambient outlet", ha="center",
            va="bottom", fontsize=14.5, color="#1f7a1f")
    ax.text(7.5, 0.12, "axis of symmetry", ha="left", va="bottom",
            fontsize=15.0, color="#555555")

    ax.set_xlim(-3.3, 13.5)
    ax.set_ylim(-1.35, 4.75)
    ax.tick_params(axis="both", which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    fig.tight_layout()

    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "axisymmetric_nozzle_geometry.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
