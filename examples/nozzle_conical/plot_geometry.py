#!/usr/bin/env python3
"""CAD-style geometry drawing of the axisymmetric micro-nozzle.

Read:  axisymmetric_nozzle_uniform_2d.msh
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
from collections import Counter

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
MESH_2D = HERE / "axisymmetric_nozzle_uniform_2d.msh"

DIM = "#1f4e79"


def read_outer_boundary(path):
    """True outer boundary segments of the 2-D quad mesh (edges used once).

    The 2-D export stores boundary line elements under a single physical tag,
    so physical-name lookups are unreliable; deriving the boundary from the
    cells always returns the exact outer contour (in mm).
    """
    with open(path) as f:
        lines = f.read().splitlines()
    nodes = {}
    i = 0
    edge_counts = Counter()
    while i < len(lines):
        s = lines[i].strip()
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
                if int(p[1]) != 3:
                    continue
                ntags = int(p[2])
                q = [int(v) for v in p[3 + ntags:3 + ntags + 4]]
                for j in range(4):
                    edge_counts[tuple(sorted((q[j], q[(j + 1) % 4])))] += 1
            i += n + 2
            continue
        i += 1
    return [(nodes[a], nodes[b]) for e, c in edge_counts.items() if c == 1
            for a, b in [e]]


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
    bnd_segs = read_outer_boundary(MESH_2D)

    #- Geometry parameters from the mesh boundaries (mm).
    x_in, x_throat, x_exit, x_end = -2.0, 0.0, 6.0, 12.0
    r_chamber, r_step, r_exit, r_outer = 1.35, 0.50, 1.80, 4.0
    y_axis = min(0.5 * (a[1] + b[1]) for a, b in bnd_segs)

    #- Classify true outer contour segments by their geometric locations:
    #-   reservoir inlet plane (x = x_in) and chamberTop reservoir (r = r_chamber)
    #-   ambient outlet end plane (x = x_end) and ambientOuter (r = r_outer)
    #-   remaining non-axis outer segments: chamberEndStep wall, coneWall,
    #-   exitPlate wall
    wall_segs, inlet_segs, outlet_segs = [], [], []
    for a, b in bnd_segs:
        xm, ym = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        if abs(a[1] - b[1]) < 1e-7 and abs(ym - y_axis) < 1e-5:
            continue
        if (abs(a[0] - b[0]) < 1e-7 and abs(xm - x_in) < 1e-6) or \
           (abs(a[1] - b[1]) < 1e-7 and abs(ym - r_chamber) < 1e-5):
            inlet_segs.append((a, b))
        elif (abs(a[0] - b[0]) < 1e-7 and abs(xm - x_end) < 1e-6) or \
             (abs(a[1] - b[1]) < 1e-7 and abs(ym - r_outer) < 1e-5):
            outlet_segs.append((a, b))
        else:
            wall_segs.append((a, b))

    assert wall_segs and inlet_segs and outlet_segs, "empty boundary group"

    fig, ax = plt.subplots(figsize=(14.0, 5.2), dpi=160)
    ax.set_aspect("equal")

    #- Wall (black), reservoir inlet/top (blue), ambient outlet (green), axis.
    ax.add_collection(LineCollection(wall_segs, colors="#111111", lw=2.6,
                                     zorder=5))
    ax.add_collection(LineCollection(inlet_segs, colors="#1f77b4", lw=2.4,
                                     zorder=5))
    ax.add_collection(LineCollection(outlet_segs, colors="#2ca02c", lw=2.4,
                                     zorder=5))
    ax.plot([x_in, x_end], [y_axis, y_axis], color="#666666", lw=1.2,
            ls="-.", zorder=3)

    #- Geometry dimensions: horizontal lengths share one baseline.
    y_dim = -0.72
    dim_h(ax, x_in, x_throat, y_dim, "2.00 mm", ext_from=y_axis)
    dim_h(ax, x_throat, x_exit, y_dim, "6.00 mm", ext_from=y_axis)
    dim_h(ax, x_exit, x_end, y_dim, "6.00 mm", ext_from=y_axis)

    dim_v(ax, x_in - 0.38, y_axis, r_chamber, "1.35 mm",
          ext_from=x_in, rotate=False, side="left")
    dim_v(ax, 0.55, y_axis, r_step, "0.50 mm",
          ext_from=x_throat, rotate=False, side="right")
    dim_v(ax, x_exit + 0.55, y_axis, r_exit, "1.80 mm",
          ext_from=x_exit, rotate=False, side="right")
    dim_v(ax, x_end + 0.45, y_axis, r_outer, "4.00 mm",
          ext_from=x_end)

    #- Cone half-angle relative to a horizontal reference.
    slope = (r_exit - r_step) / (x_exit - x_throat)
    ang = np.degrees(np.arctan(slope))
    xa = 4.1
    ya = r_step + slope * (xa - x_throat)
    ax.plot([xa, xa + 0.85], [ya, ya], color=DIM, lw=0.7, ls="--")
    ax.add_patch(Arc((xa, ya), 0.68, 0.68, theta1=0.0, theta2=ang,
                     color=DIM, lw=1.1, zorder=6))
    ax.text(xa + 0.38, ya + 0.12, f"{ang:.1f}°", ha="left", va="bottom",
            fontsize=14.0, color=DIM)

    #- Boundary and feature labels (placed clear of the contour lines).
    ax.text(x_in, r_chamber + 0.12, "inlet plane", ha="center",
            va="bottom", fontsize=14.5, color="#1f77b4")
    wx = 1.35
    wy = r_step + slope * (wx - x_throat) + 0.24
    ax.text(wx, wy, "nozzle wall", ha="left", va="bottom",
            fontsize=14.5, color="#111111", rotation=ang, rotation_mode="anchor")
    ax.text(9.0, r_outer + 0.12, "ambient outlet", ha="center",
            va="bottom", fontsize=14.5, color="#1f7a1f")
    ax.text(8.0, y_axis + 0.10, "axis of symmetry", ha="left", va="bottom",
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
