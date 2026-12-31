#!/usr/bin/env python3
"""CAD-style geometry drawing of the Rothe B=590 nozzle (Groll & Frieler 2023).

Read:  nozzle_groll2023_2d.msh
Write: figures/rothe_groll_geometry.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
MESH_2D = HERE / "nozzle_groll2023_2d.msh"

DIM = "#1f4e79"


def read_gmsh_2d(path):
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
    return names, nodes, lines_by_patch


def dim_h(ax, x1, x2, y, label, ext_from=0.0, text_offset=0.55):
    ax.annotate("", xy=(x1, y), xytext=(x2, y),
                arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0,
                                shrinkA=0, shrinkB=0))
    for x in (x1, x2):
        ax.plot([x, x], [ext_from, y], color=DIM, lw=0.65, ls="-")
    ax.text(0.5 * (x1 + x2), y + text_offset, label,
            ha="center", va="bottom", fontsize=14.5, color=DIM)


def dim_v(ax, x, y1, y2, label, ext_from=0.0, text_offset=0.6,
          rotate=True, side="right", label_y=None):
    ax.annotate("", xy=(x, y1), xytext=(x, y2),
                arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0,
                                shrinkA=0, shrinkB=0))
    for y in (y1, y2):
        ax.plot([ext_from, x], [y, y], color=DIM, lw=0.65, ls="-")
    mid = 0.5 * (y1 + y2) if label_y is None else label_y
    if rotate:
        ax.text(x + text_offset, mid, label, ha="left", va="center",
                rotation=90, fontsize=14.5, color=DIM)
    elif side == "right":
        ax.text(x + text_offset, mid, label, ha="left", va="center",
                fontsize=14.5, color=DIM)
    else:
        ax.text(x - text_offset, mid, label, ha="right", va="center",
                fontsize=14.5, color=DIM)


def main():
    names, nodes, patch_lines = read_gmsh_2d(MESH_2D)
    wall_pts = set()
    for a, b in patch_lines.get("wall", []):
        wall_pts.add(nodes[a])
        wall_pts.add(nodes[b])
    wall = np.array(sorted(wall_pts), dtype=float)
    inlet = np.array([nodes[a] for seg in patch_lines.get("inlet", [])
                      for a in seg], dtype=float)
    outlet_segs = [(nodes[a], nodes[b])
                   for a, b in patch_lines.get("outlet", [])]
    axis_pts = np.array([nodes[a] for seg in patch_lines.get("axis", [])
                         for a in seg], dtype=float)

    x_in = float(inlet[:, 0].min())
    r_in = float(inlet[:, 1].max())
    x_exit, r_exit = 50.7, 20.92
    x_box_end, r_box = 75.7, 29.0

    fig, ax = plt.subplots(figsize=(14.0, 8.2), dpi=160)
    ax.set_aspect("equal")

    ax.plot(wall[:, 0], wall[:, 1], color="#111111", lw=2.6,
            solid_joinstyle="round", zorder=5)
    ax.plot([x_in, x_in], [0.0, r_in], color="#1f77b4", lw=2.6, zorder=5)
    ax.add_collection(LineCollection(outlet_segs, colors="#2ca02c", lw=2.6,
                                     zorder=5))
    ax.plot([x_in, x_box_end], [0.0, 0.0], color="#666666", lw=1.2,
            ls="-.", zorder=3)
    ax.plot(axis_pts[:, 0], axis_pts[:, 1], color="none")

    #- Geometry dimensions.
    dim_h(ax, x_in, 0.0, -4.2, "20.30 mm", ext_from=0.0)
    dim_h(ax, 0.0, x_exit, -4.2, "50.70 mm", ext_from=0.0)
    dim_h(ax, x_exit, x_box_end, 31.7, "25.00 mm", ext_from=r_box)
    dim_v(ax, x_in - 4.4, 0.0, r_in, "8.30 mm",
          ext_from=x_in - 0.1, rotate=False, side="left")
    dim_v(ax, 0.0, 0.0, 2.55, "2.55 mm",
          ext_from=0.0, rotate=False, side="right", label_y=1.4)
    dim_v(ax, 54.0, 0.0, r_exit, "20.92 mm", ext_from=x_exit)
    dim_v(ax, 79.0, 0.0, r_box, "29.00 mm", ext_from=x_box_end)

    #- Converging half-angle (30 degrees) between wall and horizontal.
    slope_c = -np.tan(np.radians(30.0))
    intercept_c = 8.3 - slope_c * (-10.30)
    yc = slope_c * (-6.0) + intercept_c
    ax.plot([-6.0, -3.8], [yc, yc], color=DIM, lw=0.7, ls="--")
    ax.add_patch(Arc((-6.0, yc), 3.0, 3.0, theta1=-30.0, theta2=0.0,
                     color=DIM, lw=1.1, zorder=6))
    ax.text(-4.75, yc + 0.45, r"$30^\circ$", ha="center", va="bottom",
            fontsize=14.0, color=DIM)

    #- Diverging half-angle between the wall and a horizontal reference.
    b2 = (2.55 + 1.275) - 1.275 / np.cos(np.radians(20.0))
    ang_y = b2 + np.tan(np.radians(20.0)) * 20.0
    ax.plot([20.0, 26.0], [ang_y, ang_y], color=DIM, lw=0.7, ls="--")
    ax.add_patch(Arc((20.0, ang_y), 8.0, 8.0, theta1=0.0, theta2=20.0,
                     color=DIM, lw=1.1, zorder=6))
    ax.text(25.4, ang_y - 1.1, r"$20^\circ$", ha="left", va="top",
            fontsize=14.5, color=DIM)

    ax.text(x_in, r_in + 1.2, "inlet plane", ha="center",
            va="bottom", fontsize=13.5, color="#1f77b4")
    ax.text(40.0, 12.3, "nozzle wall", ha="center", va="bottom",
            fontsize=13.5, color="#111111", rotation=20)
    #- Throat wall curvature: circular arc centred at (0, r* + R).
    r_throat_arc = 1.275
    cy = 2.55 + r_throat_arc
    theta = np.radians(-100.0)
    px = r_throat_arc * np.cos(theta)
    py = cy + r_throat_arc * np.sin(theta)
    ax.plot([0.0, px], [cy, py], color=DIM, lw=0.9, zorder=4)
    ax.plot([0.0], [cy], marker="+", color=DIM, ms=6, mew=1.0, zorder=4)
    ax.annotate(
        "R = 1.275 mm", xy=(px, py), xytext=(-12.0, 13.0),
        ha="left", va="center", fontsize=13.0, color=DIM,
        arrowprops=dict(arrowstyle="->", color=DIM, lw=0.9))

    ax.text(63.0, 24.8, "outlet box", ha="center", va="center",
            fontsize=13.5, color="#1f7a1f")
    ax.text(55.0, -1.1, "axis of symmetry", ha="left", va="top",
            fontsize=12.5, color="#555555")

    ax.set_xlim(-40.0, 86.0)
    ax.set_ylim(-6.2, 35.0)
    ax.tick_params(axis="both", which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "rothe_groll_geometry.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
