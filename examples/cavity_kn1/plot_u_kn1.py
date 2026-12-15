"""Cavity Kn=1: dimensional u contour [m/s] with the Fast colormap.

Read:  output/cavity31_kn1_q31_mean.h5, cavity_31x31_quad.msh,
       fast_colorMap.json
Write: figures/cavity_kn1_field_u.png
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
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

LEVELS = np.array([-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0,
                   12.0, 14.0, 16.0, 18.0])

#- read: cell-centred fields, mesh node coordinates and the colormap
d = wpd_io.load_fields(os.path.join(HERE, "output/cavity31_kn1_q31_mean.h5"))
with open(os.path.join(HERE, "cavity_31x31_quad.msh")) as f:
    lines = f.read().splitlines()
nodes = []
i = 0
while i < len(lines):
    if lines[i].strip() == "$Nodes":
        n = int(lines[i + 1])
        for k in range(n):
            p = lines[i + 2 + k].split()
            nodes.append((float(p[1]), float(p[2])))
        break
    i += 1
nodes = np.asarray(nodes)
with open(os.path.join(HERE, "fast_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
fast = LinearSegmentedColormap.from_list("fast", pts[:, 1:], N=256)
#- extend="min" needs an explicit under colour: from_list leaves it
#- transparent, so vortex-core values below the lowest level render white
fast.set_under(pts[0, 1:])
fast.set_over(pts[-1, 1:])

#- process: bin the cell-centred data onto the graded quad grid
xs = np.sort(np.unique(nodes[:, 0]))
ys = np.sort(np.unique(nodes[:, 1]))
nx, ny = len(xs), len(ys)
iu = np.clip(np.searchsorted(xs, d["x"], side="right") - 1, 0, nx - 2)
ju = np.clip(np.searchsorted(ys, d["y"], side="right") - 1, 0, ny - 2)
fu = np.full((ny - 1, nx - 1), np.nan)
fu[ju, iu] = d["u"]
#- cell-centre values -> node values so the fill spans the full cells
fu = np.block([[fu[0:1, 0:1], 0.5 * (fu[0:1, :-1] + fu[0:1, 1:]),
                fu[0:1, -1:]],
               [0.5 * (fu[:-1, 0:1] + fu[1:, 0:1]),
                0.25 * (fu[:-1, :-1] + fu[:-1, 1:] + fu[1:, :-1] + fu[1:, 1:]),
                0.5 * (fu[:-1, -1:] + fu[1:, -1:])],
               [fu[-1:, 0:1], 0.5 * (fu[-1:, :-1] + fu[-1:, 1:]),
                fu[-1:, -1:]]])

#- plot: filled contours with black contour lines on top
fig, ax = plt.subplots(figsize=(8, 8))
#- extend="both": preserve values outside the selected level range
cf = ax.contourf(xs, ys, fu, levels=LEVELS, cmap=fast, extend="both")
ax.contour(xs, ys, fu, levels=LEVELS, colors="k", linewidths=0.5)
ax.set_aspect("equal")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x", fontsize=16)
ax.set_ylabel("y", fontsize=16)
ax.tick_params(labelsize=16)
cbar = fig.colorbar(cf, ax=ax, shrink=0.9)
cbar.set_label(r"$u$ (m/s)", fontsize=16)
cbar.set_ticks(LEVELS)
cbar.ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "cavity_kn1_field_u.png"),
            dpi=150, bbox_inches="tight", pad_inches=0)
print("wrote figures/cavity_kn1_field_u.png")
