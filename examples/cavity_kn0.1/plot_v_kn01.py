"""Cavity Kn=0.1: v contour in units of U_lid with the Fast colormap.

Read:  output/cavity36_kn0.1_q36_mean.h5, cavity_36x36_quad.msh,
       fast_colorMap.json
Write: figures/cavity_uni_rerun_kn01_v.png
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

LID = 50.0
LEVELS = np.arange(-0.16, 0.161, 0.02)

#- read: cell-centred fields, mesh node coordinates and the colormap
d = wpd_io.load_fields(os.path.join(HERE, "output/cavity36_kn0.1_q36_mean.h5"))
with open(os.path.join(HERE, "cavity_36x36_quad.msh")) as f:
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

#- process: bin the cell-centred data onto the uniform quad grid
xs = np.sort(np.unique(nodes[:, 0]))
ys = np.sort(np.unique(nodes[:, 1]))
nx, ny = len(xs), len(ys)
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
iv = np.clip(np.floor((d["x"] - xs[0]) / dx).astype(int), 0, nx - 2)
jv = np.clip(np.floor((d["y"] - ys[0]) / dy).astype(int), 0, ny - 2)
fv = np.full((ny - 1, nx - 1), np.nan)
fv[jv, iv] = d["v"] / LID
#- cell-centre values -> node values so the fill spans the full cells
fv = np.block([[fv[0:1, 0:1], 0.5 * (fv[0:1, :-1] + fv[0:1, 1:]),
                fv[0:1, -1:]],
               [0.5 * (fv[:-1, 0:1] + fv[1:, 0:1]),
                0.25 * (fv[:-1, :-1] + fv[:-1, 1:] + fv[1:, :-1] + fv[1:, 1:]),
                0.5 * (fv[:-1, -1:] + fv[1:, -1:])],
               [fv[-1:, 0:1], 0.5 * (fv[-1:, :-1] + fv[-1:, 1:]),
                fv[-1:, -1:]]])

#- plot: filled contours with black contour lines on top
fig, ax = plt.subplots(figsize=(8, 8))
#- extend="both": vortex-core |v/U_lid| exceeds the level range (+/-0.16)
cf = ax.contourf(xs, ys, fv, levels=LEVELS, cmap=fast, extend="both")
ax.contour(xs, ys, fv, levels=LEVELS, colors="k", linewidths=0.5)
ax.set_aspect("equal")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x", fontsize=16)
ax.set_ylabel("y", fontsize=16)
ax.tick_params(labelsize=16)
cbar = fig.colorbar(cf, ax=ax, shrink=0.9)
cbar.set_label(r"$v/U_{\mathrm{lid}}$", fontsize=16)
cbar.ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "cavity_uni_rerun_kn01_v.png"),
            dpi=150, bbox_inches="tight", pad_inches=0)
print("wrote figures/cavity_uni_rerun_kn01_v.png")
