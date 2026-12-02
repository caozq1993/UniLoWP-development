"""Cavity: uniform 36x36 quad mesh plot (shared by the Kn cases).

Read:  cavity_36x36_quad.msh
Write: figures/cavity_uni_rerun_mesh.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

#- read: node coordinates from the Gmsh file
nodes = []
with open(os.path.join(HERE, "cavity_36x36_quad.msh")) as f:
    lines = f.read().splitlines()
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

#- process: split coordinates into the unique grid lines
xs = np.sort(np.unique(nodes[:, 0]))
ys = np.sort(np.unique(nodes[:, 1]))

#- plot: domain outline only, no cell edges
fig, ax = plt.subplots(figsize=(8, 8))
ax.plot([xs[0], xs[-1], xs[-1], xs[0], xs[0]],
        [ys[0], ys[0], ys[-1], ys[-1], ys[0]], color="k", lw=1.0)
ax.set_aspect("equal")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x", fontsize=12)
ax.set_ylabel("y", fontsize=12)
ax.tick_params(labelsize=12)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "cavity_uni_rerun_mesh.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cavity_uni_rerun_mesh.png")
