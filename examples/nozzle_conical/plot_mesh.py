"""Nozzle: quad mesh plot (black edges on white).

Read:  axisymmetric_nozzle_uniform_2d.msh
Write: figures/nozzle_mesh_new.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

#- read: node coordinates and quad-edge segments from the Gmsh file
nodes = {}
quads = []
sec = None
nm = None
with open(os.path.join(HERE, "axisymmetric_nozzle_uniform_2d.msh")) as f:
    for ln in f:
        s = ln.strip()
        if s == "$Nodes":
            sec, nm = "n", None
            continue
        if s == "$Elements":
            sec, nm = "e", None
            continue
        if s.startswith("$End"):
            sec = None
            continue
        if sec not in ("n", "e"):
            continue
        if nm is None:
            nm = int(s)
            continue
        p = ln.split()
        nm -= 1
        if sec == "n":
            nodes[int(p[0])] = (float(p[1]) * 1e3, float(p[2]) * 1e3)
        elif int(p[1]) == 3:
            quads.append([int(k) for k in p[3 + int(p[2]):]])

#- process: collect the unique quad edges
seg = set()
for q in quads:
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        seg.add((min(a, b), max(a, b)))

#- plot: clear quad edges on white, tight to the mesh
from matplotlib.collections import LineCollection

pts = list(nodes.values())
xmin = min(p[0] for p in pts)
xmax = max(p[0] for p in pts)
ymin = min(p[1] for p in pts)
ymax = max(p[1] for p in pts)
segs = [((nodes[a][0], nodes[a][1]), (nodes[b][0], nodes[b][1]))
        for a, b in seg]
fig, ax = plt.subplots(figsize=(14, 4.6), dpi=180)
ax.add_collection(LineCollection(segs, colors="#3a3a3a", linewidths=0.40,
                                 alpha=0.90, zorder=1))
ax.set_aspect("equal")
ax.set_xlabel("$x$", fontsize=16)
ax.set_ylabel("$y$", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(xmin - 0.03, xmax + 0.03)
ax.set_ylim(ymin - 0.03, ymax + 0.03)
ax.margins(x=0.0, y=0.0)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "nozzle_mesh_new.png"),
            dpi=220, bbox_inches="tight")
print("wrote figures/nozzle_mesh_new.png")
