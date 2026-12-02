"""Cylinder M5 Kn=0.1: quad mesh plot.

Read:  cylinder_M5_r0p01_h0216_h2p4_bl6_quad60x60.msh
Write: figures/cylinder_rerun_kn01_mesh.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

#- read: node coordinates and quad-edge segments from the Gmsh file
nodes = {}
quads = []
with open(os.path.join(HERE,
                       "cylinder_M5_r0p01_h0216_h2p4_bl6_quad60x60.msh")) as f:
    lines = f.read().splitlines()
i = 0
sec = None
nm = None
while i < len(lines):
    s = lines[i].strip()
    if s == "$Nodes":
        sec, nm = "n", None
        i += 1
        continue
    if s == "$Elements":
        sec, nm = "e", None
        i += 1
        continue
    if s.startswith("$End"):
        sec = None
        i += 1
        continue
    if sec in ("n", "e"):
        if nm is None:
            nm = int(s)
            i += 1
            continue
        p = lines[i].split()
        nm -= 1
        if sec == "n":
            nodes[int(p[0])] = (float(p[1]), float(p[2]))
        elif int(p[1]) == 3:
            quads.append([int(k) for k in p[3 + int(p[2]):]])
    i += 1

#- process: collect the unique quad edges
seg = set()
for q in quads:
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        seg.add((min(a, b), max(a, b)))

#- plot: black quad edges on white
fig, ax = plt.subplots(figsize=(8, 8))
for a, b in seg:
    ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]],
            color="k", lw=0.4)
ax.set_aspect("equal")
ax.set_xlabel("x (m)", fontsize=16)
ax.set_ylabel("y (m)", fontsize=16)
ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "cylinder_rerun_kn01_mesh.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cylinder_rerun_kn01_mesh.png")
