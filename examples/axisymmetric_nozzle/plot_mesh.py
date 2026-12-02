"""Nozzle: quad mesh plot (black edges on white).

Read:  nozzle_paving_quad_2d_h8_16_100_ax25.msh
Write: figures/nozzle_mesh_paving_ax25.png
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
with open(os.path.join(HERE, "nozzle_paving_quad_2d_h8_16_100_ax25.msh")) as f:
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

#- plot: black quad edges on white
fig, ax = plt.subplots(figsize=(14, 4.6))
for a, b in seg:
    ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]],
            color="k", lw=0.35)
ax.set_aspect("equal")
ax.set_xlabel("x (mm)", fontsize=16)
ax.set_ylabel("r (mm)", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(-2,12)
ax.set_ylim(0,4)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "nozzle_mesh_paving_ax25.png"),
            dpi=200, bbox_inches="tight")
print("wrote figures/nozzle_mesh_paving_ax25.png")
