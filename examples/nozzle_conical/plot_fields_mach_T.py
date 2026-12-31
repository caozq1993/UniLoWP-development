"""Nozzle: combined field contours (top: Mach / Fast, bottom: T/T0 / cool-to-warm).

Cell fields are converted to point data with ParaView's CellDatatoPointData
rule: each mesh node gets the mean of all cells sharing it.  The point
values are then drawn as filled contours on the triangulated mesh.
The black outline uses the true mesh boundary edges; the two panels share
the axis line r = 0.  Temperature is normalised by T0 = 309.5 K.

Read:  output/*_mean.h5 (latest time-averaged snapshot),
       axisymmetric_nozzle_uniform_2d.msh, fast_colorMap.json,
       coolToWarm_colorMap.json
Write: figures/nozzle_field_mach_T.png
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402
from matplotlib.colors import (BoundaryNorm, LinearSegmentedColormap)  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

DP = 1.0e-3
GAMMA = 5.0 / 3.0
RGAS = 208.13
T0 = 309.5

#- read: mean fields and the two colormaps (latest time-averaged snapshot)
import glob
MEANS = sorted(glob.glob(os.path.join(HERE, "output", "*_mean.h5")))
if not MEANS:
    raise SystemExit("missing time-averaged snapshot: output/*_mean.h5")
MEAN = MEANS[-1]
d = wpd_io.load_fields(MEAN)
x = np.asarray(d["x"]) / DP
r = np.hypot(np.asarray(d["y"]), np.asarray(d["z"])) / DP
T = np.asarray(d["T"])
spd = np.hypot(np.asarray(d["u"]),
               np.hypot(np.asarray(d["v"]), np.asarray(d["w"])))
mach = spd / np.sqrt(GAMMA * RGAS * T)
with open(os.path.join(HERE, "fast_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
fast = LinearSegmentedColormap.from_list("fast", pts[:, 1:], N=256)
with open(os.path.join(HERE, "coolToWarm_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
c2w = LinearSegmentedColormap.from_list("coolToWarm", pts[:, 1:], N=256)

#- read: mesh nodes and quads; the h5 cells match the quads one-to-one
nodes, quads, sec, nm = {}, [], None, None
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

#- process: match every h5 cell to its quad (nearest centroid).  The h5 cell
#- order is the solver's internal numbering, NOT the gmsh quad order - the
#- sets correspond 1:1 but the permutations differ, so the centroid match is
#- mandatory before any value assignment.
from scipy.spatial import cKDTree  # noqa: E402

qc = np.array([np.mean([nodes[k] for k in q], axis=0) for q in quads])
_, cell2quad = cKDTree(qc).query(np.column_stack([x, r]), k=1)
verts = [[nodes[k] for k in q] for q in quads]

Tn = T / T0                        # normalised temperature T/T0

#- process: ParaView CellDatatoPointData: average the cell values onto the
#- mesh nodes (each node gets the mean of all cells sharing it).
node_ids = sorted(nodes)
node_index = {nid: i for i, nid in enumerate(node_ids)}
node_xy = np.array([nodes[nid] for nid in node_ids], dtype=float)
node_mach = np.zeros(len(node_ids))
node_Tn = np.zeros(len(node_ids))
node_count = np.zeros(len(node_ids))
for i in range(len(x)):
    for k in quads[cell2quad[i]]:
        j = node_index[k]
        node_mach[j] += mach[i]
        node_Tn[j] += Tn[i]
        node_count[j] += 1.0
node_mach /= np.maximum(node_count, 1.0)
node_Tn /= np.maximum(node_count, 1.0)

#- triangulate each quad into two triangles for contour drawing on point data
tris = []
for q in quads:
    a, b, c, d = (node_index[k] for k in q)
    tris.append((a, b, c))
    tris.append((a, c, d))
tri = Triangulation(node_xy[:, 0], node_xy[:, 1], np.asarray(tris))

#- boundary edges belong to exactly one quad -> black outline segments
cnt = {}
for q in quads:
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        e = (min(a, b), max(a, b))
        cnt[e] = cnt.get(e, 0) + 1
lseg_x, lseg_r = [], []
for (a, b), c in cnt.items():
    if c != 1:
        continue
    (xa, ra), (xb, rb) = nodes[a], nodes[b]
    if min(ra, rb) < 0.05:              # skip the axis line (mesh hole r=0.0125)
        continue
    lseg_x += [xa, xb, np.nan]
    lseg_r += [ra, rb, np.nan]

#- discrete colour blocks: Bykov-style Mach levels, T/T0 blocks
#- [0.1 0.25 0.5 0.75 0.8 0.9 1 1.1]
mlev = np.array([0.6, 1.0, 1.8, 2.7, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0])
Tlev = np.array([0.1, 0.2, 0.3,0.4, 0.5, 0.6,0.7, 0.8, 0.9, 1.0, 1.1])
mnorm = BoundaryNorm(mlev, fast.N, clip=True)
Tnorm = BoundaryNorm(Tlev, c2w.N, clip=True)

#- plot: point-data contours, Mach above the shared axis, T/T0 below (flipped)
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
axes[0].tricontourf(tri, node_mach, levels=mlev, cmap=fast, norm=mnorm,
                    extend="both")
axes[1].tricontourf(tri, node_Tn, levels=Tlev, cmap=c2w, norm=Tnorm,
                    extend="both")
#- crisp nozzle outline (true mesh boundary) on both panels
for ax in axes:
    ax.plot(lseg_x, lseg_r, color="k", lw=1.2)
for ax, lev, cm, norm, lab in (
        (axes[0], mlev, fast, mnorm, "Mach number"),
        (axes[1], Tlev, c2w, Tnorm, "T / $T_0$")):
    ax.set_aspect("equal")
    ax.set_ylabel("r/$d_p$", fontsize=16)
    ax.tick_params(labelsize=16)
    ax.set_xlim(-2.0, 12.0)
    ax.set_ylim(0, 4.0)
    sm = ScalarMappable(norm=norm, cmap=cm)
    cb = fig.colorbar(sm, ax=ax, shrink=0.85, label=lab)
    cb.set_label(lab, fontsize=18)
    if lev is Tlev:
        cb.ax.yaxis.set_major_formatter(
            plt.FormatStrFormatter("%.2f"))
    cb.ax.tick_params(labelsize=16)
axes[0].set_anchor("S")   # anchor both panels to the shared r = 0 line
axes[1].set_anchor("N")   # so there is no white gap in the middle
axes[1].invert_yaxis()
fig.subplots_adjust(hspace=0)
axes[1].set_xlabel("x/$d_p$", fontsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "nozzle_field_mach_T.png"),
            dpi=180, bbox_inches="tight")
print("wrote figures/nozzle_field_mach_T.png")
