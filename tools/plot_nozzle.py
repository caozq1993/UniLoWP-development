#!/usr/bin/env python3
"""Contour plot of a nozzle case CSV (Figure 8a style: density and Mach
number, mirrored about the axis) for the Sun et al. (2026) benchmark.

usage: plot_nozzle.py <case.csv> <out.png> [title]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

csv, out = sys.argv[1], sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else ""

d = np.loadtxt(csv, delimiter=",", skiprows=1)
x, r, rho, u, v, T = (d[:, i] for i in range(6))
R_GAS, GAMMA = 519.6, 5.0/3.0
mag = np.hypot(u, v)
mach = mag/np.sqrt(GAMMA*R_GAS*np.maximum(T, 1.0))

# Mirror the axisymmetric half-plane into -r so the plot matches Figure 8a.
xx = np.concatenate([x, x])
rr = np.concatenate([r, -r])
tri = mtri.Triangulation(xx, rr)


def wall(xx_):
    """Nozzle wall radius R_w(x): linear contraction, throat, convex arc."""
    out = np.empty_like(xx_)
    conv = xx_ <= -0.002
    throat = (xx_ > -0.002) & (xx_ <= 0.0)
    div = xx_ > 0.0
    out[conv] = 0.002 + 0.008*(xx_[conv] + 0.012)/0.01
    out[throat] = 0.002
    xd = np.minimum(xx_[div], 0.3)
    #- Divergent wall: 0.7 m circular arc (Figure 3a, R_l).
    out[div] = -0.5268 + np.sqrt(np.maximum(0.49 - (xd - 0.4587)**2, 0.0))
    return out


#- Drop the triangles that would bridge the empty region above the nozzle
#- body (no grid exists there, so the raw Delaunay fills it in).
cx = xx[tri.triangles].mean(axis=1)
cy = rr[tri.triangles].mean(axis=1)
tri.set_mask((cx < 0.3) & (np.abs(cy) > wall(cx) + 1.0e-4)
             & (np.abs(cy) < 0.42))

fig, ax = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)
lev = np.logspace(-6, -1, 6)
for a, val, lab, cmap in (
        (ax[0], rho, r"$\rho$ (kg/m$^3$)", "viridis"),
        (ax[1], mach, "Ma", "viridis")):
    vv = np.concatenate([val, val])
    if lab.startswith("Ma"):
        levels = np.arange(1, 28, 2)
    else:
        levels = lev
    cs = a.tricontourf(tri, np.log10(vv) if lab.startswith(r"$\rho$")
                       else vv, levels=np.log10(levels)
                       if lab.startswith(r"$\rho$") else levels,
                       cmap=cmap, extend="both")
    cb = fig.colorbar(cs, ax=a, pad=0.01)
    if lab.startswith(r"$\rho$"):
        cb.set_ticks(np.log10(levels))
        cb.set_ticklabels(["$10^{%d}$" % round(np.log10(l))
                           for l in levels])
        cb.set_label(lab)
    else:
        cb.set_label(lab)
    a.set_aspect("equal")
    a.set_ylabel("R (m)")
    a.set_xlim(0.0, 0.8)
    a.set_ylim(-0.3, 0.3)
ax[1].set_xlabel("Z (m)")
ax[0].set_title(title or "nozzle")
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)
