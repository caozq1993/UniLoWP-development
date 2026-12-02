"""Cylinder M5 Kn=0.1: Mach number field contour (Fast colormap).

Read:  output/cyl_m5_r0p01_kn01_quad.h5, fast_colorMap.json
Write: figures/cylinder_rerun_kn01_field_mach.png
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

R = 0.01
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: cell-centred fields and the Fast colormap
d = wpd_io.load_fields(os.path.join(HERE, "output/cyl_m5_r0p01_kn01_quad.h5"))
x = np.asarray(d["x"]) / R
y = np.asarray(d["y"]) / R
T = np.asarray(d["T"])
spd = np.hypot(np.asarray(d["u"]), np.asarray(d["v"]))
mach = spd / np.sqrt(GAMMA * RGAS * T)
with open(os.path.join(HERE, "fast_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
fast = LinearSegmentedColormap.from_list("fast", pts[:, 1:], N=256)

#- process: remove isolated MC-noise outlier cells with a k-nearest median
#- filter, then interpolate onto a structured grid, fill the hull gap ring
#- out to the disc edge r = 11 with nearest values, and mask outside the
#- disc and inside the cylinder body
from scipy.spatial import cKDTree  # noqa: E402

pts = np.column_stack([x, y])
_, nb = cKDTree(pts).query(pts, k=9)
Mm = np.median(mach[nb], axis=1)
mach = np.where(np.abs(mach - Mm) > 0.2, Mm, mach)
gx = np.arange(-11.0, 11.001, 0.02)
XG, YG = np.meshgrid(gx, gx)
tri = mtri.Triangulation(x, y)
MG = np.ma.filled(mtri.LinearTriInterpolator(tri, mach)(XG, YG), np.nan)
hole = ~np.isfinite(MG)
ind = distance_transform_edt(hole, return_distances=False,
                             return_indices=True)
MG = MG[tuple(ind)]
RR = np.hypot(XG, YG)
MG = np.ma.masked_where((RR > 11.0) | (RR < 1.0), MG)
lev = np.arange(-0.125, 5.51, 0.25)   # band edges offset so the uniform
                                       # freestream Ma = 5 sits mid-band

#- plot: filled contour bands, grey cylinder body, colourbar
fig, ax = plt.subplots(figsize=(8, 8))
cf = ax.contourf(XG, YG, MG, levels=lev, cmap=fast, extend="both")
ax.add_patch(plt.Circle((0, 0), 1.0, facecolor="0.8", edgecolor="k",
                        zorder=5))
ax.set_aspect("equal")
ax.set_xlim(-11, 11)
ax.set_ylim(-11, 11)
ax.set_xlabel("$x/R$", fontsize=16)
ax.set_ylabel("$y/R$", fontsize=16)
ax.tick_params(labelsize=16)
cb = fig.colorbar(cf, ax=ax, ticks=[0, 1.25, 2.5, 3.75, 5])
cb.ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "cylinder_rerun_kn01_field_mach.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cylinder_rerun_kn01_field_mach.png")
