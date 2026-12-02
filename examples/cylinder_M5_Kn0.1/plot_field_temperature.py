"""Cylinder M5 Kn=0.1: T/T_inf field contour (cool-to-warm colormap).

Read:  output/cyl_m5_r0p01_kn01_quad.h5, coolToWarm_colorMap.json
Write: figures/cylinder_rerun_kn01_field_T.png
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
TINF = 273.0

#- read: cell-centred fields and the cool-to-warm colormap
d = wpd_io.load_fields(os.path.join(HERE, "output/cyl_m5_r0p01_kn01_quad.h5"))
x = np.asarray(d["x"]) / R
y = np.asarray(d["y"]) / R
Tn = np.asarray(d["T"]) / TINF
with open(os.path.join(HERE, "coolToWarm_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
c2w = LinearSegmentedColormap.from_list("coolToWarm", pts[:, 1:], N=256)

#- process: interpolate onto a structured grid, fill the interpolation-hull
#- gap ring out to the disc edge r = 11 with nearest values, then mask
#- outside the disc and inside the cylinder body
gx = np.arange(-11.0, 11.001, 0.02)
XG, YG = np.meshgrid(gx, gx)
tri = mtri.Triangulation(x, y)
TG = np.ma.filled(mtri.LinearTriInterpolator(tri, Tn)(XG, YG), np.nan)
hole = ~np.isfinite(TG)
ind = distance_transform_edt(hole, return_distances=False,
                             return_indices=True)
TG = TG[tuple(ind)]
RR = np.hypot(XG, YG)
TG = np.ma.masked_where((RR > 11.0) | (RR < 1.0), TG)
lev = np.arange(0.875, 9.13, 0.25)    # band edges offset so the uniform
                                       # freestream T/T_inf = 1 sits mid-band

#- plot: filled contour bands, grey cylinder body, colourbar
fig, ax = plt.subplots(figsize=(8, 8))
cf = ax.contourf(XG, YG, TG, levels=lev, cmap=c2w, extend="both")
ax.add_patch(plt.Circle((0, 0), 1.0, facecolor="0.8", edgecolor="k",
                        zorder=5))
ax.set_aspect("equal")
ax.set_xlim(-11, 11)
ax.set_ylim(-11, 11)
ax.set_xlabel("$x/R$", fontsize=16)
ax.set_ylabel("$y/R$", fontsize=16)
ax.tick_params(labelsize=16)
cb = fig.colorbar(cf, ax=ax, ticks=[1, 3, 5, 7, 9])
cb.set_label("$T/T_{\\infty}$", fontsize=16)
cb.ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "cylinder_rerun_kn01_field_T.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cylinder_rerun_kn01_field_T.png")
