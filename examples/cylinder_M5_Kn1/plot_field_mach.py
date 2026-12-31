"""Cylinder M5 Kn=1: Mach number field contour (Fast colormap).

Read:  output/cyl_m5_r0p01_kn1_quad_mean.h5, fast_colorMap.json
Write: figures/cylinder_ma_kn1.png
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

R = 0.01
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: cell-centred fields and the Fast colormap
d = wpd_io.load_fields(os.path.join(HERE, "output/cyl_m5_r0p01_kn1_quad_mean.h5"))
x = np.asarray(d["x"]) / R
y = np.asarray(d["y"]) / R
T = np.asarray(d["T"])
spd = np.hypot(np.asarray(d["u"]), np.asarray(d["v"]))
mach = spd / np.sqrt(GAMMA * RGAS * T)
with open(os.path.join(HERE, "fast_colorMap.json")) as f:
    pts = np.array(json.load(f)[0]["RGBPoints"]).reshape(-1, 4)
fast = LinearSegmentedColormap.from_list("fast", pts[:, 1:], N=256)
#- ParaView-style 10 discrete colour bands
band_cmap = matplotlib.colors.ListedColormap(fast(np.linspace(0, 1, 20)))
band_norm = matplotlib.colors.BoundaryNorm(
    np.linspace(-0.125, 5.51, 21), 20)

#- process: median-denoise, then cell->point on the O-grid topology

#- median denoise: isolated MC-noise outlier cells are replaced by the
#- k-nearest median; the larger far-field window only smooths band edges
from scipy.spatial import cKDTree  # noqa: E402

_p = np.column_stack([x, y])
_t = cKDTree(_p)
_, _n9 = _t.query(_p, k=9)
_m9 = np.median(mach[_n9], axis=1)
_, _n29 = _t.query(_p, k=29)
_m29 = np.median(mach[_n29], axis=1)
_m = np.where(np.hypot(x, y) > 5.0, _m29, _m9)
mach = np.where(np.abs(mach - _m) > 0.2, _m, mach)

#- rebuild the O-grid topology: ring and sector counts from the fields
r = np.hypot(x, y)
th = np.degrees(np.arctan2(y, x))                 # (-180, 180]
ring_r = np.sort(np.unique(np.round(r, 8)))       # distinct ring radii
NR = len(ring_r)
NS = len(r)//NR
iring = np.searchsorted(ring_r, np.round(r, 8))
th_c = np.sort(np.unique(np.round(th, 6)))          # sector centre angles
isec = np.searchsorted(th_c, np.round(th, 6))        # exact sector index 0..NS-1

order = np.lexsort((isec, iring))
F = np.empty((NR, NS))
seen = np.zeros((NR, NS), dtype=bool)
F[iring[order], isec[order]] = mach[order]
seen[iring[order], isec[order]] = True
assert seen.all(), "O-grid binning incomplete"

#- ParaView-style cell data -> point data: average the 4 cells around each
#- O-grid vertex (periodic in theta, clamped in radius), then Gouraud-fill.
ri = np.clip(np.arange(NR + 1) - 1, 0, NR - 1)      # lower ring per node
rj = np.clip(np.arange(NR + 1), 0, NR - 1)          # upper ring per node
sj0 = (np.arange(NS + 1) - 1) % NS                  # lower sector per node
sj1 = np.arange(NS + 1) % NS                        # upper sector per node
FP = 0.25 * (F[ri][:, sj0] + F[ri][:, sj1]
             + F[rj][:, sj0] + F[rj][:, sj1])

#- vertex coordinates: angular every 4.5 deg, radial midway between rings
dth = float(th_c[1] - th_c[0]) if len(th_c) > 1 else 360.0/NS
th_e = np.radians(np.concatenate([[th_c[0] - dth/2],
                                  0.5*(th_c[:-1] + th_c[1:]),
                                  [th_c[-1] + dth/2]]))
dr = np.diff(ring_r)
r_e = np.concatenate([[ring_r[0] - dr[0] / 2],
                      ring_r[:-1] + dr / 2,
                      [ring_r[-1] + dr[-1] / 2]])
TH, RR = np.meshgrid(th_e, r_e)
XG, YG = RR * np.cos(TH), RR * np.sin(TH)

cmnorm = matplotlib.colors.Normalize(-0.125, 5.51)

#- plot: Gouraud smooth fill of point data, grey cylinder body, colourbar
fig, ax = plt.subplots(figsize=(8, 8))
cf = ax.pcolormesh(XG, YG, FP, cmap=fast,
                   norm=cmnorm, shading="gouraud",
                   rasterized=True)
ax.add_patch(plt.Circle((0, 0), 1.0, facecolor="0.8", edgecolor="k",
                        zorder=5))
ax.set_aspect("equal")
ax.set_xlim(-11, 11)
ax.set_ylim(-11, 11)
ax.set_xlabel("$x/R$", fontsize=16)
ax.set_ylabel("$y/R$", fontsize=16)
ax.tick_params(labelsize=16)
cb = fig.colorbar(cf, ax=ax, extend='both', ticks=[0, 1.25, 2.5, 3.75, 5])
cb.ax.tick_params(labelsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "cylinder_ma_kn1.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/" + "cylinder_ma_kn1.png")
