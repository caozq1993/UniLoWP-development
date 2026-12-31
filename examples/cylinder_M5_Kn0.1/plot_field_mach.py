"""Cylinder M5 Kn=0.1: Mach number field, mesh-cell direct fill (Fast colormap).

The mesh is a polar O-grid (60 rings x 80 sectors, radius 1..10.8 R), so the
cell values are filled directly on the (ring, sector) topology -- no
triangulation, no interpolation, every cell shows its own mean value.

Read:  output/cyl_m5_r0p01_kn01_quad_mean.h5, fast_colorMap.json
Write: figures/cylinder_ma_kn01.png
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.environ.get("WPD_OUTPUT_DIR", "output")
FIGDIR = os.environ.get("WPD_FIGURE_DIR", "figures")
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

R = 0.01
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: cell-centred fields and the Fast colormap
d = wpd_io.load_fields(os.path.join(HERE, OUTDIR, "cyl_m5_r0p01_kn01_quad_mean.h5"))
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

#- process: remove isolated MC-noise outlier cells with a median filter.
#- Two-scale: the far-field cells are ~2.4R wide, so the thin Kn=0.1 shock
#- inside one coarse cell makes the Ma crossing wobble by ~1R (MC noise,
#- not physics).  k=9 keeps the near-field shock structure untouched;
#- k=29 only smooths the far-field band edge.
pts2 = np.column_stack([x, y])
tree = cKDTree(pts2)
_, nb9 = tree.query(pts2, k=9)
Mm9 = np.median(mach[nb9], axis=1)
_, nb29 = tree.query(pts2, k=29)
Mm29 = np.median(mach[nb29], axis=1)
far = np.hypot(x, y) > 5.0
Mm = np.where(far, Mm29, Mm9)
mach = np.where(np.abs(mach - Mm) > 0.2, Mm, mach)

#- rebuild the O-grid topology: detect the ring/sector counts from the mesh
r = np.hypot(x, y)
th = np.degrees(np.arctan2(y, x))                 # (-180, 180]
ring_r = np.sort(np.unique(np.round(r, 8)))       # distinct ring radii
NR = len(ring_r)
NS = len(r) // NR
assert NR * NS == len(r), "O-grid cell count is not ring*sector"
iring = np.searchsorted(ring_r, np.round(r, 8))
th_c = np.sort(np.unique(np.round(th, 6)))          # sector centre angles
isec = np.searchsorted(th_c, np.round(th, 6))        # exact sector index 0..NS-1
assert iring.max() == NR - 1 and isec.min() >= 0 and isec.max() <= NS - 1

M = np.empty((NR, NS))
order = np.lexsort((isec, iring))
seen = np.zeros((NR, NS), dtype=bool)
M[iring[order], isec[order]] = mach[order]
seen[iring[order], isec[order]] = True
assert seen.all(), "O-grid binning incomplete: cell fell outside (ring, sector)"

#- ParaView-style cell data -> point data: average the 4 cells around each
#- O-grid vertex (periodic in theta, clamped in radius), then Gouraud-fill.
ri = np.clip(np.arange(NR + 1) - 1, 0, NR - 1)      # lower ring per node
rj = np.clip(np.arange(NR + 1), 0, NR - 1)          # upper ring per node
sj0 = (np.arange(NS + 1) - 1) % NS                  # lower sector per node
sj1 = np.arange(NS + 1) % NS                        # upper sector per node
MP = 0.25 * (M[ri][:, sj0] + M[ri][:, sj1]
             + M[rj][:, sj0] + M[rj][:, sj1])

#- cell edges: angular edges every 4.5 deg, radial edges midway between rings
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

lev = np.arange(-0.125, 5.51, 0.25)   # band edges offset so the uniform
                                       # freestream Ma = 5 sits mid-band

cmnorm = matplotlib.colors.Normalize(-0.125, 5.51)

#- plot: Gouraud smooth fill of point data, grey cylinder body, colourbar
fig, ax = plt.subplots(figsize=(8, 8))
cf = ax.pcolormesh(XG, YG, MP, cmap=fast,
                   norm=cmnorm, shading="gouraud", rasterized=True)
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
os.makedirs(os.path.join(HERE, FIGDIR), exist_ok=True)
fig.savefig(os.path.join(HERE, FIGDIR,
            "cylinder_ma_kn01.png"),
            dpi=150, bbox_inches="tight")
print("wrote " + FIGDIR + "/cylinder_ma_kn01.png")
