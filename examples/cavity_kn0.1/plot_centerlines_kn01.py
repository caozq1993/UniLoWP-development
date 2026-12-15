"""Cavity Kn=0.1: normalised centreline comparison vs the UGKWP reference.

Read:  output/cavity31_kn0.1_q31_mean.h5, REF/u_ugkwp.txt, REF/v_ugkwp.txt
Write: figures/cavity_kn01_centerlines.png
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

LID = 50.0

#- read: mean fields and the digitised UGKWP reference curves
d = wpd_io.load_fields(os.path.join(HERE, "output/cavity31_kn0.1_q31_mean.h5"))
ru = np.loadtxt(os.path.join(HERE, "REF/u_ugkwp.txt"), skiprows=1)
rv = np.loadtxt(os.path.join(HERE, "REF/v_ugkwp.txt"), skiprows=1)

#- process: pick only the single nearest cell-centre column (u vs y) and
#- row (v vs x) to avoid a two-row sawtooth; wall values at 0 and 1 are
#- one-sided two-cell extrapolations of the mean field, then normalise
xu = np.sort(np.unique(np.round(d["x"], 6)))
yv = np.sort(np.unique(np.round(d["y"], 6)))
iu = np.argmin(np.abs(xu - 0.5))
mu = np.isclose(np.round(d["x"], 6), xu[iu])
ou = np.argsort(d["y"][mu])
yu, uu = d["y"][mu][ou], d["u"][mu][ou]
u_y0 = uu[0] + (uu[0] - uu[1]) * yu[0] / (yu[1] - yu[0])
u_y1 = uu[-1] + (uu[-1] - uu[-2]) * (1 - yu[-1]) / (yu[-1] - yu[-2])
jv = np.argmin(np.abs(yv - 0.5))
mv = np.isclose(np.round(d["y"], 6), yv[jv])
ov = np.argsort(d["x"][mv])
xv, vv = d["x"][mv][ov], d["v"][mv][ov]
v_x0 = vv[0] + (vv[0] - vv[1]) * xv[0] / (xv[1] - xv[0])
v_x1 = vv[-1] + (vv[-1] - vv[-2]) * (1 - xv[-1]) / (xv[-1] - xv[-2])

#- plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(np.r_[0, yu, 1], np.r_[u_y0, uu, u_y1] / LID, "-", lw=1.6,
        color="C3", label="u")
ax.plot(np.r_[0, xv, 1], np.r_[v_x0, vv, v_x1] / LID, "-", lw=1.6,
        color="C0", label="v")
ax.plot(ru[:, 0], ru[:, 1], "^", color="k", ms=8, label="u, UGKWP")
ax.plot(rv[:, 0], rv[:, 1], "s", color="0.45", ms=8, label="v, UGKWP")
ax.set_xlabel("normalized coordinate", fontsize=16)
ax.set_ylabel("normalized velocity", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(0, 1)
ax.set_ylim(-0.15, 0.7)
ax.grid(alpha=0.5)
ax.legend(fontsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "cavity_kn01_centerlines.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cavity_kn01_centerlines.png")
