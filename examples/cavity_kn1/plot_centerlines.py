"""Cavity Kn=1: normalised centreline comparison vs the UGKWP reference.

Read:  output/cavity36_kn1_q36_mean.h5 (rebuilt by time_avg_snapshots.py),
       REF/u_ugkwp.txt, REF/v_ugkwp.txt
Write: figures/cavity_uni_rerun_kn1_centerlines.png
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

#- read: time-averaged fields and the digitised UGKWP reference curves
mean = os.path.join(HERE, "output/cavity36_kn1_q36_mean.h5")
ru = np.loadtxt(os.path.join(HERE, "REF/u_ugkwp.txt"), skiprows=1)
rv = np.loadtxt(os.path.join(HERE, "REF/v_ugkwp.txt"), skiprows=1)

#- process: centreline extraction with the paraview_line pipeline
#- (Cell-to-Point node averaging + linear interpolation on the EXACT
#- centreline); a single nearest cell row is a coarser surrogate and the
#- final-snapshot field carries statistical noise, so the time average
#- over the steady window is used
line_u = wpd_io.paraview_line(mean, 0.0, 1.0, n=400, x=0.5, y1=1.0)
oku = np.isfinite(line_u["u"])
yu = line_u["x"][oku]          #- vertical line: "x" carries the ordinate
uu = line_u["u"][oku] / LID
o1 = np.argsort(yu)
yu, uu = yu[o1], uu[o1]

line_v = wpd_io.paraview_line(mean, 0.0, 1.0, y=0.5, n=400)
okv = np.isfinite(line_v["v"])
xv = line_v["x"][okv]
vv = line_v["v"][okv] / LID
o2 = np.argsort(xv)
xv, vv = xv[o2], vv[o2]

iu = np.interp(ru[:, 0], yu, uu)
iv = np.interp(rv[:, 0], xv, vv)
rms_u = np.sqrt(np.mean((iu - ru[:, 1])**2))
rms_v = np.sqrt(np.mean((iv - rv[:, 1])**2))

#- plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(yu, uu, "-", lw=2, color="C3", label="u, UniLoWP")
ax.plot(xv, vv, "-", lw=2, color="C0", label="v, UniLoWP")
ax.plot(ru[:, 0], ru[:, 1], "^", color="k", ms=8, label="u, UGKWP")
ax.plot(rv[:, 0], rv[:, 1], "s", color="0.45", ms=8, label="v, UGKWP")
ax.set_xlabel("normalized coordinate", fontsize=16)
ax.set_ylabel("normalized velocity", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(0, 1)
ax.set_ylim(-0.15, 0.45)
ax.grid(alpha=0.5)
ax.legend(fontsize=16)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "cavity_uni_rerun_kn1_centerlines.png"),
            dpi=150, bbox_inches="tight")
print("wrote figures/cavity_uni_rerun_kn1_centerlines.png")
print(f"centreline rms deviation vs UGKWP: u {rms_u:.4f}, v {rms_v:.4f}"
      f"  (U_lid = 1)")
