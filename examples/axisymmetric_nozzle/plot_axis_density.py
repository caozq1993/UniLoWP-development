"""Nozzle: near-axis density profile vs the digitised Bykov 2023 DSMC data.

The REF/n-n0.txt second column IS the linear n/n0; the "log(y)" header is
the extractor's mislabel and must NOT be decoded with 10**(y-1) (that would
double-log the curve and inflate the x/dp > 3 tail from 0.052 to 0.113).

Axis data come from the raw solver h5 (time-averaged mean field) read
through wpd_io.paraview_line, which reproduces the ParaView plot-over-line
pipeline (CellDatatoPointData + shape-function probing, 1001 samples on the
y=z=0 ray) - the exact pipeline the reference figures use.

Read:  output/<stem>_mean.h5 (latest), REF/n-n0.txt
Write: figures/bykov_axis_profiles_ax25_density.png
"""
import glob
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

DP = 1.0e-3
RHO0 = 0.104011046284

#- read: the latest time-averaged mean field and the reference n/n0 table
MEAN = sorted(glob.glob(os.path.join(HERE, "output", "*_mean.h5")))[-1]
ref = np.loadtxt(os.path.join(HERE, "REF/n-n0.txt"), skiprows=1)
line = wpd_io.paraview_line(MEAN, -2.0e-3, 7.5e-3, y=0.0, n=1001)
xs = line["x"] / DP
ns = line["rho"] / RHO0

#- plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.semilogy(ref[:, 0], ref[:, 1], "s", ms=7, color="#2166ac",
            label="DSMC, Bykov 2023")
ax.semilogy(xs, ns, "-", lw=1.8, color="#b2182b", label="UniLoWP")
ax.set_xlabel("$X/d_p$", fontsize=16)
ax.set_ylabel("$n/n_0$", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(-2.0, 7.5)
ax.set_ylim(2e-2, 2.0)
ax.grid(alpha=0.5, which="both", ls=":")
ax.legend(fontsize=16, loc="lower left")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "bykov_axis_profiles_ax25_density.png"),
            dpi=180, bbox_inches="tight")
print("wrote figures/bykov_axis_profiles_ax25_density.png")
