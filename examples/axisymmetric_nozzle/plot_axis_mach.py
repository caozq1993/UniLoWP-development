"""Nozzle: near-axis Mach profile vs the digitised Bykov 2023 DSMC data.

Axis data come from the raw solver h5 (time-averaged mean field) read
through wpd_io.paraview_line, which reproduces the ParaView plot-over-line
pipeline (CellDatatoPointData + shape-function probing, 1001 samples on the
y=z=0 ray) - the exact pipeline the reference figures use.

Read:  output/<stem>_mean.h5 (latest), REF/Ma.txt
Write: figures/bykov_axis_profiles_ax25_mach.png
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
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: the latest time-averaged mean field and the reference Mach table
MEAN = sorted(glob.glob(os.path.join(HERE, "output", "*_mean.h5")))[-1]
ref = np.loadtxt(os.path.join(HERE, "REF/Ma.txt"), skiprows=1)
line = wpd_io.paraview_line(MEAN, -2.0e-3, 7.5e-3, y=0.0, n=1001)
xs = line["x"] / DP
spd = np.sqrt(line["u"]**2 + line["v"]**2 + line["w"]**2)
ms = spd / np.sqrt(GAMMA*RGAS*np.maximum(line["T"], 1e-9))

#- plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(ref[:, 0], ref[:, 1], "s", ms=7, color="#2166ac",
        label="DSMC, Bykov 2023")
ax.plot(xs, ms, "-", lw=1.8, color="#b2182b", label="UniLoWP")
ax.set_xlabel("$X/d_p$", fontsize=16)
ax.set_ylabel("$Ma$", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(-2.0, 7.5)
ax.set_ylim(0.0, 5.0)
ax.grid(alpha=0.5)
ax.legend(fontsize=16, loc="upper left")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures",
            "bykov_axis_profiles_ax25_mach.png"),
            dpi=180, bbox_inches="tight")
print("wrote figures/bykov_axis_profiles_ax25_mach.png")
