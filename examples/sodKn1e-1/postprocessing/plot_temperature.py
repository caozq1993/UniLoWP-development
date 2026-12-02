"""Sod shock tube Kn=1e-1: temperature profile vs the shipped UGKS reference.

The REF temperature tables use R_ref = 0.5 (T = 2p/rho); the _R1 sibling is
on the solver's R = 1 convention and is the one plotted here.

Read:  output/<latest>.h5, REF/temperature_ugks_R1.txt
Write: figures/temperature.png
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
import wpd_io  # noqa: E402

#- read: latest output snapshot and the UGKS reference table
d = wpd_io.load_fields(wpd_io.latest(os.path.join(HERE, "..", "output")))
r = np.loadtxt(os.path.join(HERE, "..", "REF", "temperature_ugks_R1.txt"),
               comments='"', ndmin=2)

#- process: sort the 1D profile by x
o = np.argsort(d["x"])

#- plot
fig, ax = plt.subplots(figsize=(8, 8), dpi=160)
ax.plot(d["x"][o], d["T"][o], "-", color="#b2182b", lw=1.6,
        label="UniLoWP")
ax.plot(r[:, 0], r[:, 1], "s", ms=6.0, ls="none", color="#2166ac",
        label="UGKS")
ax.set_xlabel(r"$x$", fontsize=16)
ax.set_ylabel(r"$T/T_0$", fontsize=16)
ax.set_xlim(-0.5, 0.5)
ax.tick_params(axis="both", labelsize=16)
ax.grid(alpha=0.5)
ax.legend(frameon=False, fontsize=16)
os.makedirs(os.path.join(HERE, "..", "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "..", "figures", "temperature.png"))
print("wrote figures/temperature.png")
