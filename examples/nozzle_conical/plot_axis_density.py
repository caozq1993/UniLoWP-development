"""Nozzle: near-axis density profile vs the digitised Bykov 2023 DSMC data.

Read:  output/*_mean.h5, REF/n-n0.txt
Write: figures/nozzle_axial_density.png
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

#- read: near-axis profile from mean snapshot and the reference n/n0 table
means = sorted(glob.glob(os.path.join(HERE, "output", "*_mean.h5")))
if not means:
    raise SystemExit("missing time-averaged snapshot: output/*_mean.h5")
fields = wpd_io.load_fields(means[-1])
fx = np.asarray(fields["x"])
fr = np.hypot(np.asarray(fields["y"]), np.asarray(fields["z"]))
columns = {}
for i in range(len(fields)):
    columns.setdefault(round(float(fx[i]), 12), []).append(i)
keys = sorted(columns.keys())
idx = np.array([
    columns[k][int(np.argmin(fr[columns[k]]))] for k in keys
], dtype=int)
xs = fx[idx] / DP
ns = np.asarray(fields["rho"])[idx] / RHO0
ref = np.loadtxt(os.path.join(HERE, "REF/n-n0.txt"), skiprows=1)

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
            "nozzle_axial_density.png"),
            dpi=180, bbox_inches="tight")
print("wrote figures/nozzle_axial_density.png")
