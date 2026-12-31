"""Nozzle: near-axis Mach profile vs the digitised Bykov 2023 DSMC data.

Read:  output/*_mean.h5, REF/Ma.txt
Write: figures/nozzle_axial_mach.png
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

#- read: near-axis profile from mean snapshot and the reference Mach table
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
u = np.asarray(fields["u"])[idx]
v = np.asarray(fields["v"])[idx]
T = np.asarray(fields["T"])[idx]
spd = np.hypot(u, v)
ms = spd / np.sqrt(GAMMA * RGAS * np.maximum(T, 1e-9))
ref = np.loadtxt(os.path.join(HERE, "REF/Ma.txt"), skiprows=1)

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
            "nozzle_axial_mach.png"),
            dpi=180, bbox_inches="tight")
print("wrote figures/nozzle_axial_mach.png")
