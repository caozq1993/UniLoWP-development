"""Nozzle: near-axis Mach profile vs the digitised Bykov 2023 DSMC data.

Read:  results_mean.csv, REF/Ma.txt
Write: figures/nozzle_axial_mach.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DP = 1.0e-3
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: ParaView profile CSV and the reference Mach table
data = np.genfromtxt(os.path.join(HERE, "results_mean.csv"),
                     delimiter=",", names=True)
ref = np.loadtxt(os.path.join(HERE, "REF/Ma.txt"), skiprows=1)
xs = np.asarray(data["Points_0"]) / DP
u = np.asarray(data["u"])
v = np.asarray(data["v"])
T = np.asarray(data["T"])
spd = np.hypot(u, v)
ms = spd / np.sqrt(GAMMA * RGAS * np.maximum(T, 1e-9))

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
