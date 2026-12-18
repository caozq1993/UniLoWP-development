"""Nozzle: near-axis density profile vs the digitised Bykov 2023 DSMC data.

Read:  results_mean.csv, REF/n-n0.txt
Write: figures/nozzle_axial_density.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DP = 1.0e-3
RHO0 = 0.104011046284

#- read: ParaView profile CSV and the reference n/n0 table
data = np.genfromtxt(os.path.join(HERE, "results_mean.csv"),
                     delimiter=",", names=True)
ref = np.loadtxt(os.path.join(HERE, "REF/n-n0.txt"), skiprows=1)
xs = np.asarray(data["Points_0"]) / DP
ns = np.asarray(data["rho"]) / RHO0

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
