"""Nozzle ghostcell160: near-axis profiles from the ParaView CSV export.

Reads output_ghostcell160/centerlines_distributions.csv (columns:
p, Points_0..2, rho, T, u, v) instead of the h5 mean field, and reproduces
the three Bykov 2023 DSMC comparison figures with the same pipeline
conventions (X/dp axis, T0/RHO0 normalisation, gamma/R from the case).

Read:  output_ghostcell160/centerlines_distributions.csv, REF/{T-T0,Ma,n-n0}.txt
Write: figures/nozzle_axial_{temperature,mach,density}.png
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
T0 = 309.5
RHO0 = 0.104011046284

#- read: the ParaView centreline CSV (deduplicate by x, sort ascending)
raw = np.genfromtxt(
    os.path.join(HERE, "output_ghostcell160/centerlines_distributions.csv"),
    delimiter=",", names=True)
x = raw["Points_0"]
order = np.argsort(x)
x = x[order]
rho = raw["rho"][order]
T = raw["T"][order]
u = raw["u"][order]
v = raw["v"][order]
# average duplicates (ParaView writes one row per sampled cell overlap)
xs, inv = np.unique(x, return_inverse=True)
cnt = np.bincount(inv)
def avg(field):
    return np.bincount(inv, weights=field) / cnt
rho, T = avg(rho), avg(T)
spd = np.sqrt(avg(u)**2 + avg(v)**2)
ns = rho / RHO0
ts = T / T0
ms = spd / np.sqrt(GAMMA*RGAS*np.maximum(T, 1e-9))

def make_fig(ref_file, sim_y, ylabel, ylim, logy, name):
    ref = np.loadtxt(os.path.join(HERE, "REF", ref_file), skiprows=1)
    fig, ax = plt.subplots(figsize=(8, 8))
    plot = ax.semilogy if logy else ax.plot
    plot(ref[:, 0], ref[:, 1], "s", ms=7, color="#2166ac",
         label="DSMC, Bykov 2023")
    plot(xs/DP, sim_y, "-", lw=1.8, color="#b2182b",
         label="UniLoWP")
    ax.set_xlabel("$X/d_p$", fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(labelsize=16)
    ax.set_xlim(-2.0, 7.5)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.5, which="both" if logy else "major", ls=":")
    ax.legend(fontsize=16, loc="lower left" if logy else "upper right")
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    out = os.path.join(HERE, "figures", f"nozzle_axial_{name}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)

make_fig("T-T0.txt", ts, "$T/T_0$", (0.0, 1.1), False, "temperature")
make_fig("Ma.txt", ms, "$Ma$", (0.0, 5.0), False, "mach")
make_fig("n-n0.txt", ns, "$n/n_0$", (2e-2, 2.0), True, "density")
