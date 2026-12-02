"""Nozzle: near-axis Mach profile vs the digitised Bykov 2023 DSMC data.

Read:  output_ax25/nf_h8_16_100_ax25_025391_mean.h5, REF/Ma.txt
Write: figures/bykov_axis_profiles_ax25_mach.png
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

DP = 1.0e-3
GAMMA = 5.0 / 3.0
RGAS = 208.13

#- read: mean fields and the reference Mach table
d = wpd_io.load_fields(os.path.join(HERE,
    "output_ax25/nf_h8_16_100_ax25_025391_mean.h5"))
ref = np.loadtxt(os.path.join(HERE, "REF/Ma.txt"), skiprows=1)

#- process: near-axis area-weighted average along the first radial cell row
#- (the wedge mesh starts at r = 12.5 um; a fixed band is unsafe because the
#- radial spacing grows with x, so adapt to the local first radial row)
x = d["x"] / DP
r = np.hypot(d["y"], d["z"]) / DP
xs, ms = [], []
for x0 in np.arange(-2.0, 7.5001, 0.05):
    sel = np.abs(x - x0) <= 0.025
    if not np.any(sel):
        continue
    sel = sel & (r <= 1.05 * r[sel].min())
    if not np.any(sel):
        continue
    wt = r[sel]
    ws = wt.sum()
    um = np.sum(wt * d["u"][sel]) / ws
    vm = np.sum(wt * d["v"][sel]) / ws
    wm = np.sum(wt * d["w"][sel]) / ws
    Tm = np.sum(wt * d["T"][sel]) / ws
    xs.append(x0)
    ms.append(np.sqrt(um * um + vm * vm + wm * wm)
              / np.sqrt(GAMMA * RGAS * max(Tm, 1e-9)))
xs = np.asarray(xs)
ms = np.asarray(ms)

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
