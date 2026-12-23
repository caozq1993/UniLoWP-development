"""Cylinder M5 Kn=0.1: stagnation-line density vs DUGKS and DSMC REF.

Read:  output/cyl_m5_r0p01_kn01_quad_mean.h5, REF/density_dugks.txt,
       REF/density_dsmc.txt
Write: figures/cylinder_stagline_kn01_rho.png
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.environ.get("WPD_OUTPUT_DIR", "output")
FIGDIR = os.environ.get("WPD_FIGURE_DIR", "figures")
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

R0 = 0.01

#- read: the two reference tables
ref_dugks = np.loadtxt(os.path.join(HERE, "REF/density_dugks.txt"),
                       skiprows=1)
ref_dsmc = np.loadtxt(os.path.join(HERE, "REF/density_dsmc.txt"),
                      skiprows=1)

#- read the raw h5 mesh and reproduce ParaView's pipeline
#- (CellDatatoPointData + shape-function probing on the stagnation line)
h5_path = os.path.join(HERE, OUTDIR, "cyl_m5_r0p01_kn01_quad_mean.h5")
line = wpd_io.paraview_line(h5_path, -0.1, -R0, y=0.0, n=400)
xs = line["x"]

#- plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(xs, line["rho"]*10000, "-", lw=1.6, color="C3",
        label="UniLoWP")
ax.plot(ref_dugks[:, 0], ref_dugks[:, 1]*10000, "s", ms=10, mfc="none",
        color="k", ls="none", label="DUGKS")
ax.plot(ref_dsmc[:, 0], ref_dsmc[:, 1]*10000, "^", ms=10, color="C0",
        ls="none", label="DSMC")
ax.set_xlabel("$x\\ (\\mathrm{m})$", fontsize=16)
ax.set_ylabel("Density $(\\times 10^4 \\ \\mathrm{kg/m^3})$", fontsize=16)
ax.tick_params(labelsize=16)
ax.grid(alpha=0.5)
ax.legend(fontsize=16)
ax.set_xlim(-0.1,)
os.makedirs(os.path.join(HERE, FIGDIR), exist_ok=True)
fig.savefig(os.path.join(HERE, FIGDIR,
            "cylinder_stagline_kn01_rho.png"),
            dpi=150, bbox_inches="tight")
print("wrote " + FIGDIR + "/cylinder_stagline_kn01_rho.png")
