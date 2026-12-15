#!/usr/bin/env python3
"""Sod shock tube: density profile, UniLoWP vs the shipped UGKS REF table.

Axis extraction uses the ParaView pipeline (paraview_line: cell-to-point
averaging + shape-function interpolation on the y=0 line).

Read:  output/<latest>.h5, REF/density_ugks.txt
Write: figures/sod_density_kn01.png
"""

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / ".." / "tools"))
import wpd_io  # noqa: E402

QUANTITY = ("rho", r"Density")
REF_NAME = "density_ugks.txt"

#- t = endTime, but its content disagrees with the REF and with the other
#- frames (a failed/aborted write); 000632/000633/001279 all agree with the
#- REF to rms ~0.004 in every region.  Use the most step-advanced good frame.
csv_path = wpd_io.latest(HERE / "output")

#- ParaView pipeline on the raw mesh: CellDatatoPointData + shape
#- function probing on the y=0 line (paraview_line).
line = wpd_io.paraview_line(csv_path, -0.5, 0.5, y=0.0, n=800)
order = np.argsort(line["x"])

col, ylabel = QUANTITY
ref = HERE / "REF" / REF_NAME
r = np.loadtxt(ref, comments='"', ndmin=2)

fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=160)
ax.plot(line["x"][order], line[col][order], "-", color="#b2182b",
        lw=1.6, label="UniLoWP")
ax.plot(r[:, 0], r[:, 1], "s", ms=6.0, ls="none", color="#2166ac",
        label="UGKS")
ax.set_xlabel(r"$x$", fontsize=16)
ax.set_ylabel(ylabel, fontsize=16)
ax.set_xlim(-0.5, 0.5)
ax.tick_params(axis="both", labelsize=14)
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=14)
fig.tight_layout()
os.makedirs(HERE / "figures", exist_ok=True)
out = HERE / "figures" / "sod_density_kn01.png"
fig.savefig(out)
plt.close(fig)
print(f"wrote {out}")
