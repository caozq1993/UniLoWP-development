"""Rebuild the time-averaged field for cavity Kn=1 from saved snapshots.

The steadyAverage output (<stem>_mean.h5) was lost in an output cleanup,
but the snapshot sequence is complete (every 500 steps).  The solver's
averaging window was [steadyAverageStart, endTime] = [0.6, 3.0] with the
run terminating early at t ~= 1.5 (steady criterion), so this script
averages every snapshot with t >= 0.6 and writes
output/cavity36_kn1_q36_mean.h5 in the standard solver format.
"""
import os
import xml.etree.ElementTree as ET

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
TSTART = 0.6

root = ET.parse(os.path.join(OUT, "cavity36_kn1_q36.xdmf")).getroot()
grids = root.findall(".//Grid[@GridType='Uniform']")

sel = []
for g in grids:
    t = float(g.find("Time").get("Value"))
    href = g.find("Geometry/DataItem").text.split(":")[0].strip()
    if t >= TSTART:
        sel.append((t, os.path.join(OUT, href)))
print(f"snapshots in averaging window: {len(sel)}  "
      f"(t = {sel[0][0]:.3f} .. {sel[-1][0]:.3f})")

acc = None
for _, path in sel:
    with h5py.File(path, "r") as f:
        fields = {k: np.asarray(f["Fields"][k][()], dtype=float)
                  for k in ("rho", "u", "v", "w", "T", "p")}
    if acc is None:
        acc = {k: v.copy() for k, v in fields.items()}
    else:
        for k in acc:
            acc[k] += fields[k]
n = float(len(sel))
for k in acc:
    acc[k] /= n

with h5py.File(sel[-1][1], "r") as src, \
     h5py.File(os.path.join(OUT, "cavity36_kn1_q36_mean.h5"), "w") as dst:
    for key in ("Points/XYZ", "Cells/Centers", "Cells/Connectivity",
                "Info/dim"):
        dst[key] = src[key][()]
    for k, v in acc.items():
        dst[f"Fields/{k}"] = v
print("wrote output/cavity36_kn1_q36_mean.h5")
