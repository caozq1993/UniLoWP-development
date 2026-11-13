#!/usr/bin/env python3
"""Centreline profiles of the lid-driven cavity (Zhu et al. 2019, Fig. 16).

Reads the cell snapshots of a cavity case and extracts
  (a) u/U_lid along the vertical centreline x = 0.5
  (b) v/U_lid along the horizontal centreline y = 0.5

The temperature centreline is not plotted; the flow is nearly isothermal and
its variation is below 1 % of Tw.

The paper averages "two neighbouring triangular cells" for each centreline
sample; the mesh here is 21 x 21 quads split into triangles, so the cells whose
centres straddle x = 0.5 (or y = 0.5) are exactly those two triangles and they
are averaged the same way.

A single Monte Carlo snapshot still carries a few percent of sampling noise.
The solver therefore writes a steady-window time average, output/<case>_mean.csv
(steadyAverage in input.conf: every step between steadyAverageStart and
steadyAverageEnd is one dt-weighted sample).  That file is used when present;
without it the script falls back to averaging the snapshots of the second half
of the run, which is far noisier.

REF/ holds the UGKWP reference profiles of that Knudsen number as two
tab-separated columns "coordinate value" with a header line:
  u_ugkwp.txt -> (y, u/U_lid)   vertical centreline
  v_ugkwp.txt -> (x, v/U_lid)   horizontal centreline
They are drawn as blue filled squares of size 6, the computed profiles as a
red solid line (same convention as the cylinder wall plots).

Common plot style: axis titles 16 pt, tick labels 14 pt, no figure title,
square canvas.
"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL_FS = 16
TICK_FS = 14
U_LID = 50.0
T_WALL = 273.0


def snapshots(caseDir):
    files = []
    for f in glob.glob(os.path.join(caseDir, "output", "*.csv")):
        b = os.path.basename(f)
        if "_wall" in b:
            continue
        m = re.search(r"_(\d+)\.csv$", b)
        if m:
            files.append((int(m.group(1)), f))
    if not files:
        sys.exit("no cell snapshot in %s/output" % caseDir)
    return sorted(files)


def meanFile(caseDir):
    """Steady-window average written by the solver, if the run produced one."""
    exact = os.path.join(caseDir, "output",
                         os.path.basename(caseDir) + "_mean.csv")
    if os.path.isfile(exact):
        return exact
    hits = sorted(glob.glob(os.path.join(caseDir, "output", "*_mean.csv")))
    return hits[-1] if hits else None


def loadSteadyMean(caseDir):
    """Average the fields over the second half of the run."""
    snaps = snapshots(caseDir)
    last = snaps[-1][0]
    used = [f for s, f in snaps if s*2 >= last]
    d0 = np.genfromtxt(used[0], delimiter=",", names=True)
    u = np.zeros(d0.size)
    v = np.zeros(d0.size)
    T = np.zeros(d0.size)
    for f in used:
        d = np.genfromtxt(f, delimiter=",", names=True)
        u += d["u"]
        v += d["v"]
        T += d["T"]
    n = float(len(used))
    d0["u"], d0["v"], d0["T"] = u/n, v/n, T/n
    return d0, used


def pairMean(coordKey, coordSamp, value):
    """Average the two triangles that make up one quad.

    The 21 x 21 quads are each split into two triangles whose centroids are
    offset by +-1/6 of the cell width along BOTH axes, so the two cells that
    straddle the centreline do NOT share the centreline coordinate.  Sorting
    by that coordinate and pairing consecutive cells recovers the two
    triangles of the same quad; their mean position is exactly the quad
    centre, which is the value the paper's "average two neighbouring
    triangular cells" rule refers to.
    """
    key = np.round(np.asarray(coordKey, dtype=float), 6)
    order = np.argsort(key)
    cs = np.asarray(coordSamp, dtype=float)[order]
    vs = np.asarray(value, dtype=float)[order]
    n = (len(key)//2)*2
    pos = 0.5*(cs[0:n:2] + cs[1:n:2])
    val = 0.5*(vs[0:n:2] + vs[1:n:2])
    return pos, val


def loadRef(path):
    if not os.path.isfile(path):
        return None
    r = np.loadtxt(path, skiprows=1)
    o = np.argsort(r[:, 0])
    return r[o, 0], r[o, 1]


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    figDir = os.path.join(case, "figures")
    os.makedirs(figDir, exist_ok=True)

    if len(sys.argv) > 2:
        # Explicit snapshot (e.g. the final file of an archived run): use it
        # as is, without the steady-window average.
        d = np.genfromtxt(sys.argv[2], delimiter=",", names=True)
        used = [sys.argv[2]]
        source = "explicit snapshot"
    elif meanFile(case) is not None:
        # Steady-window time average from the solver: one dt-weighted sample
        # per time step inside [steadyAverageStart, steadyAverageEnd].
        used = [meanFile(case)]
        d = np.genfromtxt(used[0], delimiter=",", names=True)
        source = "steady-window mean"
    else:
        d, used = loadSteadyMean(case)
        source = "snapshot average (no _mean.csv)"

    # The 21 x 21 quads are split into triangles, so the cells straddling a
    # centreline sit two per row; 0.6*dx keeps exactly those two columns.
    tol = 0.6*(1.0/21.0)

    sv = np.abs(d["x"] - 0.5) < tol
    y, u = pairMean(d["y"][sv], d["y"][sv], d["u"][sv])

    sh = np.abs(d["y"] - 0.5) < tol
    x, v = pairMean(d["x"][sh], d["x"][sh], d["v"][sh])

    refU = loadRef(os.path.join(case, "REF", "u_ugkwp.txt"))
    refV = loadRef(os.path.join(case, "REF", "v_ugkwp.txt"))

    fig, axs = plt.subplots(1, 2, figsize=(10.0, 5.0))
    axs[0].plot(u/U_LID, y, "-", lw=2.0, color="#c00000",
                label="WPD (this work)")
    if refU is not None:
        axs[0].plot(refU[1], refU[0], "s", ms=6, mfc="#1f4e79",
                    mec="#1f4e79", mew=0.8, ls="none", label="UGKWP")
    axs[0].set_xlabel(r"$u/U_{lid}$", fontsize=LABEL_FS)
    axs[0].set_ylabel(r"$y$", fontsize=LABEL_FS)
    axs[0].legend(fontsize=13, frameon=False)

    axs[1].plot(x, v/U_LID, "-", lw=2.0, color="#c00000",
                label="WPD (this work)")
    if refV is not None:
        axs[1].plot(refV[0], refV[1], "s", ms=6, mfc="#1f4e79",
                    mec="#1f4e79", mew=0.8, ls="none", label="UGKWP")
    axs[1].set_xlabel(r"$x$", fontsize=LABEL_FS)
    axs[1].set_ylabel(r"$v/U_{lid}$", fontsize=LABEL_FS)
    axs[1].legend(fontsize=13, frameon=False)

    for ax in axs:
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(figDir, "cavity_profiles.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)

    print("case     : %s" % os.path.basename(case))
    print("source   : %s" % source)
    print("files    : %d (%s .. %s)"
          % (len(used), os.path.basename(used[0]), os.path.basename(used[-1])))
    print("REF      : u=%s v=%s" % (refU is not None, refV is not None))
    print("wrote    : %s" % out)


if __name__ == "__main__":
    main()
