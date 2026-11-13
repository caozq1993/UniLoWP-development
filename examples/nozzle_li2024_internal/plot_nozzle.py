#!/usr/bin/env python3
"""Li et al. (2024) internal nozzle: axial centreline profiles vs the paper
and a meridional Mach-number map.

Reads the steady-window mean `output/wedge5_mean.csv` when the run produced
one, otherwise the final snapshot `output/wedge5.csv`.

Reference data in REF/ (two tab-separated columns, first line is a header):
    Ma_ref.txt -> (x [m], Ma)
    p_ref.txt  -> (x [m], p [Pa])

Common plot style: axis titles 16 pt, tick labels 14 pt, no figure title.
"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
R = 296.8
GAMMA = 1.4
LABEL_FS = 16
TICK_FS = 14


def dataFile():
    mean = os.path.join(HERE, "output", "wedge5_mean.csv")
    if os.path.isfile(mean):
        return mean
    final = os.path.join(HERE, "output", "wedge5.csv")
    if os.path.isfile(final):
        return final
    snaps = [f for f in glob.glob(os.path.join(HERE, "output", "wedge5_*.csv"))
             if not f.endswith("_wall.csv")]
    if not snaps:
        sys.exit("no output/wedge5*.csv in %s/output" % HERE)
    return max(snaps, key=lambda f: int(os.path.basename(f).split("_")[-1]
                                        .split(".")[0]))


def readRef(name):
    d = np.loadtxt(os.path.join(HERE, "REF", name), skiprows=1)
    return d[:, 0], d[:, 1]


def main():
    path = dataFile()
    d = np.genfromtxt(path, delimiter=",", names=True)
    print("source   : %s" % os.path.relpath(path, HERE))

    #- axial centreline: the first radial row of the 5 deg wedge.  The radial
    #- spacing grows with the local wall radius, so pick the minimum-y cell of
    #- every axial column instead of using a fixed radial band.
    key = np.round(d["x"], 9)
    o = np.lexsort((d["y"], key))
    k = key[o]
    first = np.r_[True, k[1:] != k[:-1]]
    sel = o[first]
    x = d["x"][sel]
    T = d["T"][sel]
    p = d["p"][sel]
    ma = np.hypot(d["u"][sel], d["v"][sel]) / np.sqrt(GAMMA*R*np.maximum(T, 1.0))
    o = np.argsort(x)
    x, ma, p, T = x[o], ma[o], p[o], T[o]

    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.8))
    panels = ((axs[0], ma, "Ma", "Ma_ref.txt", False),
              (axs[1], p, r"$p$ [Pa]", "p_ref.txt", True))
    for ax, val, ylab, ref, logy in panels:
        ax.plot(x*1e3, val, "-", lw=2.0, color="#c00000",
                label="WPD (this work)")
        xr, yr = readRef(ref)
        ax.plot(xr*1e3, yr, "s", ms=5, mfc="#1f4e79", mec="#1f4e79",
                ls="none", label="Li 2024")
        ax.set_xlabel(r"$x$ [mm]", fontsize=LABEL_FS)
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3, ls=":")
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=13, frameon=False)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "nozzle_li2024_profiles.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote    : %s" % out)

    #- meridional Mach-number map (one azimuthal layer -> (x, r) triangulation)
    tri = mtri.Triangulation(d["x"]*1e3, d["y"]*1e3)
    cx = tri.x[tri.triangles].mean(axis=1)
    cy = tri.y[tri.triangles].mean(axis=1)
    tri.set_mask(cy <= 0.0)
    mach = np.hypot(d["u"], d["v"]) / np.sqrt(GAMMA*R*np.maximum(d["T"], 1.0))

    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    levels = np.linspace(0.0, np.ceil(mach.max()), 41)
    cf = ax.tricontourf(tri, mach, levels=levels, cmap="viridis", extend="max")
    ax.tricontour(tri, mach, levels=levels, colors="k", linewidths=0.3,
                  alpha=0.35)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [mm]", fontsize=LABEL_FS)
    ax.set_ylabel(r"$r$ [mm]", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    cb = fig.colorbar(cf, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(r"Ma", fontsize=LABEL_FS)
    cb.ax.tick_params(labelsize=TICK_FS)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "nozzle_li2024_mach.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote    : %s" % out)

    print("centreline: %d cells, x [%.2f, %.2f] mm, Ma max %.2f, p min %.3g Pa"
          % (x.size, x.min()*1e3, x.max()*1e3, ma.max(), p.min()))


if __name__ == "__main__":
    main()
