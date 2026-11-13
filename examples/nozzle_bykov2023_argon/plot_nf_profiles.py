#!/usr/bin/env python3
"""Plot the Bykov (2023) case-2 argon nozzle: axial centreline profiles
against the digitised DSMC reference, plus meridional field maps.

Reads the last snapshot `output/<prefix>_<step>.csv` (default prefix
`nf_v2`, written by `input_nf_fix.conf`; pass another prefix, e.g.
`nf_order2`, on the command line) and the reference curves in `REF/`.

Normalisation (same as the reference):
    x   = x_m * 1000              (nozzle diameter dp = 1 mm)
    Ma  = |u| / sqrt(gamma R T)
    n/n0 = rho / rho0             rho0 = 0.104011046284 kg/m^3
    T/T0 = T / T0                 T0   = 309.5 K
    u/a0 = |u| / sqrt(gamma R T0)

Note on REF/n-n0.txt: the second column IS n/n0 (linear); the "log(y)"
header is the extractor's default column label, so no 10^ decoding is used.

Centreline panels are restricted to x <= 7.0 dp, the reference window.
The two cells at the ambientEnd corner (x = 7.48 dp, r < 0.09 dp) sit on
an area/volume ~ 1/r singularity of the single-layer wedge and reach
T -> 0 there; they are outside the reference window and excluded from
the comparison plot.  The meridional maps keep the full domain.
"""

import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "figures")
os.makedirs(OUTDIR, exist_ok=True)

R = 208.13
GAMMA = 5.0 / 3.0
RHO0 = 0.104011046284
T0 = 309.5
A0 = np.sqrt(GAMMA * R * T0)
RADIAL_BAND = 5.0e-5      # centreline cells: r = y < 0.05 mm
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "nf_v2"
XMAX_PROFILE = 7.0        # comparison window (reference data end at 6.9)


def last_snapshot():
    files = [f for f in glob.glob(os.path.join(HERE, "output", PREFIX + "_*.csv"))
             if not f.endswith("_wall.csv")]
    if not files:
        raise SystemExit("no output/%s_*.csv snapshot found" % PREFIX)
    return max(files, key=lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0]))


def read_snapshot(path):
    cols = {}
    with open(path) as fh:
        rd = csv.DictReader(fh)
        for k in ("x", "y", "rho", "u", "v", "w", "T"):
            cols[k] = []
        for row in rd:
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v) for k, v in cols.items()}


def read_ref(name):
    xs, ys = [], []
    with open(os.path.join(HERE, "REF", name)) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith('"'):
                continue
            a, b = line.split()
            xs.append(float(a))
            ys.append(float(b))
    return np.asarray(xs), np.asarray(ys)


def centreline(rows):
    m = (rows["y"] < RADIAL_BAND) & (rows["x"] * 1000.0 <= XMAX_PROFILE)
    x = rows["x"][m] * 1000.0
    rho = rows["rho"][m]
    u = rows["u"][m]
    T = rows["T"][m]
    order = np.argsort(x)
    return x[order], rho[order], u[order], T[order]


def main():
    snap = last_snapshot()
    rows = read_snapshot(snap)
    step = os.path.basename(snap).rsplit("_", 1)[-1].split(".")[0]
    x, rho, u, T = centreline(rows)

    ma = np.abs(u) / np.sqrt(GAMMA * R * np.maximum(T, 1.0))
    nn0 = rho / RHO0
    tt0 = T / T0
    ua0 = np.abs(u) / A0

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)

    def panel(a, xs, ys, label, ylabel, ylim=None, logy=False):
        a.plot(xs, ys, color="#1f4e9c", lw=1.6, label="wpdMC")
        a.set_ylabel(ylabel)
        a.grid(alpha=0.3, ls=":")
        if ylim:
            a.set_ylim(*ylim)
        if logy:
            a.set_yscale("log")

    xr, yr = read_ref("Ma.txt")
    panel(ax[0, 0], x, ma, "Ma", "Ma", ylim=(0.0, 4.6))
    ax[0, 0].plot(xr, yr, "o", ms=3.5, color="#c0392b", label="Bykov 2023 (DSMC)")
    ax[0, 0].set_title("(a) local Mach number")
    ax[0, 0].legend(frameon=False, fontsize=8)

    xr, yr = read_ref("n-n0.txt")
    panel(ax[0, 1], x, nn0, "n/n0", "n / n$_0$", logy=True, ylim=(0.03, 1.3))
    ax[0, 1].plot(xr, yr, "-", color="#c0392b", lw=1.4,
                  label="Bykov 2023 (DSMC)")
    ax[0, 1].set_title("(b) density  n/n$_0$")
    ax[0, 1].legend(frameon=False, fontsize=8)

    xr, yr = read_ref("T-T0.txt")
    panel(ax[1, 0], x, tt0, "T/T0", "T / T$_0$", ylim=(0.0, 1.05))
    ax[1, 0].plot(xr, yr, "o", ms=3.5, color="#c0392b",
                  label="Bykov 2023 (DSMC)")
    ax[1, 0].set_title("(c) temperature  T/T$_0$")
    ax[1, 0].legend(frameon=False, fontsize=8)

    xr, yr = read_ref("v-a.txt")
    panel(ax[1, 1], x, ua0, "u/a0", "u / a$_0$", ylim=(0.0, 1.8))
    ax[1, 1].plot(xr, yr, "o", ms=3.5, color="#c0392b",
                  label="Bykov 2023 (DSMC)")
    ax[1, 1].set_title("(d) axial velocity  u/a$_0$")
    ax[1, 1].legend(frameon=False, fontsize=8)

    for a in ax.flat:
        a.set_xlim(-2.0, XMAX_PROFILE + 0.05)
        a.set_xlabel("x / d$_p$")
    fig.suptitle("Bykov 2023 case 2 (argon nozzle), axial centreline, %s step %s"
                 % (PREFIX, step),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    prof = os.path.join(OUTDIR, PREFIX + "_profiles_vs_ref.png")
    fig.savefig(prof, dpi=180)
    plt.close(fig)
    print("wrote", prof, "from", snap)

    #----------------------------------------------- meridional field maps
    tri = mtri.Triangulation(rows["x"] * 1000.0, rows["y"] * 1000.0)
    cx = tri.x[tri.triangles].mean(axis=1)
    cy = tri.y[tri.triangles].mean(axis=1)
    # The chamber only exists for x<0, y<1.35 mm; mask the empty corner so
    # Delaunay triangles do not paint it.
    tri.set_mask((cx < 0.0) & (cy > 1.35))

    speed = np.sqrt(rows["u"] ** 2 + rows["v"] ** 2 + rows["w"] ** 2)
    mach = np.sqrt(rows["u"] ** 2 + rows["v"] ** 2 + rows["w"] ** 2) \
        / np.sqrt(GAMMA * R * np.maximum(rows["T"], 1.0))

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True, sharey=True)
    panels = [
        (ax[0, 0], np.log10(np.maximum(rows["rho"], 1e-8)), "log$_{10}$$\\rho$",
         "density"),
        (ax[0, 1], rows["T"], "T [K]", "temperature"),
        (ax[1, 0], speed, "|u| [m/s]", "speed"),
        (ax[1, 1], mach, "Ma", "Mach number"),
    ]
    for a, val, cb, title in panels:
        tp = a.tripcolor(tri, val, shading="gouraud", cmap="viridis")
        fig.colorbar(tp, ax=a, label=cb, fraction=0.046, pad=0.03)
        a.set_title(title)
        a.set_xlabel("x / d$_p$")
        a.set_ylabel("r / d$_p$")
        a.set_aspect("equal")
        a.set_xlim(-2.0, 7.6)
        a.set_ylim(0.0, 7.0)
    fig.suptitle("Bykov 2023 case 2, meridional field, %s step %s" % (PREFIX, step),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fld = os.path.join(OUTDIR, PREFIX + "_fields.png")
    fig.savefig(fld, dpi=180)
    plt.close(fig)
    print("wrote", fld)


if __name__ == "__main__":
    main()
