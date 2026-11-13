#!/usr/bin/env python3
"""Zoom on the last part of the Bykov (2023) case-2 divergence section.

Centreline profiles over x = 4.0...6.8 dp against the digitised DSMC
reference, plus the unsteady envelope of the last five snapshots
(t = 4.5...6.0e-5 s) and the isentropic (1-D, gamma = 5/3) area-Mach
reference curve A/A* = (r_wall(x)/r_throat)^2.

    python3 plot_nf_tail_zoom.py [prefix]

Output: figures/<prefix>_tail_zoom.png
"""
import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "nf_wt10"

GAMMA = 5.0 / 3.0
R = 208.13
RHO0 = 0.104011046284
T0 = 309.5
TAIL_START = 4.0          # dp
R_WALL = lambda x: 0.5 + 1.3 * x / 6.0
LAST_N = 5                # snapshots in the unsteady envelope


def read_snapshot(path):
    cols = {}
    with open(path) as fh:
        rd = csv.DictReader(fh)
        for k in ("x", "y", "rho", "u", "T"):
            cols[k] = []
        for row in rd:
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v) for k, v in cols.items()}


def read_ref(name):
    xs, ys = [], []
    with open(os.path.join(HERE, "REF", name)) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("#", '"')):
                continue
            a, b = s.split()
            xs.append(float(a))
            ys.append(float(b))
    return np.asarray(xs), np.asarray(ys)


def centreline(path, edges):
    """Bin the axis cells (r < 0.05 dp) and return n/n0, Ma, T/T0."""
    d = read_snapshot(path)
    x = d["x"] * 1e3
    m = (np.abs(d["y"]) * 1e3 <= 0.05) & (x >= edges[0]) & (x <= edges[-1])
    x = x[m]
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.maximum(np.bincount(idx, minlength=nb), 1)
    rho = np.bincount(idx, weights=d["rho"][m], minlength=nb) / cnt
    temp = np.bincount(idx, weights=d["T"][m], minlength=nb) / cnt
    speed = np.bincount(idx, weights=np.abs(d["u"][m]), minlength=nb) / cnt
    n = rho / RHO0
    ma = speed / np.sqrt(GAMMA * R * np.maximum(temp, 1.0))
    tt = temp / T0
    empty = np.bincount(idx, minlength=nb) == 0
    for v in (n, ma, tt):
        v[empty] = np.nan
    return n, ma, tt


def area_mach(ratio):
    """Invert A/A* (gamma = 5/3) for the supersonic branch."""
    g = GAMMA
    out = np.empty_like(ratio)
    for i, ar in enumerate(ratio):
        lo, hi = 1.0001, 30.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f = (1.0 / mid) * ((2.0 / (g + 1.0) *
                                (1.0 + 0.5 * (g - 1.0) * mid * mid))
                               ** ((g + 1.0) / (2.0 * (g - 1.0))))
            if f > ar:
                lo = mid
            else:
                hi = mid
        out[i] = 0.5 * (lo + hi)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    snaps = sorted(f for f in glob.glob(os.path.join(HERE, "output",
                                                     PREFIX + "_*.csv"))
                   if "_wall" not in f)
    snaps = snaps[-LAST_N:]
    edges = np.arange(TAIL_START, 6.81, 0.1)
    xm = 0.5 * (edges[:-1] + edges[1:])

    prof = [centreline(f, edges) for f in snaps]
    n_all = np.array([p[0] for p in prof])
    ma_all = np.array([p[1] for p in prof])
    tt_all = np.array([p[2] for p in prof])
    n_lo, n_hi = np.nanmin(n_all, 0), np.nanmax(n_all, 0)
    ma_lo, ma_hi = np.nanmin(ma_all, 0), np.nanmax(ma_all, 0)
    tt_lo, tt_hi = np.nanmin(tt_all, 0), np.nanmax(tt_all, 0)
    n_last, ma_last, tt_last = n_all[-1], ma_all[-1], tt_all[-1]

    xn, nn = read_ref("n-n0.txt")
    xm_ref, ma_ref = read_ref("Ma.txt")
    xt, tt_ref = read_ref("T-T0.txt")
    seq = np.linspace(TAIL_START, 6.8, 200)
    m1d = area_mach((R_WALL(seq) / 0.5) ** 2)
    t1d = 1.0 / (1.0 + 0.5 * (GAMMA - 1.0) * m1d ** 2)
    n1d = t1d ** (1.0 / (GAMMA - 1.0))

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.4), sharex=True)
    kw = dict(color="#1f4e9c", lw=1.8)
    band = dict(alpha=0.22, color="#1f4e9c", lw=0)

    a = ax[0, 0]
    a.fill_between(xm, n_lo, n_hi, **band, label="unsteady envelope")
    a.plot(xm, n_last, **kw, label="wpdMC, t=6.0e-5")
    a.plot(xn, nn, "-", color="#c0392b", lw=1.4, label="Bykov 2023 (DSMC)")
    a.plot(seq, n1d, ":", color="0.3", lw=1.3, label="isentropic 1-D")
    a.set_ylabel("n / n$_0$")
    a.set_title("(a) density")

    a = ax[0, 1]
    a.fill_between(xm, ma_lo, ma_hi, **band)
    a.plot(xm, ma_last, **kw)
    a.plot(xm_ref, ma_ref, "-", color="#c0392b", lw=1.4)
    a.plot(seq, m1d, ":", color="0.3", lw=1.3)
    a.set_ylabel("Ma")
    a.set_title("(b) Mach number")

    a = ax[1, 0]
    a.fill_between(xm, tt_lo, tt_hi, **band)
    a.plot(xm, tt_last, **kw)
    a.plot(xt, tt_ref, "-", color="#c0392b", lw=1.4)
    a.plot(seq, t1d, ":", color="0.3", lw=1.3)
    a.set_ylabel("T / T$_0$")
    a.set_title("(c) temperature")

    a = ax[1, 1]
    d_n = (n_last - np.interp(xm, xn, nn)) / np.interp(xm, xn, nn)
    d_ma = ma_last - np.interp(xm, xm_ref, ma_ref)
    d_t = (tt_last - np.interp(xm, xt, tt_ref)) / np.interp(xm, xt, tt_ref)
    a.axhline(0.0, color="0.4", lw=0.8)
    a.plot(xm, 100 * d_n, "-o", ms=3, color="#1f4e9c", label="n/n$_0$ [%]")
    a.plot(xm, 100 * d_t, "-s", ms=3, color="#16a085", label="T/T$_0$ [%]")
    a.plot(xm, 10 * d_ma, "-^", ms=3, color="#c0392b",
           label="Ma [0.1 unit]")
    a.set_ylabel("sim - REF")
    a.set_title("(d) signed deviation (last snapshot)")

    for a in ax.flat:
        a.set_xlim(TAIL_START, 6.85)
        a.set_xlabel("x / d$_p$")
        a.grid(alpha=0.3, ls=":")
    ax[0, 0].legend(frameon=False, fontsize=7.5)
    ax[1, 1].legend(frameon=False, fontsize=7.5)

    fig.suptitle("Bykov 2023 case 2, tail of the divergence section: "
                 "snapshot, unsteady envelope and 1-D isentropic limit",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(OUT, PREFIX + "_tail_zoom.png")
    fig.savefig(out, dpi=180)
    print("wrote", out)
    print("\nlast-snapshot deviation at the exit stations:")
    for s in (5.0, 6.0, 6.5):
        i = int(np.argmin(np.abs(xm - s)))
        print("  x=%.1f dp  n %+6.1f%%  T %+6.1f%%  Ma %+6.2f"
              % (xm[i], 100 * d_n[i], 100 * d_t[i], d_ma[i]))


if __name__ == "__main__":
    main()
