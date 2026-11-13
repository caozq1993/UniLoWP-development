#!/usr/bin/env python3
"""Nozzle: zoom on the throat / start of the diverging section (x = -1 .. 2.5 dp).

    python3 plot_nf_throat_zoom.py [--tag nf_wt10]

Panels (a)-(c): axial centreline n/n0, Ma, T/T0 -- last snapshot, envelope of
all snapshots (min/max band), and Bykov 2023 DSMC.
Panel (d): displacement thickness delta*(x) of the last snapshot, i.e.
    delta*(x) = int_0^{r_w} (1 - rho u/(rho u)_axis) dr,
plus the axial mass flux int rho u r dr, which must be constant along a choked
nozzle and is used to prove the run is stationary in the integral sense.

REF is read raw (n/n0 is already linear in REF/n-n0.txt; see ../../docs/BYKOV2023_DEBUG_ANALYSIS.md
section 25 -- the "log(y)" header of that file is an extractor default).

Output: figures/<tag>_throat_zoom.png
"""
import argparse
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO0 = 0.104011046284
T0 = 309.5
GAMMA = 5.0 / 3.0
RGAS = 208.13

XLO, XHI = -1.0, 2.5
BIN = 0.05              # dp; >= axial cell size, so no empty bins
RBAND = 0.05            # dp, centreline sampling band
SKIP = 2                # startup frames (t = 5e-6, 1e-5 s): the axial mass
                        # flux still decays downstream, so they are not a
                        # valid steady state (see ../../docs/BYKOV2023_DEBUG_ANALYSIS.md section 27)


def load_csv(f):
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    x = d[:, 0] * 1e3
    r = np.hypot(d[:, 1], d[:, 2]) * 1e3
    return x, r, d


def centreline(f, edges):
    x, r, d = load_csv(f)
    m = (r <= RBAND) & (x >= edges[0]) & (x <= edges[-1])
    x, d = x[m], d[m]
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.maximum(np.bincount(idx, minlength=nb), 1)
    n = np.bincount(idx, weights=d[:, 3], minlength=nb) / cnt / RHO0
    tt = np.bincount(idx, weights=d[:, 7], minlength=nb) / cnt / T0
    sp = np.bincount(idx, weights=np.hypot(d[:, 4], d[:, 5]),
                     minlength=nb) / cnt
    tmean = np.bincount(idx, weights=d[:, 7], minlength=nb) / cnt
    ma = sp / np.sqrt(GAMMA * RGAS * tmean)
    return 0.5 * (edges[:-1] + edges[1:]), n, ma, tt


def rband(f, xt, hw=0.05):
    x, r, d = load_csv(f)
    m = (np.abs(x - xt) <= hw) & (r > 1e-4)
    o = np.argsort(r[m])
    return r[m][o], d[m, 3][o], d[m, 4][o], d[m, 7][o]


def wall_r(xt):
    return 0.5 + 1.3 * xt / 6.0


def blockage(f, xt):
    """delta* and axial mass flux at station xt (cell-resolved, no binning)."""
    rr, rho, u, T = rband(f, xt)
    eff = rho[0] * u[0]
    dst = np.trapezoid(np.clip(1.0 - rho * u / eff, 0.0, 1.0), rr)
    flux = np.trapezoid(rho * u * rr, rr)
    return dst, flux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="nf_wt10")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(f"output/{a.tag}_0*.csv")
                   if "_wall" not in f)
    if not files:
        raise SystemExit(f"no snapshots output/{a.tag}_0*.csv")
    edges = np.arange(XLO, XHI + 1e-9, BIN)

    prof = {"n": [], "ma": [], "tt": []}
    xc = None
    for f in files:
        xc, n, ma, tt = centreline(f, edges)
        prof["n"].append(n)
        prof["ma"].append(ma)
        prof["tt"].append(tt)
    for k in prof:
        prof[k] = np.array(prof[k])

    ref_n = np.loadtxt("REF/n-n0.txt", comments='"')
    ref_t = np.loadtxt("REF/T-T0.txt", comments='"')
    ref_m = np.loadtxt("REF/Ma.txt", comments='"')
    for r in (ref_n, ref_t, ref_m):
        o = np.argsort(r[:, 0])
        r[:, :] = r[o]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.6))
    panels = (("n", r"$n/n_0$", (0.05, 0.75), ref_n),
              ("ma", "local Ma", (0.9, 3.1), ref_m),
              ("tt", r"$T/T_0$", (0.15, 1.05), ref_t))
    for ax, (key, lab, ylim, ref) in zip(axs.ravel()[:3], panels):
        v = prof[key][SKIP:]          # drop the startup frames
        ax.fill_between(xc, np.nanmin(v, axis=0), np.nanmax(v, axis=0),
                        color="tab:blue", alpha=0.18,
                        label=f"envelope of {len(v)} developed snapshots")
        ax.plot(xc, np.nanmean(v, axis=0), ":", color="k", lw=1.0,
                label="mean of developed snapshots")
        ax.plot(xc, prof[key][-1], "-", color="tab:blue", lw=1.5,
                label="last snapshot")
        ax.plot(ref[:, 0], ref[:, -1], "o", ms=3.6, mfc="none", mec="tab:red",
                label="Bykov 2023 DSMC")
        ax.axvspan(0.9, 1.6, color="0.85", alpha=0.35, zorder=0)
        ax.set_xlim(XLO, XHI)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$x/d_p$", fontsize=9)
        ax.set_ylabel(lab, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.5, loc="lower left" if key != "ma"
                  else "lower right")

    ax = axs[1, 1]
    st = np.arange(0.30, 2.51, 0.10)
    dst, flux = zip(*[blockage(files[-1], xt) for xt in st])
    ax.plot(st, dst, "-o", ms=3, color="tab:green", lw=1.2,
            label=r"$\delta^*/d_p$ (last snapshot)")
    ax.set_xlabel(r"$x/d_p$", fontsize=9)
    ax.set_ylabel(r"$\delta^*/d_p$", fontsize=9, color="tab:green")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(st, np.array(flux) / flux[0], "-s", ms=3, color="0.45", lw=1.0,
             label=r"$\int\rho u\,r\,dr$ / value at 0.3\,$d_p$")
    ax2.set_ylabel("axial mass flux (normalised)", fontsize=8, color="0.35")
    ax2.tick_params(labelsize=7)
    ax2.set_ylim(0.5, 1.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper left")
    ax.set_title("blockage and mass-flux conservation", fontsize=9)
    for i, letter in enumerate(("(a)", "(b)", "(c)", "(d)")):
        axs.ravel()[i].text(0.02, 0.96, letter, transform=axs.ravel()[i].transAxes,
                            fontsize=9, va="top")

    fig.suptitle(f"Bykov 2023 case 2: throat / start of the diverging section "
                 f"({len(files)} snapshots, {files[-1].split('/')[-1]})",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = f"figures/{a.tag}_throat_zoom.png"
    fig.savefig(out, dpi=170)
    print("wrote", out)

    print(f"\n{'x/dp':>6s}{'REF n':>8s}{'REF Ma':>8s}{'REF T':>7s}"
          f"{'sim n':>8s}{'sim Ma':>8s}{'sim T':>7s}{'d*':>7s}")
    for xt in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
        k = np.argmin(np.abs(xc - xt))
        d, _ = blockage(files[-1], xt)
        f = lambda r: np.interp(xt, r[:, 0], r[:, -1])
        print(f"{xt:6.2f}{f(ref_n):8.3f}{f(ref_m):8.3f}{f(ref_t):7.3f}"
              f"{prof['n'][-1][k]:8.3f}{prof['ma'][-1][k]:8.3f}"
              f"{prof['tt'][-1][k]:7.3f}{d:7.3f}")


if __name__ == "__main__":
    main()
