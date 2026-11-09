#!/usr/bin/env python3
"""
Compare the UGKWP solution of the Kumar et al. (2024) micro-nozzle with the
digitised reference curves in REF/.

Two reference files are used, both digitised from the paper with a 0-1
normalised abscissa:

  REF/pin0_1_T.txt   Fig. 12(b), centreline temperature at p_in = 0.1 atm
                     x_phys = xn * 205 um - 48 um   (inlet face at -48 um,
                     exit at +157 um; the digitised curve then runs from
                     -42.4 um to +143.7 um, i.e. inside the nozzle)

  REF/pin0_1_Ma.txt  Fig. 14(c), outlet Mach profile at p_in = 0.1 atm
                     r_phys = xn * 137.87 um        (full width 2*r_e; the last
                     sample then lands exactly on the wall at r = 68.9 um and
                     Ma falls monotonically from the axis to the wall)

Usage
  python3 tools/plot_kumar2024_vs_ref.py examples/kumar2024_nozzle_ar_2d \
          [--gamma 1.6666667] [--R 208.13]
"""

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Geometry of the Kumar et al. nozzle (um).
L_NOZZLE = 205.0     # inlet face (-48) .. exit (+157)
X_INLET = -48.0
R_EXIT = 68.934      # half width at the exit


def load_curve(path):
    """Read a two-column, tab separated, quoted-header reference file."""
    if not os.path.isfile(path):
        sys.exit("[ref] missing file: %s" % path)
    d = np.loadtxt(path, skiprows=1)
    d = d[np.argsort(d[:, 0])]
    return d


def load_field(path):
    if not os.path.isfile(path):
        sys.exit("[field] missing file: %s" % path)
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    # columns: x, y(=r), rho, u, v, T, p
    return dict(x=d[:, 0], r=d[:, 1], rho=d[:, 2], u=d[:, 3], v=d[:, 4],
                T=d[:, 5], p=d[:, 6])


def mach(f, gamma, Rgas):
    a = np.sqrt(gamma * Rgas * np.maximum(f["T"], 1.0e-12))
    return np.hypot(f["u"], f["v"]) / a


def centreline(f, vals):
    """Extrapolate the field to r = 0 from the two innermost cells."""
    xs = np.unique(np.round(f["x"], 12))
    out = np.empty(xs.size)
    for i, xv in enumerate(xs):
        m = np.where(np.abs(f["x"] - xv) < 5.0e-13)[0]
        m = m[np.argsort(f["r"][m])]
        r0, r1 = f["r"][m[0]], f["r"][m[1]]
        w = (0.0 - r0) / (r1 - r0)
        out[i] = vals[m[0]] + w * (vals[m[0]] - vals[m[1]])
    return xs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case directory")
    ap.add_argument("--tavg", default="output/kumar2024_ar_p01atm_tavg.csv")
    ap.add_argument("--inst", default="output/kumar2024_ar_p01atm_166824.csv")
    ap.add_argument("--refT", default="REF/pin0_1_T.txt")
    ap.add_argument("--refMa", default="REF/pin0_1_Ma.txt")
    ap.add_argument("--gamma", type=float, default=5.0 / 3.0)
    ap.add_argument("--R", type=float, default=208.13)
    ap.add_argument("--out", default="fig_vs_ref.png")
    a = ap.parse_args()

    avg = load_field(os.path.join(a.case, a.tavg))
    print("[io] averaged field : %d samples" % avg["x"].size)

    inst = None
    ipath = os.path.join(a.case, a.inst)
    if os.path.isfile(ipath):
        inst = load_field(ipath)
        print("[io] instantaneous   : %d samples" % inst["x"].size)

    Ma_avg = mach(avg, a.gamma, a.R)
    xc, T_avg = centreline(avg, avg["T"])
    _, Ma_c_avg = centreline(avg, Ma_avg)
    xc_um = xc * 1.0e6

    if inst is not None:
        _, T_inst = centreline(inst, inst["T"])
        T_band = np.abs(T_inst - T_avg)
    else:
        T_band = None

    # ---- exit plane radial profile -------------------------------------
    xe = xc[-1]
    q = np.where(np.abs(avg["x"] - xe) < 5.0e-13)[0]
    q = q[np.argsort(avg["r"][q])]
    r_um = avg["r"][q] * 1.0e6
    Ma_e = Ma_avg[q]
    Ma_e_band = None
    if inst is not None:
        Ma_i = mach(inst, a.gamma, a.R)
        Ma_e_band = np.abs(Ma_i[q] - Ma_e)
    print("[exit] plane at x = %.3f um, %d cells, r = %.2f .. %.2f um"
          % (xe * 1.0e6, q.size, r_um[0], r_um[-1]))

    # ---- reference ------------------------------------------------------
    refT = load_curve(os.path.join(a.case, a.refT))
    refM = load_curve(os.path.join(a.case, a.refMa))
    refT_x = refT[:, 0] * L_NOZZLE + X_INLET
    refT_y = refT[:, 1]
    refM_r = refM[:, 0] * 2.0 * R_EXIT
    refM_y = refM[:, 1]
    print("[ref] T  : %d pts, x = %.1f .. %.1f um, T = %.1f .. %.1f K"
          % (refT_x.size, refT_x[0], refT_x[-1], refT_y[0], refT_y[-1]))
    print("[ref] Ma : %d pts, r = %.1f .. %.1f um, Ma = %.3f .. %.3f"
          % (refM_r.size, refM_r[0], refM_r[-1], refM_y[0], refM_y[-1]))

    # ---- metrics --------------------------------------------------------
    Tc = np.interp(refT_x, xc_um, T_avg)
    dT = (Tc - refT_y) / refT_y
    Mc = np.interp(refM_r, r_um, Ma_e)
    dM = (Mc - refM_y) / refM_y
    print("[cmp] T  : rms %.2f %%, max |dev| %.2f %% at x = %.1f um"
          % (100.0 * np.sqrt(np.mean(dT ** 2)), 100.0 * np.max(np.abs(dT)),
             refT_x[np.argmax(np.abs(dT))]))
    print("[cmp] Ma : rms %.2f %%, max |dev| %.2f %% at r = %.1f um"
          % (100.0 * np.sqrt(np.mean(dM ** 2)), 100.0 * np.max(np.abs(dM)),
             refM_r[np.argmax(np.abs(dM))]))

    # ---- figure ---------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax[0].plot(refT_x, refT_y, "o-", ms=3.5, lw=0.9, color="k", mfc="none",
               label=r"Kumar 2024, Fig.12(b)  (N$_2$)")
    ax[0].plot(xc_um, T_avg, "-", lw=1.8, color="tab:red",
               label=r"UGKWP, Ar, $\gamma$=5/3")
    if T_band is not None:
        ax[0].fill_between(xc_um, T_avg - T_band, T_avg + T_band,
                           color="tab:red", alpha=0.22, lw=0,
                           label="instantaneous scatter")
    ax[0].axvline(0.0, color="0.75", ls=":", lw=1.0)
    ax[0].axvline(xe * 1.0e6, color="0.75", ls=":", lw=1.0)
    ax[0].text(0.02, 0.94, "throat", transform=ax[0].get_xaxis_transform(),
               fontsize=7, color="0.4", rotation=90, va="top")
    ax[0].set_xlabel(r"$x$ ($\mu$m)")
    ax[0].set_ylabel(r"$T$ (K)")
    ax[0].set_title(r"centreline temperature, $p_{in}$ = 0.1 atm")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].grid(alpha=0.25)

    ax[1].plot(refM_r, refM_y, "o-", ms=3.5, lw=0.9, color="k", mfc="none",
               label=r"Kumar 2024, Fig.14(c)  (N$_2$)")
    ax[1].plot(r_um, Ma_e, "-", lw=1.8, color="tab:blue",
               label=r"UGKWP, Ar, $\gamma$=5/3")
    if Ma_e_band is not None:
        ax[1].fill_between(r_um, Ma_e - Ma_e_band, Ma_e + Ma_e_band,
                           color="tab:blue", alpha=0.22, lw=0,
                           label="instantaneous scatter")
    ax[1].axvline(r_um[-1], color="0.75", ls=":", lw=1.0)
    ax[1].text(r_um[-1], 0.05, " wall", transform=ax[1].get_xaxis_transform(),
               fontsize=7, color="0.4", rotation=90, va="bottom")
    ax[1].set_xlabel(r"$r$ ($\mu$m)")
    ax[1].set_ylabel(r"$Ma$")
    ax[1].set_title(r"outlet Mach profile, $p_{in}$ = 0.1 atm")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)

    txt = "rms: T %.2f %%, Ma %.2f %%" % (
        100.0 * np.sqrt(np.mean(dT ** 2)), 100.0 * np.sqrt(np.mean(dM ** 2)))
    fig.suptitle(txt, fontsize=9, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(a.case, a.out)
    fig.savefig(out, dpi=170)
    print("[out] wrote %s" % out)


if __name__ == "__main__":
    main()
