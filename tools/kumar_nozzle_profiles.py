#!/usr/bin/env python3
"""Post-processing for the Kumar (2024) CD-nozzle UGKWP case.

Reads the solver CSV (x, r, rho, u, v, T, p; one row per cell, planar 2-D)
and writes

  <stem>_centerline.csv   x, r_first, T, Ma, p on the axis (extrapolated)
  <stem>_exit.csv         r, T, Ma, p on the outlet plane
  <stem>_contours.png     mirrored Mach / temperature / pressure fields

Targets in the paper (p_in = 0.1 atm, the rarefied case):
  Fig. 12(b)  centreline temperature
  Fig. 14(c)  Mach number profile at the outlet
  Fig. 10(c)  Mach contours + local Knudsen number

usage: kumar_nozzle_profiles.py <case.csv> [outdir]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

R_GAS = 208.13          # argon
GAMMA = 5.0/3.0         # monatomic, nDOF = 3


def load(csv):
    d = np.loadtxt(csv, delimiter=",", skiprows=1)
    if d.ndim != 2 or d.shape[1] < 6:
        raise SystemExit("%s: expected x,r,rho,u,v,T[,p] columns" % csv)
    x, r, rho, u, v, T = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4], d[:, 5]
    p = d[:, 6] if d.shape[1] > 6 else rho*R_GAS*T
    T = np.maximum(T, 1.0e-12)
    Ma = np.hypot(u, v)/np.sqrt(GAMMA*R_GAS*T)
    return x, r, rho, u, v, T, p, Ma


def centerline(x, r, T, p, Ma):
    """Axis values: extrapolate the two innermost radial rows to r = 0."""
    xs = np.unique(np.round(x, 12))
    out = []
    for xv in xs:
        m = np.where(np.abs(x - xv) < 5e-13)[0]
        if m.size < 2:
            continue
        m = m[np.argsort(r[m])]
        r1, r2 = r[m[0]], r[m[1]]
        if not (r2 > r1):
            continue
        w = (0.0 - r1)/(r2 - r1)
        def ext(c):
            return c[m[0]] + w*(c[m[0]] - c[m[1]])
        out.append((xv, r1, ext(T), ext(Ma), ext(p)))
    return np.array(out)


def exit_profile(x, r, T, p, Ma):
    xmax = np.max(x)
    m = np.where(np.abs(x - xmax) < 5e-13)[0]
    m = m[np.argsort(r[m])]
    return np.column_stack([r[m], T[m], Ma[m], p[m]])


def contours(x, r, T, p, Ma, out):
    xx = np.concatenate([x, x])
    rr = np.concatenate([r, -r])
    tri = mtri.Triangulation(xx, rr)
    fig, ax = plt.subplots(3, 1, figsize=(7.6, 11.0), sharex=True)
    for a, (f, lab, cm) in zip(ax, ((Ma, "Mach number", "viridis"),
                                    (T, "Temperature (K)", "inferno"),
                                    (p, "Pressure (Pa)", "magma"))):
        cf = a.tricontourf(tri, np.concatenate([f, f]), 60, cmap=cm)
        fig.colorbar(cf, ax=a, label=lab)
        a.set_aspect("equal")
        a.set_ylabel("r (um)")
    ax[-1].set_xlabel("x (um)")
    for a in ax:
        a.set_xlim(-55, 165)
        a.set_ylim(-72, 72)
    fig.suptitle("Kumar 2024 CD nozzle, UGKWP, Ar, p_in = 0.1 atm")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("wrote %s" % out)


def main():
    csv = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(csv) or "."
    x, r, rho, u, v, T, p, Ma = load(csv)
    stem = os.path.splitext(os.path.basename(csv))[0]

    cl = centerline(x, r, T, p, Ma)
    np.savetxt(os.path.join(outdir, stem + "_centerline.csv"), cl,
               delimiter=",", header="x,r_first,T,Ma,p", comments="")
    ex = exit_profile(x, r, T, p, Ma)
    np.savetxt(os.path.join(outdir, stem + "_exit.csv"), ex,
               delimiter=",", header="r,T,Ma,p", comments="")

    contours(x, r, T, p, Ma, os.path.join(outdir, stem + "_contours.png"))

    print("cells=%d  x=[%.1f, %.1f] um  r_max=%.1f um"
          % (x.size, 1e6*x.min(), 1e6*x.max(), 1e6*r.max()))
    print("centreline: T=[%.1f, %.1f] K  Ma=[%.3f, %.3f]"
          % (cl[:, 2].min(), cl[:, 2].max(), cl[:, 3].min(), cl[:, 3].max()))
    print("exit plane: Ma centre=%.3f  Ma mean=%.3f  T centre=%.1f K"
          % (ex[0, 2], ex[:, 2].mean(), ex[0, 1]))
    print("min T=%.2f K  max Ma=%.3f" % (T.min(), Ma.max()))


if __name__ == "__main__":
    main()
