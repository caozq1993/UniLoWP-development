#!/usr/bin/env python3
"""Compare the SPARTA DSMC wall solution with the unilowp (wpdMC) solution.

Both datasets are folded onto the surface angle
    theta = |180 deg - atan2(y,x)|
(theta = 0 at the upstream stagnation point, 180 at the rear), normalised by
rho_inf C_inf^2 (p, tau) and rho_inf C_inf^3 (q), and binned to a common grid.

The UGKS/UGKWP tables of the reference case are drawn as extra markers.

usage: compare_dsmc_unilowp.py [case_dir]

The DSMC data is post/wall_refined.txt (near-body refined grid). If the coarse
baseline post/wall.txt is present as well, it is drawn dashed and reported as a
grid-sensitivity reference; it is not required.

Writes  <case>/sparta/figures/wall_dsmc_vs_unilowp.png
        <case>/sparta/figures/wall_dsmc_mean.csv
        <case>/sparta/figures/wall_dsmc_coarse_mean.csv   (only with a baseline)
"""
import glob
import math
import os
import sys

import numpy as np

CASE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1
                       else os.path.join(os.path.dirname(__file__), ".."))
SPARTA = os.path.join(CASE, "sparta")
FIGDIR = os.path.join(SPARTA, "figures")
os.makedirs(FIGDIR, exist_ok=True)

#- freestream of the case (input.conf) --------------------------------------
R = 208.132
TINF = 273.0
RHO = 8.5839964e-7
CINF = math.sqrt(2.0 * R * TINF)
PSCALE = RHO * CINF * CINF
QSCALE = RHO * CINF * CINF * CINF


def angle(x, y):
    return np.abs(180.0 - np.degrees(np.arctan2(y, x)) % 360.0)


def read_sparta_wall(path):
    """Last dump snapshot; returns theta, p, tau, q (normalised)."""
    txt = open(path).read().split("ITEM: TIMESTEP")
    blk = txt[-1].splitlines()
    step = int(blk[1].strip())
    i = [k for k, l in enumerate(blk) if l.startswith("ITEM: SURFS")][0]
    A = np.array([x.split() for x in blk[i + 1:] if x.strip()], float)
    cx = 0.5 * (A[:, 1] + A[:, 3])
    cy = 0.5 * (A[:, 2] + A[:, 4])
    th = angle(cx, cy)
    p = A[:, 6] / PSCALE
    tau = np.hypot(A[:, 7], A[:, 8]) / PSCALE
    q = A[:, 9] / QSCALE
    return step, th, p, tau, q


def read_wpd_wall(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    if d.ndim == 0:
        d = d.reshape(1)
    th = angle(d["x"], d["y"])
    return th, d["p_w"] / PSCALE, d["tau"] / PSCALE, d["q_w"] / QSCALE


def binned(th, vals, edges):
    out = np.full(edges.size - 1, np.nan)
    idx = np.clip(np.digitize(th, edges) - 1, 0, edges.size - 2)
    for k in range(edges.size - 1):
        s = idx == k
        if np.any(s):
            out[k] = np.mean(vals[s])
    return out


def main():
    #- the near-body refined run is the reference DSMC solution; the coarser
    #- baseline dump is optional and only used to show the grid sensitivity
    p_base = os.path.join(SPARTA, "post", "wall.txt")
    p_refine = os.path.join(SPARTA, "post", "wall_refined.txt")
    have_base = os.path.isfile(p_base)
    have_refine = os.path.isfile(p_refine)
    if not (have_base or have_refine):
        raise SystemExit("no wall dump in %s/post" % SPARTA)

    step, th, p, tau, q = read_sparta_wall(p_refine if have_refine else p_base)
    print("SPARTA wall (%s): final running average at step %d" %
          ("refined" if have_refine else "base", step))

    #- the surface is discretised into 180 segments of 2 deg, their centres sit
    #- at 1,3,...,179 deg: bin on the matching 2 deg grid so every bin is filled
    edges = np.arange(0.0, 180.0 + 1e-9, 2.0)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    dsmc = {n: binned(th, v, edges) for n, v in
            (("p", p), ("tau", tau), ("q", q))}
    #- coarse-grid baseline, only meaningful when both runs are present
    refined = None
    if have_base and have_refine:
        st_r, th_r, p_r, tau_r, q_r = read_sparta_wall(p_base)
        refined = {n: binned(th_r, v, edges) for n, v in
                   (("p", p_r), ("tau", tau_r), ("q", q_r))}
        print("SPARTA base wall: final running average at step %d" % st_r)

    runs = {}
    for d in ("output_wf_h2_1600", "output_wf_h2_1600_neq"):
        files = sorted(glob.glob(os.path.join(CASE, d, "*_wall.csv")))
        if files:
            wt, wp, wtau, wq = read_wpd_wall(files[-1])
            o = np.argsort(wt)
            #- the unilowp wall mesh is clustered at the front: keep the raw
            #- points for plotting, interpolate them onto the DSMC bins for the
            #- error statistics
            runs[d] = {
                "th": wt[o],
                "p": wp[o], "tau": wtau[o], "q": wq[o],
                "p_i": np.interp(ctr, wt[o], wp[o]),
                "tau_i": np.interp(ctr, wt[o], wtau[o]),
                "q_i": np.interp(ctr, wt[o], wq[o]),
            }

    ref = {}
    for n, f in (("p", "pressure_ugkwp.txt"), ("tau", "shearStress_ugkwp.txt"),
                 ("q", "heatFlux_ugkwp.txt")):
        path = os.path.join(CASE, "REF", f)
        if os.path.isfile(path):
            ref[n] = np.loadtxt(path, skiprows=1)

    #- statistics on the 2 deg bins -----------------------------------------
    print("\n%-14s %-8s %-8s %-8s %-8s" %
          ("run", "quantity", "rms", "max|d|", "mean d"))
    cases = [(n.replace("output_wf_h2_1600", "unilowp"), r) for n, r in runs.items()]
    for n in ("p", "tau", "q"):
        if n in ref:
            r = ref[n][np.argsort(ref[n][:, 0])]
            cases.append(("UGKWP(ref)", {n + "_i": np.interp(ctr, r[:, 0], r[:, 1])}))
    for name, run in cases:
        for n in ("p", "tau", "q"):
            if n + "_i" not in run:
                continue
            d = run[n + "_i"] - dsmc[n]
            ok = ~np.isnan(d)
            print("%-14s %-8s %8.4f %8.4f %+8.4f" %
                  (name, n,
                   np.sqrt(np.mean(d[ok] ** 2)), np.max(np.abs(d[ok])),
                   np.mean(d[ok])))
    print("\n%-14s %-8s %8s %8s %8s" % ("", "mean", "DSMC", "REF", "unilowp"))
    for n in ("p", "tau", "q"):
        r = ref[n][np.argsort(ref[n][:, 0])]
        w = runs.get("output_wf_h2_1600", {}).get(n + "_i", np.full(ctr.size, np.nan))
        print("%-14s %-8s %8.3f %8.3f %8.3f" % ("", n, np.nanmean(dsmc[n]),
                                                r[:, 1].mean(), np.nanmean(w)))

    #- grid sensitivity: coarse baseline against the refined reference -------
    if refined is not None:
        print("\n%-8s %10s %12s %12s %12s" %
              ("quantity", "peak", "coarse-ref", "coarse vs REF", "coarse vs uni"))
        for n in ("p", "tau", "q"):
            r = ref[n][np.argsort(ref[n][:, 0])]
            ri = np.interp(ctr, r[:, 0], r[:, 1])
            w = runs.get("output_wf_h2_1600", {}).get(n + "_i", np.full(ctr.size, np.nan))
            d0 = refined[n] - dsmc[n]
            d1 = refined[n] - ri
            d2 = refined[n] - w
            ok = ~np.isnan(d0)
            print("%-8s %10.3f %+12.3f %+12.3f %+12.3f" %
                  (n, np.nanmax(refined[n]), np.nanmean(d0[ok]), np.nanmean(d1[ok]),
                   np.nanmean(d2[ok])))

    #- write the DSMC mean distribution -------------------------------------
    out = os.path.join(FIGDIR, "wall_dsmc_mean.csv")
    with open(out, "w") as f:
        f.write("theta_deg,p_w,p_tau,q_w\n")
        for i in range(ctr.size):
            f.write("%.1f,%.6e,%.6e,%.6e\n" %
                    (ctr[i], dsmc["p"][i], dsmc["tau"][i], dsmc["q"][i]))
    print("\nwrote %s" % out)

    #- coarse-grid baseline is written only for the grid-sensitivity record
    if refined is not None:
        out_r = os.path.join(FIGDIR, "wall_dsmc_coarse_mean.csv")
        with open(out_r, "w") as f:
            f.write("theta_deg,p_w,p_tau,q_w\n")
            for i in range(ctr.size):
                f.write("%.1f,%.6e,%.6e,%.6e\n" %
                        (ctr[i], refined["p"][i], refined["tau"][i], refined["q"][i]))
        print("wrote %s" % out_r)

    #- figure ---------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ylab = {
        "p": r"$p_w/(\rho_\infty C_\infty^2)$",
        "tau": r"$|\tau_w|/(\rho_\infty C_\infty^2)$",
        "q": r"$q_w/(\rho_\infty C_\infty^3)$",
    }
    fig, axs = plt.subplots(3, 1, figsize=(6.6, 7.6), sharex=True)
    plot_kw = {
        "output_wf_h2_1600": dict(color="#c00000", lw=2.0, ls="-",
                                  label="unilowp (baseline)"),
        "output_wf_h2_1600_neq": dict(color="#2ca02c", lw=1.4, ls="--",
                                      label="unilowp (scheme A)"),
    }
    for ax, n in zip(axs, ("p", "tau", "q")):
        if n in ref:
            r = ref[n]
            r = r[np.argsort(r[:, 0])]
            ax.plot(r[:, 0], r[:, 1], "s", ms=5, mfc="#1f4e79",
                    mec="#1f4e79", ls="none", label="UGKWP (paper)")
        ax.plot(ctr, dsmc[n], "-", color="black", lw=2.2, label="DSMC (SPARTA)")
        if refined is not None:
            ax.plot(ctr, refined[n], "--", color="#e07000", lw=1.8,
                    label="DSMC (coarse grid)")
        for d, run in runs.items():
            kw = dict(plot_kw.get(d, dict(lw=1.0, ls=":")))
            ax.plot(run["th"], run[n], **kw)
        ax.set_ylabel(ylab[n], fontsize=14)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=12)
    axs[0].legend(fontsize=9, ncol=2, frameon=False)
    axs[-1].set_xlabel(r"surface angle $\theta$ [deg]", fontsize=14)
    axs[-1].set_xlim(0.0, 180.0)
    fig.tight_layout()
    png = os.path.join(FIGDIR, "wall_dsmc_vs_unilowp.png")
    fig.savefig(png, dpi=160)
    plt.close(fig)
    print("wrote %s" % png)


if __name__ == "__main__":
    main()
