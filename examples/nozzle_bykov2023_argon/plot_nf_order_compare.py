#!/usr/bin/env python3
"""Order1 vs order2 particle-sampling overlay for the Bykov (2023) nozzle.

    python3 plot_nf_order_compare.py [PREFIX1 PREFIX2 ...]
        default: nf_fp12fan_order1 nf_fp12fan_order2

Each prefix resolves to its latest snapshot `output/<prefix>_<step>.csv`
(the run may still be advancing).  The axial centreline is the band
r = |y| < 0.05 dp, x <= 7 dp, exactly as in plot_nf_profiles.py, and the
normalisation matches the digitised DSMC reference in REF/.

Output: figures/<p1>_vs_<p2>_centerline.png
"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
FIG = os.path.join(HERE, "figures")
R = 208.13
GAMMA = 5.0 / 3.0
RHO0 = 0.104011046284
T0 = 309.5
A0 = np.sqrt(GAMMA * R * T0)
RADIAL_BAND = 5.0e-5      # m, centreline cells (r = |y|)
XMAX_PROFILE = 7.0        # dp


def last_snapshot(prefix):
    files = [f for f in glob.glob(os.path.join(OUT, prefix + "_*.csv"))
             if not f.endswith("_wall.csv")]
    if not files:
        raise SystemExit("no output/%s_*.csv snapshot found" % prefix)
    return max(files, key=lambda f: int(os.path.basename(f).split("_")[-1]
                                        .split(".")[0]))


def read_snapshot(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    keep = np.isfinite(a["rho"]) & (a["rho"] > 0) & (a["T"] > 0)
    return {k: a[k][keep] for k in ("x", "y", "rho", "u", "v", "w", "T")}


def centreline(rows):
    m = (np.abs(rows["y"]) < RADIAL_BAND) & (rows["x"] * 1000.0 <= XMAX_PROFILE)
    x = rows["x"][m] * 1000.0
    order = np.argsort(x)
    u = rows["u"][m][order]
    T = rows["T"][m][order]
    return {
        "x": x[order],
        "Ma": np.abs(u) / np.sqrt(GAMMA * R * np.maximum(T, 1.0)),
        "n": rows["rho"][m][order] / RHO0,
        "T": T / T0,
        "ua": np.abs(u) / A0,
    }


def read_ref(name):
    xs, ys = [], []
    with open(os.path.join(HERE, "REF", name)) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith('"'):
                continue
            a, b = s.split()
            xs.append(float(a))
            ys.append(float(b))
    return np.asarray(xs), np.asarray(ys)


def main():
    prefixes = sys.argv[1:] or ["nf_fp12fan_order1", "nf_fp12fan_order2"]
    os.makedirs(FIG, exist_ok=True)

    runs = []
    for p in prefixes:
        snap = last_snapshot(p)
        step = os.path.basename(snap).rsplit("_", 1)[-1].split(".")[0]
        runs.append((p, step, centreline(read_snapshot(snap)))
        print("[data] %-20s step %-6s %d centreline cells"
              % (p, step, runs[-1][2]["x"].size))

    panels = (("Ma", "Ma", "Ma.txt", (0.0, 4.6), False),
              ("n", r"$n/n_0$", "n-n0.txt", (0.03, 1.3), True),
              ("T", r"$T/T_0$", "T-T0.txt", (0.0, 1.05), False),
              ("ua", r"$u/a_0$", "v-a.txt", (0.0, 1.8), False))

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for a, (key, lab, refname, ylim, logy) in zip(ax.ravel(), panels):
        for i, (p, step, d) in enumerate(runs):
            a.plot(d["x"], d[key], "-", color=f"C{i}", lw=1.4,
                   label="%s (step %s)" % (p, step))
        rx, ry = read_ref(refname)
        a.plot(rx, ry, "o", ms=3.3, mfc="none", mec="0.3",
               label="Bykov 2023 (DSMC)")
        a.set_ylabel(lab)
        a.set_xlim(-2.0, XMAX_PROFILE + 0.05)
        a.set_ylim(*ylim)
        if logy:
            a.set_yscale("log")
        a.grid(alpha=0.3, ls=":")
        a.set_xlabel("x / $d_p$")
        a.legend(frameon=False, fontsize=8)

    a1, a2 = runs[0][2], runs[1][2]
    for key in ("Ma", "n", "T", "ua"):
        if a1["x"].size and a2["x"].size:
            y1 = np.interp(a2["x"], a1["x"], a1[key])
            rel = np.abs(y1 - a2[key]) / np.maximum(np.abs(a2[key]), 1e-30)
            print("[diff] %-3s order1 vs order2: mean rel=%.3e  max rel=%.3e"
                  % (key, rel.mean(), rel.max()))

    fig.suptitle("Bykov 2023 case 2: centreline, sampling order 1 vs 2",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FIG, "%s_vs_%s_centerline.png"
                       % (runs[0][0], runs[1][0]))
    fig.savefig(out, dpi=180)
    print("wrote", out)


if __name__ == "__main__":
    main()
