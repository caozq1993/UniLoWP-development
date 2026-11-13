#!/usr/bin/env python3
"""Sod shock tube: one figure per quantity, wpdMC vs the shipped REF tables.

Usage:
    python3 postprocessing/plot_sod_ref.py [--csv output/<file>.csv] [--refdir REF]

Figures are written to <case>/figures/ (density.png, velocity.png,
temperature.png, pressure.png).  The REF temperature tables use R_ref = 0.5
(T = 2p/rho); their _R1 siblings are on the solver's R = 1 convention and are
the ones plotted here.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

QUANTITIES = {
    "density": ("rho", "Density"),
    "velocity": ("u", "Velocity"),
    "temperature": ("T", "Temperature"),
    "pressure": ("p", "Pressure"),
}

#- REF suffix to plot first; other suffixes (e.g. ugkwp_10kparticles) are skipped
#- so each panel carries a single reference curve.
PREFERRED = ("ugks", "ugks10k")


def find_ref(refdir, stem):
    """Case-insensitive lookup of the UGKS REF table for one quantity."""
    best = None
    for name in sorted(os.listdir(refdir)):
        low = name.lower()
        if not low.endswith(".txt") or not low.startswith(stem + "_"):
            continue
        suffix = low[len(stem) + 1:-4]
        if "ugkwp" in suffix:
            continue
        if stem == "temperature":
            if not suffix.endswith("_r1"):
                continue
        if best is None or suffix in PREFERRED:
            best = refdir / name
    return best


def main():
    case = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--refdir", default=str(case / "REF"))
    ap.add_argument("--outdir", default=str(case / "figures"))
    args = ap.parse_args()

    if args.csv:
        csv_path = Path(args.csv)
    else:
        found = sorted((case / "output").glob("*.csv"))
        if not found:
            raise SystemExit(f"no CSV under {case / 'output'}")
        csv_path = found[-1]

    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    order = np.argsort(d["x"])
    os.makedirs(args.outdir, exist_ok=True)

    for name, (col, ylabel) in QUANTITIES.items():
        refdir = Path(args.refdir)
        ref = find_ref(refdir, name)
        if ref is None:
            print(f"[plot] {name}: no REF table, skipped")
            continue
        r = np.loadtxt(ref, comments='"', ndmin=2)
        fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=160)
        ax.plot(d["x"][order], d[col][order], "k-", lw=1.6, label="UniLoWP")
        ax.plot(r[:, 0], r[:, 1], "o", ms=3.5, mfc="none", mew=0.9,
                ls="none", label="UGKS")
        ax.set_xlabel(r"$x$", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_xlim(-0.5, 0.5)
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=14)
        fig.tight_layout()
        out = Path(args.outdir) / f"{name}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"[plot] wrote {out}")


if __name__ == "__main__":
    main()
