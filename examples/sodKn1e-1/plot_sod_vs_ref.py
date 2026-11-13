#!/usr/bin/env python3
"""Plot the Sod Kn=1e-1 runs against the UGKS reference tables.

Default (no options) plots the current production run:

  python3 examples/sodKn1e-1/plot_sod_vs_ref.py
      -> figures/sod_Kn1e-1_vs_REF.png

Extra runs are added with --series LABEL:STEM, where STEM is the output
file stem; the final snapshot (largest step number) is picked automatically:

  python3 examples/sodKn1e-1/plot_sod_vs_ref.py \
      --series nx=200:sod_nx200 --series ppc=160000:sod_ppc160k \
      --out sod_Kn1e-1_convergence.png
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "output")
REF = os.path.join(HERE, "REF")
os.makedirs(FIG, exist_ok=True)


def final_csv(stem):
    """Latest written snapshot of a run stem (output/<stem>_<step>.csv)."""
    hits = glob.glob(os.path.join(OUT, stem + "_*.csv"))
    if not hits:
        raise SystemExit(f"no snapshot for '{stem}' in {OUT}")
    hits.sort(key=lambda p: int(os.path.basename(p).rsplit("_", 1)[1]
                                .split(".")[0]))
    return hits[-1]


def read_case(path):
    """x,y,rho,u,v,T,p -- one 1-D strip cell per row, ordered by x."""
    rows = []
    with open(path, newline="") as f:
        for line in f:
            s = line.strip()
            if not s or s[0].isalpha() or s[0] == "#":
                continue
            parts = s.split(",")
            rows.append([float(parts[0]), float(parts[2]), float(parts[3]),
                         float(parts[5]), float(parts[6])])
    a = np.asarray(rows)
    return {"x": a[:, 0], "rho": a[:, 1], "u": a[:, 2],
            "T": a[:, 3], "p": a[:, 4]}


def read_ref(path):
    """UGKS tables: a quoted 'x<TAB>y' header followed by two numeric columns."""
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or not (s[0].isdigit() or s[0] in "+-."):
                continue
            parts = s.split()
            rows.append([float(parts[0]), float(parts[1])])
    a = np.asarray(rows)
    return a[:, 0], a[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", action="append", default=[],
                    metavar="LABEL:STEM",
                    help="extra run to overlay (repeatable)")
    ap.add_argument("--out", default="sod_Kn1e-1_vs_REF.png")
    args = ap.parse_args()

    #- With explicit --series the production run is not added, so a
    #- sampling-order A/B figure contains exactly the requested runs.
    series = [] if args.series else [("ppc=80000, nx=100", "sod_reg_homog")]
    for spec in args.series:
        label, stem = spec.split(":", 1)
        series.append((label, stem))
    data = [(lbl, read_case(final_csv(stem))) for lbl, stem in series]

    quant = [
        ("rho", "density_ugks.txt", "Density"),
        ("u", "velocity_ugks.txt", "Velocity"),
        ("T", "temperature_ugks_R1.txt", "Temperature"),
        ("p", "pressure_ugks.txt", "Pressure"),
    ]

    colors = ["C0", "C1", "C2", "C3"]
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.4))
    for k, (key, refname, label) in enumerate(quant):
        xr, yr = read_ref(os.path.join(REF, refname))
        #- Reference first, so the runs draw on top of it.
        ax[k].plot(xr, yr, "k--", lw=1.2, label="UGKS REF", zorder=1)
        for j, (lbl, d) in enumerate(data):
            yref = np.interp(d["x"], xr, yr)
            sel = (d["x"] > xr.min()) & (d["x"] < xr.max())
            err = d[key][sel] - yref[sel]
            #- Scale-relative, not pointwise: u crosses zero, so dividing by
            #- the local value would blow up where there is no signal.
            scale = np.abs(yref[sel]).max()
            print(f"{lbl:>18} {key:>3}: RMS/scale={np.sqrt(np.mean(err**2))/scale:.3e}"
                  f"  max|d|={np.abs(err).max():.3e}")
            ax[k].plot(d["x"], d[key], "-", lw=1.0, color=colors[j % 4],
                       label=lbl, zorder=2 + j)
        ax[k].set_xlabel("x")
        ax[k].set_ylabel(label)
        ax[k].set_title(f"{label}  (t = 0.15, Kn = 0.1)")
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="best")

    fig.tight_layout()
    out = os.path.join(FIG, args.out)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
