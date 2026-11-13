#!/usr/bin/env python3
"""Wall quantities of the cylinder vs angle from the front stagnation point.

Reads the last *_wall.csv snapshot written by the solver and plots
  (a) pressure           p_w / (rho_inf C_inf^2)
  (b) shear stress       |tau_w| / (rho_inf C_inf^2)
  (c) heat flux          q_w / (rho_inf C_inf^3)
against the surface angle 0..180 deg measured from the stagnation point
(0 = front, 180 = rear).

The surface is a full circle, so every angle appears twice (upper and lower
half).  The tangential momentum flux tau_t changes sign between the two
halves with the e_theta convention, therefore the unsigned magnitude |tau| is
used -- averaging the signed component would cancel the shear exactly.

The freestream state is parsed from ../input.conf, so the normalisation is
always the one used for the run (Zhu et al. 2019, Figs. 23-24).

The SPARTA DSMC surface solution (sparta/post/wall_refined.txt, 180 segments
of 2 deg, running average of the production stage) is drawn as a green dashed
line unless --dsmc "" is given; the UGKS / UGKWP tables of REF/ are drawn as a
black line and blue squares.

Common plot style: axis titles 16 pt, tick labels 14 pt, no figure title,
square canvas.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)

LABEL_FS = 16
TICK_FS = 14


def parseInput(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            cfg[parts[0]] = parts[1:]
    return cfg


def lastWallCsv(caseDir, outdir="output"):
    files = sorted(glob.glob(os.path.join(caseDir, outdir, "*_wall.csv")))
    if not files:
        sys.exit("no *_wall.csv in %s/%s" % (caseDir, outdir))
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="output",
                    help="output subdirectory holding *_wall.csv")
    ap.add_argument("--figdir", default="figures",
                    help="figure subdirectory (default 'figures')")
    ap.add_argument("--dsmc", default="sparta/post/wall_refined.txt",
                    help="SPARTA surface dump (last running average); pass an "
                         "empty string to omit the DSMC curve")
    args = ap.parse_args()

    figdir = os.path.join(CASE, args.figdir)
    os.makedirs(figdir, exist_ok=True)
    cfg = parseInput(os.path.join(CASE, "input.conf"))
    #- The deck fixes the gas either by R or by the molecule mass.
    if "R" in cfg:
        R = float(cfg["R"][0])
    else:
        R = 1.380649e-23/float(cfg["moleculeMass"][0])
    T = float(cfg["gmsh.inlet.T"][0])
    rho = float(cfg["gmsh.inlet.rho"][0])
    C = math.sqrt(2.0*R*T)
    pScale = rho*C*C
    qScale = rho*C*C*C

    csv = lastWallCsv(CASE, args.outdir)
    data = np.genfromtxt(csv, delimiter=",", names=True)
    if data.ndim == 0:
        data = data.reshape(1)

    x = data["x"]
    y = data["y"]
    theta = np.mod(np.degrees(np.arctan2(y, x)), 360.0)
    # angular distance from the stagnation point (-x, i.e. theta = 180 deg)
    thetaS = np.abs(180.0 - theta)

    p = data["p_w"]/pScale
    tau = data["tau"]/pScale          # |tau_w|, see the module docstring
    q = data["q_w"]/qScale

    # Fold the two halves: faces at the same surface angle are merged with an
    # area weight.  The 0.1 deg key only removes round-off, it is not a bin
    # width (the mesh has 50 azimuthal cells, i.e. 3.6 deg in theta_s).
    key = np.round(thetaS*10.0)/10.0
    ang, vals = [], []
    for k in np.unique(key):
        s = (key == k)
        w = data["area"][s]
        ang.append(k)
        vals.append(np.array([np.sum(v[s]*w)/np.sum(w) for v in (p, tau, q)]))
    ang = np.asarray(ang)
    vals = np.asarray(vals)
    p, tau, q = vals[:, 0], vals[:, 1], vals[:, 2]

    # Reference curves shipped in REF/ (Zhu et al. 2019): two tab separated
    # columns, "angle value", with a header line.  UGKS is drawn as a black
    # line, UGKWP as blue filled squares of size 6; the present result is the
    # red solid line so the data sets stay distinguishable.
    refDir = os.path.join(CASE, "REF")
    refNames = {
        "wall_pressure": ("pressure_ugkwp.txt", "pressure_ugks.txt"),
        "wall_shear": ("shearStress_ugkwp.txt", "shearStress_ugks.txt"),
        "wall_heatflux": ("heatFlux_ugkwp.txt", "heatFlux_ugks.txt"),
    }

    def loadRef(fname):
        path = os.path.join(refDir, fname)
        if not os.path.isfile(path):
            return None
        r = np.loadtxt(path, skiprows=1)
        o = np.argsort(r[:, 0])
        return r[o, 0], r[o, 1]

    #- SPARTA DSMC surface flux, last dump of the file (the running average of
    #- the production stage).  Columns: id v1x v1y v2x v2y area f_wq[1..4],
    #- the first momentum component is the wall normal p_w, the other two the
    #- tangential vector whose norm is |tau_w|, and f_wq[4] the energy flux.
    def loadDsmc(path):
        if not path or not os.path.isfile(path):
            return None
        blocks = open(path).read().split("ITEM: TIMESTEP")
        blk = blocks[-1].splitlines()
        k = [i for i, l in enumerate(blk) if l.startswith("ITEM: SURFS")][0]
        a = np.array([x.split() for x in blk[k + 1:] if x.strip()], float)
        cx = 0.5*(a[:, 1] + a[:, 3])
        cy = 0.5*(a[:, 2] + a[:, 4])
        th = np.abs(180.0 - np.mod(np.degrees(np.arctan2(cy, cx)), 360.0))
        o = np.argsort(th)
        return {"th": th[o],
                "p": a[o, 6]/pScale,
                "tau": np.hypot(a[o, 7], a[o, 8])/pScale,
                "q": a[o, 9]/qScale}

    dsmcPath = (args.dsmc if os.path.isabs(args.dsmc)
                else os.path.join(CASE, args.dsmc)) if args.dsmc else ""
    dsmc = loadDsmc(dsmcPath) if dsmcPath else None
    if dsmc is None:
        print("note: no SPARTA wall dump at '%s', the figures omit DSMC"
              % (dsmcPath or "<disabled>"))

    dsmcKey = {"wall_pressure": "p", "wall_shear": "tau",
               "wall_heatflux": "q"}

    def drawSeries(ax, name, v):
        ax.plot(ang, v, "-", lw=2.0, color="#c00000", zorder=3,
                label="UniLoWP")
        if dsmc is not None:
            ax.plot(dsmc["th"], dsmc[dsmcKey[name]],
                    "--", lw=1.5, color="#2ca02c", zorder=2,
                    label="DSMC (SPARTA)")
        ugks = loadRef(refNames[name][1])
        if ugks is not None:
            #- On top of the squares, otherwise the size-6 markers hide it.
            ax.plot(ugks[0], ugks[1], "-", lw=1.6, color="black", zorder=5,
                    label="UGKS")
        ugkwp = loadRef(refNames[name][0])
        if ugkwp is not None:
            ax.plot(ugkwp[0], ugkwp[1], "s", ms=6, mfc="#1f4e79",
                    mec="#1f4e79", mew=0.8, ls="none", zorder=4,
                    label="UGKWP")

    series = [
        ("wall_pressure", p, r"$p_w/(\rho_\infty C_\infty^2)$"),
        ("wall_shear", tau, r"$|\tau_w|/(\rho_\infty C_\infty^2)$"),
        ("wall_heatflux", q, r"$q_w/(\rho_\infty C_\infty^3)$"),
    ]

    for name, v, ylab in series:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        drawSeries(ax, name, v)
        ax.set_xlabel("angle [deg]", fontsize=LABEL_FS)
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
        ax.set_xlim(0.0, 180.0)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=16, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, name + ".png"), dpi=160)
        plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(6.4, 6.4), sharex=True)
    for ax, (name, v, ylab) in zip(axs, series):
        drawSeries(ax, name, v)
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=16, frameon=False)
    axs[-1].set_xlabel("angle [deg]", fontsize=LABEL_FS)
    axs[-1].set_xlim(0.0, 180.0)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "wall_quantities.png"), dpi=160)
    plt.close(fig)

    print("wall data : %s" % csv)
    print("normalised by rho_inf C_inf^2 = %.6e and rho_inf C_inf^3 = %.6e"
          % (pScale, qScale))
    print("faces     : %d, folded surface angles: %d" % (data.size, ang.size))
    if dsmc is not None:
        #- The DSMC segments sit at 1,3,...,179 deg and the WPD solution is
        #- interpolated onto them, so the statistics use the same angles.
        print("\nWPD vs DSMC (SPARTA), interpolated onto %d wall angles:"
              % dsmc["th"].size)
        print("%-12s %8s %8s %8s" % ("quantity", "rms", "max|d|", "mean d"))
        for name, v, _ in series:
            ref = np.interp(dsmc["th"], ang, v)
            dd = ref - dsmc[dsmcKey[name]]
            print("%-12s %8.3f %8.3f %+8.3f"
                  % (name.replace("wall_", ""), np.sqrt(np.mean(dd*dd)),
                     np.max(np.abs(dd)), np.mean(dd)))
    print("wrote     : %s/{wall_pressure,wall_shear,wall_heatflux,"
          "wall_quantities}.png" % figdir)


if __name__ == "__main__":
    main()
