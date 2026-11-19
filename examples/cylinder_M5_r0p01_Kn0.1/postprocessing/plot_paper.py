#!/usr/bin/env python3
"""Paper-comparison figures in SI units (arXiv:1503.07374, Sec. IV C).

The case solves the same physical problem as the reference: r = 0.01 m,
Ma_inf = 5, T_inf = Tw = 273 K, outer circle Do = 22 r, and Kn = lambda/r.
Both data sets are therefore plotted in dimensional SI units, with no
normalisation and no coordinate rescaling:

  wall      p_w [Pa], |tau_w| [Pa], q_w [W/m^2]  vs angle [deg]
  body line rho [kg/m^3], T [K], u [m/s]         vs x [m]

The wall surface is a full circle, so every angle appears twice; the two
symmetric halves are folded onto 0..180 deg with an area-weighted mean.  The
signed tangential momentum flux changes sign between the halves, so its
magnitude is folded (averaging the signed component would cancel the shear).

REF/ holds the digitised reference curves (clean, continuity-corrected files).
The files without a suffix are the DUGKS data, the *_dsmc.txt files are DSMC:
  density.txt, temperature.txt, velocity.txt  -> stagnation line, two columns
                                                 "x [m]" and the SI value
  pressure.txt, shearstress.txt, heatFlux.txt -> wall, two columns
                                                 "angle [deg]" and SI value
"heatflux.txt" (lower case f) is accepted as well, and every wall family has
a _dsmc counterpart (e.g. pressure_dsmc.txt, heatFlux_dsmc.txt).

The older decks examples/cylinder_M5_Kn0.1 and cylinder_M5_Kn1 hold a second
set of wall references (pressure/shearStress/heatFlux_ugks.txt and _ugkwp.txt).
They are NOT drawn here: those decks used a body radius of 0.5 m with
Kn = lambda/D and D = 1 m, so their Kn = 1 is lambda/r = 2 (twice the Kn of
the present case).  Their UGKS/UGKWP curves agree with their own UniLoWP run
at lambda/r = 2, and they lie 4 % (p), 21 % (tau) and 9 % (q) above the
lambda/r = 1 curves of both this deck and the digitised paper reference, as
expected from the Kn trend.  Overlaying them on this case would mix two
different Knudsen numbers.

The stagnation line is extracted with the body-fitted O-grid ring topology:
the cells are selected in the upstream wedge |y| < 0.06 |x|, x < 0, and
assigned to a radial ring by comparing their centroid radius with the mesh
ring radii.  A triangular mesh has two centroids per ring at r/3 and 2r/3 of
the layer, so pairing by sorted x (valid only for a quad mesh, one centroid
per ring) would mix adjacent rings and turn a one-ring fluctuation into an
apparent temperature spike.  Grouping by ring keeps the profile honest for
both cell types.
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
WPD = "#c00000"     # this solver
REF = "black"       # digitised DUGKS reference
DSMC = "#1f4e79"    # digitised DSMC reference

REF_WALL = {
    "wall_pressure": ("pressure.txt",),
    "wall_shear": ("shearstress.txt", "shearStress.txt"),
    "wall_heatflux": ("heatFlux.txt", "heatflux.txt", "heat_flux.txt"),
}
REF_WALL_DSMC = {
    "wall_pressure": ("pressure_dsmc.txt",),
    "wall_shear": ("shearstress_dsmc.txt", "shearStress_dsmc.txt"),
    "wall_heatflux": ("heatFlux_dsmc.txt", "heatflux_dsmc.txt"),
}
REF_LINE = {
    "stagnation_density": ("density.txt",),
    "stagnation_temperature": ("temperature.txt",),
    "stagnation_velocity": ("velocity.txt",),
}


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


def freestream():
    """rho_inf and C_inf = sqrt(2 R T_inf) of this deck."""
    cfg = parseInput(os.path.join(CASE, "input.conf"))
    if "R" in cfg:
        R = float(cfg["R"][0])
    else:
        R = 1.380649e-23/float(cfg["moleculeMass"][0])
    return (float(cfg["gmsh.inlet.rho"][0]),
            math.sqrt(2.0*R*float(cfg["gmsh.inlet.T"][0])))


def refTable(names, folder="REF"):
    """First existing <folder>/<name> as a sorted (n, 2) array, or None."""
    for name in names:
        path = os.path.join(CASE, folder, name)
        if os.path.isfile(path):
            a = np.loadtxt(path, skiprows=1)
            if a.ndim == 1:
                a = a.reshape(1, -1)
            return a[np.argsort(a[:, 0])]
    return None


def finalCsv():
    """Last cell CSV of this case (the *_wall.csv is excluded)."""
    files = [f for f in sorted(glob.glob(os.path.join(CASE, "output", "*.csv")))
             if not f.endswith("_wall.csv")]
    if not files:
        sys.exit("no cell CSV in %s/output" % CASE)
    return files[-1]


def wallCsv():
    files = sorted(glob.glob(os.path.join(CASE, "output", "*_wall.csv")))
    if not files:
        sys.exit("no *_wall.csv in %s/output" % CASE)
    return files[-1]


def foldWall(csv):
    """Area-weighted fold of the two symmetric halves onto 0..180 deg."""
    d = np.genfromtxt(csv, delimiter=",", names=True)
    if d.ndim == 0:
        d = d.reshape(1)
    theta = np.mod(d["theta_deg"], 360.0)
    ang = np.abs(180.0 - theta)
    p = d["p_w"]
    tau = np.abs(d["tau"])
    q = d["q_w"]
    area = d["area"]

    key = np.round(ang*10.0)/10.0
    a, v = [], []
    for k in np.unique(key):
        s = (key == k)
        w = area[s]
        a.append(k)
        v.append([np.sum(x[s]*w)/np.sum(w) for x in (p, tau, q)])
    return np.asarray(a), np.asarray(v)


def ringRadii():
    """Radii of the O-grid rings, read from the mesh named in input.conf."""
    cfg = parseInput(os.path.join(CASE, "input.conf"))
    mesh = os.path.join(CASE, cfg["mesh.file"][0])
    nodes = []
    with open(mesh) as f:
        lines = f.read().split("\n")
    i = lines.index("$Nodes")
    for line in lines[i+2:i+2+int(lines[i+1])]:
        s = line.split()
        nodes.append((float(s[1]), float(s[2])))
    a = np.asarray(nodes)
    return np.unique(np.round(np.hypot(a[:, 0], a[:, 1]), 9))


def stagnationLine(csv):
    """Ring-averaged profile along y = 0, upstream of the body."""
    d = np.genfromtxt(csv, delimiter=",", names=True)
    if d.ndim == 0:
        d = d.reshape(1)
    x, y = d["x"], d["y"]
    sel = (x < 0.0) & (np.abs(y) < 0.06*np.abs(x))
    if np.count_nonzero(sel) < 4:
        sys.exit("no stagnation-line cells in %s" % csv)
    r = np.hypot(x[sel], y[sel])
    rings = ringRadii()
    layer = np.clip(np.searchsorted(rings, r) - 1, 0, rings.size - 2)
    #- One bin per radial ring: a quad mesh contributes two cells (the two
    #- symmetric halves), a triangular mesh two centroids at r/3 and 2r/3.
    xs, vals = [], []
    for k in np.unique(layer):
        s = (layer == k)
        xs.append(x[sel][s].mean())
        vals.append([d[key][sel][s].mean() for key in ("rho", "T", "u")])
    xs = np.asarray(xs)
    vals = np.asarray(vals)
    order = np.argsort(xs)
    return {"x": xs[order], "rho": vals[order, 0], "T": vals[order, 1],
            "u": vals[order, 2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--csv", default=None,
                    help="cell CSV (default: last non-wall CSV in output/)")
    ap.add_argument("--wall", default=None,
                    help="wall CSV (default: last *_wall.csv in output/)")
    args = ap.parse_args()

    figdir = os.path.join(CASE, args.figdir)
    os.makedirs(figdir, exist_ok=True)

    rho, C = freestream()
    pScale, qScale = rho*C*C, rho*C*C*C

    wcsv = args.wall or wallCsv()
    ang, wall = foldWall(wcsv)
    lcsv = args.csv or finalCsv()
    line = stagnationLine(lcsv)

    wallSeries = [
        ("wall_pressure", wall[:, 0], r"$p_w$ [Pa]", pScale),
        ("wall_shear", wall[:, 1], r"$|\tau_w|$ [Pa]", pScale),
        ("wall_heatflux", wall[:, 2], r"$q_w$ [W/m$^2$]", qScale),
    ]

    def drawWall(ax, i, name, ylab, scale, withLabel=True):
        v = wallSeries[i][1]
        lab = "WPD" if withLabel else None
        ax.plot(ang, v, "-", lw=2.0, color=WPD, zorder=3, label=lab)
        ref = refTable(REF_WALL[name])
        if ref is not None:
            ax.plot(ref[:, 0], ref[:, 1], "o", ms=5, mfc="none", mew=1.2,
                    color=REF, zorder=5,
                    label="REF (DUGKS)" if withLabel else None)
        dsmc = refTable(REF_WALL_DSMC[name])
        if dsmc is not None:
            ax.plot(dsmc[:, 0], np.abs(dsmc[:, 1]), "s", ms=4.5, mfc="none",
                    mew=1.1, color=DSMC, zorder=4,
                    label="REF (DSMC)" if withLabel else None)
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
        ax.set_ylim(bottom=0.0)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3)

    for i, (name, v, ylab, scale) in enumerate(wallSeries):
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        drawWall(ax, i, name, ylab, scale)
        ax.set_xlabel("angle [deg]", fontsize=LABEL_FS)
        ax.set_xlim(0.0, 180.0)
        ax.legend(fontsize=12, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, name + "_si.png"), dpi=160)
        plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(6.4, 9.0), sharex=True)
    for i, (name, v, ylab, scale) in enumerate(wallSeries):
        drawWall(axs[i], i, name, ylab, scale, withLabel=(i == 0))
    axs[0].legend(fontsize=11, frameon=False)
    axs[-1].set_xlabel("angle [deg]", fontsize=LABEL_FS)
    axs[-1].set_xlim(0.0, 180.0)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "wall_quantities_si.png"), dpi=160)
    plt.close(fig)

    lineSeries = [
        ("stagnation_density", line["rho"], r"$\rho$ [kg/m$^3$]"),
        ("stagnation_temperature", line["T"], r"$T$ [K]"),
        ("stagnation_velocity", line["u"], r"$u$ [m/s]"),
    ]
    for name, v, ylab in lineSeries:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        ax.plot(line["x"], v, "-o", ms=3.5, lw=2.0, color=WPD, zorder=3,
                label="WPD")
        ref = refTable(REF_LINE[name])
        if ref is not None:
            ax.plot(ref[:, 0], ref[:, 1], "s", ms=4.5, mfc="none", mew=1.1,
                    color=REF, zorder=5, label="REF (DUGKS)")
        ax.set_xlabel(r"$x$ [m]", fontsize=LABEL_FS)
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=14, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, name + "_si.png"), dpi=160)
        plt.close(fig)

    print("case        : %s" % os.path.basename(CASE))
    print("wall data   : %s (%d angles)" % (wcsv, ang.size))
    print("line data   : %s (%d rings, x in [%.4g, %.4g] m)"
          % (lcsv, line["x"].size, line["x"].min(), line["x"].max()))
    i = np.argmax(line["T"])
    print("T peak      : %.1f K at x = %.5f m" % (line["T"][i], line["x"][i]))
    for name, v, _ in lineSeries:
        ref = refTable(REF_LINE[name])
        if ref is not None:
            print("REF %-10s: %d points, range [%.4g, %.4g]"
                  % (name, ref.shape[0], ref[:, 1].min(), ref[:, 1].max()))
    print("wrote       : %s/*_si.png" % figdir)


if __name__ == "__main__":
    main()
