#!/usr/bin/env python3
"""Contour maps of the final cell field, 16 discrete colour bands.

The cell CSV written by the solver holds centroid data only (x, y, rho, u, v,
T, p).  The triangle connectivity is taken from the Gmsh mesh named in
input.conf and the CSV rows are matched to the mesh elements by centroid, so
the cylinder hole stays empty instead of being bridged by a Delaunay
triangulation of the centroids.

Fields: density, pressure, temperature and speed |u|.  Every panel uses 16
bands between the field minimum and maximum, i.e. 17 contour boundaries.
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
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)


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


def loadMesh(path):
    """Triangles and centroids of a Gmsh 2.2 ASCII mesh."""
    lines = open(path).read().split("\n")

    i = lines.index("$Nodes")
    nNode = int(lines[i+1])
    xy = np.empty((nNode, 2))
    ids = np.empty(nNode, dtype=int)
    for k, line in enumerate(lines[i+2:i+2+nNode]):
        s = line.split()
        ids[k] = int(s[0])
        xy[k] = (float(s[1]), float(s[2]))
    order = np.argsort(ids)
    ids, xy = ids[order], xy[order]

    j = lines.index("$Elements")
    nElem = int(lines[j+1])
    tri = []
    for line in lines[j+2:j+2+nElem]:
        s = [int(v) for v in line.split()]
        if s[1] != 2:          # 2 = 3-node triangle
            continue
        tri.append(s[-3:])
    tri = np.asarray(tri, dtype=int)

    #- Gmsh node ids are 1-based and dense in this generator; map through a
    #- lookup so the code does not rely on that.
    lookup = np.full(ids.max()+1, -1, dtype=int)
    lookup[ids] = np.arange(ids.size)
    tri = lookup[tri]
    cent = xy[tri].mean(axis=1)
    return xy, tri, cent


def finalCsv():
    files = [f for f in sorted(glob.glob(os.path.join(CASE, "output", "*.csv")))
             if not f.endswith("_wall.csv")]
    if not files:
        sys.exit("no cell CSV in %s/output" % CASE)
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None,
                    help="cell CSV to plot (default: last non-wall CSV "
                         "in output/)")
    args = ap.parse_args()
    cfg = parseInput(os.path.join(CASE, "input.conf"))
    mesh = os.path.join(CASE, cfg["mesh.file"][0])
    xy, tri, cent = loadMesh(mesh)

    csv = args.csv or finalCsv()
    d = np.genfromtxt(csv, delimiter=",", names=True)
    if d.ndim == 0:
        d = d.reshape(1)

    #- Match CSV rows (cell order of the solver) to mesh triangles.
    dist, idx = cKDTree(cent).query(np.column_stack([d["x"], d["y"]]))
    if dist.max() > 1.0e-9:
        sys.exit("cell/mesh centroid mismatch: max distance %.3e m" % dist.max())

    #- Contour lines need nodal values: area-weighted average of the
    #- triangles sharing a node.
    p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    area = 0.5*np.abs((p1[:, 0]-p0[:, 0])*(p2[:, 1]-p0[:, 1])
                      - (p2[:, 0]-p0[:, 0])*(p1[:, 1]-p0[:, 1]))

    #- idx maps CSV row -> mesh triangle; cellRow is its inverse and puts a
    #- CSV field into mesh (triangle) order.  Using idx itself would give each
    #- triangle another cell's value: a permutation that keeps the min/max but
    #- scrambles the field.
    cellRow = np.empty(tri.shape[0], dtype=int)
    cellRow[idx] = np.arange(idx.size)

    def toNodes(cellVal):
        num = np.zeros(xy.shape[0])
        den = np.zeros(xy.shape[0])
        v = cellVal[cellRow]
        for c in range(3):
            np.add.at(num, tri[:, c], area*v)
            np.add.at(den, tri[:, c], area)
        out = np.zeros_like(num)
        ok = den > 0
        out[ok] = num[ok]/den[ok]
        return out

    speed = np.hypot(d["u"], d["v"])
    series = [
        ("density", "density", r"$\rho$ [kg/m$^3$]", d["rho"]),
        ("pressure", "pressure", r"$p$ [Pa]", d["p"]),
        ("temperature", "temperature", r"$T$ [K]", d["T"]),
        ("speed", "speed", r"$|u|$ [m/s]", speed),
    ]

    #- 16 discrete bands, shared by all panels of one field.
    cmap = ListedColormap(plt.get_cmap("jet")(np.linspace(0.0, 1.0, 16)))

    figdir = os.path.join(CASE, "figures")
    os.makedirs(figdir, exist_ok=True)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.0))
    for ax, (fname, title, unit, vals) in zip(axs.ravel(), series):
        node = toNodes(vals)
        #- Levels from the cell range: the nodal average dilutes the thin
        #- shock peak, and using its range would clip the hottest band.
        vmin, vmax = float(vals.min()), float(vals.max())
        levels = np.linspace(vmin, vmax, 17)
        cf = ax.tricontourf(xy[:, 0], xy[:, 1], tri, node,
                            levels=levels, cmap=cmap)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(unit, fontsize=12)
        cb.ax.tick_params(labelsize=9)
        ax.set_title("%s  (%.4g .. %.4g)" % (title, vmin, vmax), fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ [m]")
        ax.set_ylabel(r"$y$ [m]")
        ax.tick_params(labelsize=9)

    fig.suptitle(os.path.basename(CASE) + "  --  16 levels", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "contours_si.png"), dpi=160)
    plt.close(fig)

    #- Near-body zoom, normalised by the freestream and resampled on a fine
    #- polar grid.  The bow shock is a 1-2 mm layer at r ~ 1.8 r_body: in the
    #- 0.22 m full-domain panel that is 2-3 pixels, and the 50x50 mesh
    #- resolves the front with one or two azimuthal cells, so a cell-wise
    #- rendering breaks it into a jagged ring.  Fixed normalised ranges also
    #- stop the 21 rho_inf wall peak from flattening the shock into the
    #- lowest bands; values outside the range are shown by the extend arrows.
    rhoInf = float(cfg["gmsh.inlet.rho"][0])
    TInf = float(cfg["gmsh.inlet.T"][0])
    Rgas = float(cfg["R"][0]) if "R" in cfg \
        else 1.380649e-23/float(cfg["moleculeMass"][0])
    pInf = rhoInf*Rgas*TInf
    aInf = math.sqrt(1.6666666666666667*Rgas*TInf)

    zoomFields = [
        ("density", r"$\rho/\rho_\infty$", d["rho"]/rhoInf,
         np.linspace(0.1, 5.0, 17)),
        ("pressure", r"$p/p_\infty$", d["p"]/pInf,
         np.linspace(0.1, 40.0, 17)),
        ("temperature", r"$T/T_\infty$", d["T"]/TInf,
         np.linspace(0.5, 9.5, 17)),
        ("speed", r"$|u|/a_\infty$", speed/aInf,
         np.linspace(0.0, 5.2, 17)),
    ]

    rGrid = np.linspace(0.0102, 0.035, 420)
    tGrid = np.linspace(-np.pi, np.pi, 721)
    RR, TT = np.meshgrid(rGrid, tGrid)
    XX, YY = RR*np.cos(TT), RR*np.sin(TT)
    triang = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
    th = np.linspace(0.0, 2.0*np.pi, 400)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.0))
    for ax, (fname, lab, vals, levels) in zip(axs.ravel(), zoomFields):
        #- LinearTriInterpolator takes one value per MESH NODE, not per cell.
        interp = mtri.LinearTriInterpolator(triang, toNodes(vals))
        Z = interp(XX, YY)
        cf = ax.contourf(XX, YY, Z, levels=levels, cmap=cmap, extend="both")
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(lab, fontsize=12)
        cb.ax.tick_params(labelsize=9)
        ax.set_title("%s  (%.2f .. %.2f)" % (fname, levels[0], levels[-1]),
                     fontsize=12)
        ax.plot(0.01*np.cos(th), 0.01*np.sin(th), "-", color="white", lw=1.2)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ [m]")
        ax.set_ylabel(r"$y$ [m]")
        ax.tick_params(labelsize=9)

    fig.suptitle(os.path.basename(CASE)
                 + "  --  near-body zoom, normalised, 16 levels", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "contours_zoom.png"), dpi=160)
    plt.close(fig)

    print("case      : %s" % os.path.basename(CASE))
    print("mesh/csv  : %s / %s" % (os.path.basename(mesh), os.path.basename(csv)))
    print("cells     : %d (triangles %d)" % (d.shape[0], tri.shape[0]))
    for fname, title, unit, vals in series:
        print("%-9s : %.6g .. %.6g" % (fname, vals.min(), vals.max()))
    print("wrote     : %s" % os.path.join(figdir, "contours_si.png"))
    print("zoom      : %s" % os.path.join(figdir, "contours_zoom.png"))


if __name__ == "__main__":
    main()
