#!/usr/bin/env python3
"""Unstructured all-quad paving of the Bykov et al. (2023) case 2 nozzle.

The domain boundary is the same as in make_nozzle_bykov_structured.py, but the
interior is filled by Gmsh's unstructured quad mesher (frontal + blossom
full-quad recombination) at a single target size H_PAVE, so the whole domain is
covered by body-fitted quads of roughly equal size -- no staircase, no
structured block topology, no wall refinement.

domain (mm):  chamber  x [-2, 0]   r [R0, 1.35]
              cone     x [ 0, 6]   r [R0, 0.5 + 1.3 x / 6]
              window   x [ 6, 12]  r [R0, 4]

usage:
  make_nozzle_bykov_paving.py [out.msh] [out.png]
"""
import os
import sys

import gmsh

# ------------------------------------------------------------------ geometry (mm)
X_IN, X_THROAT, X_EXIT, X_OUT = -2.0, 0.0, 6.0, 12.0
R0 = 0.0125
R_CHAMBER = 1.35
R_THROAT = 0.5
R_EXIT = 1.8
R_WINDOW = 4.0

H_PAVE = float(os.environ.get("BY_H_PAVE", "0.0565"))     # target size (mm)
H_WALL = float(os.environ.get("BY_H_WALL", "0.0168"))     # size at walls x in [0,2] (mm)
H_WALL2 = float(os.environ.get("BY_H_WALL2", "0.0336"))   # size at other walls (mm)
H_MAX = float(os.environ.get("BY_H_MAX", "0.200"))        # global maximum size (mm)
BL_THICK = float(os.environ.get("BY_BL_THICK", "1.30"))   # refinement depth (mm)
X_AXIS2 = float(os.environ.get("BY_X_AXIS2", "2.0"))      # axis refinement: x in [0, X_AXIS2] (mm)
H_AXIS = float(os.environ.get("BY_H_AXIS", "0.0"))        # near-axis size there; 0 = off (mm)
AX_HOLD = float(os.environ.get("BY_AX_HOLD", "0.1"))      # hold H_AXIS within this radius (mm)
AX_BAND = float(os.environ.get("BY_AX_BAND", "0.6"))      # axis refinement band width (mm)

out = sys.argv[1] if len(sys.argv) > 1 else "nozzle_paving_quad_2d.msh"
img = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(out)[0] + ".png"

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("nozzle_paving")

S = 1.0e-3                                                # mm -> m


def pt(x, r):
    return gmsh.model.geo.addPoint(x*S, r*S, 0.0, H_PAVE*S)


# Boundary polygon, counter-clockwise; ids follow input.conf.
pA = pt(X_IN, R0)               # chamber inlet / axis corner
pB = pt(X_IN, R_CHAMBER)
pC = pt(X_THROAT, R_CHAMBER)
pD = pt(X_THROAT, R_THROAT)
pK = pt(2.0, R_THROAT + (R_EXIT - R_THROAT) * 2.0 / (X_EXIT - X_THROAT))
pE = pt(X_EXIT, R_EXIT)
pF = pt(X_EXIT, R_WINDOW)
pG = pt(X_OUT, R_WINDOW)
pH = pt(X_OUT, R0)
pI = pt(X_EXIT, R0)
pQ = pt(X_AXIS2, R0)           # axis split point: refinement band ends here
pJ = pt(X_THROAT, R0)

curves = [
    (1, "chamberInlet", pA, pB),
    (2, "chamberTop", pB, pC),
    (3, "chamberEndStep", pC, pD),
    (4, "coneWall", pD, pK),
    (4, "coneWall", pK, pE),
    (5, "exitPlate", pE, pF),
    (6, "ambientOuter", pF, pG),
    (7, "ambientEnd", pG, pH),
    (8, "axis", pH, pI),
    (8, "axis", pI, pQ),
    (8, "axis", pQ, pJ),
    (8, "axis", pJ, pA),
]

lines = []
for pid, name, a, b in curves:
    lines.append(gmsh.model.geo.addLine(a, b))

gmsh.model.geo.addCurveLoop(lines, 1)
gmsh.model.geo.addPlaneSurface([1], 1)
gmsh.model.geo.synchronize()

gmsh.model.addPhysicalGroup(2, [1], 9)
gmsh.model.setPhysicalName(2, 9, "domain")
for pid in sorted({c[0] for c in curves}):
    name = next(c[1] for c in curves if c[0] == pid)
    tags = [lines[k] for k, c in enumerate(curves) if c[0] == pid]
    gmsh.model.addPhysicalGroup(1, tags, pid)
    gmsh.model.setPhysicalName(1, pid, name)

# Wall refinement: only the solid walls (step, cone wall, exit plate) carry
# H_WALL, growing back to H_PAVE over BL_THICK.  chamberTop (x = -2..0 at
# r = 1.35) is a reservoir boundary, not a wall, so it is left at H_PAVE.
# Wall refinement: cone wall x in [0,2] mm carries H_WALL, all other solid
# walls (step, cone wall x in [2,6], exit plate) carry H_WALL2; both grow back
# to H_MAX over BL_THICK.  chamberTop (x = -2..0 at r = 1.35) is a reservoir
# boundary, not a wall, so it is left at H_MAX.
wall8 = [lines[3]]                        # coneWall, x in [0, 2] mm
wall16 = [lines[2], lines[4], lines[5]]   # step, coneWall x in [2,6], exit plate


def wall_threshold(curve_tags, h_min):
    d = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(d, "CurvesList", curve_tags)
    gmsh.model.mesh.field.setNumber(d, "Sampling", 400)
    t = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(t, "InField", d)
    gmsh.model.mesh.field.setNumber(t, "SizeMin", h_min*S)
    gmsh.model.mesh.field.setNumber(t, "SizeMax", H_MAX*S)
    gmsh.model.mesh.field.setNumber(t, "DistMin", h_min*S)
    gmsh.model.mesh.field.setNumber(t, "DistMax", BL_THICK*S)
    gmsh.model.mesh.field.setNumber(t, "Sigmoid", int(os.environ.get("BY_BL_SIGMOID", "0")))
    return t


def wall_threshold(curve_tags, h_min, dist_max=None, dist_min=None):
    d = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(d, "CurvesList", curve_tags)
    gmsh.model.mesh.field.setNumber(d, "Sampling", 400)
    t = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(t, "InField", d)
    gmsh.model.mesh.field.setNumber(t, "SizeMin", h_min*S)
    gmsh.model.mesh.field.setNumber(t, "SizeMax", H_MAX*S)
    gmsh.model.mesh.field.setNumber(t, "DistMin", (dist_min if dist_min is not None else h_min)*S)
    gmsh.model.mesh.field.setNumber(t, "DistMax", (dist_max or BL_THICK)*S)
    gmsh.model.mesh.field.setNumber(t, "Sigmoid", int(os.environ.get("BY_BL_SIGMOID", "0")))
    return t


fields = [wall_threshold(wall8, H_WALL),
          wall_threshold(wall16, H_WALL2)]
#- Near-axis refinement: x in [0, X_AXIS2] on the axis carries H_AXIS
#- (25% below the unrefined local size), held out to AX_HOLD and growing
#- back over AX_BAND.
if H_AXIS > 0:
    axis_seg = [lines[10]]                # pQ -> pJ, i.e. x in [0, X_AXIS2]
    fields.append(wall_threshold(axis_seg, H_AXIS, dist_max=AX_BAND,
                                 dist_min=AX_HOLD))
f_min = gmsh.model.mesh.field.add("Min")
gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", fields)
gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

# --------------------------------------------------------------------- meshing
gmsh.option.setNumber("Mesh.MeshSizeMax", H_MAX*S)
gmsh.option.setNumber("Mesh.MeshSizeMin", H_WALL*S)
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
gmsh.option.setNumber("Mesh.Algorithm", 6)          # frontal
gmsh.option.setNumber("Mesh.RecombineAll", 1)
gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)   # blossom full-quad
gmsh.option.setNumber("Mesh.Optimize", 1)
gmsh.model.mesh.generate(2)

types, tagsByType, _ = gmsh.model.mesh.getElements(2)
nQuad = sum(len(tags) for t, tags in zip(types, tagsByType) if t == 3)
nTri = sum(len(tags) for t, tags in zip(types, tagsByType) if t == 2)

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.option.setNumber("Mesh.SaveAll", 0)
gmsh.model.mesh.removeDuplicateNodes()
gmsh.write(out)
gmsh.finalize()

# ------------------------------------------------------------------ load for plot
nodes = {}
edges = []
quadsL = []
section = None
with open(out) as f:
    for line in f:
        s = line.strip()
        if s.startswith("$Nodes"):
            section = "n"
            n = int(next(f))
            for _ in range(n):
                w = next(f).split()
                nodes[int(w[0])] = (float(w[1]), float(w[2]))
            continue
        if s.startswith("$Elements"):
            section = "e"
            n = int(next(f))
            for _ in range(n):
                w = next(f).split()
                et, ntag = int(w[1]), int(w[2])
                phys = int(w[3])
                nn = w[3 + ntag:]
                if et == 1:
                    edges.append((phys, int(nn[0]), int(nn[1])))
                elif et == 3:
                    quadsL.append([int(k) for k in nn])
            continue

# ---------------------------------------------------------------------- checks
import math

def elen(a, b):
    return math.dist(nodes[a], nodes[b])

elen_all = []
for q in quadsL:
    for k in range(4):
        elen_all.append(elen(q[k], q[(k + 1) % 4]))
areas = []
for q in quadsL:
    p = [nodes[k] for k in q]
    areas.append(abs(sum(p[k][0]*p[(k + 1) % 4][1] - p[(k + 1) % 4][0]*p[k][1]
                         for k in range(4)))*0.5)

print("[bykov-pave] nodes=%d quads=%d triangles=%d boundary edges=%d"
      % (len(nodes), nQuad, nTri, len(edges)))
print("[bykov-pave] wall refinement: h_wall=%.4f mm -> h=%.4f mm over %.3f mm"
      % (H_WALL, H_PAVE, BL_THICK))
print("[bykov-pave] edge length: min=%.4f mm  mean=%.4f mm  max=%.4f mm"
      % (1e3*min(elen_all), 1e3*sum(elen_all)/len(elen_all), 1e3*max(elen_all)))
print("[bykov-pave] cell area:  min=%.4e mm^2  max=%.4e mm^2 (ratio %.2f)"
      % (1e6*min(areas), 1e6*max(areas), max(areas)/min(areas)))
if nTri:
    print("[bykov-pave] WARNING: %d triangles left (not a pure quad mesh)" % nTri)
print("[bykov-pave] wrote %s" % out)

# ----------------------------------------------------------------------- image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

seg = set()
for q in quadsL:
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        seg.add((min(a, b), max(a, b)))
grid = np.array([(nodes[a], nodes[b]) for a, b in seg])*1.0e3
bnd = np.array([(nodes[a], nodes[b]) for _, a, b in edges])*1.0e3

panels = [
    ("full domain", (-2.1, 12.1), (-0.05, 4.05), 0.20),
]
fig, ax = plt.subplots(figsize=(16, 6))
title, xlim, ylim, lw = panels[0]
ax.add_collection(LineCollection(grid, colors="#1f4fd8", linewidths=0.35))
ax.add_collection(LineCollection(bnd, colors="#d62728", linewidths=1.2))
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_aspect("equal")
ax.set_xlabel("x [mm]")
ax.set_ylabel("r [mm]")
ax.set_title("%s -- %d quads" % (title, len(quadsL)), fontsize=10)
fig.tight_layout()
fig.savefig(img, dpi=200)
print("[bykov-pave] wrote %s" % img)
