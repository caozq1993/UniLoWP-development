#!/usr/bin/env python3
"""Internal-flow-only axisymmetric quad mesh for the Li et al. (2024)
nozzle, Acta Aerodynamica Sinica 42(2):47-55, Section 2.3 / Fig. 5.

The paper gives the complete nozzle contour in SI units:

  throat section        x = 0            R_t = 0.00255 m  (Phi 5.1 mm)
  throat fillet         R_f = 0.0013 m   tangent to both walls
  inlet section         x = -0.030 m     wall angle 30 deg to the axis
  outlet section        x = +0.0507 m    wall angle 20 deg to the axis

The inlet and outlet radii are not printed in the paper.  They follow from
the tangent construction: the R_f circle is centred at (0, R_t + R_f), the
upstream line is tangent at x = -R_f sin30 and the downstream line at
x = +R_f sin20.  This gives R_in = 0.019669 m and R_out = 0.020920 m
(area ratio A_e/A_t = 67.30).  The sharp-corner extrapolation would give
19.87 mm and 21.00 mm, i.e. the same contour within 0.2 mm.

Only the flow channel is meshed: inlet plane, wall, outlet plane and axis.
There is no outer plume or back-flow block.  The wall is a zero-thickness
isothermal boundary; the paper's hatched thickness is hardware, not fluid.

Mesh: one structured block, wall-clustered radial rows and axial clustering
at the throat, written directly as Gmsh 2.2 ASCII so it matches the PETSc
DMPlex loader used by wpdSolver.

usage: make_nozzle_li2024.py [out.msh] [out.png]
"""
import math
import os
import sys

# ---------------------------------------------------------------- geometry
R_T = 0.00255                 # m, throat radius (Phi 5.1 mm)
R_F = 0.0013                  # m, throat fillet radius
ANG_UP = math.radians(30.0)   # rad, converging wall angle to the axis
ANG_DN = math.radians(20.0)   # rad, diverging wall angle to the axis
X_IN = -0.030                 # m, inlet section relative to the throat
X_OUT = 0.0507                # m, outlet section relative to the throat

R_C = R_T + R_F               # fillet centre radius
X_T1 = -R_F*math.sin(ANG_UP)  # upstream tangent point
R_T1 = R_C - R_F*math.cos(ANG_UP)
X_T2 = R_F*math.sin(ANG_DN)   # downstream tangent point
R_T2 = R_C - R_F*math.cos(ANG_DN)
R_IN = R_T1 + (X_T1 - X_IN)*math.tan(ANG_UP)
R_OUT = R_T2 + (X_OUT - X_T2)*math.tan(ANG_DN)

# ------------------------------------------------------------ mesh control
# Defaults match the delivered fine mesh.  For a cheaper explicit steady run
# the same script can be called with LI_NR=30 LI_QR=1.0 LI_DX_T=1.0e-4.
NR = int(os.environ.get("LI_NR", "60"))          # radial rows core -> wall
QR = float(os.environ.get("LI_QR", "1.02"))      # radial size ratio
DX_T = float(os.environ.get("LI_DX_T", "5.0e-5"))# axial spacing at throat
DX_NEAR = float(os.environ.get("LI_DX_NEAR", "2.0e-4"))
DX_MAX = float(os.environ.get("LI_DX_MAX", "5.0e-4"))
X_MID = float(os.environ.get("LI_X_MID", "0.010"))
R_CORE = float(os.environ.get("LI_RCORE", "1.0e-5"))
QMAX = 1.20                   # max adjacent axial size ratio


def wall_radius(x):
    """Nozzle wall radius R_w(x) for the whole internal contour."""
    if x <= X_T1:
        return R_T1 + (X_T1 - x)*math.tan(ANG_UP)
    if x < X_T2:
        return R_C - math.sqrt(max(R_F*R_F - x*x, 0.0))
    return R_T2 + (x - X_T2)*math.tan(ANG_DN)


def stretch(x0, x1, d0, q, dmax, first_fixed):
    """Monotone node list x0 -> x1 with first spacing d0 (or last, when the
    first spacing is fixed), ratio q, capped at dmax.  The final interval
    absorbs the remainder so both endpoints are hit exactly."""
    L = x1 - x0
    if not (L > 0.0 and d0 > 0.0 and dmax > 0.0):
        return None
    n = 1
    total = 0.0
    while total < L:
        total += min(d0*q**(n - 1), dmax)
        n += 1
        if n > 100000:
            raise RuntimeError("axial grading exceeded its iteration limit")
    n -= 1
    if n < 2:
        return [x0, x1]
    d = [min(d0*q**i, dmax) for i in range(n)]
    if first_fixed:
        rest = L - sum(d[:-1])
        if rest <= 0.0:
            return None
        d[-1] = rest
        if d[-1]/d[-2] > QMAX:
            return None
    else:
        s = sum(d)
        d = [v*L/s for v in d]
        if d[0] > 1.05*d0:
            return None
    out = [x0]
    for v in d:
        out.append(out[-1] + v)
    out[-1] = x1
    return out


def solve_q(x0, x1, d0, dmax, first_fixed):
    lo, hi = 1.0005, QMAX
    for _ in range(60):
        q = 0.5*(lo + hi)
        if stretch(x0, x1, d0, q, dmax, first_fixed) is None:
            hi = q
        else:
            lo = q
    return stretch(x0, x1, d0, lo, dmax, first_fixed)


def clustered(n, q):
    """Normalised radial coordinate s_j, geometric from the wall inward:
    s_0 = 0 (core), s_n = 1 (wall), first wall spacing = 1/sum(q^k)."""
    w = [q**k for k in range(n)]
    s = sum(w)
    vals = [1.0]
    for k in range(n):
        vals.append(vals[-1] - w[k]/s)
    vals.reverse()
    vals[0] = 0.0
    vals[-1] = 1.0
    for a, b in zip(vals, vals[1:]):
        if not (b > a):
            raise RuntimeError("radial clustering is not monotone")
    return vals


# ------------------------------------------------------------- axial nodes
# The near-throat region keeps dx <= DX_NEAR so that the wall-clustered
# radial spacing does not produce extreme edge aspect ratios.
seg_up = solve_q(0.0, X_T1 - X_IN, DX_T, DX_NEAR, False)
if seg_up is None:
    sys.exit("upstream axial grading failed")
x_up = [X_T1 - v for v in seg_up]
x_up.reverse()

n1 = max(4, int(round((0.0 - X_T1)/DX_T)))
n2 = max(4, int(round((X_T2 - 0.0)/DX_T)))
arc1 = [X_T1 + (0.0 - X_T1)*i/n1 for i in range(n1 + 1)]
arc2 = [0.0 + (X_T2 - 0.0)*i/n2 for i in range(n2 + 1)]
x_arc = arc1 + arc2[1:]

seg_dn1 = solve_q(X_T2, X_MID, DX_T, DX_NEAR, False)
seg_dn2 = solve_q(X_MID, X_OUT, DX_NEAR, DX_MAX, False)
if seg_dn1 is None or seg_dn2 is None:
    sys.exit("downstream axial grading failed")
seg_dn = seg_dn1 + seg_dn2[1:]

x_nodes = x_up + x_arc[1:] + seg_dn[1:]
for a, b in zip(x_nodes, x_nodes[1:]):
    if not (b > a):
        sys.exit("axial node list is not strictly increasing")
if abs(x_nodes[0] - X_IN) > 1.0e-15 or abs(x_nodes[-1] - X_OUT) > 1.0e-15:
    sys.exit("axial node list does not hit the inlet/outlet planes")

S = clustered(NR, QR)

# --------------------------------------------------------------- node table
nodes = []
node_id = {}


def node(x, r):
    key = (round(x, 12), round(r, 12))
    i = node_id.get(key)
    if i is None:
        i = len(nodes)
        nodes.append((x, r))
        node_id[key] = i
    return i


ids = [[node(x, R_CORE + (wall_radius(x) - R_CORE)*s) for s in S]
       for x in x_nodes]

edges = []


def edge(phys, a, b):
    edges.append((phys, a, b))


# inlet, wall, outlet, axis (1-D physical groups)
for j in range(NR):
    edge(1, ids[0][j], ids[0][j + 1])
for i in range(len(x_nodes) - 1):
    edge(2, ids[i][NR], ids[i + 1][NR])
for j in range(NR):
    edge(3, ids[-1][j], ids[-1][j + 1])
for i in range(len(x_nodes) - 1):
    edge(4, ids[i][0], ids[i + 1][0])

quads = []
for i in range(len(x_nodes) - 1):
    for j in range(NR):
        quads.append((ids[i][j], ids[i + 1][j],
                      ids[i + 1][j + 1], ids[i][j + 1]))

names = [(1, "inlet"), (2, "wall"), (3, "outlet"),
         (4, "axis"), (5, "domain")]

# ------------------------------------------------------------------ checks
def cross(o, a, b):
    return (a[0] - o[0])*(b[1] - o[1]) - (a[1] - o[1])*(b[0] - o[0])


nBad = 0
minArea = 1.0e30
maxRatio = 0.0
for q in quads:
    p = [nodes[n] for n in q]
    s = [cross(p[k], p[(k + 1) % 4], p[(k + 2) % 4]) for k in range(4)]
    if not (all(v > 0 for v in s) or all(v < 0 for v in s)):
        nBad += 1
    a = abs(sum(p[k][0]*p[(k + 1) % 4][1] - p[(k + 1) % 4][0]*p[k][1]
                for k in range(4)))*0.5
    minArea = min(minArea, a)
    e = [math.dist(p[k], p[(k + 1) % 4]) for k in range(4)]
    maxRatio = max(maxRatio, max(e)/min(e))

wall_r = [wall_radius(x) for x in x_nodes]
dx = [b - a for a, b in zip(x_nodes, x_nodes[1:])]
# First wall-normal spacing: S[-1]-S[-2] is the interval adjacent to the wall.
s_wall = S[-1] - S[-2]
drw = [r*s_wall for r in wall_r]
ithroat = min(range(len(x_nodes)), key=lambda i: abs(x_nodes[i]))

print("[make_nozzle_li2024] R_t=%.6f m  R_in=%.6f m  R_out=%.6f m"
      % (R_T, R_IN, R_OUT))
print("[make_nozzle_li2024] x_in=%.6f m  x_out=%.6f m  fillet tangents "
      "x=[%.6f, %.6f] m" % (X_IN, X_OUT, X_T1, X_T2))
print("[make_nozzle_li2024] nodes=%d quads=%d boundary edges=%d"
      % (len(nodes), len(quads), len(edges)))
print("[make_nozzle_li2024] axial columns=%d dx=[%.2f, %.2f] um"
      % (len(x_nodes) - 1, 1.0e6*min(dx), 1.0e6*max(dx)))
print("[make_nozzle_li2024] radial rows=%d wall dr: throat %.1f um, "
      "min %.1f um, max %.1f um"
      % (NR, 1.0e6*drw[ithroat], 1.0e6*min(drw), 1.0e6*max(drw)))
print("[make_nozzle_li2024] min quad area=%.4e m^2  non-convex=%d  "
      "max edge ratio=%.2f" % (minArea, nBad, maxRatio))
if nBad:
    sys.exit("%d non-convex quads" % nBad)

# ------------------------------------------------------------------- output
out = sys.argv[1] if len(sys.argv) > 1 else "nozzle_li2024_internal.msh"
img = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(out)[0] + ".png"

with open(out, "w") as f:
    f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    f.write("$PhysicalNames\n%d\n" % len(names))
    for pid, name in names:
        f.write('%d %d "%s"\n' % (2 if pid == 5 else 1, pid, name))
    f.write("$EndPhysicalNames\n")
    f.write("$Nodes\n%d\n" % len(nodes))
    for i, (x, r) in enumerate(nodes):
        f.write("%d %.17g %.17g 0\n" % (i + 1, x, r))
    f.write("$EndNodes\n")
    f.write("$Elements\n%d\n" % (len(edges) + len(quads)))
    eid = 1
    for phys, a, b in edges:
        f.write("%d 1 2 %d %d %d %d\n" % (eid, phys, phys, a + 1, b + 1))
        eid += 1
    for q in quads:
        f.write("%d 3 2 5 5 %d %d %d %d\n"
                % ((eid,) + tuple(n + 1 for n in q)))
        eid += 1
    f.write("$EndElements\n")

print("[make_nozzle_li2024] wrote %s" % out)


# -------------------------------------------------------------------- image
def plot_mesh():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    segs = set()
    for q in quads:
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            segs.add((min(a, b), max(a, b)))
    segs = np.array([(nodes[a], nodes[b]) for a, b in segs])

    wallSeg = np.array([(nodes[a], nodes[b]) for p, a, b in edges if p == 2])
    inletSeg = np.array([(nodes[a], nodes[b]) for p, a, b in edges if p == 1])
    outletSeg = np.array([(nodes[a], nodes[b]) for p, a, b in edges if p == 3])
    axisSeg = np.array([(nodes[a], nodes[b]) for p, a, b in edges if p == 4])

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6),
                           gridspec_kw={"width_ratios": [2.6, 1.0]})

    def draw(a, xlim, ylim, title, lw=0.18):
        a.add_collection(LineCollection(segs*1000.0, colors="0.72",
                                        linewidths=lw))
        a.add_collection(LineCollection(wallSeg*1000.0, colors="tab:blue",
                                        linewidths=1.4))
        a.add_collection(LineCollection(inletSeg*1000.0, colors="tab:orange",
                                        linewidths=1.8))
        a.add_collection(LineCollection(outletSeg*1000.0, colors="tab:green",
                                        linewidths=1.8))
        a.add_collection(LineCollection(axisSeg*1000.0, colors="k",
                                        linewidths=1.2))
        a.set_xlim(*xlim)
        a.set_ylim(*ylim)
        a.set_aspect("equal")
        a.set_xlabel("x (mm)")
        a.set_ylabel("r (mm)")
        a.set_title(title)

    draw(ax[0], (-32.0, 52.0), (0.0, 21.8),
         "full internal domain: 30 mm + 50.7 mm, %d quads" % len(quads))
    draw(ax[1], (-2.0, 2.0), (0.0, 5.2), "throat: Phi 5.1 mm, R1.3 mm fillet",
         lw=0.5)

    # Wall geometry annotations at the throat.
    ax[1].annotate("R1.3 mm", xy=(0.0, R_T*1000.0),
                   xytext=(-1.55, 4.55), fontsize=9,
                   arrowprops=dict(arrowstyle="->", lw=0.8))
    ax[1].annotate("30 deg", xy=(X_T1*1000.0, R_T1*1000.0),
                   xytext=(-1.85, 2.15), fontsize=9)
    ax[1].annotate("20 deg", xy=(X_T2*1000.0, R_T2*1000.0),
                   xytext=(1.05, 3.0), fontsize=9)
    ax[0].text(-29.0, 20.4, "inlet", color="tab:orange", fontsize=9)
    ax[0].text(48.0, 20.4, "outlet", color="tab:green", fontsize=9)
    ax[0].text(25.0, 4.0, "wall", color="tab:blue", fontsize=9)

    fig.tight_layout()
    fig.savefig(img, dpi=240)
    print("[make_nozzle_li2024] wrote %s" % img)


try:
    plot_mesh()
except Exception as exc:  # keep the mesh even if plotting is unavailable
    print("[make_nozzle_li2024] image generation failed: %s" % exc)
