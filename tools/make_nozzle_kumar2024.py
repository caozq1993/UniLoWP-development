#!/usr/bin/env python3
"""Body-fitted planar 2-D quad mesh for the microscale CD nozzle of
Kumar, Bhandarkar, Singh & Sharma (2024), Numerical Heat Transfer Part B
85(7):883-905, Section 3.2 / Figure 7.

GEOMETRY (paper, SI).  The paper prints only widths + lengths + the throat
arc; the contour is closed by the tangency construction, which is verified
numerically below:

  inlet width        L_in  = 70 um   -> half width r_in  = 35 um
  throat width       L_t   = 30 um   -> half width r_t   = 15 um
  outlet width       L_out = 138 um  -> half width r_out = 69 um
  converging length  L1    = 48 um   (inlet plane -> throat plane)
  diverging length   L2    = 157 um  (throat plane -> outlet plane)
  throat arc radius  R     = 50 um
  wall angles        th1 = 30 deg (converging), th2 = 20 deg (diverging)

With the arc centred on the axis at r = r_t + R = 65 um, the tangent points
are (+-R sin th, 65 - R cos th):
  upstream   x = -25.000 um, r = 21.699 um
  downstream x = +17.101 um, r = 18.015 um
and the straight walls then reproduce L1 = 48 um and L2 = 157 um exactly
(23.000 + 25.000 and 17.101 + 139.899).  r_in and r_out follow as 34.98 and
68.93 um, i.e. the paper's 70/138 um widths to 0.06 %.

This is the PLANAR interpretation (area ~ width, A_e/A_t = 138/30 = 4.60),
which is the one consistent with the paper's own numbers: it is what gives
the quoted one-dimensional exit Mach number 3.0869 and the design exit
pressures 2882.63 / 1441.32 / 288.26 Pa.  An axisymmetric reading of the
same widths would give A_e/A_t = 21.16 and M_e ~ 4.79.

MESH.  Structured body-fitted quads, one block, wall-clustered option,
axial clustering at the throat; written directly as Gmsh 2.2 ASCII because
that is what DMPlexCreateGmshFromFile reads in this solver.

usage: make_nozzle_kumar2024.py [out.msh] [out.png]
env  : KN_NR (radial rows), KN_QR (radial size ratio), KN_DX_T (throat dx),
       KN_DX_NEAR, KN_DX_MAX, KN_X_MID
"""
import math
import os
import sys

# ---------------------------------------------------------------- geometry (m)
R_T = 15.0e-6                  # throat half width
R_ARC = 50.0e-6                # throat arc radius
ANG_UP = math.radians(30.0)    # converging wall angle to the axis
ANG_DN = math.radians(20.0)    # diverging wall angle to the axis
X_IN = -48.0e-6                # inlet plane relative to the throat plane
X_OUT = 157.0e-6               # outlet plane relative to the throat plane
R_CORE = 0.0                   # axis at r = 0 (no hollow core)

R_C = R_T + R_ARC              # arc centre radius
X_T1 = -R_ARC*math.sin(ANG_UP)  # upstream arc tangent point
R_T1 = R_C - R_ARC*math.cos(ANG_UP)
X_T2 = R_ARC*math.sin(ANG_DN)   # downstream arc tangent point
R_T2 = R_C - R_ARC*math.cos(ANG_DN)

R_IN = R_T1 + (X_T1 - X_IN)*math.tan(ANG_UP)
R_OUT = R_T2 + (X_OUT - X_T2)*math.tan(ANG_DN)

# ------------------------------------------------------------ mesh control
NR = int(os.environ.get("KN_NR", "120"))            # radial rows axis -> wall
QR = float(os.environ.get("KN_QR", "1.0"))          # 1.0 = uniform
DX_T = float(os.environ.get("KN_DX_T", "5.0e-7"))   # dx at the throat
DX_NEAR = float(os.environ.get("KN_DX_NEAR", "1.2e-6"))
DX_MAX = float(os.environ.get("KN_DX_MAX", "3.0e-6"))
X_MID = float(os.environ.get("KN_X_MID", "30.0e-6"))
QMAX = 1.20                   # max adjacent axial size ratio


def wall_radius(x):
    """Nozzle half width R_w(x) for the whole internal contour."""
    if x <= X_T1:
        return R_T1 + (X_T1 - x)*math.tan(ANG_UP)
    if x < X_T2:
        return R_C - math.sqrt(max(R_ARC*R_ARC - x*x, 0.0))
    return R_T2 + (x - X_T2)*math.tan(ANG_DN)


def stretch(x0, x1, d0, q, dmax, first_fixed):
    """Monotone node list x0 -> x1 with first spacing d0 (or last, when the
    first spacing is fixed), ratio q, capped at dmax."""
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
    """Normalised radial coordinate s_j, geometric from the wall inward."""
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
    key = (round(x, 15), round(r, 15))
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
s_wall = S[-1] - S[-2]
drw = [r*s_wall for r in wall_r]
ithroat = min(range(len(x_nodes)), key=lambda i: abs(x_nodes[i]))

print("[kumar2024] R_t=%.3f um  R_in=%.3f um  R_out=%.3f um"
      % (1e6*R_T, 1e6*R_IN, 1e6*R_OUT))
print("[kumar2024] tangents x=[%.3f, %.3f] um  r=[%.3f, %.3f] um  "
      "check L1=%.3f L2=%.3f um"
      % (1e6*X_T1, 1e6*X_T2, 1e6*R_T1, 1e6*R_T2,
         1e6*(X_T1 - X_IN) + 1e6*(-X_T1), 1e6*(X_T2) + 1e6*(X_OUT - X_T2)))
print("[kumar2024] nodes=%d quads=%d boundary edges=%d"
      % (len(nodes), len(quads), len(edges)))
print("[kumar2024] axial columns=%d dx=[%.3f, %.3f] um"
      % (len(x_nodes) - 1, 1e6*min(dx), 1e6*max(dx)))
print("[kumar2024] radial rows=%d dr_wall: throat %.4f um, max %.4f um"
      % (NR, 1e6*drw[ithroat], 1e6*max(drw)))
print("[kumar2024] min quad area=%.4e m^2  non-convex=%d  max edge ratio=%.2f"
      % (minArea, nBad, maxRatio))
if nBad:
    sys.exit("%d non-convex quads" % nBad)

# ------------------------------------------------------------------- output
out = sys.argv[1] if len(sys.argv) > 1 else "nozzle_kumar2024_2d.msh"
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

print("[kumar2024] wrote %s" % out)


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
                           gridspec_kw={"width_ratios": [2.4, 1.0]})

    def draw(a, xlim, ylim, title, lw=0.18):
        a.add_collection(LineCollection(segs*1e6, colors="0.72",
                                        linewidths=lw))
        a.add_collection(LineCollection(wallSeg*1e6, colors="tab:blue",
                                        linewidths=1.4))
        a.add_collection(LineCollection(inletSeg*1e6, colors="tab:orange",
                                        linewidths=1.8))
        a.add_collection(LineCollection(outletSeg*1e6, colors="tab:green",
                                        linewidths=1.8))
        a.add_collection(LineCollection(axisSeg*1e6, colors="k",
                                        linewidths=1.2))
        a.set_xlim(*xlim)
        a.set_ylim(*ylim)
        a.set_aspect("equal")
        a.set_xlabel("x (um)")
        a.set_ylabel("r (um)")
        a.set_title(title)

    draw(ax[0], (-55.0, 165.0), (0.0, 72.0),
         "Kumar 2024 CD nozzle, planar 2D, %d quads" % len(quads))
    draw(ax[1], (-30.0, 30.0), (0.0, 24.0),
         "throat: r_t=15 um, arc R=50 um, 30/20 deg", lw=0.5)

    ax[1].annotate("R 50 um", xy=(0.0, R_T*1e6), xytext=(-26.0, 16.0),
                   fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax[1].annotate("30 deg", xy=(X_T1*1e6, R_T1*1e6), xytext=(-29.0, 3.0),
                   fontsize=9)
    ax[1].annotate("20 deg", xy=(X_T2*1e6, R_T2*1e6), xytext=(18.0, 6.0),
                   fontsize=9)
    ax[0].text(-46.0, 36.5, "inlet", color="tab:orange", fontsize=9)
    ax[0].text(150.0, 70.5, "outlet", color="tab:green", fontsize=9)
    ax[0].text(70.0, 30.0, "wall", color="tab:blue", fontsize=9)

    fig.tight_layout()
    fig.savefig(img, dpi=240)
    print("[kumar2024] wrote %s" % img)


try:
    plot_mesh()
except Exception as exc:  # keep the mesh even if plotting is unavailable
    print("[kumar2024] image generation failed: %s" % exc)
