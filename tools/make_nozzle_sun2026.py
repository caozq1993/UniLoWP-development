#!/usr/bin/env python3
"""Body-fitted Gmsh 2.2 quad mesh for the Sun et al. (2026) RGWT nozzle
(Aerospace 13(6):554, case 1, P0 = 500 kPa), axisymmetric (x, r) plane.

Geometry from Section 3.1 and Figure 3a of the paper (SI units):

  inlet plane        x = -0.012 m            inlet radius  R_i = 0.010 m
  convergent         x in [-0.012, -0.002]   linear R_i -> R_t
  straight throat    x in [-0.002,  0.000]   R_t = 0.002 m
  divergent          x in [ 0.000,  0.300]   convex arc R_l = 0.7 m
  outlet plane       x =  0.300 m            exit radius  R_e = 0.155 m
  plume box          x in [ 0.300,  0.800]   outer radius L_3 = 0.500 m

The divergent wall is the circular convex arc labelled R_l = 0.7 m in
Figure 3a: the arc of radius R_ARC through (0, R_t) and (L_d, R_e), with
its centre on the flow side, so the wall angle falls from about 41 deg at
the throat to about 13 deg at the exit.  A free circle fit of the
digitised Figure 3b profile gives 0.65 m, i.e. the same contour within
the 3 mm reading error of the figure.

Radial resolution at the throat follows Table 1 / Figure 4 of the paper:
Ncell,r = 80 cells across the throat *diameter*, i.e. NR = 40 rows over
0 < r < R_t (50 um cells).  Cells are stretched geometrically away from
the throat and towards the plume boundary, with every adjacent size ratio
kept below QMAX.

Blocks (conformal, quad only):
  A  nozzle interior   x in [-0.012, 0.300], 0 <= r <= R_wall(x)   NR x
  B  plume core        x in [ 0.300, 0.800], 0 <= r <= R_e         NR x
  C  plume outer       x in [ 0.300, 0.800], R_e <= r <= L_3       NR2 x

Boundary groups (1-D edges) + 2-D domain:
  inlet     x = -0.012, r in [0, R_i]
  wall      convergent + straight throat + divergent arc
  exitWall  x = 0.300,  r in [R_e, L_3]     (nozzle body end face)
  outlet    r = L_3, x in [0.300, 0.800]  and  x = 0.800
  axis      r = 0,  x in [-0.012, 0.800]
  domain
"""
import math
import sys

# ---------------------------------------------------------------- geometry
R_INLET = 0.010        # m, chamber / inlet radius (Figure 3a, R_i)
R_THROAT = 0.002       # m, throat radius
R_EXIT = 0.155         # m, exit radius
L_CONV = 0.010         # m, convergent length
L_STRAIGHT = 0.002     # m, straight throat length
L_DIV = 0.300          # m, divergent length
L_PLUME = 0.500        # m, downstream extension
R_DOMAIN = 0.500       # m, outer radius of the plume box (L_3)
R_SHELL = 0.200        # m, nozzle body outer radius = lip outer edge (Fig 3a)
#- Hollow core: the r = 0 cells are replaced by an inner cylinder of radius
#- R_CORE that carries the symmetry patch.  It removes the zero-area axis
#- faces (where the wave flux vanishes while the particles still cross) at
#- the price of 0.25 % of the throat area; same device as the Bykov case.
R_CORE = 0.0001        # m

X_IN = -(L_CONV + L_STRAIGHT)
X_EXIT = L_DIV
X_END = X_EXIT + L_PLUME

#- Divergent wall: circular arc of radius R_ARC through the throat and the
#- exit, centre on the flow side (Figure 3a label R_l = 0.7 m).
R_ARC = 0.7
_chord = math.hypot(L_DIV, R_EXIT - R_THROAT)
_ux, _ur = L_DIV/_chord, (R_EXIT - R_THROAT)/_chord
_h = math.sqrt(R_ARC*R_ARC - 0.25*_chord*_chord)
ARC_CX = 0.5*L_DIV + _h*_ur
ARC_CY = 0.5*(R_THROAT + R_EXIT) - _h*_ux

# ------------------------------------------------------------ mesh control
NR = 40                # rows across the throat radius (80 across the diameter)
QMAX = 1.2             # max adjacent cell-size ratio
DX_THROAT = R_THROAT/NR  # 50 um axial spacing at the throat
DX_MAX = 0.006         # cap on the axial spacing inside the nozzle
DX_PLUME = 0.004       # first axial spacing downstream of the exit
DX_PLUME_MAX = 0.020   # cap on the axial spacing in the plume
DR_MAX = 0.020         # cap on the radial spacing in the plume outer block


def wall(x):
    """Nozzle wall radius R_w(x)."""
    if x <= -L_STRAIGHT:
        s = (x - X_IN)/(L_CONV)
        return R_INLET + (R_THROAT - R_INLET)*s
    if x <= 0.0:
        return R_THROAT
    return ARC_CY + math.sqrt(R_ARC*R_ARC - (x - ARC_CX)**2)


def stretch(x0, x1, d0, q, dmax, first_fixed):
    """Monotone node list x0 -> x1 with first spacing d0 (or last, when the
    first spacing is fixed), ratio q, capped at dmax.  The last interval
    absorbs the remainder so both endpoints are hit exactly."""
    L = x1 - x0
    n = 1
    total = 0.0
    while total < L:
        total += min(d0*q**(n - 1), dmax)
        n += 1
    n -= 1
    if n < 2:
        return [x0, x1]
    d = [min(d0*q**i, dmax) for i in range(n)]
    if first_fixed:
        # Keep d[0] and spread the remainder over the last interval.
        rest = L - sum(d[:-1])
        if rest <= 0:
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


def chain(segments):
    out = []
    for s in segments:
        out.extend(s if not out else s[1:])
    return out


# Axial nodes: fine at the throat, stretched towards both ends.
# The fine spacing must sit at the throat, so the upstream segment is built
# in the mirrored coordinate and flipped.
xs_up = [-v for v in reversed(solve_q(0.0, -X_IN, DX_THROAT, DX_MAX, False))]
xs_dn = solve_q(0.0, X_EXIT, DX_THROAT, DX_MAX, False)
xs_pl = solve_q(X_EXIT, X_END, DX_PLUME, DX_PLUME_MAX, False)
if xs_up is None or xs_dn is None or xs_pl is None:
    sys.exit("axial grading failed to satisfy the size-ratio constraint")

x_nozzle = chain([xs_up, xs_dn])
x_plume = xs_pl

# Radial nodes of block C: first row matches block B, stretched to L_3.
# R_SHELL (nozzle body outer radius, Figure 3a) is forced to be a node so the
# pumping-gap block D can be glued onto it.
rs_in = solve_q(R_EXIT, R_SHELL, R_EXIT/NR, DR_MAX, True)
rs_gap = solve_q(R_SHELL, R_DOMAIN, rs_in[-1] - rs_in[-2], DR_MAX, False)
if rs_in is None or rs_gap is None:
    sys.exit("plume radial grading failed")
rs_out = rs_in + rs_gap[1:]

# --------------------------------------------------------------- node table
nodes = []
nodeId = {}


def node(x, r):
    key = (round(x, 12), round(r, 12))
    i = nodeId.get(key)
    if i is None:
        i = len(nodes)
        nodes.append((x, r))
        nodeId[key] = i
    return i


def block_A():
    return [[node(x, R_CORE + (wall(x) - R_CORE)*j/NR)
             for j in range(NR + 1)] for x in x_nozzle]


def block_B():
    return [[node(x, R_CORE + (R_EXIT - R_CORE)*j/NR)
             for j in range(NR + 1)] for x in x_plume]


def block_C():
    return [[node(x, r) for r in rs_out] for x in x_plume]


def block_D():
    """Pumping gap between the nozzle body shell (r = R_SHELL) and the outer
    outlet (r = L_3): the back-flow bypass around the exit lip.  Its axial
    grading is independent of the nozzle because only the x = 0.300 column
    has to match the plume block."""
    rD = [r for r in rs_out if r >= R_SHELL - 1.0e-12]
    xs_gap = solve_q(X_IN, X_EXIT, 0.5e-3, DX_MAX, False)
    if xs_gap is None:
        sys.exit("pumping-gap axial grading failed")
    return [[node(x, r) for r in rD] for x in xs_gap], rD


A = block_A()
B = block_B()
C = block_C()
#- No pumping gap: the nozzle body is a plain solid wall, so the domain is
#- only the flow channel plus the plume box (case 1 has no suction pores).
blocks = [(A, len(x_nozzle) - 1, NR), (B, len(x_plume) - 1, NR),
          (C, len(x_plume) - 1, len(rs_out) - 1)]

edges = []


def edge_row(phys, ids, along, fixed):
    if along == 'x':
        for i in range(len(ids) - 1):
            edges.append((phys, ids[i][fixed], ids[i + 1][fixed]))
    else:
        for j in range(len(ids[0]) - 1):
            edges.append((phys, ids[fixed][j], ids[fixed][j + 1]))


C_in = [row[:len(rs_in)] for row in C]       # plume outer, r <= R_SHELL

edge_row(1, A, 'r', 0)                       # inlet
edge_row(2, A, 'x', NR)                      # wall: convergent + arc
edge_row(3, C, 'r', 0)                       # exit lip face, R_e <= r <= L_3
edge_row(4, C, 'x', len(rs_out) - 1)         # outlet r = L_3, x >= 0.300
edge_row(4, B, 'r', len(x_plume) - 1)        # outlet x = 0.800, r < R_e
edge_row(4, C, 'r', len(x_plume) - 1)        # outlet x = 0.800, r > R_e
edge_row(5, A, 'x', 0)                       # axis inside the nozzle
edge_row(5, B, 'x', 0)                       # axis in the plume

names = [(1, "inlet"), (2, "wall"), (3, "exitWall"), (4, "outlet"),
         (5, "axis"), (6, "domain")]

quads = []
for ids, nx, ny in blocks:
    for i in range(nx):
        for j in range(ny):
            quads.append((ids[i][j], ids[i + 1][j],
                          ids[i + 1][j + 1], ids[i][j + 1]))

# ------------------------------------------------------------------ checks
if set(A[-1]) != set(B[0]):
    sys.exit("non-conformal nozzle|plume interface at x = 0.300")
if [row[NR] for row in B] != [row[0] for row in C]:
    sys.exit("non-conformal plume core|outer interface at r = R_e")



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

print("nodes %d  quads %d  boundary edges %d" % (len(nodes), len(quads),
                                                len(edges)))
print("min quad area %.4e m^2  non-convex %d  max edge ratio %.2f"
      % (minArea, nBad, maxRatio))
print("axial columns: nozzle %d (%.1f um .. %.1f mm), plume %d "
      "(%.1f mm .. %.1f mm)"
      % (len(x_nozzle) - 1, 1.0e6*(x_nozzle[1] - x_nozzle[0]),
         1.0e3*max(x_nozzle[i + 1] - x_nozzle[i]
                   for i in range(len(x_nozzle) - 1)),
         len(x_plume) - 1, 1.0e3*(x_plume[1] - x_plume[0]),
         1.0e3*max(x_plume[i + 1] - x_plume[i]
                   for i in range(len(x_plume) - 1))))
print("rows: nozzle %d (throat dr %.1f um), plume outer %d (first %.2f mm)"
      % (NR, 1.0e6*R_THROAT/NR, len(rs_out) - 1,
         1.0e3*(rs_out[1] - rs_out[0])))
if nBad:
    sys.exit("%d non-convex quads" % nBad)

out = sys.argv[1] if len(sys.argv) > 1 else "nozzle_sun2026_case1.msh"
with open(out, "w") as f:
    f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    f.write("$PhysicalNames\n%d\n" % len(names))
    for pid, name in names:
        f.write('%d %d "%s"\n' % (2 if pid == 6 else 1, pid, name))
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
        f.write("%d 3 2 6 6 %d %d %d %d\n" % ((eid,) + tuple(n + 1 for n in q)))
        eid += 1
    f.write("$EndElements\n")

print("wrote %s" % out)
