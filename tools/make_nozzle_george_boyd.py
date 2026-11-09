#!/usr/bin/env python3
"""2-D (x,r) body-fitted quad mesh for the George & Boyd (1999) / Bailey &
Price (1985) CO2 nozzle-plume experiment (AEDC RVC, AIAA 99-3454).

Case (George & Boyd, Table/text):
  15 deg half-angle conical nozzle, D_t = 0.6 in, D_e = 4 in, A_e/A_t = 44.4
  CO2, T0 = 710 K, p0 = 36.5 torr = 4866.18 Pa, mdot = 1.77 g/s
  isothermal wall, Tw = 300 K (500 K also reported)
  ambient 0.01 Pa / 300 K (Long et al. 2023, sec. 3.3)

WHAT IS MEASURED vs ASSUMED
---------------------------
Measured / derived (exact):
  R_t = 15.24 mm/2, R_e = 101.6 mm/2, cone half angle 15 deg,
  cone length = (R_e-R_t)/tan(15 deg) = 161.114 mm.

ASSUMED (the AEDC-TR-85-26 report could not be retrieved; George & Boyd
Fig. 1 carries a metric *axial* axis but no radial axis, so the upstream
section cannot be digitized):
  * a plenum of radius R_in = 2.5 R_t and length L_in = 2 R_t upstream of the
    throat, with a 45 deg conical contraction (L_c = R_in - R_t).
    Rationale: the throat is choked, so the exit flow is insensitive to the
    plenum; the *only* sensitive quantity is the inlet recirculation that
    Long et al. report (vortex, T up to 1100 K).  Both R_in and L_in are
    exposed below so a sensitivity pair can be run.
  * plume window R_pl = 2 R_e (= one nozzle radius beyond the lip, exactly as
    George & Boyd state for their CFD domain) and L_pl = 0.30 m downstream
    (covers the 6.9 mm / 32.3 mm measurement stations and the pitot survey).
  * exit plate at x = x_e for R_e < r < 2 R_e is a wall: George & Boyd do not
    compute the back-flow region at all, and this keeps the topology equal to
    the Bykov mesh we already validate with.

usage:
  make_nozzle_george_boyd.py OUT.msh [--rt 7.62e-3] [--re 5.08e-2]
      [--rin 1.905e-2] [--lin 1.524e-2] [--lpl 0.30] [--core 2.0e-4]
      [--nc 200] [--nr 80]
"""
import argparse
import sys

MM = 1.0
TAN15 = 0.2679491924311227

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rt", type=float, default=7.62e-3)     # throat radius
ap.add_argument("--re", type=float, default=5.08e-2)     # exit radius
ap.add_argument("--rin", type=float, default=1.905e-2)   # plenum radius
ap.add_argument("--lin", type=float, default=1.524e-2)   # plenum length
ap.add_argument("--lpl", type=float, default=0.30)       # plume length
ap.add_argument("--core", type=float, default=2.0e-4)    # hollow core radius
ap.add_argument("--nc", type=int, default=200)           # cone axial cells
ap.add_argument("--nrp", type=int, default=20)           # plenum axial cells
ap.add_argument("--nrc", type=int, default=24)           # contraction cells
ap.add_argument("--nrd", type=int, default=90)           # plume axial cells
ap.add_argument("--nr", type=int, default=80)            # radial cells (inner)
ap.add_argument("--nre", type=int, default=24)           # radial cells (outer)
a = ap.parse_args()

RT, RE, RIN, CORE = a.rt, a.re, a.rin, a.core
L_IN, L_C, L_CONE = a.lin, a.rin - a.rt, (a.re - a.rt)/TAN15
X0, X_T, X_E = -L_IN, 0.0, L_C + L_CONE   # plenum entry, contraction entry, exit
X_END = X_E + a.lpl

nodes, node_id = [], {}


def node(x, r):
    k = (round(x, 12), round(r, 12))
    i = node_id.get(k)
    if i is None:
        i = len(nodes)
        nodes.append(k)
        node_id[k] = i
    return i


blocks = []


def lin(a0, b0, n, k):
    return lambda i, j: a0 + (b0 - a0)*((i, j)[k])/n


def block(x, r, nx, ny):
    ids = [[node(x(i, j), r(i, j)) for j in range(ny + 1)]
           for i in range(nx + 1)]
    blocks.append((ids, nx, ny))
    return ids


def wall_cone(i, j, nx=a.nc):
    return RT + (i*L_CONE/nx)*TAN15


#- A: plenum            x in [X0, 0],     r in [CORE, RIN]
A = block(lin(X0, X_T, a.nrp, 0), lin(CORE, RIN, a.nr, 1), a.nrp, a.nr)
#- B: 45 deg contraction x in [0, L_C],    r in [CORE, RIN -> RT]
B = block(lin(X_T, L_C, a.nrc, 0),
          lambda i, j: CORE + (j/a.nr)*(RIN + (RT - RIN)*(i/a.nrc) - CORE),
          a.nrc, a.nr)
#- C: 15 deg cone        x in [L_C, X_E],  r in [CORE, RT -> RE]
C = block(lin(L_C, X_E, a.nc, 0),
          lambda i, j: CORE + (j/a.nr)*(wall_cone(i, j) - CORE),
          a.nc, a.nr)
#- D: plume core         x in [X_E, X_END], r in [CORE, RE]
D = block(lin(X_E, X_END, a.nrd, 0), lin(CORE, RE, a.nr, 1), a.nrd, a.nr)
#- E: plume window       x in [X_E, X_END], r in [RE, 2 RE]
E = block(lin(X_E, X_END, a.nrd, 0), lin(RE, 2*RE, a.nre, 1), a.nrd, a.nre)

edges = []


def edge_row(phys, ids, along, fixed):
    if along == 'x':
        for i in range(len(ids) - 1):
            edges.append((phys, ids[i][fixed], ids[i + 1][fixed]))
    else:
        for j in range(len(ids[0]) - 1):
            edges.append((phys, ids[fixed][j], ids[fixed][j + 1]))


edge_row(1, A, 'r', 0)                      # 1 inlet (stagnation)
edge_row(2, A, 'x', a.nr)                   # 2 plenum outer wall
edge_row(3, B, 'x', a.nr)                   # 3 contraction wall
edge_row(4, C, 'x', a.nr)                   # 4 cone wall
edge_row(5, E, 'r', 0)                      # 5 exit plate (wall)
edge_row(6, D, 'r', a.nrd)                  # 6 outflow
edge_row(6, E, 'r', a.nrd)
edge_row(7, E, 'x', a.nre)                  # 7 plume outer (reservoir)
edge_row(8, A, 'x', 0)                      # 8 axis (hollow core)
edge_row(8, B, 'x', 0)
edge_row(8, C, 'x', 0)
edge_row(8, D, 'x', 0)

names = [(1, "inlet"), (2, "plenumWall"), (3, "contractWall"), (4, "coneWall"),
         (5, "exitPlate"), (6, "outflow"), (7, "plumeOuter"), (8, "axis"),
         (9, "domain")]

quads = []
for ids, nx, ny in blocks:
    for i in range(nx):
        for j in range(ny):
            quads.append((ids[i][j], ids[i + 1][j], ids[i + 1][j + 1],
                          ids[i][j + 1]))

#- conformality guard: shared interfaces must have identical node sets
def ids_set(ids, along, fixed):
    if along == 'x':
        return set(ids[i][fixed] for i in range(len(ids)))
    return set(ids[fixed][j] for j in range(len(ids[0])))


checks = [("A|B  x=0", ids_set(A, 'r', a.nrp), ids_set(B, 'r', 0)),
          ("B|C  x=L_c", ids_set(B, 'r', a.nrc), ids_set(C, 'r', 0)),
          ("C|D  x=x_e", ids_set(C, 'r', a.nc), ids_set(D, 'r', 0)),
          ("D|E  r=Re", ids_set(D, 'x', a.nr), ids_set(E, 'x', 0))]
for lab, p, q in checks:
    if p != q:
        sys.exit("non-conformal interface %s: %d vs %d nodes, %d shared"
                 % (lab, len(p), len(q), len(p & q)))

with open(a.out, "w") as f:
    f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    f.write("$PhysicalNames\n%d\n" % len(names))
    for pid, nm in names:
        f.write('%d %d "%s"\n' % (2 if pid == 9 else 1, pid, nm))
    f.write("$EndPhysicalNames\n")
    f.write("$Nodes\n%d\n" % len(nodes))
    for i, (x, r) in enumerate(nodes):
        f.write("%d %.17g %.17g %.17g\n" % (i + 1, x*MM, r*MM, 0.0))
    f.write("$EndNodes\n")
    f.write("$Elements\n%d\n" % (len(edges) + len(quads)))
    eid = 1
    for phys, n0, n1 in edges:
        f.write("%d 1 2 %d %d %d %d\n" % (eid, phys, phys, n0 + 1, n1 + 1))
        eid += 1
    for q in quads:
        f.write("%d 3 2 9 9 %d %d %d %d\n"
                % ((eid,) + tuple(n + 1 for n in q)))
        eid += 1
    f.write("$EndElements\n")

print("geometry: R_t=%.4f mm  R_e=%.2f mm  cone=%.3f mm  exit x=%.4f m"
      % (RT*1e3, RE*1e3, L_CONE*1e3, X_E))
print("assumed : R_in=%.3f mm  L_in=%.3f mm  45deg contraction L_c=%.3f mm"
      % (RIN*1e3, L_IN*1e3, L_C*1e3))
print("plume   : r<=%.2f mm (2 R_e), x<=%.3f m" % (2*RE*1e3, X_END))
print("wrote %s: %d nodes, %d quads, %d boundary edges"
      % (a.out, len(nodes), len(quads), len(edges)))
