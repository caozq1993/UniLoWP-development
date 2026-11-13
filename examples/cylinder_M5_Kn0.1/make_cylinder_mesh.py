#!/usr/bin/env python3
"""O-grid Gmsh 2.2 mesh for a circular cylinder in cross flow (Zhu et al. 2019).

  usage: make_cylinder_mesh.py nr nt out r_in r_out h0 [quad|tri]

nr x nt cells (quad, or 2 triangles per quad -> "nr x nt x 2" triangular
cells as in the paper), geometric radial grading such that the FIRST layer (on
the cylinder) has height h0; the grading exponent is solved for, so the mesh
reproduces the paper's "50 x 50 x 2 triangular cells, minimum cell height
0.01 / 0.03 m near the wall".

Boundary physical groups: 1 cylinder (isothermal wall), 2 inlet (upstream
outer half, theta 90..270), 3 outlet (downstream outer half), 4 domain.
"""
import math
import sys

nr = int(sys.argv[1])
nt = int(sys.argv[2])
out = sys.argv[3]
r_in = float(sys.argv[4])
r_out = float(sys.argv[5])
h0 = float(sys.argv[6])
tri = len(sys.argv) > 7 and sys.argv[7].lower().startswith("tri")


def betaFromFirstLayer(nr, r_in, r_out, h0):
    # h0 = (r_out-r_in)/(nr) * beta/(exp(beta)-1)
    target = h0*nr/(r_out - r_in)

    def f(b):
        return b/math.expm1(b) - target

    lo, hi = 1.0e-6, 40.0
    if f(lo) < 0:
        return 0.0
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


beta = betaFromFirstLayer(nr, r_in, r_out, h0)


def radius(ir):
    t = ir/nr
    return r_in + (r_out - r_in)*math.expm1(beta*t)/math.expm1(beta)


nodes = []
for ir in range(nr + 1):
    r = radius(ir)
    for it in range(nt):
        th = 2.0*math.pi*it/nt
        nodes.append((r*math.cos(th), r*math.sin(th), 0.0))


def nid(ir, it):
    return ir*nt + (it % nt) + 1


cells = []
edges = []
for ir in range(nr):
    for it in range(nt):
        q = (nid(ir, it), nid(ir + 1, it),
             nid(ir + 1, it + 1), nid(ir, it + 1))
        if tri:
            #- split every quad along its (ir,it)-(ir+1,it+1) diagonal, the
            #- wall / inlet / outlet edges stay untouched
            cells.append((2, (q[0], q[1], q[2])))
            cells.append((2, (q[0], q[2], q[3])))
        else:
            cells.append((3, q))
        th_mid = 2.0*math.pi*(it + 0.5)/nt
        if ir == 0:
            edges.append((1, nid(0, it), nid(0, it + 1)))
        if ir == nr - 1:
            phys = 2 if (math.pi/2.0 < th_mid < 3.0*math.pi/2.0) else 3
            edges.append((phys, nid(nr, it), nid(nr, it + 1)))

with open(out, "w") as f:
    f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    f.write("$PhysicalNames\n4\n")
    f.write('1 1 "cylinder"\n1 2 "inlet"\n1 3 "outlet"\n2 4 "domain"\n')
    f.write("$EndPhysicalNames\n")
    f.write("$Nodes\n%d\n" % len(nodes))
    for i, (x, y, z) in enumerate(nodes):
        f.write("%d %.17g %.17g %.17g\n" % (i + 1, x, y, z))
    f.write("$EndNodes\n")
    f.write("$Elements\n%d\n" % (len(edges) + len(cells)))
    eid = 1
    for phys, a, b in edges:
        f.write("%d 1 2 %d %d %d %d\n" % (eid, phys, phys, a, b))
        eid += 1
    for typ, c in cells:
        f.write("%d %d 2 4 4 %s\n" % (eid, typ, " ".join(str(v) for v in c)))
        eid += 1
    f.write("$EndElements\n")

print("wrote %s: %d nodes, %d %s cells, %d boundary edges, beta=%.5f, "
      "h_first=%.5g h_last=%.5g"
      % (out, len(nodes), len(cells), "triangular" if tri else "quad",
         len(edges), beta,
         radius(1) - radius(0), radius(nr) - radius(nr - 1)))
