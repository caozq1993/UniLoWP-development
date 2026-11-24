#!/usr/bin/env python3
"""O-grid Gmsh 2.2 mesh for a circular cylinder in cross flow (Zhu et al. 2019).

  usage: make_cylinder_mesh.py nr nt out r_in r_out h0 [quad|tri] [h_wall] [n_wall]

nr x nt cells (quad, or 2 triangles per quad -> "nr x nt x 2" triangular
cells as in the paper), geometric radial grading such that the FIRST layer (on
the cylinder) has height h0; the grading exponent is solved for, so the mesh
reproduces the paper's "50 x 50 x 2 triangular cells, minimum cell height
0.01 / 0.03 m near the wall".

The two optional trailing arguments add an extra near-wall refinement on top of
that law: the innermost n_wall layers ramp geometrically from h_wall (at the
cylinder) up to h0, and only then does the single geometric grading continue.
With h_wall < h0 the wall Knudsen layer is resolved by more, thinner cells
without changing the layer count; default h_wall = h0, n_wall = 1 reproduces
the plain law above.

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
h_wall = float(sys.argv[8]) if len(sys.argv) > 8 else h0
n_wall = int(sys.argv[9]) if len(sys.argv) > 9 else 1
n_wall = max(1, min(n_wall, nr))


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


def layerHeights(nr, r_in, r_out, h0, h_wall, n_wall):
    """Radial layer heights: n_wall-layer wall ramp, then geometric grading.

    The ramp grows geometrically from h_wall to h0 and the geometric block then
    continues from h0 with a single ratio g, solved so the heights sum to
    r_out - r_in.  h_wall = h0, n_wall = 1 gives the plain law of
    betaFromFirstLayer.
    """
    if h_wall == h0:
        ramp = []
        m = nr
    else:
        #- n_wall thin layers growing from h_wall to h0/q, so that the first
        #- layer of the geometric block below is exactly h0.
        q = (h0/h_wall)**(1.0/n_wall)
        ramp = [h_wall*q**i for i in range(n_wall)]
        m = nr - n_wall
    if m <= 0:
        scale = (r_out - r_in)/sum(ramp)
        return [x*scale for x in ramp]

    rest = (r_out - r_in) - sum(ramp)

    #- h0*(1 + g + ... + g^(m-1)) = rest
    def miss(g):
        return h0*(g**m - 1.0)/(g - 1) - rest

    if miss(1.0 + 1.0e-12) >= 0.0:
        raise SystemExit("nr too small: h0*nr already exceeds the span")
    lo, hi = 1.0 + 1.0e-12, 4.0
    while miss(hi) < 0.0:
        hi *= 1.5
    for _ in range(300):
        mid = 0.5*(lo + hi)
        if miss(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    g = 0.5*(lo + hi)
    return ramp + [h0*g**k for k in range(m)]


heights = layerHeights(nr, r_in, r_out, h0, h_wall, n_wall)
radii = [r_in]
for h in heights:
    radii.append(radii[-1] + h)
#- absorb the round-off of the geometric sum on the outermost layer
radii[-1] = r_out


def radius(ir):
    return radii[ir]


beta = betaFromFirstLayer(nr, r_in, r_out, h0)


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
      "h_first=%.5g h_wall=%.5g n_wall=%d h_at_seam=%.5g h_last=%.5g"
      % (out, len(nodes), len(cells), "triangular" if tri else "quad",
         len(edges), beta,
         radius(1) - radius(0), h_wall, n_wall, h0,
         radius(nr) - radius(nr - 1)))
