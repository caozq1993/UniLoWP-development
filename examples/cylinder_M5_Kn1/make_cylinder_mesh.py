#!/usr/bin/env python3
"""O-grid Gmsh 2.2 mesh for a circular cylinder in cross flow, as in Zhu et al.
(arXiv:1503.07374, Sec. III C and Fig. 17).

  usage: make_cylinder_mesh.py nr nt out r_in r_out h0 [quad|tri] [n_bl]

With n_bl > 0 the wall layer is joined to the core by exactly n_bl cells of
geometric growth (h_k = h0 q^k, q = (hc/h0)^(1/n_bl)); n_bl = 0 keeps the
original exponential cluster law.

nr x nt cells (quad, or 2 triangles per quad -> "nr x nt x 2" triangular
cells as in the paper).  The radial spacing has a thin clustered boundary
layer at the cylinder, a dense core out to r_split, and a C2 smoothstep
transition to a coarser outer zone:

    h_d(r) = hc - (hc-h0) exp(-(r-r_in)/L)              dense,  r < r_split,
    h_s(r) = hc + (HOUT-hc) (r-r_split)/(r_out-r_split) sparse, r > r_split,
    h(r)   = (1-W) h_d + W h_s,   W = smoothstep over [r_split-w, r_split+w],

so h rises from the wall layer h0 over the cluster length L to the core hc,
then coarsens smoothly to HOUT at the outer boundary.  hc is solved
(bisection) so that the mesh keeps exactly nr rings: the ring positions are
obtained by integrating dr/dk = h(r) and inverting k(r) at k = 0..nr.
The paper's outer boundary is Do = 22 r (a 0.22 m diameter, r_out = 0.11 m)
for both Kn = 0.1 and 1; only the wall layer h0 differs, being finer at
Kn = 0.1 (Fig. 17(b)).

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
n_bl = int(sys.argv[8]) if len(sys.argv) > 8 else 0

R_SPLIT = 0.05        # dense below, sparse above
BLEND_LO, BLEND_HI = 0.035, 0.065   # C2 transition band around r_split
CLUSTER_L = 0.012     # wall-cluster decay length [m]
HOUT = 4.0e-3         # spacing at the outer boundary [m]


def blend(r):
    if r <= BLEND_LO:
        return 0.0
    if r >= BLEND_HI:
        return 1.0
    t = (r - BLEND_LO)/(BLEND_HI - BLEND_LO)
    return 0.5*(1.0 - math.cos(math.pi*t))


def spacing(r, hc):
    w = blend(r)
    hd = hc - (hc - h0)*math.exp(-(r - r_in)/CLUSTER_L)
    hs = hc + (HOUT - hc)*(r - R_SPLIT)/(r_out - R_SPLIT)
    return (1.0 - w)*hd + w*hs


def spacing_outer(r, hc):
    """Core/smoothstep law used beyond the n_bl-cell wall transition."""
    w = blend(r)
    hs = hc + (HOUT - hc)*(r - R_SPLIT)/(r_out - R_SPLIT)
    return (1.0 - w)*hc + w*hs


def build_bl(hc):
    """Rings with exactly n_bl geometric cells from h0 to hc, then core."""
    q = (hc/h0)**(1.0/n_bl)
    rad = [r_in]
    for k in range(n_bl):
        rad.append(rad[-1] + h0*q**k)
    while rad[-1] < r_out:
        h = spacing_outer(rad[-1], hc)
        if rad[-1] + h > r_out:
            h = r_out - rad[-1]
        rad.append(rad[-1] + h)
    return rad


def rings(hc):
    # ring count = integral of 1/h from r_in to r_out (trapezoid on a fine
    # uniform grid; hc only scales the flat part of the dense law)
    n = 4000
    d = (r_out - r_in)/n
    s = 0.0
    for i in range(n):
        ra = r_in + i*d
        s += 0.5*(1.0/spacing(ra, hc) + 1.0/spacing(ra + d, hc))*d
    return s


if n_bl > 0:
    if n_bl >= nr:
        raise SystemExit("n_bl must be smaller than nr")
    lo, hi = h0, 5.0e-2
    for _ in range(80):
        hc = 0.5*(lo + hi)
        if len(build_bl(hc)) > nr + 1:
            lo = hc
        else:
            hi = hc
    hc = hi
    radius = build_bl(hc)
    if len(radius) != nr + 1:
        raise SystemExit("cannot hit exactly %d rings with n_bl=%d" % (nr, n_bl))
else:
    lo, hi = 1.0e-4, 5.0e-2
    for _ in range(80):
        hc = 0.5*(lo + hi)
        if rings(hc) > nr:
            lo = hc
        else:
            hi = hc
    hc = 0.5*(lo + hi)

    #- Ring radii: integrate k(r) = int dr/h on a fine grid and invert.
    nGrid = 20000
    rGrid = [r_in + (r_out - r_in)*i/nGrid for i in range(nGrid + 1)]
    kGrid = [0.0]
    for i in range(nGrid):
        kGrid.append(kGrid[-1] + 0.5
                     * (1.0/spacing(rGrid[i], hc) + 1.0/spacing(rGrid[i + 1], hc))
                     * (r_out - r_in)/nGrid)
    kGrid[-1] = float(nr)
    radius = [0.0]*(nr + 1)
    radius[0], radius[nr] = r_in, r_out
    j = 0
    for ir in range(1, nr):
        target = float(ir)
        while kGrid[j + 1] < target:
            j += 1
        f = (target - kGrid[j])/(kGrid[j + 1] - kGrid[j])
        radius[ir] = rGrid[j] + f*(rGrid[j + 1] - rGrid[j])


def hAt(r):
    return spacing(r, hc)



nodes = []
for ir in range(nr + 1):
    r = radius[ir]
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

dr = [radius[i + 1] - radius[i] for i in range(nr)]
nIn = sum(1 for r in radius[1:] if r < R_SPLIT)
print("wrote %s: %d nodes, %d %s cells, %d boundary edges"
      % (out, len(nodes), len(cells), "triangular" if tri else "quad",
         len(edges)))
print("  law        : wall %.3g mm, cluster L=%.3g m, core %.3g mm, "
      "smoothstep (%.3f..%.3f m) to %.3g mm"
      % (1e3*dr[0], CLUSTER_L, 1e3*hc, BLEND_LO, BLEND_HI, 1e3*hAt(r_out)))
print("  rings      : %d inside r_split, %d outside; hc=%.3g mm"
      % (nIn, nr - nIn, 1e3*hc))
print("  spacing    : h_first=%.5g h_second=%.5g h_last=%.5g m; "
      "max growth %.4f / ring"
      % (dr[0], dr[1] if nr > 1 else 0.0, dr[-1],
         max(dr[i + 1]/dr[i] for i in range(nr - 1))))
