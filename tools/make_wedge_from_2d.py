#!/usr/bin/env python3
"""Revolve a 2-D (x,r) Gmsh quad mesh into a one-layer 3-D wedge.

The 2-D boundary line groups become 3-D boundary surfaces with the same
names/ids.  Two new cut-plane groups ``sym1`` and ``sym2`` are added, and
the extruded hex volume gets a new 3-D ``domain`` group.

This is the generic version of make_nozzle_li2024_wedge.py used for the
Bykov et al. (2023) 5-block nozzle.  The solver must be run with
``dim 3`` and the two cut planes mapped to ``wedge``.

usage:
  make_wedge_from_2d.py --input2d FILE --out FILE [--theta DEG]
                        [--ntheta N] [--theta0 DEG]
"""
import argparse
import math
import sys

import numpy as np


def read_msh2(path):
    lines = open(path).read().splitlines()
    names = {}      # id -> (dim, name)
    nodes = {}
    elems = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$PhysicalNames":
            n = int(lines[i + 1])
            for k in range(n):
                part = lines[i + 2 + k].split()
                names[int(part[1])] = (int(part[0]), part[2].strip('"'))
            i += n + 2
            continue
        if s == "$Nodes":
            n = int(lines[i + 1])
            for k in range(n):
                part = lines[i + 2 + k].split()
                nodes[int(part[0])] = (float(part[1]), float(part[2]))
            i += n + 2
            continue
        if s == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                part = [int(v) for v in lines[i + 2 + k].split()]
                etype, ntags = part[1], part[2]
                tags = part[3:3 + ntags]
                nds = part[3 + ntags:]
                elems.append((etype, tags[0], nds))
            i += n + 2
            continue
        i += 1
    return names, nodes, elems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input2d", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--theta", type=float, default=5.0)
    ap.add_argument("--ntheta", type=int, default=1)
    ap.add_argument("--theta0", type=float, default=-2.5,
                    help="first cut-plane angle (deg)")
    args = ap.parse_args()

    names2, nodes2, elems = read_msh2(args.input2d)
    #- Gmsh refinement writes 9-node quadratic quads (type 10); the four
    #- corner nodes are the ones needed for the linear wedge hexahedra.
    quads = [
        e[2][:4] if e[0] == 10 else e[2]
        for e in elems if e[0] in (3, 10)
    ]
    lines = [e for e in elems if e[0] == 1]
    if not quads or not lines:
        sys.exit("input MSH has no quad cells or boundary lines")

    #- Boundary line group ids actually present.
    side_ids = sorted({e[1] for e in lines})
    max_id = max(names2) if names2 else 0
    sym1_id = max_id + 1
    sym2_id = max_id + 2
    vol_id = max_id + 3
    domain_name = "domain"
    for pid, (dim, name) in names2.items():
        if dim == 2:
            domain_name = name
            break

    K = max(1, args.ntheta)
    dth = math.radians(args.theta) / K

    id3 = {}
    xyz = []
    for nid in sorted(nodes2):
        x, r = nodes2[nid]
        for l in range(K + 1):
            th = math.radians(args.theta0) + l * dth
            id3[(nid, l)] = len(xyz) + 1
            xyz.append((x, r * math.cos(th), r * math.sin(th)))

    def n3(nid, l):
        return id3[(nid, l)]

    hexes = []
    for q in quads:
        n0, n1, n2, n3v = q
        for l in range(K):
            hexes.append((
                n3(n0, l), n3(n1, l), n3(n2, l), n3(n3v, l),
                n3(n0, l + 1), n3(n1, l + 1), n3(n2, l + 1),
                n3(n3v, l + 1)))

    side = []
    for etype, phys, nds in lines:
        a, b = nds
        for l in range(K):
            side.append((phys, (n3(a, l), n3(b, l),
                                n3(b, l + 1), n3(a, l + 1))))

    cut1 = [(sym1_id, tuple(n3(n, 0) for n in q)) for q in quads]
    cut2 = [(sym2_id, tuple(n3(n, K) for n in q)) for q in quads]

    def tet_vol(p, i, j, k, l):
        a, b, c, d = (np.array(p[i]), np.array(p[j]),
                      np.array(p[k]), np.array(p[l]))
        return np.dot(b - a, np.cross(c - a, d - a)) / 6.0

    def hex_vol(h):
        p = [xyz[n - 1] for n in h]
        tets = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
                (0, 7, 4, 6), (0, 4, 5, 6))
        return sum(tet_vol(p, *t) for t in tets)

    vol0 = hex_vol(hexes[0])
    if vol0 < 0:
        hexes = [(h[4], h[5], h[6], h[7], h[0], h[1], h[2], h[3])
                 for h in hexes]
        vol0 = hex_vol(hexes[0])
    if not (vol0 > 0):
        sys.exit("degenerate first hex volume %g" % vol0)
    vols = [abs(hex_vol(h)) for h in hexes]

    outnames = [(2, pid, names2[pid][1]) for pid in side_ids]
    outnames += [(2, sym1_id, "sym1"), (2, sym2_id, "sym2"),
                 (3, vol_id, domain_name)]

    with open(args.out, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n%d\n" % len(outnames))
        for dim, pid, name in outnames:
            f.write('%d %d "%s"\n' % (dim, pid, name))
        f.write("$EndPhysicalNames\n")
        f.write("$Nodes\n%d\n" % len(xyz))
        for i, p in enumerate(xyz):
            f.write("%d %.17g %.17g %.17g\n" % (i + 1, p[0], p[1], p[2]))
        f.write("$EndNodes\n")
        faces = side + cut1 + cut2
        f.write("$Elements\n%d\n" % (len(hexes) + len(faces)))
        eid = 1
        for h in hexes:
            f.write("%d 5 2 %d %d %s\n" %
                    (eid, vol_id, vol_id, " ".join(str(n) for n in h)))
            eid += 1
        for phys, q in faces:
            f.write("%d 3 2 %d %d %s\n" %
                    (eid, phys, phys, " ".join(str(n) for n in q)))
            eid += 1
        f.write("$EndElements\n")

    by = {}
    for phys, q in faces:
        by[phys] = by.get(phys, 0) + 1
    print("[wedge] 2D nodes=%d quads=%d lines=%d" %
          (len(nodes2), len(quads), len(lines)))
    print("[wedge] 3D nodes=%d hexes=%d boundary quads=%d" %
          (len(xyz), len(hexes), len(faces)))
    print("[wedge] hex volume min/max=%.3e/%.3e m^3" %
          (min(vols), max(vols)))
    for pid, (dim, name) in sorted(names2.items()):
        if pid in by:
            print("[wedge] %-14s 2D id=%d -> 3D faces=%d" %
                  (name, pid, by[pid]))
    print("[wedge] sym1 id=%d faces=%d" % (sym1_id, by.get(sym1_id, 0)))
    print("[wedge] sym2 id=%d faces=%d" % (sym2_id, by.get(sym2_id, 0)))
    print("[wedge] %-14s 3D id=%d cells=%d" %
          (domain_name, vol_id, len(hexes)))
    print("[wedge] wrote %s" % args.out)


if __name__ == "__main__":
    main()
