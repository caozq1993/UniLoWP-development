#!/usr/bin/env python3
"""Split a one-layer wedge hex mesh into a wedge prism mesh (Gmsh 2.2).

Each hexahedron of the input wedge is cut along the diagonal of its
cross-section quad into two triangular prisms; the two cut-plane quads
(``sym1``/``sym2``) are split the same way so the mesh stays conforming,
while the side quads -- which span the extrusion direction -- are unchanged.

usage:
  make_prism_from_wedge.py --input FILE --out FILE [--cut sym1,sym2]

Every physical group keeps its id and name, so a deck only has to point
``mesh.file`` at the new file.
"""
import argparse
import sys


def read_msh(path):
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
                nodes[int(part[0])] = tuple(float(v) for v in part[1:4])
            i += n + 2
            continue
        if s == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                part = [int(v) for v in lines[i + 2 + k].split()]
                etype, ntags = part[1], part[2]
                tags = part[3:3 + ntags]
                elems.append((etype, tags[0], part[3 + ntags:]))
            i += n + 2
            continue
        i += 1
    return names, nodes, elems


def tet_vol(p, i, j, k, l):
    a, b, c, d = p[i], p[j], p[k], p[l]
    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    w = (d[0] - a[0], d[1] - a[1], d[2] - a[2])
    return (u[0]*(v[1]*w[2] - v[2]*w[1])
            - u[1]*(v[0]*w[2] - v[2]*w[0])
            + u[2]*(v[0]*w[1] - v[1]*w[0]))/6.0


def prism_vol(p, pr):
    s = 0.0
    for t in ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)):
        s += tet_vol(p, pr[t[0]], pr[t[1]], pr[t[2]], pr[t[3]])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", default="sym1,sym2",
                    help="comma separated names of the cut-plane groups")
    args = ap.parse_args()

    names, nodes, elems = read_msh(args.input)
    cut = {n.strip() for n in args.cut.split(",") if n.strip()}
    cut_ids = {pid for pid, (dim, name) in names.items() if name in cut}

    hexes = [e for e in elems if e[0] == 5]
    quads = [e for e in elems if e[0] == 3]
    lines = [e for e in elems if e[0] == 1]
    if not hexes:
        sys.exit("input MSH has no hexahedra (gmsh type 5)")
    if not cut_ids:
        sys.exit("none of the cut groups %s is in the mesh" % sorted(cut))

    pos = {nid: i for i, nid in enumerate(sorted(nodes))}
    xyz = [nodes[nid] for nid in sorted(nodes)]

    prisms = []
    for _, phys, h in hexes:
        #- h = (bottom quad, top quad); split the quad along node 0-2.
        for pr in ((h[0], h[1], h[2], h[4], h[5], h[6]),
                   (h[0], h[2], h[3], h[4], h[6], h[7])):
            if prism_vol(xyz, [pos[n] for n in pr]) < 0:
                #- gmsh wants (tri 0,1,2), (tri 3,4,5) right-handed
                pr = (pr[0], pr[2], pr[1], pr[3], pr[5], pr[4])
            prisms.append((phys, pr))

    faces = []
    for etype, phys, nds in quads:
        if phys in cut_ids:
            a, b, c, d = nds
            faces.append((phys, (a, b, c)))
            faces.append((phys, (a, c, d)))
        else:
            faces.append((phys, tuple(nds)))

    out_names = [(names[pid][0], pid, names[pid][1]) for pid in sorted(names)]

    with open(args.out, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n%d\n" % len(out_names))
        for dim, pid, name in out_names:
            f.write('%d %d "%s"\n' % (dim, pid, name))
        f.write("$EndPhysicalNames\n")
        f.write("$Nodes\n%d\n" % len(xyz))
        for i, p in enumerate(xyz):
            f.write("%d %.17g %.17g %.17g\n" % (i + 1, p[0], p[1], p[2]))
        f.write("$EndNodes\n")
        f.write("$Elements\n%d\n"
                % (len(prisms) + len(faces) + len(lines)))
        eid = 1
        for phys, nds in prisms:
            f.write("%d 6 2 %d %d %s\n"
                    % (eid, phys, phys, " ".join(str(n) for n in nds)))
            eid += 1
        for phys, nds in faces:
            etype = 3 if len(nds) == 4 else 2
            f.write("%d %d 2 %d %d %s\n"
                    % (eid, etype, phys, phys,
                       " ".join(str(n) for n in nds)))
            eid += 1
        for _, phys, nds in lines:
            f.write("%d 1 2 %d %d %s\n"
                    % (eid, phys, phys, " ".join(str(n) for n in nds)))
            eid += 1
        f.write("$EndElements\n")

    vols = [prism_vol(xyz, [pos[n] for n in pr]) for _, pr in prisms]
    by = {}
    for phys, nds in faces:
        by[phys] = by.get(phys, 0) + 1
    nCut = sum(1 for e in quads if e[1] in cut_ids)
    print("[prism] hexes=%d -> prisms=%d" % (len(hexes), len(prisms)))
    print("[prism] nodes=%d faces=%d (%d cut quads -> %d triangles), lines=%d"
          % (len(xyz), len(faces), nCut, 2*nCut, len(lines)))
    print("[prism] prism volume min/max=%.3e/%.3e m^3"
          % (min(vols), max(vols)))
    for pid, (dim, name) in sorted(names.items()):
        if pid in by:
            print("[prism] %-19s (id %d) faces=%d"
                  % (name, pid, by[pid]))
    print("[prism] wrote %s" % args.out)


if __name__ == "__main__":
    main()
