#!/usr/bin/env python3
"""Generate the O-grid Gmsh 2.2 mesh for a circular cylinder in cross flow.

  cylinder radius r_in, outer radius r_out, nr radial x nt circumferential
  cells with geometric radial grading towards the wall (beta > 0 refines the
  first cell, beta = 0 is uniform), supersonic inlet on the upstream outer
  half (theta 90..270) and supersonic outlet on the downstream outer half.

  usage: make_cylinder_mesh.py nr nt out [r_in r_out beta]
"""
import math
import sys

nr = int(sys.argv[1]) if len(sys.argv) > 1 else 30
nt = int(sys.argv[2]) if len(sys.argv) > 2 else 60
out = sys.argv[3] if len(sys.argv) > 3 else "cylinder.msh"
r_in = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
r_out = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
beta = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0

def radius(ir):
    t = ir / nr
    if beta <= 0.0:
        return r_in + (r_out - r_in) * t
    return r_in + (r_out - r_in) * (math.exp(beta * t) - 1.0)         / (math.exp(beta) - 1.0)

nodes = []
for ir in range(nr + 1):
    r = radius(ir)
    for it in range(nt):
        th = 2.0 * math.pi * it / nt
        nodes.append((r * math.cos(th), r * math.sin(th), 0.0))

def nid(ir, it):
    return ir * nt + (it % nt) + 1

quads = []
edges = []
eid = 1
for ir in range(nr):
    for it in range(nt):
        quads.append((nid(ir, it), nid(ir + 1, it),
                      nid(ir + 1, it + 1), nid(ir, it + 1)))
        th_mid = 2.0 * math.pi * (it + 0.5) / nt
        # inner ring edge (on the cylinder)
        if ir == 0:
            edges.append((1, nid(0, it), nid(0, it + 1)))
        # outer ring edge (inlet/outlet split at theta = 90 and 270 deg)
        if ir == nr - 1:
            phys = 2 if (math.pi / 2.0 < th_mid < 3.0 * math.pi / 2.0) else 3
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
    f.write("$Elements\n%d\n" % (len(edges) + len(quads)))
    eid = 1
    for phys, a, b in edges:
        f.write("%d 1 2 %d %d %d %d\n" % (eid, phys, phys, a, b))
        eid += 1
    for q in quads:
        f.write("%d 3 2 4 4 %d %d %d %d\n" % ((eid,) + q))
        eid += 1
    f.write("$EndElements\n")

print("wrote %s: %d nodes, %d quads, %d boundary edges"
      % (out, len(nodes), len(quads), len(edges)))
