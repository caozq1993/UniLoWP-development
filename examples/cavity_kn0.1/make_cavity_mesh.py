#!/usr/bin/env python3
"""Generate the lid-driven cavity mesh as 31 x 31 x 2 triangles (Gmsh 2.2).

    python3 make_cavity_mesh.py [beta] [outfile ...]

The paper (Zhu et al. 2019, Sec. III B) uses a wall-clustered grid: the cells
are denser next to the walls than in the middle of the cavity.  The node
positions are therefore stretched with the symmetric tanh mapping

    x(s) = 0.5 * (1 + tanh(beta*(2s-1)) / tanh(beta)),   s = j/31,

so that beta = 0 reproduces the uniform grid and larger beta clusters the
nodes at all four walls.  The default beta = 1.0 gives a first wall-normal
spacing of 0.579 * (1/31) and a centre spacing of 1.313 * (1/31), i.e. the
wall cells are 1.7x finer and the core cells 1.2x coarser than uniform
(the earlier beta = 0.6 grid gave 0.811 / 1.117).

    python3 make_cavity_mesh.py 1.0      # beta, then all three cases

Topology, node numbering (1 + i + 32*j) and element ordering are the same as
the original uniform cavity_21x21.msh, i.e. the solver input only has to name
the new mesh file.
Physical groups: 1 left, 2 right, 3 bottom, 4 top, 5 domain.
"""
import os
import sys

import numpy as np

BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
N = 31                                        # cells per direction
NP = N + 1                                    # nodes per direction

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ("cavity_kn0.1", "cavity_kn1", "cavity_kn10")
OUT = (sys.argv[2:] if len(sys.argv) > 2 else
       [os.path.join(os.path.dirname(HERE), c, "cavity_31x31.msh")
        for c in CASES])


def stretch(s):
    if BETA == 0.0:
        return s
    return 0.5*(1.0 + np.tanh(BETA*(2.0*s - 1.0))/np.tanh(BETA))


def node(i, j):
    return 1 + i + NP*j


def build():
    s = np.arange(NP)/float(N)
    p = stretch(s)

    lines = []
    lines.append("$MeshFormat")
    lines.append("2.2 0 8")
    lines.append("$EndMeshFormat")
    lines.append("$PhysicalNames")
    lines.append("5")
    lines.append('1 1 "left"')
    lines.append('1 2 "right"')
    lines.append('1 3 "bottom"')
    lines.append('1 4 "top"')
    lines.append('2 5 "domain"')
    lines.append("$EndPhysicalNames")
    lines.append("$Nodes")
    lines.append(str(NP*NP))
    for j in range(NP):
        for i in range(NP):
            lines.append("%d %.17g %.17g 0" % (node(i, j), p[i], p[j]))
    lines.append("$EndNodes")

    # left/right edges, then bottom/top edges, each pair interleaved so the
    # element list is identical to the original uniform mesh
    elems = []
    for j in range(N):
        elems.append((1, 1, node(0, j), node(0, j + 1)))
        elems.append((1, 2, node(N, j), node(N, j + 1)))
    for i in range(N):
        elems.append((1, 3, node(i, 0), node(i + 1, 0)))
        elems.append((1, 4, node(i, N), node(i + 1, N)))
    for j in range(N):
        for i in range(N):
            n00, n10 = node(i, j), node(i + 1, j)
            n01, n11 = node(i, j + 1), node(i + 1, j + 1)
            elems.append((2, 5, n00, n10, n11))
            elems.append((2, 5, n00, n11, n01))

    lines.append("$Elements")
    lines.append(str(len(elems)))
    for eid, e in enumerate(elems, start=1):
        lines.append("%d %d 2 %d 1 %s"
                     % (eid, e[0], e[1], " ".join(str(n) for n in e[2:])))
    lines.append("$EndElements")
    return "\n".join(lines) + "\n", p


def main():
    text, p = build()
    for out in OUT:
        with open(out, "w") as f:
            f.write(text)
        print("wrote %s" % out)
    print("beta        : %g" % BETA)
    print("first layer : %.6f  (%.4f x uniform)" % (p[1], p[1]*N))
    print("centre layer: %.6f  (%.4f x uniform)"
          % (p[N//2 + 1] - p[N//2], (p[N//2 + 1] - p[N//2])*N))


if __name__ == "__main__":
    main()
