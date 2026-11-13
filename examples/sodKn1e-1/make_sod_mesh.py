#!/usr/bin/env python3
"""Generate the 1-D Sod strip as an nc x 1 quad mesh (Gmsh 2.2).

    python3 make_sod_mesh.py [nc] [outfile] [quad|tri]

x runs from -0.5 to 0.5, y from 0 to 0.01.  With "tri" every quad is split
along its diagonal b(i+1)-t(i), i.e. the strip becomes an nc x 2 triangular
mesh (2*nc triangles).  Physical groups match the sodKn1e-* input.conf:
1 left, 2 right, 3 bottom (symmetry), 4 top (symmetry), 5 domain.
"""
import sys

nc = int(sys.argv[1]) if len(sys.argv) > 1 else 200
out = sys.argv[2] if len(sys.argv) > 2 else "sod_%dx1.msh" % nc
tri = len(sys.argv) > 3 and sys.argv[3].lower().startswith("tri")
h = 0.01

# node ids: 1..nc+1 bottom (y=0), nc+2..2*(nc+1) top (y=h)
def nbot(i):
    return i + 1

def ntop(i):
    return (nc + 1) + i + 1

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
lines.append(str(2*(nc + 1)))
for i in range(nc + 1):
    lines.append("%d %.17g 0 0" % (nbot(i), -0.5 + i/nc))
for i in range(nc + 1):
    lines.append("%d %.17g %g 0" % (ntop(i), -0.5 + i/nc, h))
lines.append("$EndNodes")
lines.append("$Elements")
lines.append(str(2 + 2*nc + (2*nc if tri else nc)))
eid = 0
# left / right edges
eid += 1
lines.append("%d 1 2 1 1 %d %d" % (eid, nbot(0), ntop(0)))
eid += 1
lines.append("%d 1 2 2 1 %d %d" % (eid, nbot(nc), ntop(nc)))
# bottom / top symmetry edges
for i in range(nc):
    eid += 1
    lines.append("%d 1 2 3 1 %d %d" % (eid, nbot(i), nbot(i + 1)))
for i in range(nc):
    eid += 1
    lines.append("%d 1 2 4 1 %d %d" % (eid, ntop(i), ntop(i + 1)))
# cells: one quad per column, or its two triangles (diagonal b(i+1)-t(i))
for i in range(nc):
    if tri:
        eid += 1
        lines.append("%d 2 2 5 1 %d %d %d" %
                     (eid, nbot(i), nbot(i + 1), ntop(i)))
        eid += 1
        lines.append("%d 2 2 5 1 %d %d %d" %
                     (eid, nbot(i + 1), ntop(i + 1), ntop(i)))
    else:
        eid += 1
        lines.append("%d 3 2 5 1 %d %d %d %d" %
                     (eid, nbot(i), nbot(i + 1), ntop(i + 1), ntop(i)))
lines.append("$EndElements")

with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote %s (%d %s cells)" % (out, 2*nc if tri else nc,
                                  "triangular" if tri else "quad"))
