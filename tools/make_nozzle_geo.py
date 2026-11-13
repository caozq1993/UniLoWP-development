#!/usr/bin/env python3
"""Full Bykov (2023) case-2 computational domain as an UNSTRUCTURED quad mesh.

Geometry per the paper's Fig. 1 (lengths in throat diameters, dp = 1 mm):
    chamber  x in [-2, 0]      r in [0, 1.35]
    cone     x in [ 0, 6]      r_wall = 0.5 + 1.3 x / 6
    window   x in [ 6, 12]     r in [ 0, 4]           (Le = 6, He = 4)
i.e. the axial domain ends at x = 12 dp and the outer boundary sits at
r = 4 dp, as drawn in Fig. 1.  Boundary names 1..8 follow the paper.
The hollow core r < 12.5 um is excluded so the axisymmetric r-weight never
vanishes.

Unlike the earlier block generators there is no block structure and no shared
radial distribution: one analytic size field sets the refinement, so the wall,
the axis and the nozzle can each be refined independently.  Gmsh recombines
the triangulation to quadrilaterals (required by the one-layer wedge
extrusion), then make_wedge_from_2d.py revolves it into the 3-D mesh.

usage:  make_nozzle_geo.py OUT.msh [h_axis h_far [LE HE [h_wall [h_throat]]]]

LE and HE (in throat diameters) select the downstream jet window; the Fig. 1
domain is LE=6, HE=4 (x up to 12 dp, r up to 4 dp).

h_wall (mm, default 0 = off) adds an anisotropic-free wall-normal refinement
by making the isotropic size field small near the wall polyline
chamberTop/chamberEndStep/coneWall inside x in [-0.3, 2.5] dp.  With h_wall =
0.006 and G_WALL = 0.10 (mm per mm of wall distance) the first layer is 6 um
and the size reaches the axis value h_axis at d = 0.24 mm, i.e. about 20
layers inside a 0.44 mm band -- enough to resolve delta* ~ 60 um at Re* = 830
(the h_axis = 0.03 mesh had only 2 cells there).

h_throat (mm, default 0 = off) refines the axis band behind the throat,
x in [-0.05, 1.85] dp and r < 0.20 dp: the 90 deg corner expansion fan and
the first wave cell (x = 1.0-1.5 dp) must be resolved on the throat scale
(../docs/BYKOV2023_DEBUG_ANALYSIS.md section 27).  With h_throat = 0.0035 and G_T = 0.10 the band
keeps 3.5 um cells and blends into h_axis 0.03 mm at d = 0.27 mm.

h_core (mm, default 0 = off) refines the whole core of the expansion section,
x in [-0.1, 2.4] dp and r < 0.9 dp, with the same size everywhere in that box
and a 0.09 mm/mm linear blend back to h_axis over the following 0.31 mm.  The
axial wave system of the paper's Fig. 3 (density/temperature trough at
x = 1.2 dp, recovery at 1.7 dp) spans only ~0.5 dp, i.e. 11 cells at the
50 um base size; h_core = 0.022 mm doubles that and, because it stays coarser
than the 30 um wall band's first layer (A/perimeter 2.8e-6 m vs 3.4e-6 m),
leaves dt essentially unchanged.
"""
import sys

import gmsh

R_CORE = 0.0125
L0, H0 = 2.0, 1.35
LN, RT, RE = 6.0, 0.5, 1.8
LE = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
HE = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0

#- size field (mm): fine near the axis and through the nozzle, graded in both
#- directions outside it.  A single expression is used because a min() of two
#- one-directional fields leaves the whole 338 mm axis band at the fine size,
#- which produced 600k cells instead of ~20k.
H_AX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.025
H_FAR = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
H_WALL = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
H_THROAT = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
H_CORE = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
RECOMB = int(sys.argv[9]) if len(sys.argv) > 9 else 2
R_AX = 0.7          # the axis band keeps H_AX out to this radius
X_NOZ = LN + LE + 1.0   # the axial growth starts past the jet window
G_AX = 0.06         # radial growth, mm of size per mm of radius
G_X = 0.03          # axial growth
G_WALL = 0.10       # wall-normal growth, mm of size per mm of wall distance

out = sys.argv[1] if len(sys.argv) > 1 else "nozzle_full.msh"

#- All geometry is written in metres (the solver works in SI); the constants
#- above stay in millimetres for readability.
SC = 1.0e-3

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("bykov_case2_full")
geo = gmsh.model.geo


def pt(x, r):
    return geo.addPoint(x, r, 0.0, 1.0)


A, A2 = pt(-L0, R_CORE), pt(-L0, H0)
B2, C = pt(0.0, H0), pt(0.0, RT)
D, E = pt(LN, RE), pt(LN, HE)
F, G = pt(LN + LE, HE), pt(LN + LE, R_CORE)

edges = [
    ("chamberInlet", geo.addLine(A, A2)),
    ("chamberTop", geo.addLine(A2, B2)),
    ("chamberEndStep", geo.addLine(B2, C)),
    ("coneWall", geo.addLine(C, D)),
    ("exitPlate", geo.addLine(D, E)),
    ("ambientOuter", geo.addLine(E, F)),
    ("ambientEnd", geo.addLine(F, G)),
    ("axis", geo.addLine(G, A)),
]
loop = geo.addCurveLoop([tag for _, tag in edges])
surf = geo.addPlaneSurface([loop])
geo.synchronize()

for i, (name, tag) in enumerate(edges, start=1):
    pid = gmsh.model.addPhysicalGroup(1, [tag])
    gmsh.model.setPhysicalName(1, pid, name)
pid = gmsh.model.addPhysicalGroup(2, [surf])
gmsh.model.setPhysicalName(2, pid, "domain")

size = ("min(%g, %g+%g*max(0,y-%g)+%g*max(0,x-%g))"
        % (H_FAR, H_AX, G_AX, R_AX, G_X, X_NOZ))
if H_WALL > 0.0:
    #- Exact point-to-segment distance to the wall polyline, as the minimum of
    #- three clamped forms (the clamp makes the "foot" fall on the segment end
    #- when the point is outside the segment's span):
    #-   coneWall   C(0, 0.5) -> D(6, 1.8)
    #-   endStep    B2(0, 1.35) -> C(0, 0.5)
    #-   chamberTop A2(-2, 1.35) -> B2(0, 1.35)
    #- The axial gate switches the refinement off outside [-0.3, 2.5] dp so the
    #- chamber walls and the exit plate keep the coarse size.
    SLOPE = (RE - RT) / LN
    dcone = ("sqrt((x-min(max(x,0),%g))^2+(y-(%g+%g*min(max(x,0),%g)))^2)"
             % (LN, RT, SLOPE, LN))
    dstep = ("sqrt(x^2+(y-min(max(y,%g),%g))^2)" % (RT, H0))
    dtop  = ("sqrt((x-min(max(x,%g),0))^2+(y-%g)^2)" % (-L0, H0))
    hwall = ("%g+%g*min(%s,min(%s,%s))+2.0*max(0,x-2.5)+2.0*max(0,-0.3-x)"
             % (H_WALL, G_WALL, dcone, dstep, dtop))
    size = "min(%s, %s)" % (size, hwall)
if H_THROAT > 0.0:
    #- Distance to the throat + expansion-fan axis box (x in [-0.05, 1.85],
    #- r < 0.20 dp); the clamped squared terms give the box distance and the
    #- band grows into the surrounding h_axis field after ~0.27 mm.
    T_X0, T_X1, T_Y1, G_T = -0.05, 1.85, 0.20, 0.10
    G_FAN_R = 0.03      # radial grading inside the band, mm of size per mm r
    d2 = ("(max(0,%g-x)*max(0,%g-x)"
          "+max(0,x-%g)*max(0,x-%g)"
          "+max(0,y-%g)*max(0,y-%g))" % (T_X0, T_X0, T_X1, T_X1, T_Y1, T_Y1))
    hthroat = "%g+%g*min(y,%g)+%g*sqrt(%s)" % (
        H_THROAT, G_FAN_R, T_Y1, G_T, d2)
    size = "min(%s, %s)" % (size, hthroat)
if H_CORE > 0.0:
    #- Isotropic refinement box over the expansion-section core.  The clamped
    #- squared terms give the distance to the box x in [C_X0, C_X1],
    #- y <= C_Y1, and G_CORE grows the size back to H_AX 0.56 mm outside it.
    #- The growth is deliberately gentle: a steep ramp puts a kink in the size
    #- field, and because the prism cut doubles every quad's skewness, a kink
    #- at x = C_X1 produced slivers with a 6 um altitude that halved dt.
    C_X0, C_X1, C_Y1, G_CORE = -0.1, 2.4, 0.9, 0.05
    dx = "max(0,%g-x)+max(0,x-%g)" % (C_X0, C_X1)
    hcore = "%g+%g*(%s+max(0,y-%g))" % (H_CORE, G_CORE, dx, C_Y1)
    size = "min(%s, %s)" % (size, hcore)
fld = gmsh.model.mesh.field.add("MathEval")
gmsh.model.mesh.field.setString(fld, "F", size)
gmsh.model.mesh.field.setAsBackgroundMesh(fld)

gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeMax", H_FAR)
gmsh.option.setNumber("Mesh.RecombineAll", 1)
#- 2 = "simple full-quad": guarantees an all-quad mesh and stays fast on
#- meshes of this size (blossom-based full-quad takes minutes here).
#- 0 = blossom full-quad: slower, but it is the only recombination that keeps
#- the corner of a graded size field from collapsing into slivers -- the
#- prism cut doubles every quad's skewness into one thin triangle, and dt is
#- set by the thinnest one.
gmsh.option.setNumber("Mesh.RecombinationAlgorithm", RECOMB)
gmsh.option.setNumber("Mesh.RecombineOptimizeTopology", 1)

gmsh.model.mesh.generate(2)

types, tags, _ = gmsh.model.mesh.getElements(2)
kinds = {int(t): len(tag) for t, tag in zip(types, tags)}
nNodes = len(gmsh.model.mesh.getNodes()[0])
print("2-D elements:", kinds, " nodes:", nNodes)
if set(kinds) != {3}:
    sys.exit("the mesh is not all-quadrilateral (Gmsh could not fully "
             "recombine); the wedge extrusion needs pure quads")

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write(out)
gmsh.finalize()

#- The mesh is built in millimetres (Gmsh handles that scale well; asking it
#- to mesh directly in metres with 25 um cells stalls).  Rescale the ASCII
#- MSH 2.2 node block to SI units afterwards.
lines = open(out).read().splitlines()
if lines[0] != "$MeshFormat":
    sys.exit("unexpected MSH header")
try:
    i = lines.index("$Nodes")
except ValueError:
    sys.exit("no $Nodes block")
n = int(lines[i + 1])
for k in range(n):
    p = lines[i + 2 + k].split()
    lines[i + 2 + k] = "%s %.17g %.17g %.17g" % (
        p[0], float(p[1])*SC, float(p[2])*SC, float(p[3])*SC)
open(out, "w").write("\n".join(lines) + "\n")

print("wrote", out, "(nodes rescaled to metres)")
