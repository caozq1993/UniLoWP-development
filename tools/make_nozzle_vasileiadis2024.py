#!/usr/bin/env python3
"""
Vasileiadis & White (2024), Adv. Eng. Softw. 193:103669, Sec. 3.4
"Flow through a conical nozzle": 2-D (x,r) structured quad mesh.

Geometry from the paper (all lengths in mm):

    inlet radius           Rc = 8.3
    throat radius          Rt = 2.55
    exit radius            Rd = 21.0
    throat curvature       Rt/2 = 1.275   (meridional radius of the arc)
    convergent length      Lc = 10.0
    divergent length       Ld = 50.7
    outflow region         Lo = 10.75,  Ro = 29.0

The wall is the two lines tangent to the throat circle plus the arc between
them.  That construction closes the geometry exactly: the tangency points fall
at (-0.6526, 2.7300) and (+0.4375, 2.6272) mm, giving a 30.8 deg convergent
and a 20.1 deg divergent cone whose far ends reproduce Rc and Rd to <1e-12.

Mesh matching the paper:
    360 axial cells, uniform,   in the convergent part
    240 axial cells, geometric growth 15x towards the exit, in the divergent
    250 radial cells, uniform,  inside the nozzle (r = 0 .. R(x))
     15 x 250 cells in the outflow region below the lip (r = 0 .. 21)
     15 x 250 cells above the lip (r = 21 .. 29, growth 3x outwards)
  -> 157,500 quads (the paper quotes 154,500; the 2% gap is their block split)

Output is Gmsh 2.2 ASCII in METRES, ready for tools/make_wedge_from_2d.py.
Physical groups: inlet (left face), wall (nozzle contour), axis (r = 0),
outlet (the three open faces of the outflow region -> vacuum), domain (2-D).

usage:
  make_nozzle_vasileiadis2024.py OUT.msh [--quick] [--png FILE]
"""

import argparse
import math
import sys

import numpy as np

# ------------------------------------------------------------------ geometry
RC = 8.3          # mm, inlet radius
RT = 2.55         # mm, throat radius
RD = 21.0         # mm, exit radius
ARC = RT / 2.0    # mm, throat meridional curvature radius
LC = 10.0         # mm, convergent length
LD = 50.7         # mm, divergent length
LO = 10.75        # mm, outflow region length
RO = 29.0         # mm, outflow region radius

CX, CY = 0.0, RT + ARC          # throat-arc centre: the arc bottom is (0, RT)
P_IN = (-LC, RC)                # inlet lip
Q_OU = (LD, RD)                 # exit lip


def tangent_point(p):
    """Tangent point of the line from p to the throat circle, lower branch."""
    dx, dy = CX - p[0], CY - p[1]
    d = math.hypot(dx, dy)
    if d <= ARC:
        sys.exit("point %r lies inside the throat circle" % (p,))
    alpha = math.atan2(dy, dx)
    beta = math.acos(ARC / d)
    best = None
    for phi in (alpha + beta, alpha - beta):
        cand = (CX + ARC * math.cos(phi), CY + ARC * math.sin(phi))
        if best is None or cand[1] < best[1]:   # the branch nearer the axis
            best = cand
    return best


T1 = tangent_point(P_IN)        # upstream tangency
T2 = tangent_point(Q_OU)        # downstream tangency


def wall_radius(x):
    """Meridional wall radius R(x) in mm (single-valued, no overhang)."""
    if x <= T1[0]:
        t = (x - P_IN[0]) / (T1[0] - P_IN[0])
        return P_IN[1] + t * (T1[1] - P_IN[1])
    if x >= T2[0]:
        t = (x - T2[0]) / (Q_OU[0] - T2[0])
        return T2[1] + t * (Q_OU[1] - T2[1])
    s = ARC * ARC - x * x
    if s < 0.0:
        sys.exit("arc evaluation out of range at x=%g" % x)
    return CY - math.sqrt(s)


def axial_stations(n_conv, n_div, growth):
    """Convergent: uniform.  Divergent: geometric, finest at the throat."""
    xs = list(np.linspace(-LC, 0.0, n_conv + 1))
    rg = growth ** (1.0 / (n_div - 1))
    dx0 = LD * (rg - 1.0) / (rg ** n_div - 1.0)
    dx = dx0 * rg ** np.arange(n_div)
    x = 0.0
    for k in range(n_div):
        x += dx[k]
        xs.append(x)
    xs[-1] = LD                       # kill the round-off at the exit
    return xs


def write_msh(path, nodes, quads, lines, scale):
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n4\n")
        f.write('1 1 "inlet"\n')
        f.write('1 2 "wall"\n')
        f.write('1 3 "axis"\n')
        f.write('1 4 "outlet"\n')
        f.write("$EndPhysicalNames\n")
        f.write("$Nodes\n%d\n" % len(nodes))
        for i, (x, r) in enumerate(nodes):
            f.write("%d %.17g %.17g 0\n" % (i + 1, x * scale, r * scale))
        f.write("$EndNodes\n")
        f.write("$Elements\n%d\n" % (len(quads) + len(lines)))
        eid = 1
        for (a, b, c, d) in quads:
            f.write("%d 3 2 5 5 %d %d %d %d\n" % (eid, a, b, c, d))
            eid += 1
        for (phys, a, b) in lines:
            f.write("%d 1 2 %d %d %d %d\n" % (eid, phys, phys, a, b))
            eid += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true",
                    help="coarse mesh for a smoke test (~25k cells)")
    ap.add_argument("--png", default="")
    a = ap.parse_args()

    if a.quick:
        n_conv, n_div, nj, n_out = 150, 100, 100, 8
    else:
        n_conv, n_div, nj, n_out = 360, 240, 250, 15
    growth = 15.0                     # divergent axial expansion ratio
    growth_out = 3.0                  # above-the-lip radial expansion ratio

    xs = axial_stations(n_conv, n_div, growth)
    nz_i = len(xs)
    assert len(xs) == n_conv + n_div + 1

    nodes = []                        # (x, r) in mm
    def add(x, r):
        nodes.append((x, r))
        return len(nodes)

    # --- nozzle block: i = 0 .. nz_i-1, j = 0 .. nj -----------------------
    nz = [[0] * (nj + 1) for _ in range(nz_i)]
    for i, x in enumerate(xs):
        rw = wall_radius(x)
        if rw <= 0.0:
            sys.exit("non-positive wall radius at x=%g" % x)
        for j in range(nj + 1):
            nz[i][j] = add(x, rw * j / nj)

    # --- outflow block below the lip: r = 0 .. RD, 15 axial cells ---------
    #     k = 0 reuses the last nozzle station, so the interface is conformal
    low = [[0] * (nj + 1) for _ in range(n_out + 1)]
    for j in range(nj + 1):
        low[0][j] = nz[nz_i - 1][j]
    for k in range(1, n_out + 1):
        x = LD + LO * k / n_out
        for j in range(nj + 1):
            low[k][j] = add(x, RD * j / nj)

    # --- outflow block above the lip: r = RD .. RO, growth 3x -------------
    rg = growth_out ** (1.0 / (nj - 1))
    dr0 = (RO - RD) * (rg - 1.0) / (rg ** nj - 1.0)
    r_up = [RD]
    for k in range(nj):
        r_up.append(r_up[-1] + dr0 * rg ** k)
    r_up[-1] = RO
    up = [[0] * (nj + 1) for _ in range(n_out + 1)]
    for k in range(n_out + 1):
        up[k][0] = low[k][nj]         # share the lip node row
    for k in range(n_out + 1):
        x = LD + LO * k / n_out
        for j in range(1, nj + 1):
            up[k][j] = add(x, r_up[j])

    # --- elements ---------------------------------------------------------
    quads = []
    for i in range(nz_i - 1):
        for j in range(nj):
            quads.append((nz[i][j], nz[i + 1][j],
                          nz[i + 1][j + 1], nz[i][j + 1]))
    for k in range(n_out):
        for j in range(nj):
            quads.append((low[k][j], low[k + 1][j],
                          low[k + 1][j + 1], low[k][j + 1]))
    for k in range(n_out):
        for j in range(nj):
            quads.append((up[k][j], up[k + 1][j],
                          up[k + 1][j + 1], up[k][j + 1]))

    lines = []
    for j in range(nj):                                   # inlet (x = -Lc)
        lines.append((1, nz[0][j], nz[0][j + 1]))
    for i in range(nz_i - 1):                             # wall
        lines.append((2, nz[i + 1][nj], nz[i][nj]))
    for i in range(nz_i - 1):                             # axis, nozzle part
        lines.append((3, nz[i][0], nz[i + 1][0]))
    for k in range(n_out):                                # axis, outflow part
        lines.append((3, low[k][0], low[k + 1][0]))
    for j in range(nj):                                   # exit face, r<RD
        lines.append((4, low[n_out][j + 1], low[n_out][j]))
    for j in range(nj):                                   # exit face, r>RD
        lines.append((4, up[n_out][j + 1], up[n_out][j]))
    for k in range(n_out):                                # r = Ro
        lines.append((4, up[k][nj], up[k + 1][nj]))
    for j in range(nj):                                   # lip face x = Ld
        lines.append((4, up[0][j + 1], up[0][j]))

    write_msh(a.out, nodes, quads, lines, 1.0e-3)

    print("[geo] tangency  T1=(%.6f, %.6f)  T2=(%.6f, %.6f) mm" %
          (T1[0], T1[1], T2[0], T2[1]))
    print("[geo] cone halb-angles: convergent %.3f deg, divergent %.3f deg" %
          (math.degrees(math.atan2(RC - T1[1], T1[0] + LC)),
           math.degrees(math.atan2(RD - T2[1], LD - T2[0]))))
    print("[geo] R(-Lc)=%.9f  R(0)=%.9f  R(Ld)=%.9f  (target %.1f / %.2f / %.1f)"
          % (wall_radius(-LC), wall_radius(0.0), wall_radius(LD), RC, RT, RD))
    print("[geo] cells=%d  nodes=%d  (paper: 154,500)" % (len(quads), len(nodes)))
    print("[geo] dx: first %.6f mm, throat %.6f mm, exit %.6f mm" %
          (xs[1] - xs[0], xs[n_conv + 1] - xs[n_conv], xs[-1] - xs[-2]))

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for i in range(0, nz_i - 1, max(1, nz_i // 60)):
            ax.plot([xs[i], xs[i]], [0, wall_radius(xs[i])], "-",
                    color="0.75", lw=0.4)
        for j in range(0, nj + 1, max(1, nj // 25)):
            ax.plot([xs[0], xs[-1]], [wall_radius(xs[0]) * j / nj,
                                      wall_radius(xs[-1]) * j / nj],
                    "-", color="0.75", lw=0.4)
        xw = np.linspace(-LC, LD, 2000)
        ax.plot(xw, [wall_radius(x) for x in xw], "-", color="k", lw=1.6)
        ax.plot([LD, LD + LO], [RD, RD], "-", color="k", lw=1.6)
        ax.plot([LD, LD], [RD, RO], "-", color="k", lw=1.0)
        ax.plot([LD, LD + LO], [RO, RO], "-", color="C3", lw=1.4)
        ax.plot([LD + LO, LD + LO], [0, RO], "-", color="C3", lw=1.4)
        ax.axhline(0, color="C0", lw=0.8)
        ax.text(-LC / 2, RC + 1.2, "inlet", color="C0", fontsize=8)
        ax.text(-6, -2.6, "axis (symmetry)", color="C0", fontsize=8)
        ax.text(20, wall_radius(20) + 1.0, "wall (diffuse, Tw=300 K)",
                fontsize=8)
        ax.text(48, 26, "vacuum", color="C3", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("r (mm)")
        ax.set_title("Vasileiadis 2024 conical nozzle, %d x %d + %d x %d"
                     % (n_conv + n_div, nj, n_out, nj))
        fig.tight_layout()
        fig.savefig(a.png, dpi=150)
        print("[geo] wrote %s" % a.png)


if __name__ == "__main__":
    main()
