#!/usr/bin/env python3
"""Figure 8b of Sun et al. (2026): density and static temperature along two
streamlines of the nozzle plume.

usage: streamlines.py <case.csv> <out.png> [r1/Rt r2/Rt]

The two streamlines are released at the throat plane (Z = 0) at
r = 0.2 R_t and r = 0.6 R_t and integrated with RK4 through the masked
triangulation of the cell-centred field.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

csv, out = sys.argv[1], sys.argv[2]
frac = [float(v) for v in sys.argv[3:5]] or [0.2, 0.6]

d = np.loadtxt(csv, delimiter=",", skiprows=1)
x, r, rho, u, v, T = (d[:, i] for i in range(6))
R_GAS = 519.6
R_THROAT, R_EXIT = 0.002, 0.155
X_EXIT = 0.3


def wall(xx):
    out = np.empty_like(xx)
    conv = xx <= -0.002
    mid = (xx > -0.002) & (xx <= 0.0)
    div = xx > 0.0
    out[conv] = 0.002 + 0.008*(xx[conv] + 0.012)/0.01
    out[mid] = 0.002
    xd = np.minimum(xx[div], X_EXIT)
    #- Divergent wall: 0.7 m circular arc (Figure 3a, R_l).
    out[div] = -0.5268 + np.sqrt(np.maximum(0.49 - (xd - 0.4587)**2, 0.0))
    return out


#- The nozzle interior and the plume box are two blocks; build one
#- triangulation, mask the empty region above the nozzle body.
tri = mtri.Triangulation(x, r)
cx = x[tri.triangles].mean(axis=1)
cy = r[tri.triangles].mean(axis=1)
tri.set_mask((cx < X_EXIT) & (cy > wall(cx) + 1.0e-4) & (cy < 0.42))
iu = mtri.LinearTriInterpolator(tri, u)
iv = mtri.LinearTriInterpolator(tri, v)
ir = mtri.LinearTriInterpolator(tri, rho)
iT = mtri.LinearTriInterpolator(tri, T)


def inside(px, pr):
    if px < -0.0115 or px > 0.795:
        return False
    if pr < 0.0:
        return False
    if px < X_EXIT and wall(np.array([px]))[0] < pr < 0.42:
        return False
    return pr < 0.495


def trace(x0, r0, ds=0.001, nmax=4000):
    px, pr = x0, r0
    out = [(px, pr, float(ir(px, pr)), float(iT(px, pr)))]
    for _ in range(nmax):
        def vel(px_, pr_):
            uu, vv = iu(px_, pr_), iv(px_, pr_)
            if uu is np.ma.masked or vv is np.ma.masked:
                return 0.0, 0.0
            m = np.hypot(uu, vv)
            return (0.0, 0.0) if m < 1e-9 else (uu/m, vv/m)

        k1 = vel(px, pr)
        k2 = vel(px + 0.5*ds*k1[0], pr + 0.5*ds*k1[1])
        k3 = vel(px + 0.5*ds*k2[0], pr + 0.5*ds*k2[1])
        k4 = vel(px + ds*k3[0], pr + ds*k3[1])
        px += ds*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])/6.0
        pr += ds*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])/6.0
        if not inside(px, pr):
            break
        rr = float(ir(px, pr))
        tt = float(iT(px, pr))
        if np.ma.is_masked(rr) or np.ma.is_masked(tt):
            break
        out.append((px, pr, rr, tt))
    return np.array(out)


fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax2 = ax.twinx()
cols = ("tab:red", "tab:blue")
for k, f in enumerate(frac):
    s = trace(0.0, f*R_THROAT)
    ax.semilogy(s[:, 0], s[:, 2], "-", color=cols[k],
                lw=2 if k == 0 else 1.4, ls="-" if k == 0 else "--",
                label=r"$\rho$ (streamline%d)" % (k + 1))
    ax2.semilogy(s[:, 0], s[:, 3], "--", color=cols[k], lw=1.2,
                 label=r"T (streamline%d)" % (k + 1))
    print("streamline%d: %d points, Z=%.3f..%.3f, rho_end=%.2e, T_end=%.1f"
          % (k + 1, len(s), s[0, 0], s[-1, 0], s[-1, 2], s[-1, 3]))
ax.set_xlabel("Z (m)")
ax.set_ylabel(r"$\rho$ (kg/m$^3$)")
ax2.set_ylabel("T (K)")
ax.set_xlim(0.0, 0.8)
ax.grid(alpha=0.3)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=140)
print("wrote", out)
