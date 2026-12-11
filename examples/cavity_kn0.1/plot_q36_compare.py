"""Cavity Kn=0.1 (36x36, lid U=50 m/s): new-code results vs UGKWP REF.

The REF txt columns are (normalized coordinate, normalized velocity):
  u_ugkwp.txt  -> u/U_lid along the vertical centreline x = 0.5
  v_ugkwp.txt  -> v/U_lid along the horizontal centreline y = 0.5

Read:  output/cavity36_kn0.1_q36.h5        (instantaneous, final step)
       output/cavity36_kn0.1_q36_mean.h5   (time average, steadyAverage)
Write: figures/q36_centerlines.png, figures/q36_u.png, figures/q36_v.png,
       figures/q36_T.png, figures/q36_mach.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import wpd_io  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

ULID = 50.0

mean = os.path.join(HERE, "output/cavity36_kn0.1_q36_mean.h5")
inst = os.path.join(HERE, "output/cavity36_kn0.1_q36.h5")


def load(path):
    import h5py
    f = h5py.File(path, "r")
    c = f["Cells/Centers"][:]
    d = {k: f[f"Fields/{k}"][:] for k in ("rho", "u", "v", "T", "p")}
    f.close()
    return c, d


cm, dm = load(mean)
ci, di = load(inst)

x, y = cm[:, 0], cm[:, 1]

# ------------------------------------------------------------------
# 1. centreline profiles vs UGKWP
# ------------------------------------------------------------------
ref_u = np.loadtxt(os.path.join(HERE, "REF/u_ugkwp.txt"), skiprows=1)
ref_v = np.loadtxt(os.path.join(HERE, "REF/v_ugkwp.txt"), skiprows=1)

#- Centreline profiles from the ParaView plot-over-line CSV exports:
#-   u.csv  -> u along the vertical centreline x = 0.5 (y sweeps 0..1)
#-   v.csv  -> v along the horizontal centreline y = 0.5 (x sweeps 0..1)
def load_csv(path, col):
    a = np.genfromtxt(path, delimiter=",", names=True)
    #- u.csv varies along Points_1 (y), v.csv along Points_0 (x);
    #- ParaView repeats each sample row, keep the first occurrence
    c = a["Points_1"] if col == "u" else a["Points_0"]
    o = np.argsort(c)
    _, idx = np.unique(np.round(c[o], 8), return_index=True)
    return c[o][idx], a[col][o][idx]

ys, us = load_csv(os.path.join(HERE, "u.csv"), "u")
us = us/ULID
xs, vs = load_csv(os.path.join(HERE, "v.csv"), "v")
vs = vs/ULID

#- Wall endpoints: the probe's node-averaged piecewise-linear field clamps
#- at the boundary node, so the sub-cell Knudsen-layer rise inside the last
#- half cell is lost and the CSV endpoint lands on the first-cell value.
#- One-sided two-cell extrapolation from the nearest cell column recovers
#- the wall slip value (same treatment as cavity_uni_rerun_kn01_centerlines).
xu = np.sort(np.unique(np.round(x, 6)))
iu = np.argmin(np.abs(xu - 0.5))
mu = np.isclose(np.round(x, 6), xu[iu])
ou2 = np.argsort(y[mu])
uu2 = dm["u"][mu][ou2]
us[0] = (uu2[0] + (uu2[0] - uu2[1])*0.5)/ULID
us[-1] = (uu2[-1] + (uu2[-1] - uu2[-2])*0.5)/ULID
yv2 = np.sort(np.unique(np.round(y, 6)))
jv = np.argmin(np.abs(yv2 - 0.5))
mv = np.isclose(np.round(y, 6), yv2[jv])
ov2 = np.argsort(x[mv])
vv2 = dm["v"][mv][ov2]
vs[0] = (vv2[0] + (vv2[0] - vv2[1])*0.5)/ULID
vs[-1] = (vv2[-1] + (vv2[-1] - vv2[-2])*0.5)/ULID

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(ys, us, "-", lw=2.0, color="C3", label="u, UniLoWP (new, mean)")
ax.plot(xs, vs, "-", lw=2.0, color="C0", label="v, UniLoWP (new, mean)")
ax.plot(ref_u[:, 0], ref_u[:, 1], "^", color="k", ms=8, label="u, UGKWP")
ax.plot(ref_v[:, 0], ref_v[:, 1], "s", color="0.45", ms=8, label="v, UGKWP")
ax.set_xlabel("normalized coordinate", fontsize=16)
ax.set_ylabel("normalized velocity", fontsize=16)
ax.tick_params(labelsize=16)
ax.set_xlim(0, 1)
ax.set_ylim(-0.15, 0.7)
ax.grid(alpha=0.5)
ax.legend(fontsize=16, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q36_centerlines.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)
print("wrote figures/q36_centerlines.png")

# centreline rms deviation vs UGKWP points
iu = np.interp(ref_u[:, 0], ys, us)
iv = np.interp(ref_v[:, 0], xs, vs)
rms_u = np.sqrt(np.mean((iu - ref_u[:, 1])**2))
rms_v = np.sqrt(np.mean((iv - ref_v[:, 1])**2))
print(f"centreline rms deviation vs UGKWP: u {rms_u:.4f}, v {rms_v:.4f}"
      f"  (U_lid = 1)")

# ------------------------------------------------------------------
# 2. contour maps (time-averaged field)
# ------------------------------------------------------------------
tri = Triangulation(x, y)


def contour(ax, v, title, cmap="viridis", sym=False, levels=None):
    if sym:
        vm = np.nanmax(np.abs(v))
        t = ax.tripcolor(tri, v, shading="gouraud", cmap=cmap,
                         vmin=-vm, vmax=vm)
    elif levels is not None:
        t = ax.tricontourf(tri, v, levels=levels, cmap=cmap)
    else:
        t = ax.tripcolor(tri, v, shading="gouraud", cmap=cmap)
    ax.set_title(title, fontsize=15)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=13)
    ax.set_ylabel("y", fontsize=13)
    ax.tick_params(labelsize=12)
    plt.colorbar(t, ax=ax, shrink=0.9)


fig, axes = plt.subplots(2, 2, figsize=(15.5, 13))
lv = np.linspace(-0.12, 0.62, 26)
contour(axes[0, 0], dm["u"]/ULID, "u / U_lid (mean)", cmap="RdYlBu_r",
        levels=lv)
contour(axes[0, 1], dm["v"]/ULID, "v / U_lid (mean)", cmap="RdYlBu_r",
        levels=np.linspace(-0.16, 0.16, 23))
contour(axes[1, 0], dm["T"], "T (K, mean)")
sp = np.sqrt(dm["u"]**2 + dm["v"]**2)/ULID
contour(axes[1, 1], sp, "Ma (mean)")
fig.suptitle("Cavity Kn=0.1 36x36, lid U=50 m/s — time-averaged (new code)",
             fontsize=16)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q36_contours.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)
print("wrote figures/q36_contours.png")

#- individual u and v contour maps in the style of the rerun figures
for key, fname, levels, cmap in (
    ("u", "q36_u.png", np.linspace(-0.12, 0.62, 26), "RdYlBu_r"),
    ("v", "q36_v.png", np.linspace(-0.16, 0.16, 23), "RdYlBu_r"),
):
    fig, ax = plt.subplots(figsize=(9.5, 8))
    contour(ax, dm[key]/ULID, f"{key} / U_lid (mean)", cmap=cmap,
            levels=levels)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{fname}")

fig, ax = plt.subplots(figsize=(9.5, 8))
contour(ax, dm["T"], "T (K, mean)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q36_T.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote figures/q36_T.png")

fig, ax = plt.subplots(figsize=(9.5, 8))
contour(ax, sp, "Ma (mean)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q36_mach.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote figures/q36_mach.png")
