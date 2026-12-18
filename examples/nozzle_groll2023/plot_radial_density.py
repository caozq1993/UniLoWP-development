#!/usr/bin/env python3
"""Rothe B=590 nozzle: radial density at x/r*=18.7, UniLoWP vs REF.

Read:  output_rothe_groll/wedge2_mean.h5,
       REF/radialdensity_{DSMC,NS,exp}.txt
Write: figures/rothe_groll_radial_density.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / ".." / "tools"))
import wpd_io  # noqa: E402

REFDIR = HERE / "REF"
MEAN_H5 = HERE / "output_rothe_groll" / "wedge2_mean.h5"
R_STAR_MM = 2.55
R_ARC_MM = 1.275
THROAT_RC_MM = R_STAR_MM + R_ARC_MM
B2_MM = THROAT_RC_MM - R_ARC_MM / np.cos(np.radians(20.0))
DIV_TAN = np.tan(np.radians(20.0))
X_RADIAL_RS = 18.7


def load_digitized(name):
    path = REFDIR / name
    if not path.is_file():
        raise SystemExit(f"missing digitized reference file: {path}")
    a = np.genfromtxt(path, delimiter="\t", names=True, encoding="utf-8-sig")
    names = a.dtype.names
    return np.column_stack([a[names[0]], a[names[1]]])


def nozzle_wall_radius_mm(x_mm):
    return B2_MM + DIV_TAN * x_mm


def load_radial(h5_path):
    fields = wpd_io.load_fields(str(h5_path))
    r = np.hypot(fields["y"], fields["z"])
    x = fields["x"]
    columns = {}
    for i in range(len(fields)):
        key = round(float(x[i]), 12)
        columns.setdefault(key, []).append(i)
    keys = np.array(sorted(columns.keys()))
    center_idx = np.array([
        columns[k][int(np.argmin(r[columns[k]]))] for k in keys
    ], dtype=int)
    center_idx = center_idx[np.argsort(x[center_idx])]

    xt = X_RADIAL_RS * R_STAR_MM * 1.0e-3
    j = int(np.searchsorted(x[center_idx], xt)) - 1
    j = max(0, min(j, len(center_idx) - 2))
    x1, x2 = x[center_idx[j]], x[center_idx[j + 1]]
    alpha = (xt - x1) / (x2 - x1)

    def column(key):
        sel = np.asarray(columns[key], dtype=int)
        return sel[np.argsort(r[sel])]

    c1 = column(round(float(x1), 12))
    c2 = column(round(float(x2), 12))
    if len(c1) != len(c2):
        j = int(np.argmin(np.abs(x[center_idx] - xt)))
        x1 = x2 = x[center_idx[j]]
        alpha = 0.0
        c1 = c2 = column(round(float(x1), 12))

    r_rad = (1.0 - alpha) * r[c1] + alpha * r[c2]
    rho_rad = ((1.0 - alpha) * fields["rho"][c1]
               + alpha * fields["rho"][c2])
    rw_mm = nozzle_wall_radius_mm(xt * 1.0e3)
    return {
        "r_over_rw": r_rad / (rw_mm * 1.0e-3),
        "rho_ratio": rho_rad / rho_rad[0],
        "x_radial_rs": xt / (R_STAR_MM * 1.0e-3),
        "rw_radial_mm": rw_mm,
    }


def compare_points(sim_x, sim_y, ref):
    xr, yr = ref[:, 0], ref[:, 1]
    inside = ((xr >= sim_x.min()) & (xr <= sim_x.max())
              & np.isfinite(yr))
    xr, yr = xr[inside], yr[inside]
    pred = np.interp(xr, sim_x, sim_y)
    err = pred - yr
    rel_l2 = float(np.linalg.norm(err) / max(np.linalg.norm(yr), 1e-30))
    med = float(np.median(np.abs(pred / yr - 1.0)))
    return len(yr), rel_l2, med


def main():
    if not MEAN_H5.is_file():
        raise SystemExit(f"missing mean field: {MEAN_H5}")
    rad = load_radial(MEAN_H5)
    print("radial cut: x/r* = %.4f (x = %.4f mm, r_w = %.4f mm)"
          % (rad["x_radial_rs"], rad["x_radial_rs"] * R_STAR_MM,
             rad["rw_radial_mm"]))

    for src in ("DSMC", "NS", "exp"):
        ref = load_digitized(f"radialdensity_{src}.txt")
        n, l2, med = compare_points(
            rad["r_over_rw"], rad["rho_ratio"], ref)
        print("radialdensity vs %-4s: n=%2d rel-L2=%.4f median|rel|=%.4f"
              % (src, n, l2, med))

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=160)
    dsmc = load_digitized("radialdensity_DSMC.txt")
    ns = load_digitized("radialdensity_NS.txt")
    exp = load_digitized("radialdensity_exp.txt")
    ax.plot(dsmc[:, 0], dsmc[:, 1], ls="none", marker="o", ms=6.0,
            color="#8c8c00", alpha=0.95, label="DSMC (digitized)")
    ax.plot(ns[:, 0], ns[:, 1], ls="none", marker="s", ms=6.0,
            color="#2ca02c", label="NS (digitized)")
    ax.plot(exp[:, 0], exp[:, 1], ls="none", marker="x", ms=8.0, mew=1.8,
            color="#ff7f0e", label="Rothe Exp. (digitized)")
    ax.plot(rad["r_over_rw"], rad["rho_ratio"], color="#b2182b", lw=2.0,
            label="UniLoWP", zorder=10)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.1, 1.05)
    ax.set_xlabel(r"$r/r_w$", fontsize=16)
    ax.set_ylabel(r"$\rho/\rho_{\rm cl}$", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, ls=":", lw=0.7, alpha=0.55)
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    os.makedirs(HERE / "figures", exist_ok=True)
    out = HERE / "figures" / "rothe_groll_radial_density.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
