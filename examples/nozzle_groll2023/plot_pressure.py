#!/usr/bin/env python3
"""Rothe B=590 nozzle: centreline pressure, UniLoWP vs digitized REF.

Read:  output_rothe_groll/wedge2_mean.h5,
       REF/pressure_{DSMC,NS,exp}.txt
Write: figures/rothe_groll_pressure.png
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
RHO0 = 0.0053182839173251135
T0 = 300.0
RGAS = 1.380649e-23 / 4.651782345e-26
P0 = RHO0 * RGAS * T0


def load_digitized(name):
    path = REFDIR / name
    if not path.is_file():
        raise SystemExit(f"missing digitized reference file: {path}")
    a = np.genfromtxt(path, delimiter="\t", names=True, encoding="utf-8-sig")
    names = a.dtype.names
    return np.column_stack([a[names[0]], a[names[1]]])


def load_profile(h5_path):
    fields = wpd_io.load_fields(str(h5_path))
    x = np.asarray(fields["x"])
    r = np.hypot(fields["y"], fields["z"])
    columns = {}
    for i in range(len(fields)):
        key = round(float(x[i]), 12)
        columns.setdefault(key, []).append(i)
    keys = sorted(columns.keys())
    idx = np.array([
        columns[k][int(np.argmin(r[columns[k]]))] for k in keys
    ], dtype=int)
    idx = idx[np.argsort(x[idx])]
    return {"x": x[idx], "p": np.asarray(fields["p"])[idx]}


def compare_points(sim_x, sim_y, ref):
    xr, yr = ref[:, 0], ref[:, 1]
    inside = ((xr >= sim_x.min()) & (xr <= sim_x.max())
              & np.isfinite(yr))
    xr, yr = xr[inside], yr[inside]
    pred = np.interp(xr, sim_x, sim_y)
    ok = (pred > 0) & (yr > 0)
    err = np.log10(pred[ok]) - np.log10(yr[ok])
    rms = float(np.sqrt(np.mean(err ** 2)))
    med = float(np.median(np.abs(pred[ok] / yr[ok] - 1.0)))
    return len(err), rms, med


def main():
    if not MEAN_H5.is_file():
        raise SystemExit(f"missing mean field: {MEAN_H5}")
    prof = load_profile(MEAN_H5)
    x_rs = prof["x"] / (R_STAR_MM * 1.0e-3)
    p_ratio = prof["p"] / P0

    for src in ("DSMC", "NS", "exp"):
        ref = load_digitized(f"pressure_{src}.txt")
        n, rms, med = compare_points(x_rs, p_ratio, ref)
        print("pressure vs %-4s: n=%2d log10-RMS=%.4f median|rel|=%.4f"
              % (src, n, rms, med))

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=160)
    dsmc = load_digitized("pressure_DSMC.txt")
    ns = load_digitized("pressure_NS.txt")
    exp = load_digitized("pressure_exp.txt")
    ax.plot(dsmc[:, 0], dsmc[:, 1], ls="none", marker="o", ms=6.0,
            color="#8c8c00", alpha=0.95, label="DSMC (digitized)")
    ax.plot(ns[:, 0], ns[:, 1], ls="none", marker="s", ms=6.0,
            color="#2ca02c", label="NS (digitized)")
    ax.plot(exp[:, 0], exp[:, 1], ls="none", marker="x", ms=8.0, mew=1.8,
            color="#ff7f0e", label="Rothe Exp. (digitized)")
    ax.semilogy(x_rs, p_ratio, color="#b2182b", lw=2.0,
                label="UniLoWP", zorder=10)
    ax.set_xlim(-8.0, 30.0)
    ax.set_ylim(1.0e-3, 1.1)
    ax.set_xlabel(r"$x/r_*$", fontsize=16)
    ax.set_ylabel(r"$p/p_0$", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, which="both", ls=":", lw=0.7, alpha=0.55)
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    os.makedirs(HERE / "figures", exist_ok=True)
    out = HERE / "figures" / "rothe_groll_pressure.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
