#!/usr/bin/env python3
"""Normal shock M=10: normalized velocity profile, UniLoWP vs digitized REF.

Read:  output/normal_shock_M10_nd_mean.h5, REF/velocity_Ma10.txt
Write: figures/normal_shock_M10_nd_velocity.png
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

REF_NAME = "velocity_Ma10.txt"
OUT_NAME = "normal_shock_M10_nd_velocity.png"
MACH = 10.0
GAMMA = 5.0 / 3.0
RHO1, T1, R = 1.0, 1.0, 1.0


def load_profile(path):
    f = wpd_io.load_fields(str(path))
    x = np.asarray(f["x"])
    xs = np.unique(np.round(x, 12))
    out = {"x": xs}
    for name in ("rho", "u", "T"):
        vals = np.asarray(f[name])
        out[name] = np.array([
            vals[np.abs(x - xv) < 1.0e-10].mean() for xv in xs
        ])
    return out


def main():
    h5_path = HERE / "output" / "normal_shock_M10_nd_mean.h5"
    if not h5_path.is_file():
        raise SystemExit(f"missing mean field: {h5_path}")
    prof = load_profile(h5_path)

    a1 = np.sqrt(GAMMA * R * T1)
    u1 = MACH * a1
    rho_ratio = ((GAMMA + 1.0) * MACH**2) / ((GAMMA - 1.0) * MACH**2 + 2.0)
    u2 = u1 / rho_ratio
    sim = (prof["u"] - u2) / (u1 - u2)

    ref = np.loadtxt(HERE / "REF" / REF_NAME, comments='"', ndmin=2)
    x = prof["x"]
    inside = (ref[:, 0] >= x.min()) & (ref[:, 0] <= x.max())
    err = np.interp(ref[inside, 0], x, sim) - ref[inside, 1]
    print(f"velocity: median={np.median(np.abs(err)):.4f} "
          f"rel-L2={np.linalg.norm(err)/np.linalg.norm(ref[inside, 1]):.4f} "
          f"max={np.max(np.abs(err)):.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=160)
    ax.plot(x, sim, "-", color="#b2182b", lw=1.6, label="UniLoWP")
    ax.plot(ref[:, 0], ref[:, 1], "s", ms=6.0, ls="none", color="#2166ac",
            label="Reference")
    ax.set_xlabel(r"$x$", fontsize=16)
    ax.set_ylabel("Normalized velocity", fontsize=16)
    ax.set_xlim(-25.0, 25.0)
    ax.set_ylim(-0.06, 1.08)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=14)
    fig.tight_layout()
    os.makedirs(HERE / "figures", exist_ok=True)
    out = HERE / "figures" / OUT_NAME
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
