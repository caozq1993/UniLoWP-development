#!/usr/bin/env python3
"""Bykov (2023) case-2 argon nozzle: one figure per quantity vs digitised REF.

Usage:
    python3 postprocessing/plot_nozzle_ref.py [--csv output/<snap>.csv]

Figures are written to <case>/figures/ (mach.png, density.png,
temperature.png, velocity.png) -- one physical quantity per figure, as
requested; nothing is merged into a single multi-panel plot.

Normalisation (identical to REF/ and to plot_nf_profiles.py):
    x     = x_m * 1e3                     (nozzle diameter d_p = 1 mm)
    Ma    = |u| / sqrt(gamma R T)
    n/n0  = rho / RHO0                    RHO0 = 0.104011046284 kg/m^3
    T/T0  = T / T0                        T0   = 309.5 K
    u/a0  = |u| / sqrt(gamma R T0)

REF/n-n0.txt carries LINEAR n/n0 in its second column (the "log(y)" text is
only the extractor's default header): the chamber value is 1.013 and the
exit value 0.0525, consistent with Ma = 4.6 at the exit.  Pass
--n-log-offset 1 if a re-digitised log10-axis table is ever supplied.

Only the near-axis (r = 0) profile is compared, as in the paper's Fig. 3.
The band is adapted to the first radial cell row and is area (r) weighted,
so the growing radial spacing does not silently drop out outer stations.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DP = 1.0e-3
RGAS = 208.13
GAMMA = 5.0 / 3.0
T0 = 309.5
RHO0 = 0.104011046284
A0 = np.sqrt(GAMMA * RGAS * T0)

QUANTITIES = {
    "mach": ("Ma", r"$Ma$"),
    "density": ("n", r"$n/n_0$"),
    "temperature": ("T", r"$T/T_0$"),
    "velocity": ("u", r"$u/a_0$"),
}


def load_ref(path, log_offset=0.0):
    """Read a digitised REF table, returning linear values."""
    with open(path) as fh:
        header = fh.readline().lower()
    raw = np.loadtxt(path, skiprows=1, ndmin=2)
    if "log" in header and log_offset > 0.0:
        return raw[:, 0], 10.0 ** (raw[:, 1] - log_offset)
    return raw[:, 0], raw[:, 1]


def averaged_fields(paths):
    """Equal-weight average of consecutive snapshots in conserved variables.

    Averaging the primitives (T, u) is not conservative: with equal rho it is
    close, but the mass-weighted form is exact for a field that fluctuates by
    a few percent, so rho, rho*u and rho*E are averaged and the primitives
    re-derived.  The snapshots of one run are equally spaced in time, so equal
    weights equal a dt-weighted mean to first order.
    """
    acc = {"rho": 0.0, "mx": 0.0, "my": 0.0, "mz": 0.0, "rhoE": 0.0}
    base = None
    for p in paths:
        d = np.genfromtxt(p, delimiter=",", names=True)
        if base is None:
            base = d
            for k in acc:
                acc[k] = np.zeros(len(d["x"]))
        rho = d["rho"]
        eTot = (d["p"]/(GAMMA - 1.0)
                + 0.5*rho*(d["u"]**2 + d["v"]**2 + d["w"]**2))
        acc["rho"] += rho
        acc["mx"] += rho*d["u"]
        acc["my"] += rho*d["v"]
        acc["mz"] += rho*d["w"]
        acc["rhoE"] += eTot
    n = float(len(paths))
    rho = acc["rho"]/n
    u, v, w = acc["mx"]/n/rho, acc["my"]/n/rho, acc["mz"]/n/rho
    eInt = acc["rhoE"]/n/rho - 0.5*(u*u + v*v + w*w)
    out = {k: base[k] for k in ("x", "y", "z") if k in base.dtype.names}
    out.update(rho=rho, u=u, v=v, w=w, T=2.0*eInt/(3.0*RGAS))
    return out


def sim_profile(path, xmin=-2.0, xmax=7.0, dx=0.05, rband=0.0):
    """Near-axis profile of a cell-centred CSV (first radial row, r-weighted)."""
    d = (np.genfromtxt(path, delimiter=",", names=True)
         if not isinstance(path, dict) else path)
    x = d["x"] / DP
    hasZ = ("z" in d) if isinstance(d, dict) else ("z" in d.dtype.names)
    r = np.hypot(d["y"], d["z"]) / DP if hasZ else np.abs(d["y"]) / DP
    rho, T = d["rho"], d["T"]
    u, v, w = d["u"], d["v"], d["w"]

    xs, nn, mm, tt = [], [], [], []
    for x0 in np.arange(xmin, xmax + 0.5*dx, dx):
        sel = np.abs(x - x0) <= 0.5*dx
        if not np.any(sel):
            continue
        sel = sel & (r <= 1.05*r[sel].min()) if rband <= 0 else sel & (r <= rband)
        if not np.any(sel):
            continue
        wt = r[sel]
        ws = wt.sum()
        if not (ws > 0):
            continue
        um = np.sum(wt*u[sel]) / ws
        vm = np.sum(wt*v[sel]) / ws
        wm = np.sum(wt*w[sel]) / ws
        Tm = np.sum(wt*T[sel]) / ws
        rm = np.sum(wt*rho[sel]) / ws
        xs.append(x0)
        nn.append(rm / RHO0)
        mm.append(np.sqrt(um*um + vm*vm + wm*wm)
                  / np.sqrt(GAMMA*RGAS*max(Tm, 1e-9)))
        tt.append(Tm / T0)

    x = np.asarray(xs)
    n = np.asarray(nn)
    ma = np.asarray(mm)
    t = np.asarray(tt)
    #- |u|/a0 = Ma * sqrt(T/T0) because a = sqrt(gamma R T).
    ua = ma * np.sqrt(t)
    return x, n, ma, t, ua


def main():
    case = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--refdir", default=str(case / "REF"))
    ap.add_argument("--outdir", default=str(case / "figures"))
    ap.add_argument("--n-log-offset", type=float, default=0.0,
                    help="set to 1 for a log10(n/n0)+1 digitised table")
    ap.add_argument("--avg", type=int, default=1,
                    help="average the last N snapshots of the run "
                         "(conserved variables) before extracting the profile")
    ap.add_argument("--rband", type=float, default=0.0,
                    help="fixed radial band (x/dp); 0 follows the first cell row, "
                         "which leaves a single cell per station")
    args = ap.parse_args()

    if args.csv:
        csv_path = Path(args.csv)
    else:
        found = (case / "output").glob("*.csv")
        #- Newest file, not the last name: output/ may still hold an older
        #- run (a different output stem) whose snapshots sort later.
        found = [p for p in found if not p.name.endswith("_wall.csv")]
        if not found:
            raise SystemExit(f"no CSV under {case / 'output'}")
        csv_path = max(found, key=lambda p: p.stat().st_mtime)

    if args.avg > 1:
        stem = re.sub(r"_\d+\.csv$", "", csv_path.name)
        sibs = sorted(
            (p for p in csv_path.parent.glob(stem + "_*.csv")
             if re.search(r"_\d+\.csv$", p.name)),
            key=lambda p: int(re.search(r"_(\d+)\.csv$", p.name).group(1)))
        picks = sibs[-args.avg:]
        print(f"[plot] averaging {len(picks)} snapshots: "
              f"{picks[0].name} .. {picks[-1].name}")
        src = averaged_fields(picks)
    else:
        src = csv_path

    x, n, ma, tt, ua = sim_profile(src, rband=args.rband)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    refs = {
        "mach": ("Ma.txt", "o"),
        "density": ("n-n0.txt", "o"),
        "temperature": ("T-T0.txt", "o"),
        "velocity": ("v-a.txt", "o"),
    }
    sims = {"mach": ma, "density": n, "temperature": tt, "velocity": ua}
    logs = {"density": True}

    print(f"[plot] {csv_path}")
    for name, (col, ylabel) in QUANTITIES.items():
        ref_file, marker = refs[name]
        rx, ry = load_ref(Path(args.refdir) / ref_file,
                          args.n_log_offset if name == "density" else 0.0)
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=150)
        plotter = ax.semilogy if logs.get(name) else ax.plot
        plotter(rx, ry, marker, ms=3.2, mfc="none", mew=0.9, ls="none",
                color="0.25", label=f"Bykov 2023 (DSMC), REF/{ref_file}")
        plotter(x, sims[name], "-", color="tab:blue", lw=1.7, label="wpdMC")
        ax.set_xlabel(r"$x/d_p$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-2.0, 7.0)
        ax.set_title(f"{case.name}: {name}")
        ax.grid(alpha=0.3, which="both", ls=":")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        out = outdir / f"{name}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"[plot] wrote {out}")


if __name__ == "__main__":
    main()
