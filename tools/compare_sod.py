#!/usr/bin/env python3
"""Compare a PETSc UGKWP Sod profile with the paper REF tables (UGKS / UGKWP
10k particles) shipped in <case>/REF.  The exact Riemann solution is computed
only for the printed error table; by default it is not drawn in the figure.

Usage:
    python3 tools/compare_sod.py <case>/output/<file>.csv [--t 0.15] [--plot out.png]

The exact solution uses gamma = 1 + 2/nDOF = 5/3 and the same initial states as
ugkWpFoam/examples/sodKn1e-*: (rhoL,pL) = (1.0,1.0), (rhoR,pR) = (0.125,0.1).
The shipped REF temperature tables were written with R_ref = 0.5 (T = 2p/rho);
they are read from the companion ``temperature_<suffix>_R1.txt`` produced by
``tools/normalize_sod_ref.py``, so this comparison path applies NO scaling.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np

GAMMA = 5.0 / 3.0
RGAS = 1.0
RHO_L, P_L = 1.0, 1.0
RHO_R, P_R = 0.125, 0.1

FIELDS = ("rho", "u", "p", "T")
REF_FILES = {
    "rho": "density",
    "u": "velocity",
    "p": "pressure",
    "T": "temperature",
}
REF_LABELS = {
    "ugks": ("UGKS", "o", "tab:green"),
    "ugks10k": ("UGKS (10k)", "o", "tab:green"),
    "ugkwp": ("UGKWP", "^", "tab:orange"),
    "ugkwp10k": ("UGKWP (10k)", "^", "tab:orange"),
    "ugkwp10kparticles": ("UGKWP (10k)", "^", "tab:orange"),
}
REF_FALLBACK = (("REF", "s", "tab:purple"), ("REF-2", "D", "tab:brown"))


def analytic_sod(x, t, x0=0.0):
    gam = GAMMA
    uL = uR = 0.0
    aL = math.sqrt(gam * P_L / RHO_L)
    aR = math.sqrt(gam * P_R / RHO_R)
    gm1, gp1 = gam - 1.0, gam + 1.0

    def u_rarefaction(p):
        return uL + 2.0 * aL / gm1 * (1.0 - (p / P_L) ** (gm1 / (2.0 * gam)))

    def u_shock(p):
        return uR + (p - P_R) * math.sqrt(
            2.0 / (gp1 * RHO_R) / (p + gm1 / gp1 * P_R)
        )

    lo, hi = min(P_L, P_R), max(P_L, P_R)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if u_rarefaction(mid) - u_shock(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    ps = 0.5 * (lo + hi)
    us = u_rarefaction(ps)

    rho_sL = RHO_L * (ps / P_L) ** (1.0 / gam)
    rho_sR = RHO_R * (ps / P_R + gm1 / gp1) / (gm1 / gp1 * (ps / P_R) + 1.0)
    a_sL = aL * (ps / P_L) ** (gm1 / (2.0 * gam))
    S_shock = uR + aR * math.sqrt(gp1 / (2.0 * gam) * (ps / P_R) + gm1 / (2.0 * gam))

    xi = (x - x0) / t
    rho = np.empty_like(x)
    u = np.empty_like(x)
    p = np.empty_like(x)
    for n, s in enumerate(xi):
        if s <= -aL + uL:
            rho[n], u[n], p[n] = RHO_L, uL, P_L
        elif s < us - a_sL:
            uu = 2.0 / gp1 * (aL + (s - uL))
            aa = aL - 0.5 * gm1 * (uu - uL)
            rho[n] = RHO_L * (aa / aL) ** (2.0 / gm1)
            u[n] = uu
            p[n] = P_L * (rho[n] / RHO_L) ** gam
        elif s < us:
            rho[n], u[n], p[n] = rho_sL, us, ps
        elif s < S_shock:
            rho[n], u[n], p[n] = rho_sR, us, ps
        else:
            rho[n], u[n], p[n] = RHO_R, uR, P_R
    return {"rho": rho, "u": u, "p": p, "T": p / (rho * RGAS)}


def rel_errors(val, ref):
    l1 = np.mean(np.abs(val - ref)) / np.mean(np.abs(ref))
    l2 = np.sqrt(np.mean((val - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))
    return l1, l2


def read_ref(path):
    if not path.exists():
        return None
    return np.loadtxt(path, comments='"', ndmin=2)


def load_ref_sets(ref_dir):
    """Collect every REF set present, whatever the file-name spelling.

    The shipped tables use both ``<field>_ugks.txt`` and ``<field>_UGKS.txt``
    (and optional ``ugkwp_10kparticles`` siblings), so the suffix is matched
    case-insensitively and a set is kept only if all four fields exist.
    """
    if not ref_dir.is_dir():
        return []

    suffixes = None
    for key, stem in REF_FILES.items():
        found = set()
        for path in ref_dir.iterdir():
            name = path.name.lower()
            if not name.endswith(".txt"):
                continue
            if not name.startswith(stem + "_"):
                continue
            found.add(path.name[len(stem) + 1:-4])
        suffixes = found if suffixes is None else (suffixes & found)

    loaded = []
    for index, raw in enumerate(sorted(suffixes or (), key=str.lower)):
        curves = {}
        for key, stem in REF_FILES.items():
            path = None
            for cand in (f"{stem}_{raw}.txt", f"{stem}_{raw.upper()}.txt",
                         f"{stem}_{raw.lower()}.txt"):
                if (ref_dir / cand).exists():
                    path = ref_dir / cand
                    break
            if path is None:
                curves = None
                break
            if key == "T":
                #- REF tables use R_ref = 0.5; the _R1 sibling is already on
                #- the solver's R = 1 convention, so it is read as-is.
                r1 = path.with_name(path.stem + "_R1" + path.suffix)
                if not r1.exists():
                    raise SystemExit(
                        f"{r1} missing: run "
                        f"'python3 tools/normalize_sod_ref.py {ref_dir}' "
                        f"(REF temperature tables use R_ref = 0.5)"
                    )
                data = read_ref(r1)
            else:
                data = read_ref(path)
            curves[key] = (data[:, 0], data[:, 1])
        if curves is None:
            continue

        #- The set must be on the solver's R = 1 convention.  After the _R1
        #- normalisation p/(rho T) is 1 within the digitisation noise; a
        #- constant factor here means a stale/mixed REF table.
        lo = max(c[0].min() for c in curves.values())
        hi = min(c[0].max() for c in curves.values())
        if hi > lo:
            g = np.linspace(lo, hi, 50)
            rr = np.interp(g, curves["rho"][0], curves["rho"][1])
            pp = np.interp(g, curves["p"][0], curves["p"][1])
            tt = np.interp(g, curves["T"][0], curves["T"][1])
            m = (rr > 0) & (tt > 0)
            med = float(np.median(pp[m] / (rr[m] * tt[m])))
            if not (0.95 <= med <= 1.05):
                raise SystemExit(
                    f"REF set '{raw}': p/(rho T) = {med:.3f} after the _R1 "
                    f"normalisation (expected ~1); regenerate it with "
                    f"tools/normalize_sod_ref.py"
                )
        base = raw.lower().replace("_", "")
        label, marker, colour = REF_LABELS.get(
            base, REF_FALLBACK[index % len(REF_FALLBACK)]
        )
        loaded.append((label, marker, colour, curves))

    return loaded


def case_dir_from_csv(csv_path):
    p = Path(csv_path).resolve()
    if p.parent.name == "output":
        return p.parent.parent
    return p.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--t", type=float, default=0.15)
    ap.add_argument("--x0", type=float, default=0.0)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    d = np.genfromtxt(args.csv, delimiter=",", names=True)
    x = d["x"]
    val = {"rho": d["rho"], "u": d["u"], "p": d["p"], "T": d["T"]}
    exact = analytic_sod(x, args.t, args.x0)

    case_dir = case_dir_from_csv(args.csv)
    ref_sets = load_ref_sets(case_dir / "REF")

    print(f"[compare] {args.csv}")
    for key in FIELDS:
        l1, l2 = rel_errors(val[key], exact[key])
        print(f"[compare] {key:3s}  vs exact   L1 {l1:.4e}  L2 {l2:.4e}")
    for label, _, _, curves in ref_sets:
        for key in FIELDS:
            rx, ry = curves[key]
            rr = np.interp(x, rx, ry)
            l1, l2 = rel_errors(val[key], rr)
            print(f"[compare] {key:3s}  vs {label:11s} L1 {l1:.4e}  L2 {l2:.4e}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for ax, key in zip(axes.ravel(), FIELDS):
            ax.plot(x, val[key], "-", color="tab:red", lw=1.9,
                    label="WPD/PETSc (current)")
            for label, marker, colour, curves in ref_sets:
                rx, ry = curves[key]
                ax.plot(rx, ry, marker, mfc="none", mec=colour, ms=4.5,
                        alpha=0.7, label=f"REF {label}")
            ax.set_ylabel(key)
            ax.grid(alpha=0.3)
            ax.set_xlim(x.min(), x.max())
        axes[0][0].legend(fontsize=7)
        axes[0][0].set_title(
            f"Sod shock tube, t = {args.t:g}  ({case_dir.name})"
        )
        axes[1][0].set_xlabel("x")
        axes[1][1].set_xlabel("x")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=140)
        print(f"[compare] wrote {args.plot}")


if __name__ == "__main__":
    main()
