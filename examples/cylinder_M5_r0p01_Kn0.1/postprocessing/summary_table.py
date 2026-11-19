#!/usr/bin/env python3
"""Stagnation-point summary of the Ma = 5, Kn = 0.1 cylinder diagnostics.

For every case it reports, on the 180 deg wall face (mirrored, area weighted):
  p_w, |tau_w|, q_w and the wave/particle split, eta, and
  T_inc        -- the incident half-space temperature implied by the (p_w, q_w)
                  pair of a diffuse wall at Tw:
                      p = m G sqrt(pi R/2) (sqrt(T_inc) + sqrt(Tw))
                      q = 2 R G (T_inc - Tw)             (per unit mass)
                  which removes the number flux G and leaves one number that
                  can be compared with the reference solution directly.
  q_front      -- mean q_w over the windward arc 10..95 deg, relative to the
                  DUGKS tabulation (REF/heatFlux.txt).

usage: python3 summary_table.py
"""

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)

R = 208.132
TW = 273.0

CASES = [
    ("50x50      ", "output_50x50/cyl_m5_r0p01_kn01_wall.csv"),
    ("80x80 base ", "output/cyl_m5_r0p01_kn01_wall.csv"),
    ("A h_wall1e-4", "../cylinder_M5_r0p01_Kn0.1_hwall1e-4/output/cyl_m5_r0p01_kn01_h1e-4_wall.csv"),
    ("B Nr=3200  ", "../cylinder_M5_r0p01_Kn0.1_Nr3200/output/cyl_m5_r0p01_kn01_nr3200_wall.csv"),
    ("C 80x160   ", "../cylinder_M5_r0p01_Kn0.1_nt160/output/cyl_m5_r0p01_kn01_nt160_wall.csv"),
    ("D no O(h)  ", "../cylinder_M5_r0p01_Kn0.1_noWallCorr/output/cyl_m5_r0p01_kn01_nocorr_wall.csv"),
]


def load_ref(name):
    p = os.path.join(CASE, "REF", name)
    r = list(csv.reader(open(p), delimiter="\t"))[1:]
    return sorted((float(a), float(b)) for a, b in r)


def interp(rf, a):
    if not rf or a < rf[0][0] or a > rf[-1][0]:
        return None
    for i in range(len(rf) - 1):
        if rf[i][0] <= a <= rf[i + 1][0]:
            t = (a - rf[i][0]) / (rf[i + 1][0] - rf[i][0])
            return rf[i][1] + t * (rf[i + 1][1] - rf[i][1])
    return None


def fold(path, band):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        th = float(r["theta_deg"]) % 360.0
        d = abs(180.0 - th)
        d = min(d, 360.0 - d)
        if d <= band:
            out.setdefault(round(d, 3), []).append(r)
    res = []
    for d, rs in out.items():
        w = sum(float(r["area"]) for r in rs)
        g = {}
        for k in ("p_w", "q_w", "q_w_wave", "q_w_part", "tau", "eta", "a0"):
            g[k] = sum(float(r["area"]) * float(r[k]) for r in rs) / w
        res.append((d, g))
    return sorted(res)


def t_inc(p, q):
    """Solve q/p = 2R(T-Tw)/(sqrt(pi R/2)(sqrt(T)+sqrt(Tw)))."""
    target = q / p
    lo, hi = TW + 1e-9, 5.0e4
    c = 2.0 * R / math.sqrt(math.pi * R / 2.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        v = c * (mid - TW) / (math.sqrt(mid) + math.sqrt(TW))
        if v < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", default=None,
                    help="summarise this wall CSV instead of the built-in "
                         "case list")
    args = ap.parse_args()
    cases = [("current run ", args.wall)] if args.wall else CASES
    ref = load_ref("heatFlux.txt")
    print(f"{'case':12s} {'p_w':>7s} {'|tau|':>7s} {'q_w':>9s} {'wave%':>6s}"
          f" {'eta':>6s} {'T_inc':>7s} {'q_front':>8s}")
    for name, wall in cases:
        wp = os.path.join(CASE, wall)
        if not os.path.exists(wp):
            print(f"{name}  -- wall csv not available yet --")
            continue
        st = fold(wp, 5.0)
        w = sum(1.0 for _ in st)
        g = {}
        for k in ("p_w", "q_w", "q_w_wave", "q_w_part", "tau", "eta", "a0"):
            g[k] = sum(d[1][k] for d in st) / w
        qf, nf = 0.0, 0
        for d, gg in fold(wp, 95.0):
            if d < 10.0:
                continue
            rq = interp(ref, d)
            if rq:
                qf += 100.0 * (gg["q_w"] / rq - 1.0)
                nf += 1
        qf = qf / nf if nf else float("nan")
        print(f"{name:12s} {g['p_w']:7.2f} {g['tau']:7.3f} {g['q_w']:9.1f}"
              f" {100 * g['q_w_wave'] / g['q_w']:6.1f} {g['eta']:6.3f}"
              f" {t_inc(g['p_w'], g['q_w']):7.1f} {qf:7.1f}%")
    #- reference, same T_inc estimator
    for nm, f in (("DUGKS", "heatFlux.txt"), ("DSMC", "heatFlux_dsmc.txt")):
        fq = load_ref(f)
        fp = load_ref("pressure.txt" if nm == "DUGKS" else "pressure_dsmc.txt")
        fs = load_ref("shearstress.txt" if nm == "DUGKS" else "shearstress_dsmc.txt")
        qq = min(fq, key=lambda p: p[0])[1]
        pp = min(fp, key=lambda p: p[0])[1]
        ss = min(fs, key=lambda p: p[0])[1]
        print(f"{nm + ' ref':12s} {pp:7.2f} {ss:7.3f} {qq:9.1f}"
              f" {'--':>6s} {'--':>6s} {t_inc(pp, qq):7.1f}")


if __name__ == "__main__":
    main()
