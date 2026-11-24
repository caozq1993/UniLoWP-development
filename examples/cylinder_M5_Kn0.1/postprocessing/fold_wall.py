#!/usr/bin/env python3
"""Fold a wall-diagnostics CSV at the stagnation point (theta = 180 deg).

The solver writes one row per wall face per recorded angle; theta_deg is the
face angle measured from the upstream (+x) axis, so the stagnation point sits
at 180 deg.  Faces are mirrored about that axis and area-weighted, which is the
same estimator used for the sigma estimates in the paper comparison.

usage: fold_wall.py <wall.csv> [<wall.csv> ...]
"""

import csv
import sys

FIELDS = ("p_w", "p_w_wave", "p_w_part", "tau", "q_w", "q_w_wave", "q_w_part",
          "Tw", "Tghost", "rhoGhost", "eta", "a0")
BAND = 5.0  # degrees of half-width around the stagnation point


def fold(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise SystemExit(f"empty wall file: {path}")

    near = []
    for r in rows:
        th = float(r["theta_deg"]) % 360.0
        d = abs(180.0 - th)
        d = min(d, 360.0 - d)
        if d <= BAND:
            near.append((float(r["area"]), r))
    if not near:
        raise SystemExit(f"no faces within {BAND} deg of stagnation: {path}")

    wsum = sum(a for a, _ in near)
    out = {}
    for k in FIELDS:
        out[k] = sum(a * float(r[k]) for a, r in near) / wsum
    out["n_faces"] = len(near)
    out["area"] = wsum
    return out


def main():
    for path in sys.argv[1:]:
        o = fold(path)
        print(f"--- {path}")
        print(f"    faces={o['n_faces']}  area={o['area']:.6e}")
        print(f"    p_w      = {o['p_w']:10.4f} Pa"
              f"   (wave {o['p_w_wave']:9.3f} / part {o['p_w_part']:9.3f})")
        print(f"    q_w      = {o['q_w']:10.1f} W/m2"
              f"   (wave {o['q_w_wave']:9.1f} = {100 * o['q_w_wave'] / o['q_w']:5.1f}%"
              f" / part {o['q_w_part']:9.1f})")
        print(f"    |tau_w|  = {o['tau']:10.4f} Pa")
        print(f"    Tw={o['Tw']:.1f} K  Tghost={o['Tghost']:.1f} K"
              f"  rhoGhost={o['rhoGhost']:.6e} kg/m3")
        print(f"    eta={o['eta']:.4f}  a0={o['a0']:.4f}")


if __name__ == "__main__":
    main()
