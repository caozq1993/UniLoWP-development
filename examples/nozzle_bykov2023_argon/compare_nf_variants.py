#!/usr/bin/env python3
"""Numeric centreline comparison of baseline vs. variant runs (Bykov case 2).

Usage:
    python3 compare_nf_variants.py [prefix ...]      # default: nf_v2
    python3 compare_nf_variants.py nf_v2 nf_order2 nf_shakhov

For each `output/<prefix>_<step>.csv` (the last snapshot is used) the axial
centreline is averaged over r < 0.05 dp, |x - station| <= 0.05 dp, and
compared with the digitised DSMC reference in `REF/`:

    Ma      <- REF/Ma.txt        (direct value)
    T/T0    <- REF/T-T0.txt      (direct value)
    n/n0    <- REF/n-n0.txt      (linear n/n0; "log(y)" is just a column label)

The mismatch window of ../../docs/BYKOV2023_DEBUG_ANALYSIS.md 20.7 is x = 0.9-1.6 dp; its mean
absolute deviation is printed below the table.
"""

import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = 208.13
GAMMA = 5.0 / 3.0
RHO0 = 0.104011046284
T0 = 309.5

STATIONS = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00]
BAND = 0.05          # dp, both the radial and the axial sampling half-width
WINDOW = (0.9, 1.6)  # dp, the mismatch window of section 20.7


def last_snapshot(prefix):
    files = [f for f in glob.glob(os.path.join(HERE, "output", prefix + "_*.csv"))
             if not f.endswith("_wall.csv")]
    if not files:
        raise SystemExit("no output/%s_*.csv snapshot found" % prefix)
    return max(files, key=lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0]))


def read_snapshot(path):
    cols = {}
    with open(path) as fh:
        rd = csv.DictReader(fh)
        for k in ("x", "y", "rho", "u", "v", "w", "T"):
            cols[k] = []
        for row in rd:
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v) for k, v in cols.items()}


def read_ref(name):
    xs, ys = [], []
    with open(os.path.join(HERE, "REF", name)) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith('"'):
                continue
            a, b = line.split()
            xs.append(float(a))
            ys.append(float(b))
    return np.asarray(xs), np.asarray(ys)


def ref_values():
    xm, ma = read_ref("Ma.txt")
    xn, nn = read_ref("n-n0.txt")
    xt, tt = read_ref("T-T0.txt")
    ref = {}
    for x in STATIONS:
        ref[x] = (
            float(np.interp(x, xn, nn)),
            float(np.interp(x, xm, ma)),
            float(np.interp(x, xt, tt)),
        )
    return ref


def sample(x, r, rho, u, T, station):
    m = (np.abs(x - station) <= BAND) & (r <= BAND) & (T > 1.0)
    if not np.any(m):
        return None
    ma = np.mean(np.abs(u[m]) / np.sqrt(GAMMA * R * T[m]))
    return float(np.mean(rho[m]) / RHO0), float(ma), float(np.mean(T[m]) / T0)


def main():
    prefixes = sys.argv[1:] or ["nf_v2"]
    ref = ref_values()

    data = {}
    for p in prefixes:
        snap = last_snapshot(p)
        rows = read_snapshot(snap)
        x = rows["x"] * 1e3
        r = np.abs(rows["y"]) * 1e3   # single-layer wedge: r = y
        data[p] = (snap, [sample(x, r, rows["rho"], rows["u"], rows["T"], s) for s in STATIONS])

    head = "x/dp | REF  n/n0   Ma    T/T0 "
    for p in prefixes:
        head += "| %-13s n/n0   Ma    T/T0 " % p
    print(head)
    print("-" * len(head))
    for i, s in enumerate(STATIONS):
        n_ref, ma_ref, t_ref = ref[s]
        line = "%5.2f | %8.3f %6.3f %6.3f " % (s, n_ref, ma_ref, t_ref)
        for p in prefixes:
            v = data[p][1][i]
            line += "| %19s " % ("  --" if v is None else
                                 "%7.3f %6.3f %6.3f" % v)
        print(line)

    print("\nmismatch window x = %.1f-%.1f dp, mean |sim - REF| (Ma) / rel (n/n0):" % WINDOW)
    for p in prefixes:
        snap, vals = data[p]
        dma, dn = [], []
        for i, s in enumerate(STATIONS):
            if not (WINDOW[0] <= s <= WINDOW[1]) or vals[i] is None:
                continue
            n_ref, ma_ref, _ = ref[s]
            dn.append(abs(vals[i][0] - n_ref) / n_ref)
            dma.append(abs(vals[i][1] - ma_ref))
        print("  %-12s mean|dMa|=%6.3f  mean|dn/n0|=%5.1f%%   (%s)"
              % (p, np.mean(dma), 100.0 * np.mean(dn), os.path.basename(snap)))


if __name__ == "__main__":
    main()
