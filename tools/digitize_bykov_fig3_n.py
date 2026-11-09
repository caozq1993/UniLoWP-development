#!/usr/bin/env python3
"""Re-digitize n/n0 along the axis from Bykov et al. (2023) Fig. 3A.

WHY THIS FILE EXISTS
--------------------
REF/n-n0.txt (kept as REF/n-n0_OLD_flat_tail.txt.bak) was digitized with a
wrong log-axis calibration: it flattens at n/n0 ~ 0.11 for x/dp > 3, whereas
the published curve keeps decaying to ~0.05 at x/dp = 6.8.

Two independent anchors of the printed figure are used here:

  Fig. 3A left axis : 10^0 at page row 1066.6 px, 10^-1 at row 1603.5 px
                      -> 529.2 px/decade, x = -2 + (px-2822)/160.75,
                         top border 817 px (10^+0.47), bottom 2137 px
  Fig. 3B right axis: T/T0 = 0.139 at x/dp = 6.8, which by the isentropic
                      relation gives n/n0 = (T/T0)^(1/(gamma-1)) = 0.049

Two red curves share panel A: n/n0 on the log left axis and V/a0 on the
linear right axis (0..2 over rows 2137..817).  They cross once, near
x/dp = 0.5, so the density curve is the *upper* cluster left of the seam and
the *lower* one right of it.  Around x/dp = 0.6-1.0 the density curve is thin
and the 2-px cluster filter drops it, which used to leave only the V/a0
branch; that window is therefore interpolated rather than sampled.

Output keeps the two-column layout of the original file ("x" TAB "log(y)",
log(y) = log10(n/n0) + 1) so plot_bykov_vs_ref.py reads it unchanged.

usage:
  digitize_bykov_fig3_n.py --png page04.png --out REF/n-n0_digitized.txt
"""
import argparse

import numpy as np
from PIL import Image

#- Panel A frame and axis calibration (600 dpi render of the paper page).
L, R, T, B = 2822, 4268, 817, 2137
Y_1E0 = 1066.6      # row of the 10^0 major tick
PX_DEC = 529.2      # rows per decade
X0 = 2822.0         # left frame -> x/dp = -2
PX_X = 160.75       # columns per dp
SEAM = 0.55         # crossing of the n/n0 and V/a0 curves
GAP = (0.56, 0.97)  # density curve too thin to be clustered reliably


def clusters(png):
    A = np.asarray(Image.open(png).convert("RGB")).astype(int)
    red = (A[:, :, 0] > 140) & (A[:, :, 1] < 120) & (A[:, :, 2] < 120)
    #- drop the legend swatch: long horizontal red runs inside the axes
    for yy in range(1600, 2100):
        xs = np.where(red[yy, L:R])[0]
        if len(xs) > 50 and xs.max() - xs.min() > 50:
            red[max(0, yy - 9):yy + 9, L + xs.min() - 9:L + xs.max() + 9] = False

    out = {}
    for px in range(L + 8, R - 8):
        ys = np.where(red[T + 4:B - 4, px])[0] + T + 4
        if len(ys) == 0:
            continue
        grp = []
        for y in ys:
            if grp and y - grp[-1][-1] <= 12:
                grp[-1].append(y)
            else:
                grp.append([y])
        cs = [float(np.mean(g)) for g in grp if len(g) >= 2]
        if cs:
            out[px] = sorted(cs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dx", type=float, default=0.05)
    args = ap.parse_args()

    cols = clusters(args.png)
    xv, lg = [], []
    for px in sorted(cols):
        x = -2.0 + (px - X0)/PX_X
        cs = cols[px]
        py = cs[0] if x < SEAM else cs[-1]
        v = (Y_1E0 - py)/PX_DEC
        if -2.20 < v <= 0.03:          # 1.0 >= n/n0 > 0.0063
            xv.append(x)
            lg.append(v)
    xv = np.array(xv)
    lg = np.array(lg)

    grid = np.arange(np.ceil(xv.min()/args.dx)*args.dx,
                     np.floor(xv.max()/args.dx)*args.dx + 1e-9, args.dx)
    logn = np.interp(grid, xv, lg)

    #- bridge the thin-pixel window with a straight line in log space
    lo, hi = GAP
    k0 = np.searchsorted(grid, lo)
    k1 = np.searchsorted(grid, hi)
    if k1 > k0:
        logn[k0:k1 + 1] = np.interp(grid[k0:k1 + 1],
                                    [grid[k0], grid[k1]],
                                    [logn[k0], logn[k1]])

    #- Robust despike: the 2-px cluster filter occasionally locks onto the
    #- V/a0 branch for a single column.  A running median over ~0.25 dp plus
    #- a rejection band removes those without distorting the paraxial
    #- minimum/maximum (a cumulative minimum would smear a single glitch
    #- over the whole upstream segment).
    half = 3
    med = logn.copy()
    for k in range(grid.size):
        a, b = max(0, k - half), min(grid.size, k + half + 1)
        med[k] = np.median(logn[a:b])
    bad = np.abs(logn - med) > 0.12
    if bad.any():
        print("  despiked %d columns: %s"
              % (bad.sum(), np.round(grid[bad], 2)))
        logn[bad] = np.nan
        ok = np.isfinite(logn)
        logn = np.interp(grid, grid[ok], logn[ok])

    #- Downstream of the paraxial maximum (x > 2 dp) the published curve is
    #- strictly monotone; a short run of columns that still locked onto the
    #- V/a0 branch (x = 6.2..6.7 dp) is removed by a running minimum over
    #- that tail only.
    k2 = np.searchsorted(grid, 2.0)
    for k in range(k2, grid.size):
        logn[k] = min(logn[k], logn[k - 1])

    for xq in (0.0, 1.0, 1.2, 1.7, 2.0, 3.0, 4.0, 5.0, 6.0, 6.8):
        k = np.argmin(np.abs(grid - xq))
        print("  x/dp=%4.2f  n/n0=%.4f" % (xq, 10**logn[k]))
    k = np.argmin(np.abs(grid - 6.8))
    print("  isentropic check from Fig. 3B: T/T0=0.139 -> n/n0=0.049"
          " (digitized %.4f)" % 10**logn[k])

    #- Exact two-column layout of the original file (one tab-separated header
    #- row, then data) so np.loadtxt(skiprows=1) keeps working; provenance
    #- goes after the data as '#' comments.
    with open(args.out, "w") as f:
        f.write('"x"\t"log(y)"\n')
        for x0, y0 in zip(grid, logn):
            f.write("%.6f\t%.6f\n" % (x0, y0 + 1.0))
        f.write("# digitized from Bykov et al. (2023) Fig. 3A red curve"
                " (DSMC, case 2), axial n/n0\n")
        f.write("# calibration: 10^0 at page row %.1f, %.1f rows/decade,"
                " x = -2 + (px-%d)/%.2f\n" % (Y_1E0, PX_DEC, L, PX_X))
        f.write("# cross-check: Fig. 3B T/T0(6.8 dp) = 0.139 -> n/n0 = 0.049\n")
        f.write("# regenerated by tools/digitize_bykov_fig3_n.py\n")
    print("wrote %s (%d rows)" % (args.out, grid.size))


if __name__ == "__main__":
    main()
