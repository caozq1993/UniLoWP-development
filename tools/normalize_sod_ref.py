#!/usr/bin/env python3
"""Normalise the Sod REF temperature tables to the solver's gas constant.

The shipped Sod REF tables (density/velocity/pressure/temperature) were
generated with R_ref = 0.5: their temperature column satisfies
T = 2 p / rho.  The solver runs the same non-dimensional Sod case with
R = 1, so the raw T column is twice the solver's temperature.  The correction
is a *unit* conversion, not a physical change: p and rho are identical.

This tool writes a companion file ``temperature_<suffix>_R1.txt`` with
T_R1 = 0.5 * T_raw, verifies that median(p / (rho T_R1)) ~ 1, and leaves the
raw reference files untouched.  compare_sod.py reads ONLY the ``_R1`` files,
so the comparison path contains no scaling operation.

Only directories whose measured R_ref lies in [0.48, 0.52] are converted.
The M20 cylinder tables (R_ref ~ 0.60, mixed UGKWP/UGKS sources) are rejected:
they are not a single-convention set and need re-digitisation instead.

Usage:
    python3 tools/normalize_sod_ref.py [REF_DIR ...]

With no arguments, every examples/*/REF directory is scanned.
"""
import glob
import os
import sys

import numpy as np


def _load(path):
    # Same reader as compare_sod.py: the tables carry a quoted "x" "y" header.
    return np.loadtxt(path, comments='"', ndmin=2)


def _sibling(refdir, stem, suffix):
    for name in os.listdir(refdir):
        low = name.lower()
        if not low.endswith(".txt"):
            continue
        if not low.startswith(stem + "_"):
            continue
        if low[len(stem) + 1:-4] == suffix.lower():
            return os.path.join(refdir, name)
    return None


def _rref(refdir, suffix, tfile):
    dfile = _sibling(refdir, "density", suffix)
    pfile = _sibling(refdir, "pressure", suffix)
    if dfile is None or pfile is None:
        return None
    t = _load(tfile)
    r = _load(dfile)
    p = _load(pfile)
    lo = max(t[:, 0].min(), r[:, 0].min(), p[:, 0].min())
    hi = min(t[:, 0].max(), r[:, 0].max(), p[:, 0].max())
    if not hi > lo:
        return None
    g = np.linspace(lo, hi, 200)
    tt = np.interp(g, t[:, 0], t[:, 1])
    rr = np.interp(g, r[:, 0], r[:, 1])
    pp = np.interp(g, p[:, 0], p[:, 1])
    m = (rr > 0) & (tt > 0)
    if not np.any(m):
        return None
    return float(np.median(pp[m] / (rr[m] * tt[m])),)


def main(argv):
    dirs = argv[1:] or sorted(glob.glob(
        os.path.join(os.path.dirname(__file__), "..", "examples", "*", "REF")))
    n_done = 0
    for refdir in dirs:
        if not os.path.isdir(refdir):
            print(f"[skip] {refdir}: not a directory")
            continue
        for name in sorted(os.listdir(refdir)):
            low = name.lower()
            if not (low.startswith("temperature_") and low.endswith(".txt")):
                continue
            if low.endswith("_r1.txt"):
                continue
            suffix = name[len("temperature_"):-4]
            path = os.path.join(refdir, name)
            rref = _rref(refdir, suffix, path)
            if rref is None:
                print(f"[skip] {path}: no matching density/pressure pair")
                continue
            if not (0.48 <= rref <= 0.52):
                print(f"[skip] {path}: R_ref={rref:.4f} is not the Sod "
                      f"R=0.5 convention")
                continue

            t = _load(path)
            tn = t.copy()
            tn[:, 1] *= 0.5
            out = os.path.join(refdir, name[:-4] + "_R1.txt")
            np.savetxt(out, tn, fmt="%.12e", header='"x"\t"y"', comments="")

            # Verify the written table is on the solver's R=1 convention.
            chk = _rref(refdir, suffix, out)
            print(f"[ok] {out}: R_ref(raw)={rref:.4f} -> "
                  f"R_check(R1)={chk:.4f} ({len(tn)} rows)")
            n_done += 1
    print(f"[done] wrote {n_done} normalised temperature tables")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
