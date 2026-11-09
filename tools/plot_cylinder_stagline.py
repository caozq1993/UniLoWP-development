#!/usr/bin/env python3
"""Cylinder stagnation-line comparison in the Liu et al. (2018) Fig. 11 units.

    python3 tools/plot_cylinder_stagline.py CSV [CSV ...] --ref DIR
            [--out PNG] [--profile-csv PATH]
            [--R 0.01] [--rho 8.585e-6] [--T 273] [--Rgas 208.132]

The stagnation line is one mesh column (the azimuthal column nearest
theta = 180 deg).  Every radial cell of that column is plotted as delivered
by the solver: no binning, no averaging, no interpolation.

Normalisation (Liu, Zhu & Xu 2018, Sec. 4.3):
    x* = x/R_cyl,  rho* = rho/rho_inf,  T* = T/T_inf,
    u* = u_x/U_ref,  p* = p/(rho_inf U_ref^2),  U_ref = sqrt(2 R_gas T_inf)
The REF columns in <case>/REF are read exactly as shipped; they are never
scaled, renormalised or written.
"""
import argparse
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF_STEMS = {"rho": "density_norm_", "T": "temperature_norm_",
             "p": "pressure_norm_", "u": "vx_norm_"}

PANELS = (("rho", "Density", (-4.0, -1.0), (0.0, 25.0)),
          ("u", "X velocity", (-10.0, 0.0), (0.0, 20.0)),
          ("p", "Pressure", (-10.0, 0.0), (0.0, 250.0)),
          ("T", "Temperature", (-10.0, 0.0), (0.0, 100.0)))

MARKERS = {"UGKS": ("-", "k"), "UGKWP": ("o", "tab:red")}


def _load(path):
    a = np.loadtxt(path, comments='"', ndmin=2)
    o = np.argsort(a[:, 0])
    return a[o, 0], a[o, -1]


def load_ref(refdir):
    sets = {}
    for name in os.listdir(refdir):
        if not name.endswith(".txt"):
            continue
        for key, stem in REF_STEMS.items():
            if name.startswith(stem):
                suffix = name[len(stem):-4]
                sets.setdefault(suffix, {})[key] = os.path.join(refdir, name)
                break
    loaded = {}
    for suffix, files in sorted(sets.items(), key=lambda kv: kv[0].lower()):
        if all(key in files for key in REF_STEMS):
            loaded[suffix] = {key: _load(files[key]) for key in REF_STEMS}
        else:
            print(f"[warn] REF set '{suffix}': incomplete, skipped")
    if not loaded:
        raise SystemExit(f"{refdir}: no complete REF set found")
    return loaded


def report_raw(refs):
    for suffix, curves in refs.items():
        print(f"[ref ] set '{suffix}': raw columns, no conversion")
        for key in ("rho", "T", "p", "u"):
            x, y = curves[key]
            print(f"        {key:3s}: {x.size:3d} pts  "
                  f"x=[{x.min():8.3f},{x.max():8.3f}]  "
                  f"y=[{y.min():10.6g},{y.max():10.6g}]  "
                  f"first={y[0]:10.6g} last={y[-1]:10.6g}")


def check_my_state(csv, Rgas, tol=1e-6):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    ok = d["rho"] > 0
    rel = np.abs(d["p"][ok] - d["rho"][ok] * Rgas * d["T"][ok]) \
        / np.abs(d["p"][ok])
    return float(rel.max())


def column_profile(csv, target_deg, Rcyl, rho_inf, T_inf, Rgas):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    x, y = d["x"], d["y"]
    th = np.degrees(np.arctan2(y, x))
    th = np.where(th < 0.0, th + 360.0, th)
    cols = np.unique(np.round(th, 4))
    col = float(cols[np.argmin(np.abs(cols - target_deg))])
    sel = np.abs(th - col) < 1.0e-3
    if not np.any(sel):
        raise SystemExit(f"{csv}: no cell column at {target_deg:.3f} deg")
    U_ref = math.sqrt(2.0 * Rgas * T_inf)
    P_dyn = rho_inf * U_ref ** 2
    q = {"rho": d["rho"] / rho_inf,
         "u": d["u"] / U_ref,
         "p": d["p"] / P_dyn,
         "T": d["T"] / T_inf}
    o = np.argsort(x[sel])
    out = {"theta": col, "n": int(sel.sum()),
           "x": x[sel][o] / Rcyl,
           "r": np.hypot(x[sel], y[sel])[o] / Rcyl}
    for key in q:
        out[key] = q[key][sel][o]
    return out


def write_profile_csv(path, prof):
    head = "x_over_R,rho_star,ux_star,p_star,T_star"
    a = np.column_stack([prof["x"], prof["rho"], prof["u"],
                         prof["p"], prof["T"]])
    np.savetxt(path, a, delimiter=",", header=head, comments="")
    print(f"[data] wrote '{path}' ({a.shape[0]} cells, theta="
          f"{prof['theta']:.3f} deg, no binning)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="stagline.png")
    ap.add_argument("--profile-csv", default=None)
    ap.add_argument("--R", type=float, default=0.01)
    ap.add_argument("--rho", type=float, default=8.585e-6)
    ap.add_argument("--T", type=float, default=273.0)
    ap.add_argument("--Rgas", type=float, default=208.132)
    a = ap.parse_args()

    labels = (a.labels.split(",") if a.labels
              else [os.path.basename(c) for c in a.csvs])

    refs = load_ref(a.ref)
    report_raw(refs)
    for c in a.csvs:
        e = check_my_state(c, a.Rgas)
        print(f"[check] {os.path.basename(c)}: max|p-rho R T|/p = {e:.2e}")
        if e > 1e-6:
            raise SystemExit(f"{c}: p != rho R T, the CSV is not on the "
                             f"declared gas constant R={a.Rgas}")

    runs = [(lab, column_profile(c, 180.0, a.R, a.rho, a.T, a.Rgas))
            for lab, c in zip(labels, a.csvs)]
    if a.profile_csv:
        write_profile_csv(a.profile_csv, runs[0][1])

    for (lab, prof), csv in zip(runs, a.csvs):
        print(f"[line] {lab}: theta={prof['theta']:.3f} deg  "
              f"N={prof['n']}  x/R=[{prof['x'].min():.3f},"
              f"{prof['x'].max():.3f}]  r/R=[{prof['r'].min():.3f},"
              f"{prof['r'].max():.3f}]")
        mir = column_profile(csv, 360.0 - prof["theta"],
                             a.R, a.rho, a.T, a.Rgas)
        print(f"[mirr] theta={mir['theta']:.3f} deg  N={mir['n']}  "
              "max|q-q_mirror|/max|q|: "
              + "  ".join(f"{k} {np.max(np.abs(prof[k]-mir[k]))/np.max(np.abs(prof[k])):.4f}"
                          for k in ("rho", "u", "p", "T")))

    fig, ax = plt.subplots(2, 2, figsize=(9.0, 7.4))
    for Ax, (key, label, xlim, ylim) in zip(ax.ravel(), PANELS):
        for i, (lab, prof) in enumerate(runs):
            Ax.plot(prof["x"], prof[key], "-", color=f"C{i}", lw=1.5,
                    label=lab)
        for suffix, curves in refs.items():
            rx, rv = curves[key]
            sym, colour = MARKERS.get(suffix.upper(), ("o", "0.4"))
            if sym == "-":
                Ax.plot(rx, rv, "-", color=colour, lw=1.0,
                        label=f"{suffix} REF")
            else:
                Ax.plot(rx, rv, sym, ms=4.0, mfc="none", mec=colour,
                        label=f"{suffix} REF")
        Ax.set_xlim(xlim)
        Ax.set_ylim(ylim)
        Ax.set_xlabel("X", fontsize=9)
        Ax.set_ylabel(label, fontsize=9)
        Ax.tick_params(labelsize=8)
        Ax.grid(alpha=0.25)

    h, l = ax.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False,
               handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))

    for Ax, letter in zip(ax.ravel(), ("(a)", "(b)", "(c)", "(d)")):
        Ax.text(0.97, 0.02, letter, transform=Ax.transAxes,
                ha="right", va="bottom", fontsize=10)

    fig.suptitle("Cylinder M=20, Kn=1: stagnation line", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(a.out, dpi=170)
    print("saved", a.out)

    print(f"\n{'':18s}{'rho*':>9s}{'T*':>9s}{'p*':>10s}{'u*':>9s}")
    for lab, prof in runs:
        print(f"{lab[:18]:18s}"
              f"{prof['rho'].max():9.2f}{prof['T'].max():9.2f}"
              f"{prof['p'].max():10.2f}{prof['u'].max():9.2f}")
    for suffix, curves in refs.items():
        print(f"{suffix + ' REF':18s}"
              f"{curves['rho'][1].max():9.2f}{curves['T'][1].max():9.2f}"
              f"{curves['p'][1].max():10.2f}{curves['u'][1].max():9.2f}")


if __name__ == "__main__":
    main()
