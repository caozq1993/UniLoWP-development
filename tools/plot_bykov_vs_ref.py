#!/usr/bin/env python3
"""Plot Bykov case-2 near-axis M and n/n0 against digitized paper data.

The digitized n-n0 file stores log10(n/n0)+1 (the PDF log axis was exported with
a +1 calibration offset).  The chamber value 1.008 therefore corresponds to
n/n0 = 10**(1.008-1) = 1.02, consistent with the paper's Fig. 3.  If the raw file
is later corrected, pass --no-log-offset to plot 10**logy directly.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DP = 1.0e-3
RGAS = 208.13
GAMMA = 5.0 / 3.0
T0 = 309.5
RHO0 = 0.104011046284


def load_ref_n(path, log_offset=1.0):
    """Read REF n/n0 and return LINEAR n/n0.

    The digitized file stores log10(n/n0) + log_offset (the PDF left axis is
    logarithmic and was exported with a +1 calibration).  The column header
    is checked so a raw linear file is also accepted:
      * header mentions "log" -> 10**(y - log_offset)
      * otherwise            -> y as-is (already linear)
    This is the ONLY place the REF density is converted; every plot below
    sees linear n/n0 and uses a log y-axis.
    """
    with open(path) as f:
        header = f.readline().lower()
    raw = np.loadtxt(path, skiprows=1)
    if "log" in header:
        return raw[:, 0], 10.0**(raw[:, 1] - log_offset), True
    return raw[:, 0], raw[:, 1], False


def sim_profile(path, xmin=-2.0, xmax=7.5, dx=0.05, rband=0.0):
    """Near-axis profile of a cell-centred CSV.

    The paper's Fig. 3 is an axis profile (r = 0); the wedge mesh starts at
    r = R_CORE = 12.5 um, so the best available proxy is the first radial cell
    row.  Two things matter for a fair comparison:

      * the band must stay below the first cell centre (~16-19 um), otherwise
        cells at 2-3 core radii pollute the value (the earlier version used
        50 um and a plain unweighted mean over the band);
      * the average must be area (r) weighted, not mass weighted - a
        mass-weighted average biases the value towards the dense side of any
        residual gradient across the band.
    """
    d = np.genfromtxt(path, delimiter=",", names=True)
    x = d["x"] / DP
    r = np.hypot(d["y"], d["z"]) / DP
    rho, T = d["rho"], d["T"]
    u, v, w = d["u"], d["v"], d["w"]

    xs, nn, mm, tt = [], [], [], []
    for x0 in np.arange(xmin, xmax + 0.5*dx, dx):
        sel = np.abs(x - x0) <= 0.5*dx
        if not np.any(sel):
            continue
        #- rband = 0: adapt to the local first radial row.  A fixed band is
        #- unsafe because the radial spacing grows with x (12.5 um at the
        #- throat, ~46 um at the lip), so a 20 um band silently drops the
        #- whole profile beyond a few diameters and np.interp then flat-lines.
        if rband > 0:
            sel = sel & (r <= rband)
        else:
            sel = sel & (r <= 1.05*r[sel].min())
        if not np.any(sel):
            continue
        wt = r[sel]                     # area weight of an axisymmetric ring
        ws = wt.sum()
        if not (ws > 0):
            continue
        um = np.sum(wt*u[sel])/ws
        vm = np.sum(wt*v[sel])/ws
        wm = np.sum(wt*w[sel])/ws
        Tm = np.sum(wt*T[sel])/ws
        rm = np.sum(wt*rho[sel])/ws
        xs.append(x0)
        nn.append(rm/RHO0)
        mm.append(np.sqrt(um*um + vm*vm + wm*wm)
                  / np.sqrt(GAMMA*RGAS*max(Tm, 1e-9)))
        tt.append(Tm/T0)
    return (np.asarray(xs), np.asarray(nn), np.asarray(mm),
            np.asarray(tt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-mean", required=True)
    ap.add_argument("--sim-mean-label", default="UGKWP, time mean")
    ap.add_argument("--sim-final", default=None)
    ap.add_argument("--sim-snapshots", default="",
                    help="comma-separated instantaneous snapshots to overlay")
    ap.add_argument("--snapshot-labels", default="",
                    help="comma-separated labels for --sim-snapshots")
    ap.add_argument("--ref-ma", required=True)
    ap.add_argument("--ref-n", required=True)
    ap.add_argument("--ref-t", default=None,
                    help="digitized T/T0 along the axis (adds a third panel)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-log-offset", action="store_true",
                    help="plot 10**logy instead of 10**(logy-1)")
    args = ap.parse_args()

    xm, nm, mm, tm = sim_profile(args.sim_mean)
    xf = nf = mf = tf = None
    if args.sim_final:
        xf, nf, mf, tf = sim_profile(args.sim_final)

    snaps = []
    if args.sim_snapshots:
        paths = [p for p in args.sim_snapshots.split(",") if p]
        labels = [s for s in args.snapshot_labels.split(",") if s]
        for k, path in enumerate(paths):
            xs, ns, ms, ts = sim_profile(path)
            label = labels[k] if k < len(labels) else f"snap{k+1}"
            snaps.append((label, xs, ns, ms, ts))

    ref_ma = np.loadtxt(args.ref_ma, skiprows=1)
    offset = 0.0 if args.no_log_offset else 1.0
    xn_ref, n_ref, ref_n_is_log = load_ref_n(args.ref_n, offset)

    nPanel = 3 if args.ref_t else 2
    figsize = (16.0, 4.4) if nPanel == 3 else (11.0, 4.4)
    fig, ax = plt.subplots(1, nPanel, figsize=figsize, sharex=True)

    ax[0].plot(ref_ma[:, 0], ref_ma[:, 1], "ks", ms=3.2, mfc="none",
               label="Bykov 2023, Fig. 3 (digitized)")
    cmap = plt.get_cmap("Blues")
    for k, (lab, xs, ns, ms, ts) in enumerate(snaps):
        c = cmap(0.35 + 0.5*k/max(1, len(snaps)-1))
        ax[0].plot(xs, ms, color=c, lw=0.9, label=lab)
        ax[1].semilogy(xs, ns, color=c, lw=0.9, label=lab)
        if nPanel == 3:
            ax[2].plot(xs, ts, color=c, lw=0.9, label=lab)
    ax[0].plot(xm, mm, color="tab:blue", lw=1.8,
               label=args.sim_mean_label)
    if mf is not None:
        ax[0].plot(xf, mf, color="tab:blue", lw=0.9, alpha=0.45,
                   label="UGKWP, t=1e-4 s")
    ax[0].set_ylabel(r"$M$")
    ax[0].set_xlabel(r"$X/d_p$")
    ax[0].set_xlim(-2.0, 7.5)
    ax[0].set_ylim(0.0, 5.0)
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left")

    ax[1].semilogy(xn_ref, n_ref, "ks", ms=3.2, mfc="none",
                   label="Bykov 2023, Fig. 3 (digitized)")
    ax[1].semilogy(xm, nm, color="tab:blue", lw=1.8,
                   label=args.sim_mean_label)
    ax[1].set_ylabel(r"$n/n_0$")
    ax[1].set_xlabel(r"$X/d_p$")
    ax[1].set_xlim(-2.0, 7.5)
    ax[1].set_ylim(2e-2, 2.0)
    ax[1].grid(alpha=0.3, which="both", ls=":")
    ax[1].legend(fontsize=8, loc="lower left")

    ref_t = None
    if nPanel == 3:
        ref_t = np.loadtxt(args.ref_t, skiprows=1)
        ax[2].plot(ref_t[:, 0], ref_t[:, 1], "ks", ms=3.2, mfc="none",
                   label="Bykov 2023, Fig. 3 (digitized)")
        ax[2].plot(xm, tm, color="tab:blue", lw=1.8,
                   label=args.sim_mean_label)
        ax[2].set_ylabel(r"$T/T_0$")
        ax[2].set_xlabel(r"$X/d_p$")
        ax[2].set_xlim(-2.0, 7.5)
        ax[2].set_ylim(0.0, 1.1)
        ax[2].grid(alpha=0.3)
        ax[2].legend(fontsize=8, loc="upper right")

    fig.suptitle("Bykov case 2: near-axis profiles (r < 0.05 $d_p$, no M smoothing)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=180)
    fig.savefig(args.out.replace(".png", ".pdf"))
    print("wrote", args.out)
    print("REF n/n0 is %s; converted with 10**(y-%g) for plotting"
          % ("log-axis data" if ref_n_is_log else "linear data", offset))

    #- Qualitative metrics at the paper's shock and exit.
    print("\n x/dp    M_ref   M_sim   n/n0_ref  n/n0_sim")
    for xx in [-1.0, 0.0, 1.0, 1.2, 1.4, 1.7, 2.0, 3.0, 5.0, 6.0, 6.8]:
        jm = np.argmin(np.abs(ref_ma[:, 0] - xx))
        jn = np.argmin(np.abs(xn_ref - xx))
        ks = np.argmin(np.abs(xm - xx))
        print(f"{xx:6.2f}  {ref_ma[jm, 1]:7.3f}  {mm[ks]:7.3f}  "
              f"{n_ref[jn]:9.4f}  {nm[ks]:9.4f}")

    if ref_t is not None:
        print("\n x/dp    T/T0_ref  T/T0_sim  M_ref  isentropic_T/T0")
        for xx in [-1.0, 0.0, 1.0, 1.2, 1.4, 1.7, 2.0, 3.0, 5.0, 6.0, 6.8]:
            jt = np.argmin(np.abs(ref_t[:, 0] - xx))
            jm = np.argmin(np.abs(ref_ma[:, 0] - xx))
            ks = np.argmin(np.abs(xm - xx))
            Mr = ref_ma[jm, 1]
            print(f"{xx:6.2f}  {ref_t[jt, 1]:8.3f}  {tm[ks]:8.3f}  "
                  f"{Mr:6.3f}  {1.0/(1.0+(GAMMA-1.0)/2.0*Mr*Mr):8.3f}")


if __name__ == "__main__":
    main()
