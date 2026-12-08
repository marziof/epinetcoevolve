#!/usr/bin/env python3
"""rho_map.py: (rho, beta) phase diagram of the closure along the ray s = rho * s_system.

Multiplying all four s by the same factor is exactly the rho axis (eta = gamma = 1), so for a fixed system
(direction in s-space) this shows how beta_c, the saddle-node beta_sn and the Hopf edges move as rewiring gets
faster/slower. Vertical dash-dot line = the rho at which that system is actually simulated.

    python rho_map.py                       # S1 S2 S3 S4, 160 rho values in [1e-3, 1e2]
    python rho_map.py S2 S4 --n 80 --lo 1e-2 --hi 1e1
    python rho_map.py --cut 0.003           # replot with another bistability cut (uses cached .npz)
Same folder as region_map.py and ode_mapper.py.  Outputs rho_map_<S>.{npz,png} and rho_map_all.png.
Check printed per system: closed-form beta_c(rho) = (1 + rho*S_d) / (p + rho*s_d0) vs the numerical beta_c.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import region_map as rm   # run_cells, BETA_CAP

# (s_c0, s_c1, s_d0, s_d1), rho of the system as simulated
SYSTEMS = {"S1": ((0.95, 0.05, 0.05, 0.95), 1.0),
           "S2": ((0.056, 0.412, 1.424, 0.291), 0.1),
           "S3": ((1.0, 0.0, 0.0, 1.0), 1.0),     # pure homophily: concordant connect, discordant disconnect (beta_c = 1 + rho)
           "S4": ((0.056, 0.013, 0.003, 4.176), 0.63)}


def beta_c_formula(s, rho):
    sc0, sc1, sd0, sd1 = s
    Sc, Sd = sc0 + sc1, sd0 + sd1
    return (1 + rho * Sd) / (sc0 / Sc + rho * sd0)


def get_data(name, rhos, jobs, recompute, outdir):
    path = os.path.join(outdir, f"rho_map_{name}.npz")
    if os.path.exists(path) and not recompute:
        z = np.load(path)
        if len(z["rhos"]) == len(rhos) and np.allclose(z["rhos"], rhos):
            print(f"  loaded {path}")
            return {k: z[k] for k in z.files}
    s, _ = SYSTEMS[name]
    print(f"  computing {name}: {len(rhos)} rho values")
    res = rm.run_cells([tuple(r * v for v in s) for r in rhos], jobs)
    res["rhos"] = rhos
    np.savez(path, **res)
    return res


def spans(mask, x):
    """Intervals of x where mask is True, as text."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            out.append(f"[{x[start]:.3g}, {x[end]:.3g}]")
            start = None
    return " ".join(out) if out else "none"


def draw(ax, name, d, cut):
    s, rho_sys = SYSTEMS[name]
    x = d["rhos"]
    ok = d["ok"] > 0.5
    back = (d["backward"] > 0.5) & ok & ~np.isnan(d["beta_sn"])
    wide = back & (d["rel_width"] > cut)
    hopf = (d["hopf"] > 0.5) & ok & ~np.isnan(d["hopf_lo"])
    bc, bsn, lo, hi = d["beta_c"], d["beta_sn"], d["hopf_lo"], d["hopf_hi"]
    fin = np.concatenate([bc[ok & np.isfinite(bc)], hi[hopf]])
    ymin, ymax = 1.0, min(rm.BETA_CAP, 1.4 * np.nanmax(fin)) if fin.size else 10.0
    bc0 = np.where(ok & np.isfinite(bc), bc, np.nan)
    floor = np.where(back, bsn, bc0)
    g = np.isfinite(floor)
    gb = np.isfinite(bc0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.fill_between(x, ymin, np.where(g, floor, ymin), where=g, color="#EDEDED", lw=0)
    ax.fill_between(x, np.where(back, bsn, ymin), np.where(back, bc0, ymin), where=back, color="#CFE3F2", lw=0)
    ax.fill_between(x, np.where(wide, bsn, ymin), np.where(wide, bc0, ymin), where=wide, color="#0072B2", alpha=0.55, lw=0)
    ax.fill_between(x, np.where(gb, bc0, ymax), ymax, where=gb, color="#FFF4D6", lw=0)
    ax.fill_between(x, np.where(hopf, lo, ymin), np.where(hopf, hi, ymin), where=hopf, color="#009E73", alpha=0.5, lw=0)
    ax.plot(x, bc0, "k-", lw=1.4)
    ax.plot(x, np.where(back, bsn, np.nan), "k--", lw=1.2)
    ax.plot(x, np.where(hopf, lo, np.nan), color="#00674d", ls=":", lw=1.4)
    ax.plot(x, np.where(hopf, hi, np.nan), color="#00674d", ls=":", lw=1.4)
    ax.axvline(rho_sys, color="gray", lw=0.9, ls="-.")
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"$\rho$"); ax.set_ylabel(r"$\beta/\gamma$")
    ax.set_title(f"{name}: s = {s}", fontsize=9)
    return back, wide, hopf, ok


HANDLES = [Patch(facecolor="#EDEDED", edgecolor="gray", label="disease-free only"),
           Patch(facecolor="#CFE3F2", edgecolor="gray", label="bistable, narrow (window <= cut)"),
           Patch(facecolor="#0072B2", alpha=0.55, label="bistable (window > cut)"),
           Patch(facecolor="#FFF4D6", edgecolor="gray", label="stable endemic only"),
           Patch(facecolor="#009E73", alpha=0.5, label="Hopf: unstable focus"),
           plt.Line2D([], [], color="k", ls="-", label=r"$\beta_c$"),
           plt.Line2D([], [], color="k", ls="--", label=r"$\beta_{sn}$"),
           plt.Line2D([], [], color="#00674d", ls=":", label="Hopf edges"),
           plt.Line2D([], [], color="gray", ls="-.", label=r"$\rho$ of the simulated system")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--lo", type=float, default=1e-3)
    ap.add_argument("--hi", type=float, default=1e2)
    ap.add_argument("--cut", type=float, default=0.01)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    rhos = np.geomspace(a.lo, a.hi, a.n)
    data = {}
    for name in a.systems:
        d = get_data(name, rhos, a.jobs, a.recompute, a.outdir)
        data[name] = d
        ok = d["ok"] > 0.5
        formula = np.array([beta_c_formula(SYSTEMS[name][0], r) for r in rhos])
        dev = np.nanmax(np.abs(d["beta_c"][ok] - formula[ok]) / formula[ok])
        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        back, wide, hopf, _ = draw(ax, name, d, a.cut)
        ax.legend(handles=HANDLES, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.outdir, f"rho_map_{name}.png"), dpi=150)
        plt.close(fig)
        print(f"{name}: points ok {int(ok.sum())}/{ok.size} | max rel dev numeric vs closed-form beta_c = {dev:.2e}")
        print(f"   backward for rho in {spans(back, rhos)}")
        print(f"   bistable (> cut) for rho in {spans(wide, rhos)}")
        print(f"   Hopf for rho in {spans(hopf, rhos)}")
    if len(data) > 1:
        n = len(data)
        fig, axs = plt.subplots(-(-n // 2), 2, figsize=(11, 4.4 * (-(-n // 2))), squeeze=False)
        for ax, (name, d) in zip(axs.flat, data.items()):
            draw(ax, name, d, a.cut)
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(handles=HANDLES, fontsize=7, loc="lower center", ncol=5, frameon=False)
        fig.savefig(os.path.join(a.outdir, "rho_map_all.png"), dpi=150)
        print("saved rho_map_all.png")


if __name__ == "__main__":
    main()
