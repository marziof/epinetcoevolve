#!/usr/bin/env python3
"""basin_boundary.py: which initial conditions end disease-free in the closure (bistable regime).

For a system s = (s_c0, s_c1, s_d0, s_d1), rho and beta inside the bistable window [beta_sn, beta_c], the closure
ends disease-free or endemic depending on the start. Start states are given by the simulator's flags
    p1   initial infected fraction
    p00, p01, p11   edge probabilities of S-S, S-I, I-I pairs   (a00, a01, a11 in the text)
and are mapped to the closure state with x_from_edge_probs. For each beta and p1 this script finds, by bisection,
the critical p00* such that  p00 < p00*  ->  disease-free,   p00 > p00*  ->  endemic   (p01, p11 fixed).

    python basin_boundary.py                                   # S2, beta = 2.3 2.6 3.0 3.5 4.0 4.4
    python basin_boundary.py --sys S2 --betas 3.0 3.5 --n 30 --a01 0.1 --a11 0.5 --jobs 4
    python basin_boundary.py --betas 3.0 --beta-detail 3.0     # left panel: one beta; right panel: p01/p11 dependence
Outputs: basin_boundary_<sys>.png and .csv (columns beta, p1, p00_star; 0 = endemic for every p00, nan = disease-free for every p00).
Only meaningful where DFE and an endemic state are both stable (beta_sn < beta < beta_c).
Same folder as ode_mapper.py (or ode_analysis/ beside this file).
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_here = Path(__file__).resolve().parent
for _p in (_here, _here / "ode_analysis"):
    sys.path.insert(0, str(_p))
from ode_mapper import analyze_draw, integrate, x_from_edge_probs   # <-- your module name

SYSTEMS = {"S1": ((0.95, 0.05, 0.05, 0.95), 1.0),
           "S2": ((0.056, 0.412, 1.424, 0.291), 0.1),
           "S3": ((1.0, 0.0, 0.0, 1.0), 1.0),
           "S4": ((0.056, 0.013, 0.003, 4.176), 0.63)}

CFG = {}   # filled in main; workers get it via _init (needed on macOS 'spawn')


def _init(cfg):
    CFG.update(cfg)


def outcome(beta, p1, p00, p01, p11):
    """1 = endemic, 0 = disease-free (q below 1e-3 at t_max, or the integration ended early)."""
    th, rho, tmax = CFG["th"], CFG["rho"], CFG["tmax"]
    t, X = integrate(x_from_edge_probs(p1, p00, p01, p11), beta, th, rho=rho, t_max=tmax, dt=0.5)
    return 0 if (t[-1] < tmax - 1 or X[-1, 0] < 1e-3) else 1


def p00_star(args):
    beta, p1, p01, p11 = args
    lo, hi = 0.01, 0.95
    if outcome(beta, p1, hi, p01, p11) == 0:
        return np.nan                    # disease-free even for the densest network
    if outcome(beta, p1, lo, p01, p11) == 1:
        return 0.0                       # endemic even for a very sparse network
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if outcome(beta, p1, mid, p01, p11) == 1:
            hi = mid
        else:
            lo = mid
    return hi


def curves(pool, betas, p1s, p01, p11):
    jobs = [(b, p, p01, p11) for b in betas for p in p1s]
    res = np.array(pool.map(p00_star, jobs, chunksize=4)).reshape(len(betas), len(p1s))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sys", default="S2", choices=list(SYSTEMS))
    ap.add_argument("--betas", type=float, nargs="+", default=[2.3, 2.6, 3.0, 3.5, 4.0, 4.4])
    ap.add_argument("--beta-detail", type=float, default=3.0, help="beta for the right panel")
    ap.add_argument("--a01", type=float, default=0.1, help="initial S-I edge probability (--p01)")
    ap.add_argument("--a11", type=float, default=0.5, help="initial I-I edge probability (--p11)")
    ap.add_argument("--n", type=int, default=22, help="number of p1 values")
    ap.add_argument("--p1min", type=float, default=1e-3)
    ap.add_argument("--p1max", type=float, default=0.5)
    ap.add_argument("--tmax", type=float, default=1500.0)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    th, rho = SYSTEMS[a.sys]
    CFG.update(th=th, rho=rho, tmax=a.tmax)
    info = analyze_draw(th, rho=rho)
    print(f"{a.sys}: rho={rho}, beta_sn={info['beta_sn']:.3f}, beta_c={info['beta_c']:.3f}, "
          f"baseline p_c* = {th[0] / (th[0] + th[1]):.4f}")
    outside = [b for b in a.betas if not (info["beta_sn"] < b < info["beta_c"])]
    if outside:
        print(f"  warning: beta {outside} outside ({info['beta_sn']:.3f}, {info['beta_c']:.3f}): no bistability there")

    p1s = np.geomspace(a.p1min, a.p1max, a.n)
    with Pool(a.jobs, initializer=_init, initargs=(dict(CFG),)) as pool:
        left = curves(pool, a.betas, p1s, a.a01, a.a11)
        variants = [(0.02, 0.5, ":"), (a.a01, a.a11, "-"), (0.5, 0.5, "--"), (a.a01, 0.05, "-.")]
        right = [(v, curves(pool, [a.beta_detail], p1s, v[0], v[1])[0]) for v in variants]

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(a.betas)))
    for b, y, c in zip(a.betas, left, cols):
        ax[0].plot(p1s, y, color=c, label=f"β={b:g}")
    ax[0].axhline(th[0] / (th[0] + th[1]), color="k", ls=":", lw=0.9)
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"initial infected fraction $p_1$")
    ax[0].set_ylabel(r"critical $p_{00}^*$  (--p00)")
    ax[0].set_title(f"{a.sys}: endemic above the curve, disease-free below\n(p01={a.a01:g}, p11={a.a11:g}; dotted: baseline $p_c^*$)", fontsize=9)
    ax[0].legend(fontsize=8, loc="upper right")
    for (v, y) in right:
        ax[1].plot(p1s, y, v[2], label=f"p01={v[0]:g}, p11={v[1]:g}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel(r"$p_1$")
    ax[1].set_ylabel(r"$p_{00}^*$")
    ax[1].set_title(f"β={a.beta_detail:g}: dependence on p01 and p11", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    stem = f"{a.outdir}/basin_boundary_{a.sys}"
    fig.savefig(stem + ".png", dpi=150)
    with open(stem + ".csv", "w") as f:
        f.write("beta,p1,p00_star\n")
        for b, y in zip(a.betas, left):
            for p, v in zip(p1s, y):
                f.write(f"{b:g},{p:.6g},{v:.6g}\n")
    print(f"saved {stem}.png and .csv")
    for b, y in zip(a.betas, left):
        print(f"  beta={b:g}: p00* at p1={p1s[0]:.3g} -> {y[0]:.3f}, at p1={p1s[len(p1s) // 2]:.3g} -> {y[len(p1s) // 2]:.3f}")


if __name__ == "__main__":
    main()