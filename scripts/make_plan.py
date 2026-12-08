#!/usr/bin/env python3
"""make_plan.py: build a simulation plan (sim_plan.csv) from the closed mean-field ODE.

Each row is one run configuration for the Rust simulator (flags as in scripts/menu.py), plus the closure's
prediction for exactly that run: the ODE is integrated from the same initial condition (rho, s, beta, p1, p00,
p01, p11) up to the same t_max, so simulation and closure can be compared run by run.

    python make_plan.py archetypes                    # Tier B: frozen-edge check, S1, S2, S4
    python make_plan.py sample --per-class 6          # Tier A: stratified sample of s-space
    python make_plan.py all                           # both
    python make_plan.py scaling --seeds 10            # error-vs-n: S1/S2/S4 at fixed beta, n = 1000..3000, full statistics
Options: --out sim_plan.csv  --seeds 5  --n-small 1000  --n-hopf 3000  --tmax-cap 1000  --cut 0.2
         --smin 0.02 --smax 10   (simulable window for rho*S_c and rho*S_d in Tier A)  --rng 1  --diag 1.0

ASSUMPTIONS TO CHECK against the Rust code (I have not run it):
  * p00 / p01 / p11 are per-pair edge probabilities for SS / SI / II pairs (closure: a00, a01, a11).
CONFIRMED from the Rust code: p00/p01/p11 are per-pair probabilities by endpoint colours; p1 is a per-vertex Bernoulli
  probability (realized q(0) differs by ~sqrt(p1(1-p1)/n)); burn_in (simulation time) only gates the closure-diagnostic
  columns and discards nothing (so discard transients in the analysis); closure start: q = p1, p_d = 2q(1-q) p01,
  p_c0 = (1-q)^2 p00, p_c1 = q^2 p11 (large-n form). Rows with n >= DENS_ONLY_N get densities_only=1 (cheap sampling).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

_here = Path(__file__).resolve().parent
for _p in (_here, _here / "ode_analysis"):
    sys.path.insert(0, str(_p))

from ode_mapper import (analyze_draw, beta_c, dfe_decay_rate, edge_probs, endemic_roots,
                        integrate, jac, x_from_edge_probs)   # <-- your module name

BETA_CAP = 1e4
DENS_ONLY_N = 3000   # full motif statistics are dense matrix products per sample: use --densities_only from this n

COLUMNS = ["id", "group", "label", "pred_class", "start", "start_ref_beta",
           "n", "rho", "eta", "beta", "gamma", "sd0", "sd1", "sc0", "sc1",
           "p1", "p00", "p01", "p11", "sample_delta", "t_max", "burn_in", "diagnostic_fraction", "densities_only",
           "n_seeds", "seed0",
           "ode_status", "ode_q_end", "ode_q_min", "ode_q_max", "ode_period", "ode_t_ext",
           "beta_c", "beta_sn", "hopf_lo", "hopf_hi", "margin"]

S1 = dict(th=(0.95, 0.05, 0.05, 0.95), rho=1.0)           # th = (s_c0, s_c1, s_d0, s_d1)
S2 = dict(th=(0.056, 0.412, 1.424, 0.291), rho=0.1)
S4 = dict(th=(0.056, 0.013, 0.003, 4.176), rho=0.63)


# ----------------------------------------------------------------------------
# closure helpers
# ----------------------------------------------------------------------------
def lead_eig(x, beta, th, rho):
    ev = np.linalg.eigvals(jac(x, beta, th, rho=rho))
    return ev[np.argmax(ev.real)]


def pick_root(th, rho, beta, kind):
    """'stable': stable endemic root with the largest q; 'focus': unstable focus. None if absent."""
    best = None
    for x in endemic_roots(beta, th, rho=rho):           # sorted by q, ascending
        lead = lead_eig(x, beta, th, rho)
        if kind == "stable" and lead.real < 0:
            best = x
        if kind == "focus" and lead.real > 0 and abs(lead.imag) > 1e-9:
            return x
    return best


def suggest_tmax(th, beta, rho=1.0, factor=10.0, cap=1000.0):
    """~10 / (slowest relevant rate): edge relaxation, DFE decay, and each endemic root's leading eigenvalue."""
    Sc, Sd = th[0] + th[1], th[2] + th[3]
    rates = [rho * min(Sc, Sd), abs(dfe_decay_rate(beta, th, rho=rho))]
    for x in endemic_roots(beta, th, rho=rho):
        rates.append(abs(lead_eig(x, beta, th, rho).real))
    return float(min(cap, factor / min(r for r in rates if r > 1e-12)))


def backward_margin(th, rho):
    """x_d0*K / (p*bracket) - 1: > 0 backward, < 0 forward; |margin| = relative distance to the boundary."""
    sc0, sc1, sd0, sd1 = (rho * v for v in th)
    Sc, Sd = sc0 + sc1, sd0 + sd1
    p = th[0] / (th[0] + th[1])
    K = 4 - 2 * Sc**2 - Sc * (2 + Sc) * Sd
    return sd0 * K / (p * (Sc * (2 + Sc) + 4 * Sd * (1 + Sc))) - 1


def low_start(th, q0=0.02):
    """Sparse start: few infected, uniform edge probability s_c0/S_c (recap: 0.12 for S2)."""
    p = th[0] / (th[0] + th[1])
    return dict(p1=q0, p00=p, p01=p, p11=p)


def root_start(x):
    a00, a01, a11 = edge_probs(x)
    return dict(p1=float(x[0]), p00=float(a00), p01=float(a01), p11=float(a11))


def high_start(th, rho, beta):
    """Adapted-network start: stable endemic root at beta, or at 1.5*beta_c if none exists at beta."""
    x = pick_root(th, rho, beta, "stable")
    ref = beta
    if x is None:
        ref = 1.5 * beta_c(th, rho=rho)
        x = pick_root(th, rho, ref, "stable")
    return (root_start(x), ref) if x is not None else (None, None)


def ode_prediction(th, beta, rho, start, t_max, perturb=1.0):
    """perturb: scale q(0) (focus starts sit exactly on an unstable point; the chain's noise kicks it off, the ODE needs a nudge)."""
    x0 = x_from_edge_probs(start["p1"] * perturb, start["p00"], start["p01"], start["p11"])
    dt = max(0.05, t_max / 4000)
    t, X = integrate(x0, beta, th, rho=rho, t_max=t_max, dt=dt)
    q = X[:, 0]
    if t[-1] < t_max - 2 * dt:
        return dict(ode_status="extinct", ode_q_end=0.0, ode_t_ext=float(t[-1]))
    ql = q[t > 0.7 * t_max]
    pk, _ = find_peaks(ql)
    amp = ql.max() - ql.min()
    status = "oscillating" if (amp > 1e-3 and len(pk) >= 3) else "stationary"
    if ql.max() < 1e-3:
        return dict(ode_status="extinct", ode_q_end=0.0, ode_t_ext=float(t[-1]))   # decayed below 1e-3
    out = dict(ode_status=status, ode_q_end=float(ql[-1] if status == "stationary" else ql.mean()),
               ode_q_min=float(ql.min()), ode_q_max=float(ql.max()))
    if len(pk) >= 3:
        out["ode_period"] = float(np.mean(np.diff(t[t > 0.7 * t_max][pk])))
    return out


# ----------------------------------------------------------------------------
# rows
# ----------------------------------------------------------------------------
def make_row(group, label, th, rho, beta, n, seeds, start_name, start, ref_beta=None,
             tmax=None, cap=1000.0, diag=1.0, meta=None, seed0=1000,
             dens_only=None, sample_delta=None, burn_in=None):
    tmax = float(tmax) if tmax else suggest_tmax(th, beta, rho, cap=cap)
    for k in ("p00", "p01", "p11"):
        assert 0.0 <= start[k] <= 1.0, f"edge probability {k} = {start[k]} outside [0, 1]"
    row = dict(id=f"{group}-{label}-b{beta:.4g}-{start_name}-n{n}", group=group, label=label,
               start=start_name, start_ref_beta=ref_beta if ref_beta is not None else beta,
               n=n, rho=rho, eta=1.0, beta=beta, gamma=1.0,
               sc0=th[0], sc1=th[1], sd0=th[2], sd1=th[3],
               sample_delta=sample_delta if sample_delta else round(max(0.05, tmax / (2000 if n < DENS_ONLY_N else 1000)), 4),
               t_max=tmax, burn_in=burn_in if burn_in is not None else 0.5 * tmax,
               diagnostic_fraction=diag,
               densities_only=int(n >= DENS_ONLY_N) if dens_only is None else int(dens_only),
               n_seeds=seeds, seed0=seed0)
    row.update(start)
    row.update(ode_prediction(th, beta, rho, start, tmax, perturb=1.05 if start_name == "focus" else 1.0))
    row.update(meta or {})
    return row


def archetype_rows(n_small, seeds, cap, diag):
    rows = []
    add = lambda *a, **k: rows.append(make_row(*a, seeds=seeds, diag=diag, **k))

    # frozen edges: closure q* = 1 - 1/(beta p)
    for p in (0.3, 0.6):
        add("frozen", f"p{p}", S1["th"], 0.0, 5.0, n_small, start_name="uniform",
            start=dict(p1=0.1, p00=p, p01=p, p11=p), tmax=100.0, meta=dict(pred_class="frozen"))

    def both_starts(name, th, rho, beta, n, pred_class):
        add(name, "x", th, rho, beta, n, start_name="low", start=low_start(th), cap=cap,
            meta=dict(pred_class=pred_class))
        hs, ref = high_start(th, rho, beta)
        if hs is not None:
            add(name, "x", th, rho, beta, n, start_name="high", start=hs, ref_beta=ref, cap=cap,
                meta=dict(pred_class=pred_class))

    th, rho = S1["th"], S1["rho"]
    add("S1", "x", th, rho, 1.0, n_small, start_name="low", start=low_start(th), cap=cap,
        meta=dict(pred_class="forward: decay below beta_c"))
    for b in (2.5, 3.5, 5.0):
        both_starts("S1", th, rho, b, n_small, "forward")

    th, rho = S2["th"], S2["rho"]
    info = analyze_draw(th, rho=rho)
    bmid = float(np.sqrt(info["beta_sn"] * info["beta_c"]))
    for b in (1.9, 2.6, bmid, 4.0, 5.0):
        both_starts("S2", th, rho, b, n_small, "backward")

    th, rho = S4["th"], S4["rho"]
    for n in (1000, 3000, 5000):
        x = pick_root(th, rho, 20.0, "focus")
        add("S4", "x", th, rho, 20.0, n, start_name="focus", start=root_start(x), tmax=1000.0,
            meta=dict(pred_class="hopf"))
    for b in (10.0, 25.0):
        x = pick_root(th, rho, b, "stable")
        add("S4", "x", th, rho, b, 3000, start_name="stable", start=root_start(x), tmax=1000.0,
            meta=dict(pred_class="hopf-window control"))
    return rows


# ----------------------------------------------------------------------------
# error-vs-n study: fixed points, closure-equilibrium starts, full statistics at every n
# ----------------------------------------------------------------------------
# (label, th/rho source, beta, start kind, t_max, sample_delta)
def scaling_rows(sizes, seeds, diag):
    rows = []
    th1, r1 = S1["th"], S1["rho"]
    th2, r2 = S2["th"], S2["rho"]
    info2 = analyze_draw(th2, rho=r2)
    b2 = float(np.sqrt(info2["beta_sn"] * info2["beta_c"]))
    th4, r4 = S4["th"], S4["rho"]
    points = [
        ("S1", th1, r1, 3.5, "equilibrium", root_start(pick_root(th1, r1, 3.5, "stable")), 60.0, 0.5),
        ("S2", th2, r2, b2, "adapted", root_start(pick_root(th2, r2, b2, "stable")), 214.0, 2.0),
        ("S2", th2, r2, b2, "sparse", low_start(th2), 214.0, 2.0),
        ("S4", th4, r4, 25.0, "equilibrium", root_start(pick_root(th4, r4, 25.0, "stable")), 1000.0, 1.0),
    ]
    for name, th, rho, beta, start_name, start, tmax, sd in points:
        for n in sizes:
            rows.append(make_row(f"scale_{name}", "x", th, rho, beta, n, seeds, start_name, start,
                                 tmax=tmax, diag=diag, dens_only=False, sample_delta=sd,
                                 meta=dict(pred_class="scaling")))
    return rows


# ----------------------------------------------------------------------------
# Tier A: stratified sample of s-space (rho = 1)
# ----------------------------------------------------------------------------
def draw_s(rng, box):
    lo, hi = {"generic": ((1e-3,) * 4, (10.0,) * 4),
              "hopf": ((1e-3, 1e-3, 1e-3, 1.4), (0.3, 0.1, 2e-2, 10.0))}[box]
    return tuple(float(10 ** rng.uniform(np.log10(a), np.log10(b))) for a, b in zip(lo, hi))


def classify_draw(th, cut):
    a = analyze_draw(th, rho=1.0)
    hi = a["hopf_intervals"]
    info = dict(beta_c=a["beta_c"], beta_sn=a["beta_sn"], margin=backward_margin(th, 1.0),
                hopf_lo=hi[0][0] if hi else np.nan, hopf_hi=hi[0][1] if hi else np.nan)
    hopf_clean = bool(hi) and bool(hi[0][2]) and bool(hi[0][3]) and 30 * a["beta_c"] <= BETA_CAP
    if hopf_clean and not (a["backward"] and a["rel_width"] > cut):
        return "hopf", info
    if a["backward"] and a["rel_width"] > cut:
        return "bistable", info
    if not a["backward"]:
        return ("forward_near" if -0.3 < info["margin"] < 0 else "forward"), info
    return None, info                      # marginal backward window: not used


def sample_points(per_class, rng, smin, smax, cut, max_tries):
    quota = dict(bistable=per_class, forward=per_class, forward_near=per_class, hopf=per_class)
    got = {k: [] for k in quota}
    tries = 0
    while tries < max_tries and any(len(got[k]) < quota[k] for k in quota):
        tries += 1
        box = "hopf" if (len(got["hopf"]) < quota["hopf"] and rng.random() < 0.5) else "generic"
        th = draw_s(rng, box)
        Sc, Sd = th[0] + th[1], th[2] + th[3]
        if min(Sc, Sd) < smin or max(Sc, Sd) > smax:
            continue
        cls, info = classify_draw(th, cut)
        if cls in got and len(got[cls]) < quota[cls]:
            got[cls].append((th, info))
    for k in quota:
        if len(got[k]) < quota[k]:
            print(f"  warning: only {len(got[k])}/{quota[k]} points found for class '{k}' in {tries} tries")
    return got


def sample_rows(per_class, seeds, n_small, n_hopf, cap, diag, cut, smin, smax, rng_seed, max_tries=2500):
    rng = np.random.default_rng(rng_seed)
    got = sample_points(per_class, rng, smin, smax, cut, max_tries)
    rows = []
    for cls, pts in got.items():
        for i, (th, info) in enumerate(pts):
            meta = dict(pred_class=cls, **{k: info[k] for k in ("beta_c", "beta_sn", "hopf_lo", "hopf_hi", "margin")})
            group, label = f"A_{cls}", f"pt{i}"
            mk = lambda beta, n, name, start, ref=None, **kw: rows.append(
                make_row(group, label, th, 1.0, beta, n, seeds, name, start, ref_beta=ref,
                         cap=cap, diag=diag, meta=meta, **kw))
            bc = info["beta_c"]
            if cls == "bistable":
                b = float(np.sqrt(info["beta_sn"] * bc))
                mk(b, n_small, "low", low_start(th))
                hs, ref = high_start(th, 1.0, b)
                if hs:
                    mk(b, n_small, "high", hs, ref)
            elif cls in ("forward", "forward_near"):
                b = 1.3 * bc
                mk(b, n_small, "low", low_start(th))
                hs, ref = high_start(th, 1.0, b)
                if hs:
                    mk(b, n_small, "high", hs, ref)
                x = pick_root(th, 1.0, 1.5 * bc, "stable")
                if x is not None:                                    # quench: adapted network, beta below beta_c
                    mk(0.9 * bc, n_small, "quench", root_start(x), 1.5 * bc)
            elif cls == "hopf":
                b = float(np.sqrt(info["hopf_lo"] * info["hopf_hi"]))
                x = pick_root(th, 1.0, b, "focus")
                if x is not None:
                    mk(b, n_hopf, "focus", root_start(x))
    return rows


# ----------------------------------------------------------------------------
def write_plan(rows, path, seed_base=1000):
    for i, r in enumerate(rows):
        r["seed0"] = seed_base + 100 * i
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    runs = sum(int(r["n_seeds"]) for r in rows)
    cost = sum(int(r["n_seeds"]) * (r["n"] / 5000) ** 2 * (r["t_max"] / 500) for r in rows)
    print(f"wrote {path}: {len(rows)} configurations, {runs} runs")
    print(f"cost ~ {cost:.1f} x (n=5000, t_max=500) runs; at 1-7 min each (your estimate) ~ {cost:.0f}-{7 * cost:.0f} core-minutes")
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    for g, rs in by.items():
        print(f"  {g:16s} {len(rs):3d} configs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["archetypes", "sample", "all", "scaling"])
    ap.add_argument("--out", default="sim_plan.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-small", type=int, default=1000)
    ap.add_argument("--n-hopf", type=int, default=3000)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--tmax-cap", type=float, default=1000.0)
    ap.add_argument("--cut", type=float, default=0.2, help="min closure window / beta_c for a 'bistable' sample point")
    ap.add_argument("--smin", type=float, default=0.02)
    ap.add_argument("--smax", type=float, default=10.0)
    ap.add_argument("--rng", type=int, default=1)
    ap.add_argument("--sizes", default="1000,1500,2000,3000", help="n values for the scaling mode")
    ap.add_argument("--diag", type=float, default=1.0, help="diagnostic_fraction passed to the simulator")
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    if a.what == "scaling":
        rows += scaling_rows([int(v) for v in a.sizes.split(",")], a.seeds, a.diag)
    if a.what in ("archetypes", "all"):
        rows += archetype_rows(a.n_small, a.seeds, a.tmax_cap, a.diag)
    if a.what in ("sample", "all"):
        rows += sample_rows(a.per_class, a.seeds, a.n_small, a.n_hopf, a.tmax_cap, a.diag,
                            a.cut, a.smin, a.smax, a.rng)
    write_plan(rows, a.out)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()