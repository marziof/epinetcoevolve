"""Step 7: sampling sweep over the four edge rates (rho = eta = gamma = 1).

Run:   python step7_sweep.py time        # time 20 draws first
       python step7_sweep.py run 10000   # full sweep (resumable)

Change the import below to the module that holds your steps 1-5
(rhs, jac, endemic_roots, poly_coeffs, beta_c, p_c_star, analyze_draw, ...).
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from scripts.ode_analysis.ode_mapper import analyze_draw   # <-- your module name here

COLUMNS = ["draw_id", "s_c0", "s_c1", "s_d0", "s_d1", "p_c_star", "S_c", "S_d",
           "beta_c", "backward", "backward_probe", "beta_sn", "window_width",
           "hopf", "n_hopf_intervals", "hopf_lo", "hopf_hi", "hopf_lo_ok", "hopf_hi_ok",
           "beta_cap_hit", "runtime_s", "error", "rel_width"]

BETA_CAP = 1e4   # hopf_intervals scans up to 30*beta_c; flag draws where that exceeds the cap


def sample_thetas(N, seed, lo=1e-4, hi=10.0):
    """(N, 4) log-uniform draws; draw i depends only on (seed, i)."""
    children = np.random.SeedSequence(seed).spawn(N)
    return np.array([10 ** np.random.default_rng(c).uniform(np.log10(lo), np.log10(hi), 4)
                     for c in children])


def analyze_safe(args):
    draw_id, th = args
    th = tuple(float(v) for v in th)
    row = {c: np.nan for c in COLUMNS}
    row.update(draw_id=draw_id, s_c0=th[0], s_c1=th[1], s_d0=th[2], s_d1=th[3],
               S_c=th[0] + th[1], S_d=th[2] + th[3], error="")
    t0 = time.time()
    try:
        r = analyze_draw(th, rho=1.0, eta=1.0, gamma=1.0)
        hi = r["hopf_intervals"]
        row.update(
            p_c_star=float(r["p_c_star"]), beta_c=float(r["beta_c"]),
            backward=bool(r["backward"]),                      # <-- add this
            backward_probe=bool(r["backward_probe"]),
            beta_sn=float(r["beta_sn"]), window_width=float(r["window_width"]),
            hopf=bool(r["hopf"]), n_hopf_intervals=len(hi),
            beta_cap_hit=bool(30 * float(r["beta_c"]) > BETA_CAP),
            rel_width=float(r["rel_width"])
        )
        if hi:
            lo_, hi_, lo_ok, hi_ok = hi[0]
            row.update(hopf_lo=float(lo_), hopf_hi=float(hi_),
                       hopf_lo_ok=lo_ok, hopf_hi_ok=hi_ok)
    except Exception as e:                       # one bad draw must not kill the run
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    row["runtime_s"] = time.time() - t0
    return row


def _done_ids(outfile):
    if not os.path.exists(outfile):
        return set()
    with open(outfile, newline="") as f:
        return {int(r["draw_id"]) for r in csv.DictReader(f)}


def run_sweep(N, seed=0, outfile="sweep.csv", n_jobs=None, chunksize=4, lo=1e-4, hi=10.0):
    thetas = sample_thetas(N, seed, lo, hi)
    done = _done_ids(outfile)
    todo = [(i, thetas[i]) for i in range(N) if i not in done]
    print(f"{len(done)} draws already done, {len(todo)} to run")
    new_file = not os.path.exists(outfile)
    with open(outfile, "a", newline="") as f, Pool(n_jobs) as pool:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        for k, row in enumerate(pool.imap_unordered(analyze_safe, todo, chunksize=chunksize), 1):
            w.writerow(row)
            if k % 50 == 0:
                f.flush()
                print(f"  {k}/{len(todo)}", end="\r")
        f.flush()
    print("\ndone")


def time_test(n=20, seed=0):
    thetas = sample_thetas(n, seed)
    rows = [analyze_safe((i, thetas[i])) for i in range(n)]
    rt = np.array([r["runtime_s"] for r in rows])
    print(f"mean {rt.mean():.2f}s, max {rt.max():.2f}s, errors: {sum(bool(r['error']) for r in rows)}/{n}")
    for r in rows:
        if r["error"]:
            print("  ERROR", r["draw_id"], r["error"])


def summarize(outfile="sweep.csv"):
    """Sanity checks on the output file (needs pandas)."""
    import pandas as pd
    d = pd.read_csv(outfile)
    ok = d[d["error"].isna() | (d["error"] == "")]
    print(f"rows {len(d)}, error rate {1 - len(ok)/len(d):.2%}")

    b = ok[ok.backward == True]                      # <-- the missing line
    print("backward draws:", len(b),
          "| beta_sn >= beta_c:", int((b.beta_sn >= b.beta_c).sum()),
          "| backward but beta_sn NaN:", int(b.beta_sn.isna().sum()))
    for thr in [0, 1e-4, 1e-3, 1e-2, 5e-2]:
        print(f"backward with rel_width > {thr:g}: {int((b.rel_width > thr).sum())}")

    h = ok[ok.hopf == True]
    print("hopf draws:", len(h),
          "| edge-touching or unverified:", int(((h.hopf_lo_ok != True) | (h.hopf_hi_ok != True)).sum()),
          "| multi-interval:", int((ok.n_hopf_intervals > 1).sum()),
          "| cap hit:", int((ok.beta_cap_hit == True).sum()))

    sub = b[(b.s_c1 < b.s_c0) & (b.rel_width > 1e-2)]
    print("bistable (rel_width>1e-2) with s_c1<s_c0: n =", len(sub),
          "| min s_d0/s_c0 =", (sub.s_d0 / sub.s_c0).min() if len(sub) else None)
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "time"
    if cmd == "time":
        time_test()
    elif cmd == "run":
        run_sweep(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    elif cmd == "summary":
        summarize()