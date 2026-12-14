"""
Experiment driver.  Usage:  python3 sis_experiments.py pilot   (about 10-15 min on 2 cores)
                            python3 sis_experiments.py full    (n up to 4000+; hours; run on a cluster)
Writes pickles to ./results/.
"""
import sys, os, pickle, time
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sis_mv_validation import Par, run, stack

BASE = dict(beta=6.0, rho=0.3, sc=(1.0, 0.1, 0.0), sd=(0.3, 3.0, 0.3),
            q0=0.2, p0=(0.5, 0.5, 0.5), T=10.0, dt=0.01)


def job(a):
    label, mode, n, seed, parkw, shadow = a
    t0 = time.time()
    r = run(n, Par(**parkw), seed, mode, shadow=shadow)
    return label, n, seed, r, time.time() - t0


def execute(jobs, workers=2):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for label, n, seed, r, dt in ex.map(job, jobs, chunksize=1):
            out.setdefault((label, n), []).append(r)
    return out


def plan(scale):
    J = []
    if scale == "pilot":
        ns = [50, 100, 200, 400, 800, 1600]
        reps = {50: 240, 100: 120, 200: 60, 400: 30, 800: 15, 1600: 8}
        nbench, rbench = 1600, 40
        conv = {100: 160, 200: 80, 400: 40, 800: 20}
        rho_list = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        nrho, rrho = 600, 12
    else:
        # n=3200 costs roughly 0.25 s/step -> ~4 min/run; n=6400 (~1 s/step) is optional
        ns = [100, 200, 400, 800, 1600, 3200]
        reps = {n: max(12, 80000 // n) for n in ns}
        nbench, rbench = 3200, 64
        conv = {200: 320, 400: 160, 800: 80, 1600: 40}
        rho_list = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        nrho, rrho = 1200, 24
    # E1: finite n (with shadow kernel for the hazard-concentration test)
    for n in ns:
        for r in range(reps[n]):
            J.append(("finite", "finite", n, 10_000 * n + r, BASE, True))
    # benchmark = kernel particles; plus its own convergence in N
    for r in range(rbench):
        J.append(("mv", "mv", nbench, 7_000_000 + r, BASE, False))
    for N, R in conv.items():
        for r in range(R):
            J.append(("mv", "mv", N, 8_000_000 + 100 * N + r, BASE, False))
    # negative control: memoryless kernel
    for r in range(rbench // 2):
        J.append(("memless", "memless", 800, 9_000_000 + r, BASE, False))
    # discretisation check of the benchmark
    for dt in (0.02, 0.005):
        for r in range(20):
            J.append((f"mv_dt{dt}", "mv", 800, 6_000_000 + r, dict(BASE, dt=dt), False))
    # E3: covariance diagnostic vs rho, and neutral control
    for rho in rho_list:
        for r in range(rrho):
            J.append((f"rho{rho}", "mv", nrho, 5_000_000 + r, dict(BASE, rho=rho), False))
    neutral = dict(BASE, sc=(1.0, 1.0, 1.0), sd=(1.0, 1.0, 1.0), rho=1.0, p0=(0.5, 0.5, 0.5))
    for r in range(rrho):
        J.append(("neutral", "mv", nrho, 4_000_000 + r, neutral, False))
    # biggest jobs first for load balance
    J.sort(key=lambda a: -a[2])
    return J


if __name__ == "__main__":
    scale = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    os.makedirs("results", exist_ok=True)
    jobs = plan(scale)
    print(len(jobs), "jobs", flush=True)
    t0 = time.time()
    res = execute(jobs)
    with open(f"results/{scale}.pkl", "wb") as f:
        pickle.dump({"res": res, "base": BASE}, f)
    print("done in %.0fs" % (time.time() - t0), flush=True)
