#!/usr/bin/env python3
"""run_plan.py: launch the Rust simulator for every row of sim_plan.csv (parallel, resumable).

Put this next to scripts/menu.py: it reuses menu.build_command / menu.find_binary so the flags stay in sync.

    python scripts/run_plan.py sim_plan.csv --dry-run --limit 5     # print commands only
    python scripts/run_plan.py sim_plan.csv --jobs 4 --folder plan   # run (skips finished CSVs)
    python scripts/run_plan.py sim_plan.csv --only S2 --jobs 4      # only ids/groups matching 'S2'

Outputs: output/<folder>/<id>-r<k>.csv per replicate, plus output/<folder>/runs_index.csv (id, replicate, seed, path, status, seconds).
"""
import argparse
import csv
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from menu import BOOL_FLAGS, NUMERIC_FLAGS, OUTPUT_ROOT, PROJECT_ROOT, build_command, find_binary


def load_rows(path, only):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if only:
        rows = [r for r in rows if only in r["id"] or only in r["group"]]
    return rows


def expand(rows, folder):
    jobs = []
    for r in rows:
        for k in range(int(r["n_seeds"])):
            values = {f: (int(float(r[f])) if f == "n" else float(r[f])) for f in NUMERIC_FLAGS}
            values["seed"] = str(int(r["seed0"]) + k)
            for b in BOOL_FLAGS:
                values[b] = bool(int(float(r.get(b) or 0)))
            jobs.append((r["id"], k + 1, values, OUTPUT_ROOT / folder / f"{r['id']}-r{k + 1}.csv"))
    return jobs


def run_job(args):
    binary, (rid, rep, values, path) = args
    if path.exists() and path.stat().st_size > 0:
        return rid, rep, values["seed"], path, "skipped", 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(binary, values, path)
    t0 = time.time()
    env = dict(os.environ, NO_COLOR="1")
    done = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    status = "ok" if done.returncode == 0 else f"failed({done.returncode}): {done.stderr.strip()[:120]}"
    return rid, rep, values["seed"], path, status, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--folder", default="plan")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", help="substring of id or group")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--binary")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    try:
        binary = find_binary(a.binary, a.build)
    except FileNotFoundError:
        if not a.dry_run:
            raise
        binary = Path("<netcoevolve-binary>")
    jobs = expand(load_rows(a.plan, a.only), a.folder)
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} runs, {a.jobs} in parallel")
    if a.dry_run:
        for _, _, values, path in jobs[:10]:
            print("  " + shlex.join(build_command(binary, values, path)))
        return

    index = OUTPUT_ROOT / a.folder / "runs_index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    new = not index.exists()
    with open(index, "a", newline="") as f, ThreadPoolExecutor(a.jobs) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "replicate", "seed", "path", "status", "seconds"])
        for k, res in enumerate(pool.map(run_job, [(binary, j) for j in jobs]), 1):
            w.writerow([res[0], res[1], res[2], str(res[3]), res[4], f"{res[5]:.1f}"])
            f.flush()
            print(f"  [{k}/{len(jobs)}] {res[0]} r{res[1]}: {res[4]} ({res[5]:.0f} s)", flush=True)


if __name__ == "__main__":
    main()