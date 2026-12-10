# scripts/mv_validation/overlay_rust_t2.py
import csv
from collections import defaultdict
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_tests import (
    RESULTS,
    align_trajectories,
    load_rust_trajectories,
    resolve_rust_dir,
    rust_files,
    save_figure,
    t2_scenarios,
    write_rows,
)


def _extract_N_from_path(p: Path) -> int | None:
    """Extract node count N from path/filename (e.g., _N4000, n4000, N=4000)."""
    m = re.search(r"(?:^|[/_-])n=?(\d+)(?:[/_.-]|$)", str(p), re.IGNORECASE)
    if m:
        return int(m.group(1))
    # Fallback: check CSV header columns if N is not in the path
    with p.open("r", encoding="utf-8") as f:
        first_row = next(csv.DictReader(f), None)
        if first_row:
            for col in ("N", "n", "n_nodes", "num_nodes", "nodes"):
                if first_row.get(col):
                    return int(float(first_row[col]))
    return None


def filter_rust_paths_by_N(
    paths: list[Path],
    min_N: int = 2000,
    pick_largest_N: bool = True,
) -> tuple[list[Path], int | None]:
    by_N: dict[int, list[Path]] = defaultdict(list)
    for p in paths:
        n_nodes = _extract_N_from_path(p)
        if n_nodes is not None and n_nodes >= min_N:
            by_N[n_nodes].append(p)

    if not by_N:
        return [], None

    if pick_largest_N:
        best_N = max(by_N)
        return by_N[best_N], best_N

    merged = [p for n_val in sorted(by_N) for p in by_N[n_val]]
    return merged, max(by_N)


# 1. Load the long-format Kaggle T2_closure_bias.csv
all_rows: list[dict[str, str]] = []
by_exp_series: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)

with (RESULTS / "T2_closure_bias.csv").open("r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        # Keep non-Rust rows so re-running this script never duplicates (F)
        if not row["series"].startswith("(F)"):
            all_rows.append(row)
        if row.get("observable", "q") != "q":
            continue
        by_exp_series[(row["experiment"], row["series"])].append(
            {
                "time": float(row["time"]),
                "mean": float(row["mean"]),
                "ci95_low": float(row["ci95_low"]),
                "ci95_high": float(row["ci95_high"]),
            }
        )

# 2. Scan your local output/ directory for matching Rust CSVs and filter by N
all_rust = rust_files(resolve_rust_dir("."))
rust, n_nodes = filter_rust_paths_by_N(all_rust, min_N=2000, pick_largest_N=False)
print(f"Scanning {len(rust)}/{len(all_rust)} Rust CSVs under output/ (N={n_nodes})...")

scenarios = t2_scenarios(quick=False)
fig, axes = plt.subplots(3, 2, figsize=(11, 11.5))

for ax, (label, params, t_final) in zip(axes.flat, scenarios):
    exp_series = {s: rows for (exp, s), rows in by_exp_series.items() if exp == label}
    mv_series = next(s for s in exp_series if s.startswith("(A)"))
    ode_series = next(s for s in exp_series if s.startswith("(B)"))

    mv_rows = exp_series[mv_series]
    ode_rows = exp_series[ode_series]

    t = np.asarray([r["time"] for r in mv_rows])
    q_mean = np.asarray([r["mean"] for r in mv_rows])
    q_low = np.asarray([r["ci95_low"] for r in mv_rows])
    q_high = np.asarray([r["ci95_high"] for r in mv_rows])
    t_ode = np.asarray([r["time"] for r in ode_rows])
    q_4d = np.asarray([r["mean"] for r in ode_rows])

    ax.plot(t, q_mean, lw=2, label="(A) McKean-Vlasov")
    ax.fill_between(t, q_low, q_high, alpha=0.2)
    ax.plot(t_ode, q_4d, "--", lw=2, label="(B) 4D closure")

    # Overlay (F) Rust Gillespie if matching parameter files exist locally
    rust_paths = load_rust_trajectories(rust, params, max_time=t_final) if rust else []
    print(f"  {label}: found {len(rust_paths)} matching Rust trajectories (N={n_nodes})")
    if rust_paths:
        for obs in ("q", "p_d", "p_c0", "p_c1"):
            rust_mat = align_trajectories(rust_paths, t, obs)
            if rust_mat.size == 0:
                continue
            r_mean = np.nanmean(rust_mat, axis=0)
            r_low = np.nanquantile(rust_mat, 0.025, axis=0)
            r_high = np.nanquantile(rust_mat, 0.975, axis=0)
            if obs == "q":
                ax.plot(
                    t,
                    r_mean,
                    ":",
                    lw=2.2,
                    color="black",
                    label=f"(F) Rust (N={n_nodes}, reps={len(rust_paths)})",
                )
            for ti, m_val, lo_val, hi_val in zip(t, r_mean, r_low, r_high):
                all_rows.append(
                    {
                        "experiment": label,
                        "series": "(F) Rust Gillespie",
                        "time": f"{ti:.6g}",
                        "observable": obs,
                        "mean": f"{m_val:.8g}",
                        "ci95_low": f"{lo_val:.8g}",
                        "ci95_high": f"{hi_val:.8g}",
                        "replicates": str(len(rust_paths)),
                    }
                )

    ax.set(xlabel="t", ylabel="q(t)", title=f"{label} (beta={params.beta}, rho={params.rho})")
    ax.grid(True, alpha=0.25)

handles, labels = axes[0, 0].get_legend_handles_labels()
for ax in axes.flat:
    if len(ax.get_legend_handles_labels()[0]) > len(handles):
        handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.96))

write_rows(RESULTS / "T2_closure_bias.csv", all_rows)
save_figure(fig, "T2_closure_bias.png")
print("Saved updated T2_closure_bias.png and T2_closure_bias.csv!")