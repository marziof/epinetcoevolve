#!/usr/bin/env python3
"""Plot the (beta, sd0) initial-condition phase diagram from menu.py sweep CSVs.

The simulation CSVs are expected to be stored together in one output folder.
Each CSV's first comment line must contain its parameters, e.g.
# n=100 ... beta=2 ... sd0=0.1 ... p1=0.1 ... p01=0.1 ...

Run from the project root:
    python scripts/plot_phase_diagram.py
or:
    python scripts/plot_phase_diagram.py --folder S2_grid__sweep_n100_T200.0-runs_rho0.1
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"

# Edit this to the single folder containing all sweep CSVs.
PLOT_FOLDER = "S2_grid_sweep_T200.0-runs_rho0.1"
PLOT_PATTERN = "*.csv"

# Average q over this many final time units in each simulation.
# Increase it if q has not settled by the end of the simulation.
FINAL_WINDOW = 1.0

# The two paired initial-condition scenarios configured in menu.py.
IC_SCENARIOS = {
    "low": {"p1": 0.1, "p01": 0.1},
    "high": {"p1": 0.9, "p01": 0.9},
}

PARAMETER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


def parse_parameters(path: Path) -> dict[str, str]:
    """Read parameter metadata from the first comment line of a simulation CSV."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return dict(PARAMETER_RE.findall(line))
            if line.strip():
                break
    return {}


def final_window_mean(data: pd.DataFrame, column: str, window: float) -> float:
    valid = data[["time", column]].apply(pd.to_numeric, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    end_time = float(valid["time"].max())
    selected = valid[valid["time"] >= end_time - window]
    if selected.empty:
        return float("nan")
    return float(selected[column].mean())


def scenario_name(params: dict[str, str]) -> str | None:
    """Identify the configured paired IC scenario from p1 and p01."""
    try:
        p1 = float(params["p1"])
        p01 = float(params["p01"])
    except (KeyError, ValueError):
        return None

    for name, expected in IC_SCENARIOS.items():
        if (
            np.isclose(p1, expected["p1"], atol=1e-9, rtol=0)
            and np.isclose(p01, expected["p01"], atol=1e-9, rtol=0)
        ):
            return name
    return None


def load_summary(folder: Path, pattern: str, window: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {folder}")

    for path in files:
        try:
            params = parse_parameters(path)
            beta = float(params["beta"])
            sd0 = float(params["sd0"])
            scenario = scenario_name(params)
            if scenario is None:
                # Ignore CSVs that are not one of the two requested IC scenarios.
                continue

            data = pd.read_csv(path, comment="#")
            if "time" not in data.columns:
                print(f"Skipping {path.name}: missing time column", file=sys.stderr)
                continue
            q_column = "q" if "q" in data.columns else "col1"
            if q_column not in data.columns:
                print(f"Skipping {path.name}: missing q/col1 column", file=sys.stderr)
                continue

            q_final = final_window_mean(data, q_column, window)
            if np.isfinite(q_final):
                rows.append({
                    "beta": beta,
                    "sd0": sd0,
                    "scenario": scenario,
                    "p1": float(params["p1"]),
                    "p01": float(params["p01"]),
                    "q_final": q_final,
                    "file": path.name,
                })
        except (OSError, KeyError, ValueError, pd.errors.ParserError) as error:
            print(f"Skipping {path.name}: {error}", file=sys.stderr)

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError(
            "No usable simulation CSVs found. Check the folder, CSV metadata "
            "and IC_SCENARIOS."
        )
    return summary


def parameter_edges(values: np.ndarray, logarithmic: bool = False) -> np.ndarray:
    """Return cell edges for pcolormesh, including the outer half-steps."""
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        if logarithmic:
            factor = np.sqrt(10.0)
            return np.array([values[0] / factor, values[0] * factor])
        return np.array([values[0] - 0.5, values[0] + 0.5])

    if logarithmic:
        logs = np.log10(values)
        mids = (logs[:-1] + logs[1:]) / 2
        edges = np.empty(len(values) + 1)
        edges[1:-1] = mids
        edges[0] = logs[0] - (mids[0] - logs[0])
        edges[-1] = logs[-1] + (logs[-1] - mids[-1])
        return 10 ** edges

    mids = (values[:-1] + values[1:]) / 2
    edges = np.empty(len(values) + 1)
    edges[1:-1] = mids
    edges[0] = values[0] - (mids[0] - values[0])
    edges[-1] = values[-1] + (values[-1] - mids[-1])
    return edges


def make_grid(
    aggregated: pd.DataFrame,
    scenario: str,
    betas: np.ndarray,
    sd0_values: np.ndarray,
) -> np.ndarray:
    selected = aggregated[aggregated["scenario"] == scenario]
    pivot = selected.pivot(index="sd0", columns="beta", values="q_mean")
    return pivot.reindex(index=sd0_values, columns=betas).to_numpy(dtype=float)


def plot_phase_diagram(summary: pd.DataFrame, folder: Path, window: float) -> Path:
    # Average independent repetitions at each (beta, sd0, IC) point.
    aggregated = (
        summary.groupby(["beta", "sd0", "scenario"], as_index=False)
        .agg(
            q_mean=("q_final", "mean"),
            q_std=("q_final", "std"),
            n_runs=("q_final", "count"),
        )
    )
    aggregated["q_std"] = aggregated["q_std"].fillna(0.0)

    betas = np.sort(aggregated["beta"].unique().astype(float))
    sd0_values = np.sort(aggregated["sd0"].unique().astype(float))
    if np.any(sd0_values <= 0):
        raise ValueError("All sd0 values must be positive for a logarithmic axis.")

    low = make_grid(aggregated, "low", betas, sd0_values)
    high = make_grid(aggregated, "high", betas, sd0_values)
    difference = np.abs(high - low)

    # Save raw per-run values and aggregated grid values alongside the figures.
    out_dir = folder / "plots" / "phase_diagram"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "phase_diagram_all_runs.csv", index=False)
    aggregated.to_csv(out_dir / "phase_diagram_summary.csv", index=False)

    beta_edges = parameter_edges(betas)
    sd0_edges = parameter_edges(sd0_values, logarithmic=True)

    panels = [
        (low, "Low initial infection", r"$\bar q_{\mathrm{final}}$"),
        (high, "High initial infection", r"$\bar q_{\mathrm{final}}$"),
        (difference, "Initial-condition dependence", r"$|\bar q_{\mathrm{high}}-\bar q_{\mathrm{low}}|$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    for ax, (values, title, colorbar_label) in zip(axes, panels):
        mesh = ax.pcolormesh(
            sd0_edges,
            beta_edges,
            np.ma.masked_invalid(values.T),
            shading="flat",
            cmap="viridis",
        )
        fig.colorbar(mesh, ax=ax, label=colorbar_label)
        ax.set_xscale("log")
        ax.set_xlabel(r"$s_{d0}$")
        ax.set_ylabel(r"$\beta$")
        ax.set_xticks(sd0_values)
        ax.set_yticks(betas)
        ax.grid(which="both", alpha=0.18)

    axes[0].set_ylabel(r"$s_{d0}$")
    fig.suptitle(
        f"Final infection density by initial condition "
        f"(mean over last {window:g} time units)",
        fontsize=14,
    )
    fig.tight_layout()

    combined_path = out_dir / "phase_diagram.png"
    fig.savefig(combined_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Also save each panel separately for easier use in reports.
    for values, title, colorbar_label in panels:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        mesh = ax.pcolormesh(
            sd0_edges,
            beta_edges,
            np.ma.masked_invalid(values.T),
            shading="flat",
            cmap="viridis",
        )
        fig.colorbar(mesh, ax=ax, label=colorbar_label)
        ax.set_xscale("log")
        ax.set_xlabel(r"$s_{d0}$")
        ax.set_ylabel(r"$\beta$")
        ax.set_xticks(sd0_values)
        ax.set_yticks(betas)
        ax.grid(which="both", alpha=0.18)
        fig.tight_layout()
        stem = {
            "Low initial infection": "low_initial_infection",
            "High initial infection": "high_initial_infection",
            "Initial-condition dependence": "ic_difference",
        }[title]
        fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"Wrote {combined_path}")
    print(f"Wrote {out_dir / 'phase_diagram_summary.csv'}")
    print(f"Wrote {out_dir / 'phase_diagram_all_runs.csv'}")
    print("\nRuns per (beta, sd0, initial condition):")
    print(aggregated["n_runs"].value_counts().sort_index().to_string())
    missing = int(aggregated["n_runs"].lt(1).sum())
    if missing:
        print(f"Warning: {missing} aggregated cells have no runs.")
    return combined_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=PLOT_FOLDER,
                        help="simulation folder inside output/")
    parser.add_argument("--pattern", default=PLOT_PATTERN)
    parser.add_argument("--final-window", type=float, default=FINAL_WINDOW,
                        help="time interval at the end of each run to average")
    args = parser.parse_args()

    if args.final_window <= 0:
        parser.error("--final-window must be positive")

    folder = (OUTPUT_ROOT / args.folder).resolve()
    try:
        folder.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        parser.error("--folder must name a directory inside output/")
    if not folder.is_dir():
        raise FileNotFoundError(f"Simulation folder not found: {folder}")

    summary = load_summary(folder, args.pattern, args.final_window)
    print(
        f"Loaded {len(summary)} runs: "
        f"{summary['beta'].nunique()} beta values, "
        f"{summary['sd0'].nunique()} sd0 values."
    )
    plot_phase_diagram(summary, folder, args.final_window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
