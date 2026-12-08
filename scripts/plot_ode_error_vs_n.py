#!/usr/bin/env python3
"""Plot mean ODE-vs-simulation error against system size n.

Each CSV is compared with its own four-density ODE, initialized from that
CSV's first density row. Errors are time-averaged absolute differences.
One figure and summary CSV are produced for each density.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from scipy.stats import t


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SAVE_PLOTS=True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"

#PLOT_FOLDER = "S3_n_sweep_single_T200.0-runs_rho1.0"
PLOT_FOLDER = "S4_n_sweep_T200.0-runs_rho0.63" #"S3_n_sweep_sweep_T200.0-runs_rho1.0"
PLOT_PATTERN = "*.csv"

# Runs with different p1 are kept separate (e.g. p1=0.05 and p1=0.95).
GROUP_PARAMETER = "p1"
FILTER_BETA = 25.0  # Set to None to include all beta values

ODE_METHOD = "DOP853"
RTOL = 1e-8
ATOL = 1e-10

SHOW_PLOTS = False
LOG_X_AXIS = True

TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11


PARAMETER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

# ODE state order and corresponding CSV column alternatives.
STATE_COLUMNS = {
    "q": ("q", "col1"),
    "pd": ("p_d", "e01"),
    "pc0": ("p_c0", "e00"),
    "pc1": ("p_c1", "e11"),
}

DENSITY_LABELS = {
    "q": r"$q$ (vertex-1 density)",
    "pd": r"$p_d$",
    "pc0": r"$p_{c0}$",
    "pc1": r"$p_{c1}$",
}


def parse_parameters(path: Path) -> dict[str, str]:
    """Read the parameter header from a simulation CSV."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return dict(PARAMETER_RE.findall(line))
            if line.strip():
                break
    return {}


def load_run(path: Path):
    data = pd.read_csv(path, comment="#")
    if "time" not in data.columns:
        raise ValueError(f"{path.name}: missing time column")

    for column in data.columns:
        if column != "time":
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["time"] = pd.to_numeric(data["time"], errors="coerce")
    data = (
        data.dropna(subset=["time"])
        .sort_values("time")
        .drop_duplicates("time")
        .reset_index(drop=True)
    )
    if len(data) < 2:
        raise ValueError(f"{path.name}: need at least two distinct sample times")

    params = parse_parameters(path)

    # System size: from the CSV header (n=...); fall back to the filename (n1000_ ... or __n1000-).
    if "n" not in params:
        match = re.search(r"(?:^|_)n(\d+)(?:_|-)", path.name)
        if not match:
            raise ValueError(f"{path.name}: cannot find n in header or filename")
        params["n"] = match.group(1)
    if GROUP_PARAMETER not in params:
        raise ValueError(f"{path.name}: parameter header has no {GROUP_PARAMETER}")
    return data, params


def get_state_columns(data: pd.DataFrame) -> dict[str, str]:
    result = {}
    for state, candidates in STATE_COLUMNS.items():
        column = next((c for c in candidates if c in data.columns), None)
        if column is None:
            raise ValueError(f"CSV lacks a column for ODE state {state}")
        result[state] = column
    return result


def get_ode_parameters(params: dict[str, str]) -> dict[str, float]:
    names = ("eta", "rho", "beta", "gamma", "sd0", "sd1", "sc0", "sc1")
    try:
        return {name: float(params[name]) for name in names}
    except (KeyError, ValueError) as error:
        raise ValueError(f"Missing or invalid ODE parameter: {error}") from error


def solve_ode(times: np.ndarray, initial: np.ndarray,
              params: dict[str, str]) -> np.ndarray:
    """Return ODE values in rows, in state order q, pd, pc0, pc1."""
    rates = get_ode_parameters(params)

    def rhs(_time: float, state: np.ndarray) -> list[float]:
        q, pd, pc0, pc1 = state
        denominator = max(1.0 - q, 1e-12)

        eta = rates["eta"]
        rho = rates["rho"]
        beta = rates["beta"]
        gamma = rates["gamma"]
        sd0, sd1 = rates["sd0"], rates["sd1"]
        sc0, sc1 = rates["sc0"], rates["sc1"]

        return [
            eta * (beta * pd / 2.0 - gamma * q),
            eta * (
                beta * (
                    pd * pc0 / denominator
                    - pd * pd / (2.0 * denominator)
                )
                + gamma * (2.0 * pc1 - pd)
            )
            + rho * (
                2.0 * q * (1.0 - q) * sd0 - (sd0 + sd1) * pd
            ),
            eta * (gamma * pd - beta * pd * pc0 / denominator)
            + rho * (
                sc0 * (1.0 - q) ** 2 - (sc0 + sc1) * pc0
            ),
            eta * (
                beta * pd * pd / (2.0 * denominator) - 2.0 * gamma * pc1
            )
            + rho * (
                sc0 * q ** 2 - (sc0 + sc1) * pc1
            ),
        ]

    solution = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        initial,
        t_eval=times,
        method=ODE_METHOD,
        rtol=RTOL,
        atol=ATOL,
    )
    if not solution.success:
        raise ValueError(f"ODE solver failed: {solution.message}")
    return solution.y


def run_errors(data: pd.DataFrame, params: dict[str, str]) -> dict[str, float]:
    """Compute one time-averaged absolute error for each ODE state."""
    columns = get_state_columns(data)
    times = data["time"].to_numpy(dtype=float)

    first = data.iloc[0]
    initial = np.array(
        [first[columns[state]] for state in ("q", "pd", "pc0", "pc1")],
        dtype=float,
    )
    if not np.all(np.isfinite(initial)):
        raise ValueError("Initial density row contains non-finite values")

    ode = solve_ode(times, initial, params)

    errors = {}
    duration = float(times[-1] - times[0])
    if duration <= 0:
        raise ValueError("Time interval must have positive duration")

    for index, state in enumerate(("q", "pd", "pc0", "pc1")):
        simulated = data[columns[state]].to_numpy(dtype=float)
        if not np.all(np.isfinite(simulated)):
            raise ValueError(f"Non-finite simulation values in {columns[state]}")
        
        pointwise_error = np.abs(simulated - ode[index])
        # Time average of |simulation - ODE| over this run's observed interval.
        #errors[state] = float(np.trapezoid(pointwise_error, times) / duration)
        #errors[state] = float(np.sqrt(np.mean(pointwise_error**2)))
        sim_values = simulated
        ode_values = ode[index]
        #errors[state] = float(np.sqrt(np.mean((sim_values - ode_values)**2)) / np.sqrt(np.mean(ode_values**2))) if np.mean(ode_values**2) > 1e-12 else np.nan
        # RMSE
        errors[state] = float(np.sqrt(np.trapezoid((sim_values - ode_values)**2, times) / duration))
        # relative RMSE
        #errors[state] = float(np.sqrt(np.trapezoid((sim_values - ode_values)**2, times) / duration) / np.sqrt(np.trapezoid(ode_values**2, times) / duration)) if np.trapezoid(ode_values**2, times) / duration > 1e-12 else np.nan
        #errors[state] = float(np.max(pointwise_error[-10:]))

    return errors




def plot_fluctuations_vs_n(runs, n_boot=2000, seed=12345):
    """
    Measure stochastic fluctuations across independent simulations.

    For each n and initial-condition group:
      1. Compute the time-averaged across-run standard deviation.
      2. Bootstrap independent runs to estimate a 95% confidence interval.
      3. Fit fluctuation(n) = C * n^(-alpha).
    """

    from scipy.stats import linregress

    states = ("q", "pd", "pc0", "pc1")
    parameter = GROUP_PARAMETER
    rng = np.random.default_rng(seed)

    # Group runs by system size and initial condition.
    groups = {}

    for run in runs:
        params = run["params"]
        n = float(params["n"])
        ic = float(params[parameter])

        groups.setdefault((n, ic), []).append(run["data"])

    results = []

    for (n, ic), group_runs in sorted(groups.items()):

        m = len(group_runs)

        if m < 2:
            continue

        state_columns = [
            get_state_columns(df) for df in group_runs
        ]

        # Common time interval.
        t_start = max(df["time"].min() for df in group_runs)
        t_end = min(df["time"].max() for df in group_runs)

        times = group_runs[0]["time"].to_numpy()
        times = times[(times >= t_start) & (times <= t_end)]

        if len(times) < 2:
            continue

        duration = times[-1] - times[0]

        if duration <= 0:
            continue

        for state in states:

            # Interpolate all trajectories onto a common time grid.
            trajectories = np.array([
                np.interp(
                    times,
                    df["time"].to_numpy(),
                    df[columns[state]].to_numpy(dtype=float)
                )
                for df, columns in zip(group_runs, state_columns)
            ])

            # Original estimate.
            variance_t = np.var(trajectories, axis=0, ddof=1)

            fluctuation = np.sqrt(
                np.trapezoid(variance_t, times) / duration
            )

            # Bootstrap by resampling independent runs.
            bootstrap_values = []

            for _ in range(n_boot):
                indices = rng.integers(0, m, size=m)
                sample = trajectories[indices]

                bootstrap_variance = np.var(
                    sample, axis=0, ddof=1
                )

                bootstrap_fluctuation = np.sqrt(
                    np.trapezoid(bootstrap_variance, times)
                    / duration
                )

                bootstrap_values.append(bootstrap_fluctuation)

            bootstrap_values = np.asarray(bootstrap_values)

            # Approximate 95% bootstrap confidence interval.
            bootstrap_se = np.std(bootstrap_values, ddof=1)

            ci_low = max(
                fluctuation - 1.96 * bootstrap_se,
                np.finfo(float).tiny
            )
            ci_high = fluctuation + 1.96 * bootstrap_se

            results.append({
                "n": n,
                parameter: ic,
                "variable": state,
                "fluctuation": fluctuation,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "bootstrap_se": bootstrap_se,
                "runs": m,
            })

    summary = pd.DataFrame(results)

    if summary.empty:
        raise ValueError(
            "No groups with at least two independent runs were found."
        )

    # Plot all four densities.
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8),
        constrained_layout=True
    )
    axes = axes.flatten()

    ic_values = sorted(summary[parameter].unique())
    colours = plt.cm.tab10(np.linspace(0, 1, len(ic_values)))

    for ax, state in zip(axes, states):

        subset = summary[summary["variable"] == state]

        for ic, colour in zip(ic_values, colours):

            data = (
                #subset[subset[parameter] == ic]
                subset[
                    (subset[parameter] == ic) &
                    (subset["n"] >= 1500)
                ]
                .sort_values("n")
            )

            if data.empty:
                continue

            x = data["n"].to_numpy(dtype=float)
            y = data["fluctuation"].to_numpy(dtype=float)

            lower = data["ci95_low"].to_numpy(dtype=float)
            upper = data["ci95_high"].to_numpy(dtype=float)

            # Bootstrap confidence intervals.
            ax.errorbar(
                x,
                y,
                yerr=np.vstack((y - lower, upper - y)),
                fmt="o",
                color=colour,
                capsize=3,
                markersize=5,
                label=f"{parameter}={ic:g}",
            )

            # Power-law fit: fluctuation = C * n^(-alpha).
            mask = (
                (x > 0)
                & (y > 0)
                & np.isfinite(y)
            )

            if np.count_nonzero(mask) < 2:
                continue

            fit = linregress(
                np.log(x[mask]),
                np.log(y[mask])
            )

            alpha = -fit.slope
            C = np.exp(fit.intercept)
            r_squared = fit.rvalue ** 2

            x_fit = np.geomspace(
                x[mask].min(),
                x[mask].max(),
                100
            )
            y_fit = C * x_fit ** (-alpha)

            ax.plot(
                x_fit,
                y_fit,
                "--",
                color=colour,
                linewidth=1.5,
                label=(
                    rf"Fit: $n^{{-{alpha:.2f}}}$, "
                    rf"$R^2={r_squared:.3f}$"
                )
            )

            print(
                f"{state}, {parameter}={ic:g}: "
                f"alpha={alpha:.3f}, "
                f"R²={r_squared:.4f}"
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"System size $n$", fontsize=LABEL_SIZE)
        ax.set_ylabel("Time-averaged SD", fontsize=LABEL_SIZE)
        ax.set_title(DENSITY_LABELS[state], fontsize=TITLE_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_SIZE)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=LEGEND_SIZE)

    fig.suptitle(
        f"Stochastic fluctuations vs system size "
        f"(beta={FILTER_BETA})",
        fontsize=TITLE_SIZE
    )

    return fig, summary



def main() -> int:
    folder = (OUTPUT_ROOT / PLOT_FOLDER).resolve()
    try:
        folder.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        raise ValueError("PLOT_FOLDER must be inside output/")
    if not folder.is_dir():
        raise FileNotFoundError(f"Output folder not found: {folder}")

    paths = sorted(folder.glob(PLOT_PATTERN))
    if not paths:
        raise FileNotFoundError(
            f"No CSV files matching {PLOT_PATTERN!r} in {folder}"
        )


    rows = []
    runs = []
    for path in paths:
        try:
            data, params = load_run(path)
            if FILTER_BETA is not None and not np.isclose(float(params["beta"]), FILTER_BETA):
                continue
            errors = run_errors(data, params)
            runs.append({
                "data": data,
                "params": params
            })
            row = {
                "n": float(params["n"]),
                GROUP_PARAMETER: float(params[GROUP_PARAMETER]),
                "file": path.name,
                **{f"{state}_error": value for state, value in errors.items()},
            }
            rows.append(row)
            print(
                f"Processed {path.name}: "
                f"n={row['n']:g}, {GROUP_PARAMETER}={row[GROUP_PARAMETER]:g}"
            )
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
            print(f"Skipping {path.name}: {error}", file=sys.stderr)

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No usable runs were found")

    output_dir = folder / "plots" / f"beta{FILTER_BETA}"#"ode_error_vs_n"
    output_dir.mkdir(parents=True, exist_ok=True)

    for state, label in DENSITY_LABELS.items():
        error_column = f"{state}_error"

        summary = (
            results.groupby(["n", GROUP_PARAMETER])[error_column]
            .agg(mean_error="mean", std_error="std", runs="count")
            .reset_index()
            .sort_values(["n", GROUP_PARAMETER])
        )
        summary["std_error"] = summary["std_error"].fillna(0.0)
        summary["sem"] = summary["std_error"] / np.sqrt(summary["runs"])
        summary["sem"] = summary["sem"].fillna(0.0)
        summary["ci95"] = t.ppf(0.975, summary["runs"] - 1) * summary["sem"]

        stem = f"{state}_error_vs_n"
        csv_path = output_dir / f"{stem}.csv"
        png_path = output_dir / f"{stem}.png"
        summary.to_csv(csv_path, index=False)

        fig, ax = plt.subplots(figsize=(8, 5))
        for group_value, group in summary.groupby(GROUP_PARAMETER):
            group = group.sort_values("n")
            ax.errorbar(
                group["n"],
                group["mean_error"],
                yerr = group["ci95"], #group["sem"],
                #yerr=group["std_error"],
                marker="o",
                capsize=3,
                linewidth=1.5,
                label=f"{GROUP_PARAMETER}={group_value:g}",
            )

        if LOG_X_AXIS:
            ax.set_xscale("log")
        ax.set_xlabel(r"System size $n$", fontsize=LABEL_SIZE)
        ax.set_ylabel("Time-averaged RMSE", fontsize=LABEL_SIZE)
        ax.set_title(f"ODE approximation error: {label}", fontsize=TITLE_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_SIZE)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=LEGEND_SIZE)
        # fig.tight_layout()
        # fig.savefig(png_path, dpi=300)
        

        from scipy.stats import linregress

        # colours of the data lines, in the order they were plotted
        data_lines = [l for l in ax.get_lines()]
        colors = [l.get_color() for l in data_lines]

        for i, (group_value, group) in enumerate(summary.groupby(GROUP_PARAMETER)):
            group = group.sort_values("n")
            x = group["n"].to_numpy(dtype=float)
            y = group["mean_error"].to_numpy(dtype=float)

            mask = (x > 0) & (y > 0) & np.isfinite(y)
            if mask.sum() < 2:
                continue
            fit = linregress(np.log(x[mask]), np.log(y[mask]))

            alpha = -fit.slope
            C = np.exp(fit.intercept)

            x_fit = np.geomspace(x[mask].min(), x[mask].max(), 100)
            y_fit = C * x_fit**(-alpha)

            ax.plot(
                x_fit, y_fit, "--",
                color=colors[i] if i < len(colors) else None,
                label=f"Fit: $n^{{-{alpha:.2f}}}$, $R^2={fit.rvalue**2:.3f}$",
            )

            print(f"{GROUP_PARAMETER}={group_value:g}: "
                  f"alpha={alpha:.3f}, R²={fit.rvalue**2:.4f}")

        ax.legend(fontsize=LEGEND_SIZE)      # <- after the fits
        fig.tight_layout()
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        print(f"Wrote {png_path}")
        print(f"Wrote {csv_path}")

    # Save the per-run values too, so individual runs can be inspected.
    results.to_csv(output_dir / "per_run_errors.csv", index=False)
    print(f"Wrote {output_dir / 'per_run_errors.csv'}")

    fig_fluct, fluctuation_summary = plot_fluctuations_vs_n(runs)

    if SAVE_PLOTS:
        fig_fluct.savefig(
            output_dir / "fluctuations_vs_n.png",
            dpi=200, bbox_inches="tight"
        )

        fluctuation_summary.to_csv(
            output_dir / "fluctuations_vs_n.csv",
            index=False
        )

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig_fluct)
        
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
