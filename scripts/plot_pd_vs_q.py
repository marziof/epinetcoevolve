"""
Plot p_d against q for existing SIS simulation runs.

Expected input:
    output/<PLOT_FOLDER>/*.csv

Expected data columns:
    time, q, pd

The script filters files by beta and simulation n (parsed from filenames),
then plots full and post-transient phase-plane trajectories. It also computes
a binned, across-run spread of p_d at fixed q.

Run from the project root:
    python scripts/plot_pd_vs_q.py

Adjust the configuration block below if needed.
"""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

s_params = "S2"
t="T200"

OUTPUT_ROOT = Path("output")
#PLOT_FOLDER = "S3_n_sweep_sweep_T200.0-runs_rho1.0"
PLOT_FOLDER = f"{s_params}_IC_single_{t}.0-runs_rho0.1"#"S3_IC_single_{t}.0-runs_rho1.0"

PLOT_PATTERN = "*.csv"

BETA = 5.0
SIMULATION_N = 2000
# None = plot all initial conditions
# Example: (0.1, 0.5) = plot only this IC
SELECTED_IC = None

# Discard the first fraction of each run when testing post-transient collapse.
# Set to 0.0 to retain the entire trajectory, or change to e.g. 0.2.
TRANSIENT_FRACTION = 0.2

# Number of q-bins used for the across-run spread plot.
N_Q_BINS = 25
MIN_RUNS_PER_BIN = 2

OUTPUT_DIR = Path(f"plots/{s_params}/{t}")
SHOW_PLOTS = True
SAVE_PLOTS = True


# ---------------------------------------------------------------------
# File selection and loading
# ---------------------------------------------------------------------

IC_PATTERN = re.compile(
    r"_p1(?P<p1>[\d.eE+-]+)_p01(?P<p01>[\d.eE+-]+)_nsim"
)

def parse_initial_conditions(filename):
    match = IC_PATTERN.search(filename)
    if match is None:
        return None

    return (
        float(match.group("p1")),
        float(match.group("p01")),
    )


def parse_filename_parameters(path):
    """Extract beta and simulation n from a simulation filename."""
    name = path.stem

    beta_match = re.search(r"(?:^|_)beta([-+0-9.eE]+)", name)
    # Prefer the final __n... suffix (e.g. __n2000-r10), rather than
    # an earlier parameter such as params_n5000.
    n_match = re.search(r"__n(\d+)(?:[-_]|$)", name)
    if n_match is None:
        n_matches = list(re.finditer(r"(?:^|_)n(\d+)(?:[-_]|$)", name))
        n_match = n_matches[-1] if n_matches else None

    beta = float(beta_match.group(1)) if beta_match else None
    n = int(n_match.group(1)) if n_match else None
    return beta, n



def load_runs():
    folder = OUTPUT_ROOT / PLOT_FOLDER
    if not folder.is_dir():
        raise FileNotFoundError(f"Simulation folder not found: {folder.resolve()}")

    files = sorted(folder.glob(PLOT_PATTERN))
    selected_files = []

    for path in files:
        beta, n = parse_filename_parameters(path)
        if beta is None or n is None:
            continue
        if np.isclose(beta, BETA, rtol=0, atol=1e-9) and n == SIMULATION_N:
            selected_files.append(path)

    if not selected_files:
        raise FileNotFoundError(
            f"No files matched beta={BETA} and n={SIMULATION_N} "
            f"in {folder.resolve()}.\n"
            "Check the filename format and the configuration block."
        )

    runs = []

    for path in selected_files:
        # Extract initial conditions from filename
        ic = parse_initial_conditions(path.name)
        if ic is None:
            print(f"Skipping {path.name}: could not parse initial conditions")
            continue

        p1, p01 = ic

        # Simulation files may begin with comment/metadata lines
        df = pd.read_csv(path, comment="#")
        df.columns = [str(c).strip() for c in df.columns]

        required = {"time", "q", "p_d"}
        missing = required.difference(df.columns)

        if missing:
            print(f"\nSkipping: {path.name}")
            print(f"  Actual columns: {list(df.columns)}")
            print(f"  Missing columns: {sorted(missing)}")
            print(df.head(3))
            continue

        df = df[["time", "q", "p_d"]].apply(
            pd.to_numeric, errors="coerce"
        )
        df = df.rename(columns={"p_d": "pd"})
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        df = df.sort_values("time").drop_duplicates("time")

        print(
            f"{path.name}: {len(df)} valid rows "
            f"(p1={p1}, p01={p01})"
        )

        if len(df) < 2:
            print(f"Skipping {path.name}: fewer than two valid observations")
            continue

        t0 = float(df["time"].iloc[0])
        t1 = float(df["time"].iloc[-1])

        cutoff = t0 + TRANSIENT_FRACTION * (t1 - t0)
        post = df[df["time"] >= cutoff].copy()

        runs.append({
            "name": path.stem,
            "path": path,
            "data": df,
            "post": post,
            "q0": float(df["q"].iloc[0]),
            "pd0": float(df["pd"].iloc[0]),
            "p1": p1,
            "p01": p01,
            "cutoff": cutoff,
        })

    if not runs:
        raise RuntimeError(
            "Files matched the filters, but none had usable time series."
        )

        # Identify available initial-condition groups
    groups = sorted({
        (run["p1"], run["p01"]) for run in runs
    })

    print(f"\nLoaded {len(runs)} runs.")
    print(f"Found {len(groups)} initial-condition groups:")

    for p1, p01 in groups:
        count = sum(
            run["p1"] == p1 and run["p01"] == p01
            for run in runs
        )
        print(f"  p1={p1}, p01={p01}: {count} runs")

    # Optionally select a single initial-condition group
    if SELECTED_IC is not None:
        runs = [
            run for run in runs
            if np.isclose(run["p1"], SELECTED_IC[0])
            and np.isclose(run["p01"], SELECTED_IC[1])
        ]

        if not runs:
            raise ValueError(
                f"No runs found for SELECTED_IC={SELECTED_IC}. "
                f"Available groups: {groups}"
            )

        print(f"\nSelected IC: {SELECTED_IC} ({len(runs)} runs)")

    return runs


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_trajectories_full(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    colours = plt.cm.tab20(np.linspace(0, 1, max(len(runs), 2)))

    for i, run in enumerate(runs):
        colour = colours[i % len(colours)]
        label = f"run {i + 1}: q0={run['q0']:.3g}, pd0={run['pd0']:.3g}"

        d = run["data"]
        p = run["post"]

        axes[0].plot(d["q"], d["pd"], color=colour, alpha=0.85,
                     linewidth=1.2, label=label)
        axes[1].plot(p["q"], p["pd"], color=colour, alpha=0.85,
                     linewidth=1.2, label=label)

        # Mark the start of each post-transient segment.
        if len(p):
            axes[1].scatter(p["q"].iloc[0], p["pd"].iloc[0],
                            color=[colour], s=22, zorder=3)

    axes[0].set_title("Full trajectories")
    axes[1].set_title(f"After transient ({TRANSIENT_FRACTION:.0%} of run)")
    for ax in axes:
        ax.set_xlabel(r"Infected fraction $q$")
        ax.set_ylabel(r"Disagreement density $p_d$")
        ax.grid(alpha=0.25)

    axes[0].legend(fontsize=7, loc="best")
    axes[1].legend(fontsize=7, loc="best")

    fig.suptitle(f"$p_d$ against $q$: beta={BETA}, n={SIMULATION_N}, "
                 f"{len(runs)} runs")
    return fig


def compute_binned_spread(runs):
    """
    For each run, average p_d among its post-transient observations in each
    q-bin. Then compute the mean and standard deviation across runs.

    This gives each run at most one contribution per bin, reducing the
    overweighting of runs that spend longer in a particular q-range.
    """
    q_all = np.concatenate([
        r["post"]["q"].to_numpy(dtype=float)
        for r in runs if len(r["post"])
    ])
    if len(q_all) == 0:
        raise RuntimeError("No post-transient observations available.")

    q_min, q_max = float(np.min(q_all)), float(np.max(q_all))
    if np.isclose(q_min, q_max):
        raise RuntimeError("Post-transient q values have no spread; cannot bin them.")

    edges = np.linspace(q_min, q_max, N_Q_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    per_run_bin_means = []
    for run in runs:
        d = run["post"]
        if d.empty:
            continue
        bin_id = np.digitize(d["q"].to_numpy(), edges[1:-1])
        values = np.full(N_Q_BINS, np.nan)
        for b in range(N_Q_BINS):
            mask = bin_id == b
            if np.any(mask):
                values[b] = float(d["pd"].to_numpy()[mask].mean())
        per_run_bin_means.append(values)

    matrix = np.asarray(per_run_bin_means)
    counts = np.sum(np.isfinite(matrix), axis=0)
    means = np.full(N_Q_BINS, np.nan)
    stds = np.full(N_Q_BINS, np.nan)

    for b in range(N_Q_BINS):
        vals = matrix[:, b]
        vals = vals[np.isfinite(vals)]
        if len(vals) >= MIN_RUNS_PER_BIN:
            means[b] = vals.mean()
            stds[b] = vals.std(ddof=1) if len(vals) > 1 else 0.0

    summary = pd.DataFrame({
        "q_bin_center": centres,
        "mean_pd_across_runs": means,
        "std_pd_across_runs": stds,
        "runs_in_bin": counts,
    })
    return summary


# def plot_binned_spread(summary):
#     valid = summary["mean_pd_across_runs"].notna()
#     fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)

#     ax.errorbar(
#         summary.loc[valid, "q_bin_center"],
#         summary.loc[valid, "mean_pd_across_runs"],
#         yerr=summary.loc[valid, "std_pd_across_runs"],
#         fmt="o-",
#         capsize=3,
#         linewidth=1.2,
#         markersize=4,
#     )
#     ax.set_xlabel(r"Infected fraction $q$")
#     ax.set_ylabel(r"Mean $p_d$ across runs (error bars: SD)")
#     ax.set_title(r"Across-run spread of $p_d$ at fixed $q$")
#     ax.grid(alpha=0.25)
#     return fig





def plot_trajectories(runs):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), constrained_layout=True
    )

    groups = {}
    for run in runs:
        ic = (run["p1"], run["p01"])
        groups.setdefault(ic, []).append(run)

    colours = plt.cm.tab10(np.linspace(0, 1, len(groups)))

    for (ic, group_runs), colour in zip(groups.items(), colours):
        label = rf"$p_1={ic[0]},\ p_{{01}}={ic[1]}$"

        for i, run in enumerate(group_runs):
            d = run["data"]
            p = run["post"]

            axes[0].plot(
                d["q"], d["pd"],
                color=colour, alpha=0.65, linewidth=1.0,
                label=label if i == 0 else None
            )

            axes[1].plot(
                p["q"], p["pd"],
                color=colour, alpha=0.65, linewidth=1.0,
                label=label if i == 0 else None
            )

            if len(p):
                axes[1].scatter(
                    p["q"].iloc[0], p["pd"].iloc[0],
                    color=[colour], s=18, zorder=3
                )

            axes[1].scatter(
                p["q"].iloc[-1], p["pd"].iloc[-1],
                color=[colour],
                marker="X",
                s=65,
                edgecolors="black",
                linewidths=0.7,
                zorder=5
            )

    axes[0].set_title("Full trajectories")
    axes[1].set_title(
        f"After transient ({TRANSIENT_FRACTION:.0%} discarded)"
    )

    for ax in axes:
        ax.set_xlabel(r"Infected fraction $q$")
        ax.set_ylabel(r"Discordant-edge density $p_d$")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"$p_d$ against $q$: beta={BETA}, n={SIMULATION_N}, "
        f"{len(runs)} runs"
    )

    return fig

def plot_trajectories_grouped(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2),
                             constrained_layout=True)

    groups = {}
    for run in runs:
        key_ic = (run["p1"], run["p01"])
        groups.setdefault(key_ic, []).append(run)

    colours = plt.cm.tab10(np.linspace(0, 1, len(groups)))

    for ax, key, title in [
        (axes[0], "data", "Full trajectories"),
        (axes[1], "post", "After transient"),
    ]:
        # Common q-bins across all groups
        q_values = np.concatenate([
            r[key]["q"].to_numpy(dtype=float)
            for r in runs if len(r[key])
        ])

        edges = np.linspace(q_values.min(), q_values.max(), 40)
        centres = 0.5 * (edges[:-1] + edges[1:])

        for (ic, group_runs), colour in zip(groups.items(), colours):
            run_means = []

            for run in group_runs:
                d = run[key]
                if d.empty:
                    continue

                bin_id = np.digitize(d["q"].to_numpy(), edges[1:-1])
                values = np.full(len(centres), np.nan)

                for b in range(len(centres)):
                    mask = bin_id == b
                    if np.any(mask):
                        values[b] = d["pd"].to_numpy()[mask].mean()

                run_means.append(values)

            if not run_means:
                continue

            matrix = np.asarray(run_means)

            mean = np.nanmean(matrix, axis=0)
            count = np.sum(np.isfinite(matrix), axis=0)

            # Avoid warnings for bins with fewer than two runs
            std = np.full(len(centres), np.nan)
            for b in range(len(centres)):
                vals = matrix[:, b]
                vals = vals[np.isfinite(vals)]
                if len(vals) >= 2:
                    std[b] = np.std(vals, ddof=1)

            valid = (count >= 2) & np.isfinite(std)

            label = rf"$p_1={ic[0]},\ p_{{01}}={ic[1]}$"

            ax.plot(centres[valid], mean[valid],
                    color=colour, linewidth=2, label=label)

            ax.fill_between(
                centres[valid],
                mean[valid] - std[valid],
                mean[valid] + std[valid],
                color=colour, alpha=0.15



            )

        ax.set_title(title)
        ax.set_xlabel(r"Infected fraction $q$")
        ax.set_ylabel(r"Discordant-edge density $p_d$")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"$p_d$ against $q$: beta={BETA}, n={SIMULATION_N}, "
        f"{len(runs)} runs"
    )

    return fig



# ANALYSIS

# def analyse_post_transient_cloud(runs):
#     # Give each run equal weight by taking at most 500 evenly spaced points.
#     samples = []

#     for run in runs:
#         d = run["post"]
#         if len(d) == 0:
#             continue

#         indices = np.linspace(
#             0, len(d) - 1, min(500, len(d)), dtype=int
#         )
#         samples.append(
#             d.iloc[indices][["q", "pd"]].to_numpy(dtype=float)
#         )

#     X = np.vstack(samples)

#     # Centre and covariance
#     centre = X.mean(axis=0)
#     covariance = np.cov(X, rowvar=False)

#     eigenvalues, eigenvectors = np.linalg.eigh(covariance)
#     order = np.argsort(eigenvalues)[::-1]
#     eigenvalues = eigenvalues[order]
#     eigenvectors = eigenvectors[:, order]

#     ratio = eigenvalues[1] / eigenvalues[0]

#     print("\n--- Post-transient cloud analysis ---")
#     print(f"Number of observations: {len(X)}")
#     print(f"Centre: q={centre[0]:.5f}, pd={centre[1]:.5f}")
#     print(f"SD:     q={X[:, 0].std():.5f}, pd={X[:, 1].std():.5f}")
#     print(f"Eigenvalues: {eigenvalues}")
#     print(f"Minor/major eigenvalue ratio: {ratio:.5f}")

#     # Plot cloud and principal directions
#     fig, ax = plt.subplots(figsize=(7, 6))

#     ax.scatter(X[:, 0], X[:, 1], s=5, alpha=0.15)

#     # Principal directions, scaled by one standard deviation
#     for i in range(2):
#         direction = eigenvectors[:, i] * np.sqrt(eigenvalues[i])
#         ax.plot(
#             [centre[0] - direction[0], centre[0] + direction[0]],
#             [centre[1] - direction[1], centre[1] + direction[1]],
#             linewidth=2,
#             label=f"PC{i+1}: eigenvalue={eigenvalues[i]:.3e}"
#         )

#     ax.scatter(*centre, color="red", marker="x",
#                s=100, label="Cloud centre")

#     ax.set_xlabel(r"Infected fraction $q$")
#     ax.set_ylabel(r"Disagreement density $p_d$")
#     ax.set_title("Post-transient cloud and principal directions")
#     ax.legend()
#     ax.grid(alpha=0.25)

#     return fig


def analyse_post_transient_cloud(runs):
    fig, ax = plt.subplots(figsize=(7, 6))

    groups = {}
    for run in runs:
        ic = (run["p1"], run["p01"])
        groups.setdefault(ic, []).append(run)

    colours = plt.cm.tab10(np.linspace(0, 1, len(groups)))

    for (ic, group_runs), colour in zip(groups.items(), colours):
        samples = []

        for run in group_runs:
            d = run["post"]
            if len(d) == 0:
                continue

            indices = np.linspace(
                0, len(d) - 1, min(500, len(d)), dtype=int
            )
            samples.append(
                d.iloc[indices][["q", "pd"]].to_numpy(dtype=float)
            )

        if not samples:
            continue

        X = np.vstack(samples)
        centre = X.mean(axis=0)

        ax.scatter(
            X[:, 0], X[:, 1],
            s=5, alpha=0.18, color=colour
        )

        ax.scatter(
            centre[0], centre[1],
            color=colour, marker="x", s=100,
            label=rf"$p_1={ic[0]},\ p_{{01}}={ic[1]}$"
        )

        print(
            f"IC {ic}: centre q={centre[0]:.5f}, "
            f"pd={centre[1]:.5f}"
        )

    ax.set_xlabel(r"Infected fraction $q$")
    ax.set_ylabel(r"Discordant-edge density $p_d$")
    ax.set_title("Post-transient cloud by initial condition")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    return fig


# def plot_conditional_spread(runs):
#     n_bins = 25

#     # Common q-range across all post-transient runs
#     q_all = np.concatenate([
#         r["post"]["q"].to_numpy()
#         for r in runs if len(r["post"])
#     ])

#     edges = np.linspace(q_all.min(), q_all.max(), n_bins + 1)
#     centres = 0.5 * (edges[:-1] + edges[1:])

#     # One mean pd value per run and q-bin
#     run_values = []

#     for run in runs:
#         d = run["post"]
#         values = np.full(n_bins, np.nan)

#         bin_id = np.digitize(d["q"].to_numpy(), edges[1:-1])

#         for b in range(n_bins):
#             mask = bin_id == b
#             if np.any(mask):
#                 values[b] = d["pd"].to_numpy()[mask].mean()

#         run_values.append(values)

#     matrix = np.asarray(run_values)

#     means = np.nanmean(matrix, axis=0)
#     stds = np.nanstd(matrix, axis=0, ddof=1)
#     counts = np.sum(np.isfinite(matrix), axis=0)

#     valid = counts >= 2


#     from numpy.polynomial import Polynomial

#     # Fit only bins with at least 5 contributing runs
#     fit_mask = counts >= 5
#     x = centres[fit_mask]
#     y = means[fit_mask]

#     # Weighted cubic polynomial fit
#     weights = np.sqrt(counts[fit_mask])
#     fit = Polynomial.fit(x, y, deg=3, w=weights)
#     y_fit = fit(x)

#     # Goodness of fit
#     ss_res = np.sum((y - y_fit)**2)
#     ss_tot = np.sum((y - y.mean())**2)
#     r2 = 1 - ss_res / ss_tot
#     rmse = np.sqrt(np.mean((y - y_fit)**2))

#     print("\n--- Cubic fit: pd = Phi(q) ---")
#     print(fit.convert())
#     print(f"R² = {r2:.6f}")
#     print(f"RMSE = {rmse:.6e}")


#     fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True,constrained_layout=True)

#     # Mean relationship
#     axes[0].plot(centres[valid], means[valid], "o-")
#     axes[0].set_ylabel(r"Mean $p_d$")
#     axes[0].set_title(r"Conditional mean: $p_d$ given $q$")
#     axes[0].grid(alpha=0.25)

#     # Plot the fitted curve on the conditional mean panel
#     x_fit = np.linspace(x.min(), x.max(), 200)
#     axes[0].plot(
#         x_fit, fit(x_fit),
#         "--", color="black", linewidth=2,
#         label=f"Cubic fit (R²={r2:.4f})"
#     )
#     axes[0].legend()

#     # Conditional spread
#     axes[1].plot(centres[valid], stds[valid], "o-")
#     axes[1].set_xlabel(r"Infected density $q$")
#     axes[1].set_ylabel(r"SD of $p_d$ across runs")
#     axes[1].set_title("Conditional spread")
#     axes[1].grid(alpha=0.25)

#     axes[2].plot(centres, counts, "o-")
#     axes[2].set_xlabel(r"Infected density $q$")
#     axes[2].set_ylabel("Number of runs")
#     axes[2].set_title("Coverage across runs")
#     axes[2].set_ylim(0, len(runs) + 1)
#     axes[2].grid(alpha=0.25)

#     return fig


def plot_conditional_spread(runs, degree=2):
    n_bins = 25

    # Common q-range across all post-transient runs
    q_all = np.concatenate([
        r["post"]["q"].to_numpy()
        for r in runs if len(r["post"])
    ])

    edges = np.linspace(q_all.min(), q_all.max(), n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    # One mean pd value per run and q-bin
    run_values = []

    for run in runs:
        d = run["post"]
        values = np.full(n_bins, np.nan)

        bin_id = np.digitize(d["q"].to_numpy(), edges[1:-1])

        for b in range(n_bins):
            mask = bin_id == b
            if np.any(mask):
                values[b] = d["pd"].to_numpy()[mask].mean()

        run_values.append(values)

    matrix = np.asarray(run_values)

    means = np.nanmean(matrix, axis=0)
    stds = np.nanstd(matrix, axis=0, ddof=1)
    counts = np.sum(np.isfinite(matrix), axis=0)

    # Plot points with at least 2 contributing runs
    valid = counts >= 2

    # Fit only bins with at least 5 contributing runs
    fit_mask = counts >= 5
    x = centres[fit_mask]
    y = means[fit_mask]

    if len(x) <= degree:
        raise ValueError("Not enough populated bins for polynomial fit.")

    from numpy.polynomial import Polynomial

    weights = np.sqrt(counts[fit_mask])
    fit = Polynomial.fit(x, y, deg=degree, w=weights)
    y_fit = fit(x)

    # Goodness of fit
    ss_res = np.sum((y - y_fit)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(np.mean((y - y_fit)**2))

    coeffs = fit.convert().coef


    print(f"\n--- Degree-{degree} fit: pd = Phi(q) ---")
    print(fit.convert())
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6e}")


    # # Fit only bins with at least 5 contributing runs
    # fit_mask = counts >= 5
    # x = centres[fit_mask]
    # y = means[fit_mask]

    # weights = np.sqrt(counts[fit_mask])

    # # Constrained quadratic: pd = 0.5*q + a2*q^2
    # a2 = np.sum(weights**2 * x**2 * (y - 0.5*x)) / \
    #     np.sum(weights**2 * x**4)

    # y_fit = 0.5*x + a2*x**2

    # # Goodness of fit
    # ss_res = np.sum((y - y_fit)**2)
    # ss_tot = np.sum((y - y.mean())**2)
    # r2 = 1 - ss_res / ss_tot
    # rmse = np.sqrt(np.mean((y - y_fit)**2))

    # print("\n--- Constrained quadratic fit: pd = 0.5*q + a2*q^2 ---")
    # print(f"a2 = {a2:.6f}")
    # print(f"R² = {r2:.6f}")
    # print(f"RMSE = {rmse:.6e}")

    # Format coefficients for legend
    coeff_text = ", ".join(
        f"a{i}={c:.3g}" for i, c in enumerate(coeffs)
    )

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    ax.errorbar(
        centres[valid],
        means[valid],
        yerr=stds[valid],
        fmt="o",
        color="royalblue",
        ecolor="steelblue",
        markersize=5,
        capsize=3,
        elinewidth=1.2,
        label="Conditional mean ± SD"
    )

    x_fit = np.linspace(x.min(), x.max(), 200)

    ax.plot(
        x_fit,
        fit(x_fit),
        color="darkred",
        linewidth=2,
        label=(
            f"Degree-{degree} fit\n"
            f"{coeff_text}\n"
            f"$R^2={r2:.4f}$"
        )
    )

    # ax.plot(
    #     x_fit,
    #     0.5*x_fit + a2*x_fit**2,
    #     color="darkred",
    #     linewidth=2,
    #     label=rf"$p_d=0.5q+{a2:.3g}q^2$ ($R^2={r2:.4f}$)"
    # )

    ax.set_xlabel(r"Infected density $q$")
    ax.set_ylabel(r"Mean $p_d$")
    ax.set_title(r"Conditional mean: $p_d$ given $q$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    return fig



def plot_conditional_by_ic(runs):
    n_bins = N_Q_BINS

    q_all = np.concatenate([
        r["post"]["q"].to_numpy(dtype=float)
        for r in runs if len(r["post"])
    ])

    edges = np.linspace(q_all.min(), q_all.max(), n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    groups = {}
    for run in runs:
        ic = (run["p1"], run["p01"])
        groups.setdefault(ic, []).append(run)

    colours = plt.cm.tab10(np.linspace(0, 1, len(groups)))

    fig, axes = plt.subplots(
        3, 1, figsize=(8, 10), sharex=True,
        constrained_layout=True
    )

    for (ic, group_runs), colour in zip(groups.items(), colours):
        run_values = []

        for run in group_runs:
            d = run["post"]
            values = np.full(n_bins, np.nan)

            bin_id = np.digitize(
                d["q"].to_numpy(), edges[1:-1]
            )

            for b in range(n_bins):
                mask = bin_id == b
                if np.any(mask):
                    values[b] = d["pd"].to_numpy()[mask].mean()

            run_values.append(values)

        matrix = np.asarray(run_values)

        means = np.full(n_bins, np.nan)
        stds = np.full(n_bins, np.nan)
        counts = np.sum(np.isfinite(matrix), axis=0)

        for b in range(n_bins):
            vals = matrix[:, b]
            vals = vals[np.isfinite(vals)]

            if len(vals) >= MIN_RUNS_PER_BIN:
                means[b] = vals.mean()
                if len(vals) >= 2:
                    stds[b] = vals.std(ddof=1)

        valid = counts >= MIN_RUNS_PER_BIN
        label = rf"$p_1={ic[0]},\ p_{{01}}={ic[1]}$"

        # Conditional mean
        axes[0].plot(
            centres[valid], means[valid],
            "o-", color=colour, markersize=3,
            label=label
        )

        # Conditional standard deviation
        axes[1].plot(
            centres[valid], stds[valid],
            "o-", color=colour, markersize=3,
            label=label
        )

        # Number of runs contributing to each bin
        axes[2].plot(
            centres, counts,
            "o-", color=colour, markersize=3,
            label=label
        )

    axes[0].set_ylabel(r"Mean $p_d$")
    axes[0].set_title("Conditional mean")
    axes[1].set_ylabel(r"SD of $p_d$")
    axes[1].set_title("Within-IC conditional spread")
    axes[2].set_ylabel("Number of runs")
    axes[2].set_xlabel(r"Infected fraction $q$")
    axes[2].set_title("Coverage")

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    return fig



def main():
    runs = load_runs()
    print(f"Loaded {len(runs)} runs for beta={BETA}, n={SIMULATION_N}.")
    print(f"Post-transient cutoff: first {TRANSIENT_FRACTION:.0%} of each run discarded.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"pd_vs_q_beta{BETA:g}_n{SIMULATION_N}"

    fig1 = plot_trajectories(runs)
    fig2 = plot_conditional_spread(runs)  #plot_conditional_by_ic(runs)
    fig3 = analyse_post_transient_cloud(runs)
    fig4 = plot_trajectories_grouped(runs)

    if SAVE_PLOTS:
        suffix = (
            "all_IC" if SELECTED_IC is None
            else f"p1{SELECTED_IC[0]}_p01{SELECTED_IC[1]}"
        )
        stem = f"pd_vs_q_beta{BETA:g}_n{SIMULATION_N}_{suffix}"

        paths = [
            OUTPUT_DIR / f"{stem}_trajectories.png",
            OUTPUT_DIR / f"{stem}_conditional.png",
            OUTPUT_DIR / f"{stem}_cloud.png",
            OUTPUT_DIR / f"{stem}_traj_grouped.png",
        ]

        for fig, path in zip([fig1, fig2, fig3, fig4], paths):
            fig.savefig(path, dpi=300, bbox_inches="tight")
            print(f"Saved: {path}")

    if SHOW_PLOTS:
        plt.show()
    else:
        for fig in [fig1, fig2, fig3, fig4]:
            plt.close(fig)

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)
        plt.close(fig4)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise
