#!/usr/bin/env python3
"""Create plots from simulation CSV files produced by ``menu.py``.

Edit the PLOT_* block for repeatable plotting, then run
``python scripts/run_plots.py --manual``. The script also supports an
interactive menu and command-line options.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"

# Edit this block for repeatable plots.
# PLOT_MODE = "multiple"  # single, multiple, errors, or bifurcation, "rho_critical", "rho_heatmap"
# PLOT_FOLDER = "S3_explore_single_n5000_T200.0-runs_rho0.1"  # "manual-runs"
# PLOT_PATTERN = "*.csv" #"*_nsim10-r*.csv"
# PLOT_COMPONENT = "vertex"  # both, vertex, or edge (single/multiple modes)
# PLOT_OUTPUT = f"plots/{PLOT_MODE}_{PLOT_FOLDER}_{PLOT_COMPONENT}_explore.png"
# PLOT_PARAMETER = "beta"  # parameter used by bifurcation mode
# PLOT_MULTIPLE_PARAMETER_VALUE: float | None = None #1.5 #40.0  # e.g. 1.15; None keeps all matching values
# PLOT_GROUP_BY = "p1"  # separate bifurcation curves by this fixed parameter
# PLOT_PARAMETER_RANGE: tuple[float | None, float | None] = (None, None)#(100, 5000)# (1.2, 1.3) #(, 2)  # e.g. (0.5, 1.5)
# PLOT_P1_VALUES: list[float] | None = [0.05, 0.95] #[100, 500, 1000, 2000,5000]  # e.g. [0.05], [0.05, 0.95], or None for all

PLOT_MODE = "multiple"
PLOT_FOLDER = "S4/S4_n_sweep_T200.0-runs_rho0.63" #"S3_explore_single_n5000_T200.0-runs_rho0.1" #"S3_grid__sweep_n2000_T200.0-runs_rho0.1"#"S3_explore_single_n5000_T200.0-runs_rho0.1"
PLOT_PATTERN = "*.csv"
PLOT_COMPONENT = "vertex"
PLOT_PARAMETER = "beta" #"beta"
PLOT_MULTIPLE_PARAMETER_VALUE = 16.0
PLOT_OUTPUT = f"plots/TEST_{PLOT_MODE}_{PLOT_FOLDER}_{PLOT_COMPONENT}_{PLOT_PARAMETER}_{PLOT_MULTIPLE_PARAMETER_VALUE}.png"

PLOT_PARAMETER_RANGE = (0, 20)
PLOT_GROUP_BY = "p1"#"p1"
#PLOT_P1_VALUES = [100, 500, 1000, 2000, 4000] #[0.05, 0.95]  # These filenames show p1=0.05
PLOT_P1_VALUES = [0.5]  # None for all p1 values
PLOT_N_VALUES = [5000]
#PLOT_N_VALUES = [100, 500, 1000, 2000, 4000]  # None for all n
PLOT_FINAL_WINDOW = 1.0
PLOT_SHOW = False
PLOT_ODE = True
PLOT_ODE_METHOD = "DOP853"
PLOT_TITLE_SIZE = 16
PLOT_LABEL_SIZE = 14
PLOT_TICK_SIZE = 12
PLOT_LEGEND_SIZE = 11
# if values stop at a time less than 100, pad with the last value to the end of the longest run for mean/spread calculations
PAD_TO_END = False
def pad_to_end_func(data: pd.DataFrame, column: str, end_time: float) -> pd.DataFrame:
    if column not in data or data.empty:
        return data
    last_time = float(data["time"].max())
    if last_time >= end_time:
        return data
    last_value = float(data[column].iloc[-1])
    padding = pd.DataFrame({"time": [last_time, end_time], column: [last_value, last_value]})
    return pd.concat([data, padding], ignore_index=True)


PARAMETER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
ERROR_COLUMNS = (
    "drift_error",
    "identity_si_error",
    "identity_ss_error",
    "n_var_error",
    "n_cov_error",
)
RELATIVE_ERROR_COLUMNS = (
    "n_var_relative_error",
    "drift_relative_error",
)


def resolve_folder(folder: str) -> Path:
    candidate = (OUTPUT_ROOT / folder).resolve()
    try:
        candidate.relative_to(OUTPUT_ROOT.resolve())
    except ValueError as error:
        raise ValueError("--folder must name a directory inside output/") from error
    if not candidate.is_dir():
        raise FileNotFoundError(f"Output folder not found: {candidate}")
    return candidate


def parse_parameters(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return dict(PARAMETER_RE.findall(line))
            if line.strip():
                break
    return {}


def load_csv(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    data = pd.read_csv(path, comment="#")
    if "time" not in data.columns:
        raise ValueError(f"Missing time column in {path.name}")
    for column in data.columns:
        if column != "time":
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if {"n_var_s", "n_var_reference"}.issubset(data.columns):
        data["n_var_error"] = data["n_var_s"] - data["n_var_reference"]
    if {"n_cov_s", "n_cov_reference"}.issubset(data.columns):
        data["n_cov_error"] = data["n_cov_s"] - data["n_cov_reference"]
    if {"n_var_error", "n_var_reference"}.issubset(data.columns):
        reference = data["n_var_reference"].abs()
        data["n_var_relative_error"] = np.where(
            reference > 1e-12,
            data["n_var_error"] / reference,
            np.nan,
        )
    if {"drift_error", "drift_closed"}.issubset(data.columns):
        reference = data["drift_closed"].abs()
        data["drift_relative_error"] = np.where(
            reference > 1e-12,
            data["drift_error"] / reference,
            np.nan,
        )
    if {"p_d", "p_c0", "p_c1"}.issubset(data.columns):
        data["edge_density"] = data["p_d"] + data["p_c0"] + data["p_c1"]
    elif {"e00", "e01", "e11"}.issubset(data.columns):
        data["edge_density"] = data["e00"] + data["e01"] + data["e11"]
    return data, parse_parameters(path)


def output_path(folder: Path, requested: str | None, default_stem: str) -> Path:
    path = (OUTPUT_ROOT / requested).resolve() if requested else folder / f"{default_stem}.png"
    try:
        path.relative_to(OUTPUT_ROOT.resolve())
    except ValueError as error:
        raise ValueError("--out must point inside output/") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def vertex_columns(data: pd.DataFrame) -> list[tuple[str, str]]:
    columns = []
    if "q" in data:
        columns.append(("q", "q: vertex-1 density"))
    elif "col1" in data:
        columns.append(("col1", "vertex-1 density"))
    if "col0" in data:
        columns.append(("col0", "vertex-0 density"))
    return columns


def edge_columns(data: pd.DataFrame) -> list[tuple[str, str]]:
    candidates = [
        ("edge_density", "total edge density"),
        ("p_d", "discordant edges"),
        ("concordant_present", "concordant edges"),
        ("p_c0", "0-0 edges"),
        ("p_c1", "1-1 edges"),
    ]
    return [(column, label) for column, label in candidates if column in data]


def style_axis(axis: plt.Axes) -> None:
    axis.tick_params(axis="both", labelsize=PLOT_TICK_SIZE)


def ode_parameters(params: dict[str, str]) -> dict[str, float]:
    names = ("eta", "rho", "beta", "gamma", "sd0", "sd1", "sc0", "sc1")
    try:
        return {name: float(params[name]) for name in names}
    except (KeyError, ValueError) as error:
        raise ValueError(f"Missing ODE parameter in CSV header: {error}") from error


def ode_columns(data: pd.DataFrame) -> dict[str, str]:
    candidates = {
        "q": ("q", "col1"),
        "pd": ("p_d", "e01"),
        "pc0": ("p_c0", "e00"),
        "pc1": ("p_c1", "e11"),
    }
    result = {}
    for name, choices in candidates.items():
        column = next((choice for choice in choices if choice in data), None)
        if column is None:
            raise ValueError(f"CSV lacks the ODE density column for {name}")
        result[name] = column
    return result


def solve_ode(data: pd.DataFrame, params: dict[str, str], method: str = "DOP853") -> tuple[np.ndarray, np.ndarray]:
    """Solve the four-density ODE at the CSV's sample times."""
    columns = ode_columns(data)
    times = data["time"].dropna().to_numpy(dtype=float)
    times = np.unique(times)
    if len(times) < 2:
        raise ValueError("Need at least two sample times for ODE comparison")
    values = data.iloc[0]
    initial = np.array([values[columns[name]] for name in ("q", "pd", "pc0", "pc1")], dtype=float)
    if not np.all(np.isfinite(initial)):
        raise ValueError("Initial density row contains non-finite values")
    rates = ode_parameters(params)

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
            eta * (beta * (pd * pc0 / denominator - pd * pd / (2.0 * denominator))
                   + gamma * (2.0 * pc1 - pd))
            + rho * (2.0 * q * (1.0 - q) * sd0 - (sd0 + sd1) * pd),
            eta * (gamma * pd - beta * pd * pc0 / denominator)
            + rho * (sc0 * (1.0 - q) ** 2 - (sc0 + sc1) * pc0),
            eta * (beta * pd * pd / (2.0 * denominator) - 2.0 * gamma * pc1)
            + rho * (sc0 * q ** 2 - (sc0 + sc1) * pc1),
        ]

    solution = solve_ivp(rhs, (times[0], times[-1]), initial, t_eval=times,
                         method=method, rtol=1e-8, atol=1e-10)
    if not solution.success:
        raise ValueError(f"ODE solver failed: {solution.message}")
    return solution.t, solution.y


def plot_ode_sections(axes: np.ndarray, data: pd.DataFrame, params: dict[str, str],
                      sections: list[str], label_suffix: str = "") -> None:
    time, solution = solve_ode(data, params, PLOT_ODE_METHOD)
    density_columns = {
        "vertex": [(0, "q ODE")],
        "edge": [(1, "p_d ODE"), (2, "p_c0 ODE"), (3, "p_c1 ODE")],
    }
    for index, section in enumerate(sections):
        axis = axes[index, 0]
        for state_index, label in density_columns[section]:
            axis.plot(time, solution[state_index], linestyle="--", linewidth=1.8,
                      label=f"{label}{label_suffix}")


def plot_trajectory(data: pd.DataFrame, title: str, path: Path, show: bool,
                    component: str = "both", params: dict[str, str] | None = None) -> None:
    if component not in {"both", "vertex", "edge"}:
        raise ValueError("component must be both, vertex, or edge")
    if not vertex_columns(data) and not edge_columns(data):
        raise ValueError("CSV contains no recognised vertex or edge density columns")
    sections = [] if component == "both" else [component]
    if component == "both":
        sections = ["vertex", "edge"]
    figure, axes = plt.subplots(len(sections), 1, figsize=(9, 4 * len(sections)),
                                sharex=True, squeeze=False)
    for index, section in enumerate(sections):
        axis = axes[index, 0]
        columns = vertex_columns(data) if section == "vertex" else edge_columns(data)
        for column, label in columns:
            axis.plot(data["time"], data[column], label=label)
        axis.set_title("Vertex densities" if section == "vertex" else "Edge densities",
                       fontsize=PLOT_TITLE_SIZE)
        axis.legend(fontsize=PLOT_LEGEND_SIZE)
    if PLOT_ODE:
        if params is None:
            raise ValueError("ODE overlay requires CSV parameters")
        plot_ode_sections(axes, data, params, sections)
        for axis in axes[:, 0]:
            axis.legend(fontsize=PLOT_LEGEND_SIZE)
    axes[-1, 0].set_xlabel("time", fontsize=PLOT_LABEL_SIZE)
    for axis in axes[:, 0]:
        style_axis(axis)
        axis.grid(alpha=0.3)
    figure.suptitle(title, fontsize=PLOT_TITLE_SIZE)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)


def aggregate_runs(
    runs: list[tuple[Path, pd.DataFrame, dict[str, str]]],
    column: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Align trajectories, padding early-stopped runs with their last value."""
    usable = []
    for _, data, _ in runs:
        if column not in data:
            continue
        values = data[["time", column]].dropna().sort_values("time")
        if len(values) >= 2:
            usable.append(values.drop_duplicates("time"))
    if not usable:
        return None

    start = max(float(values["time"].min()) for values in usable)
    longest = max(usable, key=lambda values: float(values["time"].max()))
    grid = longest["time"].to_numpy(dtype=float)
    grid = grid[grid >= start]
    if len(grid) == 0:
        return None

    aligned = np.vstack([
        np.interp(grid, values["time"].to_numpy(dtype=float), values[column].to_numpy(dtype=float))
        for values in usable
    ])
    mean = aligned.mean(axis=0)
    spread = aligned.std(axis=0, ddof=1) if len(aligned) > 1 else np.zeros_like(mean)
    return grid, mean, spread


def plot_mean_with_spread(axis: plt.Axes, runs: list[tuple[Path, pd.DataFrame, dict[str, str]]],
                          columns: list[tuple[str, str]], label_suffix: str = "") -> None:
    for column, label in columns:
        aggregate = aggregate_runs(runs, column)
        if aggregate is None:
            continue
        time, mean, spread = aggregate
        line = axis.plot(time, mean, label=f"{label}{label_suffix}")[0]
        axis.fill_between(time, mean - spread, mean + spread,
                          color=line.get_color(), alpha=0.18)


def plot_multiple(
    runs: Iterable[tuple[Path, pd.DataFrame, dict[str, str]]],
    path: Path,
    show: bool,
    p1_values: list[float] | None = None,
    n_values: list[float] | None = None,
    pad_to_end: bool = True,
    component: str = "both",
    group_parameter: str = "p1",
    n_parameter: str = "n",
) -> None:
    runs_list = list(runs)
    if not runs_list:
        raise ValueError("No runs provided to plot_multiple")

    if n_values is not None:
        runs_list = [
            (source, data, params)
            for source, data, params in runs_list
            if n_parameter in params
            and any(abs(float(params[n_parameter]) - allowed) < 1e-9 for allowed in n_values)
        ]

    if pad_to_end and runs_list:
        longest_run = max(runs_list, key=lambda item: float(item[1]["time"].max()))
        end_time = float(longest_run[1]["time"].max())
        padded_runs = []
        for source, data, params in runs_list:
            padded_data = data.copy()
            for column in padded_data.columns:
                if column != "time":
                    padded_data = pad_to_end_func(padded_data, column, end_time)
            padded_runs.append((source, padded_data, params))
        runs_list = padded_runs

    if component not in {"both", "vertex", "edge"}:
        raise ValueError("component must be both, vertex, or edge")

    parameter_values = sorted({
        float(params[group_parameter])
        for _, _, params in runs_list
        if group_parameter in params
    })

    selected = []
    for value in parameter_values:
        if p1_values is not None and not any(
            abs(value - allowed) < 1e-9 for allowed in p1_values
        ):
            continue
        group = [
            (source, data, params)
            for source, data, params in runs_list
            if group_parameter in params
            and abs(float(params[group_parameter]) - value) < 1e-9
        ]
        if group:
            selected.append((value, group))

    if not selected:
        raise ValueError(f"No runs matched the requested {group_parameter} values")
    if sum(len(group) for _, group in selected) < 2:
        raise ValueError("Multiple-run mode requires at least two CSV files")

    sections = ["vertex", "edge"] if component == "both" else [component]
    figure, axes = plt.subplots(
        len(sections), 1,
        figsize=(9, 4 * len(sections)),
        sharex=True, squeeze=False,
    )

    for value, group in selected:
        suffix = f" ({group_parameter}={value:g}, runs={len(group)})"
        for index, section in enumerate(sections):
            columns = (
                vertex_columns(group[0][1])
                if section == "vertex"
                else edge_columns(group[0][1])
            )
            plot_mean_with_spread(axes[index, 0], group, columns, suffix)

        if PLOT_ODE:
            longest_run = max(group, key=lambda item: float(item[1]["time"].max()))
            mean_initial = longest_run[1].copy()
            for column in mean_initial.columns:
                if column == "time":
                    continue
                values = [
                    data.iloc[0][column]
                    for _, data, _ in group
                    if column in data
                ]
                if values:
                    mean_initial.loc[mean_initial.index[0], column] = np.mean(values)
            plot_ode_sections(
                axes, mean_initial, group[0][2], sections,
                f" ({group_parameter}={value:g})",
            )

    for index, section in enumerate(sections):
        axes[index, 0].set_title(
            ("Vertex" if section == "vertex" else "Edge") + " densities across runs",
            fontsize=PLOT_TITLE_SIZE,
        )
    axes[-1, 0].set_xlabel("time", fontsize=PLOT_LABEL_SIZE)

    for axis in axes[:, 0]:
        style_axis(axis)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=PLOT_LEGEND_SIZE)

    figure.tight_layout()
    figure.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)


def plot_errors(data: pd.DataFrame, title: str, path: Path, show: bool) -> None:
    # plot aboslute error - need to add np.abs() to the error columns to avoid negative values
    available = [(column, column.replace("_", " ")) for column in ERROR_COLUMNS if column in data]
    relative = [(column, column.replace("_", " ")) for column in RELATIVE_ERROR_COLUMNS if column in data]
    if not available and not relative:
        raise ValueError("No closure-error columns found in this CSV")
    rows = 2 if relative else 1
    figure, axes = plt.subplots(rows, 1, figsize=(9, 4.5 * rows), sharex=True,
                                squeeze=False)
    absolute_axis = axes[0, 0]
    for column, label in available:
        #absolute_axis.plot(data["time"], data[column], label=label)
        absolute_axis.plot(data["time"], np.abs(data[column]), label=label)
    absolute_axis.axhline(0.0, color="black", linewidth=0.7)
    absolute_axis.set_title(f"{title}: absolute errors", fontsize=PLOT_TITLE_SIZE)
    absolute_axis.set_ylabel("absolute error", fontsize=PLOT_LABEL_SIZE)
    style_axis(absolute_axis)
    absolute_axis.grid(alpha=0.3)
    if available:
        absolute_axis.legend(fontsize=PLOT_LEGEND_SIZE)
    if relative:
        relative_axis = axes[1, 0]
        for column, label in relative:
            relative_axis.plot(data["time"], data[column], label=label)
        relative_axis.axhline(0.0, color="black", linewidth=0.7)
        relative_axis.set_title("Relative errors", fontsize=PLOT_TITLE_SIZE)
        relative_axis.set_ylabel("error / |reference|", fontsize=PLOT_LABEL_SIZE)
        style_axis(relative_axis)
        relative_axis.legend(fontsize=PLOT_LEGEND_SIZE)
        relative_axis.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("time", fontsize=PLOT_LABEL_SIZE)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)


def final_value(data: pd.DataFrame, column: str, window: float) -> float:
    valid = data[["time", column]].dropna()
    if valid.empty:
        return float("nan")
    end = float(valid["time"].max())
    selected = valid[valid["time"] >= end - window]
    return float(selected[column].mean())


def plot_bifurcation(
    runs: Iterable[tuple[Path, pd.DataFrame, dict[str, str]]],
    parameter: str,
    group_by: str,
    window: float,
    path: Path,
    show: bool,
    parameter_range: tuple[float | None, float | None] = (None, None),
) -> None:
    rows = []
    for source, data, params in runs:
        try:
            parameter_value = float(params[parameter])
            group_value = float(params[group_by])
        except (KeyError, ValueError):
            print(f"Skipping {source.name}: no numeric {parameter} or {group_by} in header", file=sys.stderr)
            continue
        if ((parameter_range[0] is not None and parameter_value < parameter_range[0])
                or (parameter_range[1] is not None and parameter_value > parameter_range[1])):
            continue
        vertex_column = "q" if "q" in data else "col1"
        observables = [(vertex_column, "vertex-1 density"),
                       ("edge_density", "total edge density"),
                       ("p_d", "discordant edges (p_d)"),
                       ("p_c0", "0-0 edges (p_c0)"),
                       ("p_c1", "1-1 edges (p_c1)")]
        for column, label in observables:
            if column in data:
                rows.append({"parameter": parameter_value, "observable": label, "column": column,
                             group_by: group_value, "value": final_value(data, column, window),
                             "file": source.name})
    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError(f"No usable runs found for bifurcation parameter '{parameter}'")
    grouped = (summary.groupby(["parameter", group_by, "observable"], as_index=False)
               .agg(value=("value", "mean"), spread=("value", "std"), runs=("value", "count")))
    grouped["spread"] = grouped["spread"].fillna(0.0)
    grouped.to_csv(path.with_suffix(".csv"), index=False)
    figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for (observable, group_value), curve in grouped.groupby(["observable", group_by]):
        axes[0 if observable == "vertex-1 density" else 1].errorbar(
            curve["parameter"], curve["value"], yerr=curve["spread"], marker="o", capsize=3,
            label=f"{observable}, {group_by}={group_value:g}",
        )
    axes[0].set_title(f"Final vertex density vs {parameter}", fontsize=PLOT_TITLE_SIZE)
    axes[1].set_title(f"Final edge densities vs {parameter}", fontsize=PLOT_TITLE_SIZE)
    axes[1].set_xlabel(parameter, fontsize=PLOT_LABEL_SIZE)
    for axis in axes:
        style_axis(axis)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=PLOT_LEGEND_SIZE)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)


def load_runs(folder: Path, pattern: str) -> list[tuple[Path, pd.DataFrame, dict[str, str]]]:
    runs = []
    for path in sorted(folder.glob(pattern)):
        try:
            data, params = load_csv(path)
            runs.append((path, data, params))
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print(f"Skipping {path.name}: {error}", file=sys.stderr)
    if not runs:
        raise FileNotFoundError(f"No readable CSV files matching {pattern!r} in {folder}")
    return runs


def filter_runs_by_parameter(
    runs: list[tuple[Path, pd.DataFrame, dict[str, str]]],
    parameter: str,
    value: float | None,
) -> list[tuple[Path, pd.DataFrame, dict[str, str]]]:
    if value is None:
        return runs
    selected = []
    for source, data, params in runs:
        try:
            actual = float(params[parameter])
        except (KeyError, ValueError):
            continue
        if abs(actual - value) <= 1e-9:
            selected.append((source, data, params))
    if not selected:
        raise ValueError(f"No runs found with {parameter}={value:g}")
    return selected


def run(mode: str, folder_name: str, pattern: str, output: str | None,
    parameter: str, group_by: str, window: float, show: bool,
    p1_values: list[float] | None = None,
    n_values: list[float] | None = None,
    pad_to_end: bool = True,
    parameter_range: tuple[float | None, float | None] = (None, None),
    component: str = "both",
    multiple_parameter_value: float | None = None) -> Path:
    if mode not in {"single", "multiple", "errors", "bifurcation", "rho_critical", "rho_heatmap"}:
        raise ValueError("mode must be single, multiple, errors, or bifurcation")
    if parameter_range[0] is not None and parameter_range[1] is not None and parameter_range[0] > parameter_range[1]:
        raise ValueError("parameter minimum cannot be greater than parameter maximum")
    # folder = resolve_folder(folder_name)
    # runs = load_runs(folder, pattern)
    if PLOT_MODE in {"rho_critical", "rho_heatmap"}:
        folders = sorted(OUTPUT_ROOT.glob("S3_grid__sweep_n2000_T200.0-runs_rho*"))
        folders = [folder for folder in folders if folder.is_dir()]

        if not folders:
            raise FileNotFoundError("No matching rho sweep folders found")

        runs = []
        for folder in folders:
            print(f"Loading {folder.name}")
            runs.extend(load_runs(folder, PLOT_PATTERN))

        folder = OUTPUT_ROOT
    else:
        folder = resolve_folder(PLOT_FOLDER)
        runs = load_runs(folder, PLOT_PATTERN)
    if mode == "single":
        source, data, _ = runs[0]
        path = output_path(folder, output, f"{source.stem}-plot")
        plot_trajectory(data, source.stem, path, show, component, runs[0][2])
    elif mode == "multiple":
        runs = filter_runs_by_parameter(
            runs, parameter, multiple_parameter_value
        )
        path = output_path(folder, output, "multiple-runs")
        plot_multiple(
            runs,
            path,
            show,
            p1_values,
            n_values,
            pad_to_end,
            component,
            group_parameter=group_by,
        )
    elif mode == "errors":
        source, data, _ = runs[0]
        path = output_path(folder, output, f"{source.stem}-errors")
        plot_errors(data, source.stem, path, show)
    elif mode == "bifurcation":
        path = output_path(folder, output, f"bifurcation-{parameter}")
        plot_bifurcation(runs, parameter, group_by, window, path, show, parameter_range)
    elif mode == "rho_heatmap":
        path = output_path(folder, output, "rho_beta_heatmap")
        plot_rho_beta_heatmap(runs, window, path, show)
    else:  # rho_critical
        path = output_path(folder, output, "rho_vs_beta_crit")
        plot_rho_vs_beta_crit(
            runs=runs,
            window=window,
            path=path,
            show=show,
            extinction_tol=1e-3,
        )
    print(f"Wrote {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", action="store_true", help="use the editable PLOT_* configuration")
    parser.add_argument("--mode", choices=["single", "multiple", "errors", "bifurcation", "rho_critical", "rho_heatmap"])
    parser.add_argument("--folder", default=PLOT_FOLDER)
    parser.add_argument("--pattern", default=PLOT_PATTERN)
    parser.add_argument("--out", help="PNG path inside output/")
    parser.add_argument("--parameter", default=PLOT_PARAMETER)
    parser.add_argument("--parameter-value", type=float, default=None,
                        help="select one parameter value in multiple mode, e.g. beta=1.15")
    parser.add_argument("--parameter-min", type=float, default=None,
                        help="minimum bifurcation parameter value")
    parser.add_argument("--parameter-max", type=float, default=None,
                        help="maximum bifurcation parameter value")
    parser.add_argument("--group-by", default=PLOT_GROUP_BY,
                        help="fixed header parameter used for separate bifurcation curves (default: p1)")
    parser.add_argument("--p1", type=float, nargs="+", default=None,
                        help="select one or more p1 groups in multiple mode")
    parser.add_argument("--component", choices=["both", "vertex", "edge"],
                        default=PLOT_COMPONENT,
                        help="plot vertex densities, edge densities, or both")
    parser.add_argument("--ode", action="store_true",
                        help="overlay the four-density ODE on single/multiple plots")
    parser.add_argument("--final-window", type=float, default=PLOT_FINAL_WINDOW)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def interactive() -> int:
    mode = input("Plot type [single/multiple/errors/bifurcation/rho_critical/rho_heatmap] (single): ").strip() or "single"
    folder = input(f"Folder inside output/ [{PLOT_FOLDER}]: ").strip() or PLOT_FOLDER
    parameter = input(f"Bifurcation parameter [{PLOT_PARAMETER}]: ").strip() or PLOT_PARAMETER
    group_by = input(f"Separate curves by [{PLOT_GROUP_BY}]: ").strip() or PLOT_GROUP_BY
    run(mode, folder, PLOT_PATTERN, None, parameter, group_by, PLOT_FINAL_WINDOW, PLOT_SHOW,
        PLOT_P1_VALUES, PLOT_N_VALUES, PAD_TO_END)
    return 0


def main() -> int:
    global PLOT_ODE
    args = parse_args()
    PLOT_ODE = PLOT_ODE or args.ode
    try:
        if args.manual:
            run(PLOT_MODE, PLOT_FOLDER, PLOT_PATTERN, PLOT_OUTPUT,
                PLOT_PARAMETER, PLOT_GROUP_BY, PLOT_FINAL_WINDOW, PLOT_SHOW,
                PLOT_P1_VALUES, PLOT_N_VALUES, PAD_TO_END, PLOT_PARAMETER_RANGE, PLOT_COMPONENT,
                PLOT_MULTIPLE_PARAMETER_VALUE)
        elif args.mode:
            run(args.mode, args.folder, args.pattern, args.out,
                args.parameter, args.group_by, args.final_window, args.show,
                args.p1, (args.parameter_min, args.parameter_max), args.component,
                args.parameter_value)
        else:
            return interactive()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0



# def main() -> int:
#     global PLOT_ODE
#     args = parse_args()
#     PLOT_ODE = PLOT_ODE or args.ode

#     try:
#         if args.manual:
#             folder = resolve_folder(PLOT_FOLDER)
#             runs = load_runs(folder, PLOT_PATTERN)

#             plot_rho_vs_beta_crit(
#                 runs=runs,
#                 window=PLOT_FINAL_WINDOW,
#                 path=output_path(
#                     folder,
#                     "plots/rho_vs_beta_crit.png",
#                     "rho_vs_beta_crit",
#                 ),
#                 show=PLOT_SHOW,
#                 extinction_tol=1e-3,
#             )
#         elif args.mode:
#             run(
#                 args.mode, args.folder, args.pattern, args.out,
#                 args.parameter, args.group_by, args.final_window, args.show,
#                 args.p1, (args.parameter_min, args.parameter_max),
#                 args.component, args.parameter_value,
#             )
#         else:
#             return interactive()

#     except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
#         print(f"Error: {error}", file=sys.stderr)
#         return 2

#     return 0



def plot_rho_vs_beta_crit(
    runs: Iterable[tuple[Path, pd.DataFrame, dict[str, str]]],
    window: float,
    path: Path,
    show: bool = False,
    extinction_tol: float = 1e-3,
) -> None:
    """Plot rho vs the largest beta that converges approximately to zero."""

    rows = []

    # Use the same final-window average as plot_bifurcation().
    for source, data, params in runs:
        try:
            rho = float(params["rho"])
            beta = float(params["beta"])
        except (KeyError, ValueError):
            print(
                f"Skipping {source.name}: missing numeric rho or beta",
                file=sys.stderr,
            )
            continue

        q_column = "q" if "q" in data.columns else "col1"
        if q_column not in data.columns:
            print(
                f"Skipping {source.name}: no q or col1 column",
                file=sys.stderr,
            )
            continue

        q_final = final_value(data, q_column, window)
        if not np.isfinite(q_final):
            continue

        rows.append({
            "rho": rho,
            "beta": beta,
            "q_final": q_final,
            "extinct": abs(q_final) <= extinction_tol,
            "file": source.name,
        })

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError("No usable runs found for rho vs beta_crit")

    # Save all measured final densities for easy inspection.
    summary = summary.sort_values(["rho", "beta"])
    summary.to_csv(path.with_name(path.stem + "_all_values.csv"), index=False)

    print("\nFinal densities for each sweep:")
    print(summary[["rho", "beta", "q_final", "extinct"]].to_string(index=False))

    critical_points = []

    # For each rho, select the largest beta classified as extinct.
    for rho, group in summary.groupby("rho"):
        extinct_runs = group[group["extinct"]]

        if extinct_runs.empty:
            print(
                f"rho={rho:g}: no beta has q_final <= {extinction_tol:g}; "
                "skipping"
            )
            continue

        beta_crit = float(extinct_runs["beta"].max())

        # Report the next sampled beta, if one exists.
        higher_beta = group[group["beta"] > beta_crit]
        beta_first_endemic = (
            float(higher_beta["beta"].min())
            if not higher_beta.empty
            else np.nan
        )

        critical_points.append({
            "rho": rho,
            "beta_crit": beta_crit,
            "beta_first_higher": beta_first_endemic,
            "q_at_beta_crit": float(
                extinct_runs.loc[extinct_runs["beta"].idxmax(), "q_final"]
            ),
        })

        print(
            f"rho={rho:g}: beta_crit={beta_crit:g}, "
            f"next sampled beta={beta_first_endemic:g}"
            if np.isfinite(beta_first_endemic)
            else f"rho={rho:g}: beta_crit={beta_crit:g} "
                 "(no higher beta sampled)"
        )

    critical = pd.DataFrame(critical_points)

    if critical.empty:
        raise ValueError(
            "No extinct runs found. Check the printed final densities "
            "and increase extinction_tol if appropriate."
        )

    critical = critical.sort_values("rho")
    critical.to_csv(path.with_suffix(".csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(critical["rho"], critical["beta_crit"], marker="o")
    ax.set_xlabel("rho", fontsize=PLOT_LABEL_SIZE)
    ax.set_ylabel(r"$\beta_{\mathrm{crit}}$", fontsize=PLOT_LABEL_SIZE)
    ax.set_title(
        "Largest beta with approximately zero final density",
        fontsize=PLOT_TITLE_SIZE,
    )
    style_axis(ax)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)

    if show:
        plt.show()

    plt.close(fig)

    print(f"Wrote {path}")
    print(f"Wrote {path.with_suffix('.csv')}")
    print(f"Wrote {path.with_name(path.stem + '_all_values.csv')}")


def plot_rho_beta_heatmap(
    runs: Iterable[tuple[Path, pd.DataFrame, dict[str, str]]],
    window: float,
    path: Path,
    show: bool = False,
) -> None:
    """Heatmap of final vertex-1 density over (beta, rho)."""

    rows = []
    for source, data, params in runs:
        try:
            rho = float(params["rho"])
            beta = float(params["beta"])
        except (KeyError, ValueError):
            print(f"Skipping {source.name}: missing rho or beta", file=sys.stderr)
            continue

        q_column = "q" if "q" in data.columns else "col1"
        if q_column not in data.columns:
            print(f"Skipping {source.name}: missing q or col1", file=sys.stderr)
            continue

        q_final = final_value(data, q_column, window)
        if np.isfinite(q_final):
            rows.append({
                "rho": rho,
                "beta": beta,
                "q_final": q_final,
                "file": source.name,
            })

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError("No usable runs found for rho-beta heatmap")

    # Average duplicate runs at the same (rho, beta).
    grid = summary.pivot_table(
        index="rho",
        columns="beta",
        values="q_final",
        aggfunc="mean",
    ).sort_index().sort_index(axis=1)

    summary.to_csv(path.with_name(path.stem + "_all_values.csv"), index=False)
    grid.to_csv(path.with_suffix(".csv"))

    fig, ax = plt.subplots(figsize=(9, 6))

    # Mask missing combinations rather than treating them as zero.
    values = np.ma.masked_invalid(grid.to_numpy(dtype=float))
    mesh = ax.pcolormesh(
        grid.columns.to_numpy(dtype=float),
        grid.index.to_numpy(dtype=float),
        values,
        shading="nearest",
        cmap="viridis",
    )

    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label("Final vertex-1 density", fontsize=PLOT_LABEL_SIZE)

    ax.set_xlabel(r"$\beta$", fontsize=PLOT_LABEL_SIZE)
    ax.set_ylabel(r"$\rho$", fontsize=PLOT_LABEL_SIZE)
    ax.set_title(
        f"Final infection density (last {window:g} time units)",
        fontsize=PLOT_TITLE_SIZE,
    )
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300)

    if show:
        plt.show()
    plt.close(fig)

    print(f"Wrote {path}")
    print(f"Wrote {path.with_suffix('.csv')}")


if __name__ == "__main__":
    raise SystemExit(main())