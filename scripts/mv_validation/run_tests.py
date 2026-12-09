#!/usr/bin/env python3
"""Run numerical validation experiments for the coevolving SIS McKean--Vlasov limit.

The script only reads existing Rust output; it never builds or launches the Rust
simulator. Generated summaries and 300-dpi figures are written below output/.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import re
import sys
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # Fallback if tqdm is not installed
    def tqdm(iterable: Iterable, **_kwargs: object) -> Iterable:  # type: ignore[misc]
        return iterable

from mvsis import (
    Parameters,
    closed_rhs,
    hierarchy_rhs,
    make_params,
    select_device,
    simulate_particle_system,
    solve_closed_ode,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "output"
RESULTS = OUTPUT_ROOT / "mv_validation"
PARAMETER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


@dataclass(frozen=True)
class SuiteConfig:
    """Centralized configuration for all validation experiments (T1--T5)."""

    # T1: Exact proposition-1 hierarchy residual
    t1_system: str = "S3"
    t1_beta: float = 4.0
    t1_p1: float = 0.1
    t1_sizes: tuple[int, ...] = (300, 600, 1200)
    t1_dts: tuple[float, ...] = (0.02, 0.01, 0.005)
    t1_final_time: float = 10.0
    t1_repeats: int = 20

    # T2: 4D closure bias across S3 (forward/fast), S2 (bistable), and S4 (Hopf)
    t2_M: int = 2000
    t2_dt: float = 0.02
    t2_sample_dt: float = 0.1
    t2_repeats: int = 20

    # T3: Propagation of chaos rate O(M^{-1/2})
    t3_system: str = "S3"
    t3_beta: float = 4.0
    t3_p1: float = 0.1
    t3_sizes: tuple[int, ...] = (250, 500, 1000, 2000, 4000)
    t3_ref_M: int = 16000
    t3_ref_repeats: int = 5
    t3_repeats: int = 25
    t3_final_time: float = 15.0
    t3_dt: float = 0.02
    t3_sample_dt: float = 0.1

    # T4: Fast-rewiring closure defect scaling (rho -> infinity)
    t4_M: int = 4000
    t4_rhos: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
    t4_tail_min_rho: float = 5.0
    t4_beta: float = 6.0
    t4_sc0: float = 2.0
    t4_sc1: float = 1.0
    t4_sd0: float = 1.0
    t4_sd1: float = 2.0
    t4_p1: float = 0.1
    t4_repeats: int = 15
    t4_final_time: float = 15.0
    t4_sample_dt: float = 0.1

    # T5: Slow-manifold collapse in (q, p_d)
    t5_systems: tuple[str, ...] = ("S3", "S4")
    t5_M: int = 2000
    t5_repeats: int = 5
    t5_dt: float = 0.02
    t5_sample_dt: float = 0.1


DEFAULT_CONFIG = SuiteConfig()

QUICK_CONFIG = SuiteConfig(
    t1_sizes=(40, 80, 120),
    t1_dts=(0.1, 0.05, 0.025),
    t1_final_time=0.3,
    t1_repeats=2,
    t2_M=120,
    t2_dt=0.04,
    t2_repeats=2,
    t3_sizes=(20, 40, 80),
    t3_ref_M=120,
    t3_ref_repeats=2,
    t3_repeats=2,
    t3_final_time=0.6,
    t3_dt=0.04,
    t4_M=100,
    t4_rhos=(0.5, 1.0, 2.0, 5.0),
    t4_tail_min_rho=1.0,
    t4_repeats=2,
    t4_final_time=0.6,
    t5_M=100,
    t5_repeats=1,
    t5_dt=0.04,
)

def t2_scenarios(quick: bool) -> list[tuple[str, Parameters, float]]:
    """Declarative scenarios matching the exact Rust Gillespie parameter tuples."""
    return [
        (
            "T2a_S3_supercritical_beta2.5",
            make_params("S3", beta=2.5, p1=0.05, p00=0.50, p01=0.50, p11=0.50),
            0.6 if quick else 100.0,
        ),
        (
            "T2b_S3_fast_infection",
            make_params("S3", beta=22.0, rho=10.0, p1=0.10, p00=0.50, p01=0.50, p11=0.50),
            0.6 if quick else 15.0,
        ),
        (
            "T2c_S2_bistable_low",
            make_params("S2", beta=3.0, p1=0.05, p00=0.12, p01=0.50, p11=0.50),
            0.6 if quick else 200.0,
        ),
        (
            "T2c_S2_bistable_high",
            make_params("S2", beta=3.0, p1=0.50, p00=0.50, p01=0.50, p11=0.50),
            0.6 if quick else 200.0,
        ),
        (
            "T2d_S4_oscillatory_beta20",
            make_params("S4", beta=20.0, p1=0.09, p00=0.20, p01=0.05, p11=0.07),
            0.6 if quick else 200.0,
        ),
        (
            "T2d_S4_damped_beta25",
            make_params("S4", beta=25.0, p1=0.11, p00=0.15, p01=0.05, p11=0.06),
            0.6 if quick else 200.0,
        ),
    ]


T5_INITIAL_GRIDS: dict[str, tuple[float, float, tuple[tuple[float, float, float, float], ...]]] = {
    "S3": (
        25.0,
        4.0,
        (
            (0.05, 0.2, 0.1, 0.3),
            (0.10, 0.5, 0.5, 0.5),
            (0.20, 0.8, 0.2, 0.4),
            (0.40, 0.3, 0.7, 0.6),
            (0.65, 0.6, 0.3, 0.8),
            (0.90, 0.9, 0.5, 0.9),
        ),
    ),
    "S4": (
        40.0,
        20.0,
        (
            (0.03, 0.1, 0.02, 0.05),
            (0.05, 0.2, 0.05, 0.07),
            (0.10, 0.4, 0.05, 0.10),
            (0.30, 0.2, 0.05, 0.07),
            (0.50, 0.2, 0.05, 0.07),
            (0.80, 0.5, 0.10, 0.30),
        ),
    ),
}


def t5_initial_conditions(system: str) -> tuple[float, list[tuple[str, Parameters]]]:
    if system not in T5_INITIAL_GRIDS:
        raise KeyError(f"No T5 initial condition grid registered for system {system!r}")
    t_final, beta, grid = T5_INITIAL_GRIDS[system]
    specs = [
        (f"IC{i + 1}", make_params(system, beta=beta, p1=p1, p00=p00, p01=p01, p11=p11))
        for i, (p1, p00, p01, p11) in enumerate(grid)
    ]
    return t_final, specs


def load_config(args: argparse.Namespace) -> SuiteConfig:
    base = QUICK_CONFIG if args.quick else DEFAULT_CONFIG
    if args.config is None:
        return base
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in payload.items()}
    return SuiteConfig(**{**base.__dict__, **fields})


def bootstrap_mean(values: Sequence[float], rng: np.random.Generator) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(finite.mean())
    if finite.size == 1:
        return mean, mean, mean
    draws = rng.choice(finite, size=(1000, finite.size), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return mean, float(low), float(high)


def bootstrap_statistic(
    values: Sequence[float], statistic: Callable[[np.ndarray], float], rng: np.random.Generator
) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(statistic(finite))
    if finite.size == 1:
        return point, point, point
    draws = np.asarray(
        [statistic(rng.choice(finite, size=finite.size, replace=True)) for _ in range(1000)]
    )
    low, high = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
    return point, float(low), float(high)


def bootstrap_slope(
    x: Sequence[float], replicate_values: Sequence[np.ndarray], rng: np.random.Generator
) -> tuple[float, float, float]:
    """Bootstrap a log-log weighted least-squares slope from replicate samples."""
    xs = np.asarray(x, dtype=float)

    def estimate(samples: Sequence[np.ndarray]) -> float:
        ys = np.asarray([np.mean(sample) for sample in samples], dtype=float)
        if np.any(~np.isfinite(ys)) or np.any(ys <= 0):
            return float("nan")
        log_x, log_y = np.log(xs), np.log(ys)
        errors = np.asarray(
            [
                np.std(sample, ddof=1) / np.sqrt(len(sample)) / np.mean(sample)
                if len(sample) > 1 and np.mean(sample) > 0
                else 1.0
                for sample in samples
            ]
        )
        weights = 1.0 / np.maximum(errors, 1e-6) ** 2
        design = np.column_stack((np.ones_like(log_x), log_x))
        coefficients = np.linalg.solve(
            design.T @ (weights[:, None] * design), design.T @ (weights * log_y)
        )
        return float(coefficients[1])

    point = estimate(replicate_values)
    if all(len(values) < 2 for values in replicate_values):
        return point, point, point
    slopes = []
    for _ in range(1000):
        sampled = [
            rng.choice(values, size=len(values), replace=True)
            if len(values) > 1
            else values
            for values in replicate_values
        ]
        slope = estimate(sampled)
        if np.isfinite(slope):
            slopes.append(slope)
    low, high = np.quantile(slopes, [0.025, 0.975]) if slopes else (np.nan, np.nan)
    return point, float(low), float(high)


def write_rows(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in materialized for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)


def save_figure(figure: plt.Figure, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    figure.savefig(RESULTS / name, dpi=300, bbox_inches="tight")
    plt.close(figure)


def resolve_rust_dir(value: str | None) -> Path | None:
    if value is None:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = OUTPUT_ROOT / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(OUTPUT_ROOT.resolve())
    except ValueError as error:
        raise ValueError("--rust-dir must resolve to a directory inside output/") from error
    if not candidate.is_dir():
        raise FileNotFoundError(f"Rust output directory does not exist: {candidate}")
    return candidate


def parse_rust_parameters(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return dict(PARAMETER_RE.findall(line))
            if line.strip():
                break
    return {}


def is_densities_only(metadata: dict[str, str]) -> bool:
    return metadata.get("densities_only", "").strip().lower() in {"true", "1", "yes"}


def read_rust_csv(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    metadata = parse_rust_parameters(path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        lines = (line for line in handle if not line.startswith("#"))
        reader = csv.DictReader(lines)
        if reader.fieldnames is None or "time" not in reader.fieldnames:
            raise ValueError(f"Missing time column in Rust CSV: {path}")
        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in columns:
                try:
                    columns[name].append(float(row[name]) if row[name] else np.nan)
                except (TypeError, ValueError):
                    columns[name].append(np.nan)
    return metadata, {name: np.asarray(values, dtype=float) for name, values in columns.items()}


def rust_files(directory: Path | None) -> list[Path]:
    return sorted(directory.rglob("*.csv")) if directory is not None else []


def metadata_matches(metadata: dict[str, str], params: Parameters, *, include_p1: bool = True) -> bool:
    keys = ("eta", "beta", "gamma", "rho", "sd0", "sd1", "sc0", "sc1")
    keys += ("p1", "p00", "p01", "p11") if include_p1 else ("p00", "p01", "p11")
    for key in keys:
        if key not in metadata:
            return False
        try:
            if not np.isclose(float(metadata[key]), float(getattr(params, key)), rtol=1e-6, atol=1e-9):
                return False
        except ValueError:
            return False
    return True


def load_rust_trajectories(
    files: Sequence[Path], params: Parameters, *, include_p1: bool = True, max_time: float | None = None
) -> list[dict[str, np.ndarray]]:
    trajectories = []
    for path in files:
        metadata = parse_rust_parameters(path)
        if not metadata_matches(metadata, params, include_p1=include_p1):
            continue
        if is_densities_only(metadata):
            continue
        _, columns = read_rust_csv(path)
        aliases = {
            "q": ("q", "col1"),
            "p_d": ("p_d", "e01"),
            "p_c0": ("p_c0", "e00"),
            "p_c1": ("p_c1", "e11"),
        }
        trajectory: dict[str, np.ndarray] = {"time": columns["time"]}
        for name, choices in aliases.items():
            column = next((choice for choice in choices if choice in columns), None)
            if column is not None:
                trajectory[name] = columns[column]
        if "q" not in trajectory or "p_d" not in trajectory:
            continue
        valid = np.isfinite(trajectory["time"])
        if max_time is not None:
            valid &= trajectory["time"] <= max_time + 1e-9
        for name in tuple(trajectory):
            trajectory[name] = trajectory[name][valid]
        if len(trajectory["time"]) >= 2:
            trajectories.append(trajectory)
    return trajectories


def align_trajectories(
    trajectories: Sequence[dict[str, np.ndarray]], grid: np.ndarray, column: str
) -> np.ndarray:
    aligned = []
    for trajectory in trajectories:
        if column not in trajectory:
            continue
        times = trajectory["time"]
        values = trajectory[column]
        valid = np.isfinite(times) & np.isfinite(values)
        if valid.sum() < 2:
            continue
        sample_times, sample_values = times[valid], values[valid]
        inside = (grid >= sample_times[0] - 1e-9) & (grid <= sample_times[-1] + 1e-9)
        values_on_grid = np.full(grid.shape, np.nan, dtype=float)
        values_on_grid[inside] = np.interp(
            np.clip(grid[inside], sample_times[0], sample_times[-1]), sample_times, sample_values
        )
        if sample_values[-1] <= 1e-12:
            values_on_grid[grid > sample_times[-1] + 1e-9] = 0.0
        aligned.append(values_on_grid)
    return np.asarray(aligned, dtype=float)


def summarize_ensemble(
    trajectories: Sequence[dict[str, np.ndarray]], grid: np.ndarray, columns: Sequence[str], rng: np.random.Generator
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    summaries = {}
    for column in columns:
        values = align_trajectories(trajectories, grid, column)
        if values.size == 0:
            continue
        means, lows, highs = [], [], []
        for index in range(len(grid)):
            finite = values[:, index]
            finite = finite[np.isfinite(finite)]
            mean, low, high = bootstrap_mean(finite, rng)
            means.append(mean)
            lows.append(low)
            highs.append(high)
        summaries[column] = (np.asarray(means), np.asarray(lows), np.asarray(highs))
    return summaries


def save_ensemble_rows(
    rows: list[dict[str, object]],
    experiment: str,
    label: str,
    grid: np.ndarray,
    trajectories: Sequence[dict[str, np.ndarray]],
    columns: Sequence[str],
    rng: np.random.Generator,
    metadata: dict[str, object] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    summary = summarize_ensemble(trajectories, grid, columns, rng)
    for name, (means, lows, highs) in summary.items():
        for index, time in enumerate(grid):
            row: dict[str, object] = {
                "experiment": experiment,
                "series": label,
                "time": float(time),
                "observable": name,
                "mean": float(means[index]),
                "ci95_low": float(lows[index]),
                "ci95_high": float(highs[index]),
                "replicates": len(trajectories),
            }
            if metadata:
                row.update(metadata)
            rows.append(row)
    return summary


def simulate_many(
    M: int,
    params: Parameters,
    t_final: float,
    dt: float,
    repeats: int,
    device: str,
    *,
    dtype: str = "auto",
    sample_dt: float | None = None,
    seed_offset: int = 0,
    desc: str | None = None,
) -> list[dict[str, np.ndarray]]:
    sample_every = max(1, int(round(sample_dt / dt))) if sample_dt else 1
    iterator = tqdm(range(repeats), desc=desc or f"M={M}", leave=False)
    return [
        simulate_particle_system(
            M,
            params,
            t_final,
            dt,
            seed=seed_offset + index,
            device=device,
            dtype=dtype,
            sample_every=sample_every,
        )
        for index in iterator
    ]


def local_trajectories(results: Sequence[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    return [{key: value for key, value in result.items()} for result in results]


def test_t1(args: argparse.Namespace, cfg: SuiteConfig, device: str, rng: np.random.Generator) -> None:
    sizes, steps, final_time = cfg.t1_sizes, cfg.t1_dts, cfg.t1_final_time
    repeats = args.repeats or cfg.t1_repeats
    params = make_params(cfg.t1_system, beta=cfg.t1_beta, p1=cfg.t1_p1)
    rows: list[dict[str, object]] = []
    residuals: dict[tuple[int, float], list[np.ndarray]] = {}
    for M in sizes:
        for dt in steps:
            residuals[(M, dt)] = []
            print(f"T1 ({cfg.t1_system}): M={M}, dt={dt:g}, replicates={repeats}", flush=True)
            for replicate in tqdm(range(repeats), desc=f"T1 M={M} dt={dt:g}", leave=False):
                path = simulate_particle_system(
                    M,
                    params,
                    final_time,
                    dt,
                    seed=10_000 * M + int(1000 * dt) + replicate,
                    device=device,
                    dtype=args.dtype,
                    sample_every=1,
                )
                state = np.column_stack((path["q"], path["p_d"], path["p_c0"], path["p_c1"]))
                accumulated = np.zeros(4)
                for k in range(len(path["time"]) - 1):
                    step_dt = path["time"][k + 1] - path["time"][k]
                    rhs = hierarchy_rhs(state[k], path["W0"][k], path["W1"][k], params)
                    accumulated += rhs * step_dt
                residuals[(M, dt)].append(state[-1] - state[0] - accumulated)
    for (M, dt), values in residuals.items():
        array = np.asarray(values)
        for index, name in enumerate(("q", "p_d", "p_c0", "p_c1")):
            bias = abs(float(np.mean(array[:, index])))
            spread = float(np.std(array[:, index], ddof=1)) if len(array) > 1 else float("nan")
            _, bias_low, bias_high = bootstrap_statistic(
                array[:, index], lambda sample: abs(float(np.mean(sample))), rng
            )
            _, sd_low, sd_high = bootstrap_statistic(
                array[:, index],
                lambda sample: float(np.std(sample, ddof=1)) if len(sample) > 1 else float("nan"),
                rng,
            )
            rows.append(
                {
                    "M": M,
                    "dt": dt,
                    "observable": name,
                    "mean_signed_residual": float(np.mean(array[:, index])),
                    "mean_abs_residual": bias,
                    "mean_abs_residual_ci95_low": bias_low,
                    "mean_abs_residual_ci95_high": bias_high,
                    "sd_residual": spread,
                    "sd_ci95_low": sd_low,
                    "sd_ci95_high": sd_high,
                    "replicates": len(array),
                }
            )
    write_rows(RESULTS / "T1_hierarchy_residuals.csv", rows)
    figure, axes = plt.subplots(4, 2, figsize=(11, 13))
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(sizes)))
    for observable_index, observable in enumerate(("q", "p_d", "p_c0", "p_c1")):
        bias_axis, sd_axis = axes[observable_index]
        for color, M in zip(colors, sizes):
            selected = [row for row in rows if row["M"] == M and row["observable"] == observable]
            selected.sort(key=lambda row: float(row["dt"]))
            positive = [row for row in selected if float(row["mean_abs_residual"]) > 0]
            if positive:
                bias_axis.loglog(
                    [row["dt"] for row in positive],
                    [row["mean_abs_residual"] for row in positive],
                    "o-",
                    color=color,
                    label=f"M={M}",
                )
        for color, dt in zip(plt.cm.plasma(np.linspace(0.12, 0.88, len(steps))), steps):
            selected = [row for row in rows if row["dt"] == dt and row["observable"] == observable]
            selected.sort(key=lambda row: int(row["M"]))
            positive = [row for row in selected if np.isfinite(float(row["sd_residual"])) and float(row["sd_residual"]) > 0]
            if positive:
                sd_axis.loglog(
                    [row["M"] for row in positive],
                    [row["sd_residual"] for row in positive],
                    "o-",
                    color=color,
                    label=f"dt={dt:g}",
                )
        bias_axis.set(xlabel="time step, dt", ylabel=f"|mean residual| ({observable})")
        sd_axis.set(xlabel="particle count, M", ylabel=f"residual sd ({observable})")
        for axis in (bias_axis, sd_axis):
            axis.grid(True, which="both", alpha=0.25)
            handles, _ = axis.get_legend_handles_labels()
            if handles:
                axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    save_figure(figure, "T1_exact_hierarchy.png")


def test_t2(
    args: argparse.Namespace, cfg: SuiteConfig, device: str, rng: np.random.Generator, rust: Sequence[Path]
) -> None:
    M = cfg.t2_M
    repeats = args.repeats or cfg.t2_repeats
    dt = cfg.t2_dt
    sample_dt = cfg.t2_sample_dt
    scenarios = t2_scenarios(args.quick)
    rows: list[dict[str, object]] = []
    n_rows = int(np.ceil(len(scenarios) / 2))
    figure, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows), sharex=False)
    for scenario_index, (scenario, params, t_final) in enumerate(scenarios):
        print(f"T2: {scenario}, M={M}, replicates={repeats}", flush=True)
        grid = np.linspace(0.0, t_final, max(2, int(round(t_final / sample_dt)) + 1))
        results = simulate_many(
            M,
            params,
            t_final,
            dt,
            repeats,
            device,
            dtype=args.dtype,
            sample_dt=sample_dt,
            seed_offset=20_000 + scenario_index * 10_000,
            desc=scenario,
        )
        particle_paths = local_trajectories(results)
        particle_summary = save_ensemble_rows(
            rows, scenario, "(A) particles", grid, particle_paths, ("q", "p_d"), rng
        )
        ode = solve_closed_ode(params, grid)
        for i, time in enumerate(grid):
            for column, state_index in (("q", 0), ("p_d", 1)):
                rows.append(
                    {
                        "experiment": scenario,
                        "series": "(B) 4D closure",
                        "time": float(time),
                        "observable": column,
                        "mean": float(ode[state_index, i]),
                        "ci95_low": float(ode[state_index, i]),
                        "ci95_high": float(ode[state_index, i]),
                        "replicates": 1,
                    }
                )
        rust_paths = load_rust_trajectories(rust, params, max_time=t_final)
        if rust_paths:
            save_ensemble_rows(rows, scenario, "(F) Rust Gillespie", grid, rust_paths, ("q", "p_d"), rng)
        axis = axes.flat[scenario_index]
        for column, color in (("q", "tab:blue"), ("p_d", "tab:orange")):
            if column not in particle_summary:
                continue
            mean, low, high = particle_summary[column]
            axis.plot(grid, mean, color=color, label=f"A: {column}")
            axis.fill_between(grid, low, high, color=color, alpha=0.18)
            axis.plot(grid, ode[0 if column == "q" else 1], color=color, linestyle="--", label=f"B: {column}")
            rust_summary = summarize_ensemble(rust_paths, grid, (column,), rng) if rust_paths else {}
            if column in rust_summary:
                rust_mean, rust_low, rust_high = rust_summary[column]
                axis.plot(grid, rust_mean, color=color, linestyle=":", label=f"F: {column}")
                axis.fill_between(grid, rust_low, rust_high, color=color, alpha=0.10)
        axis.set_title(scenario.replace("_", " "))
        axis.set_xlabel("time")
        axis.set_ylabel("density")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, ncol=2, frameon=False)
    for extra_axis in axes.flat[len(scenarios) :]:
        extra_axis.set_visible(False)
    write_rows(RESULTS / "T2_closure_bias.csv", rows)
    figure.tight_layout()
    save_figure(figure, "T2_closure_bias.png")

def test_t3(
    args: argparse.Namespace, cfg: SuiteConfig, device: str, rng: np.random.Generator, rust: Sequence[Path]
) -> None:
    sizes, reference_size = cfg.t3_sizes, cfg.t3_ref_M
    repeats = args.repeats or cfg.t3_repeats
    final_time, dt, sample_dt = cfg.t3_final_time, cfg.t3_dt, cfg.t3_sample_dt
    params = make_params(cfg.t3_system, beta=cfg.t3_beta, p1=cfg.t3_p1)
    reference_repeats = cfg.t3_ref_repeats
    grid = np.linspace(0.0, final_time, int(round(final_time / sample_dt)) + 1)
    print(f"T3 ({cfg.t3_system}): reference M={reference_size}, replicates={reference_repeats}", flush=True)
    reference_paths = simulate_many(
        reference_size,
        params,
        final_time,
        dt,
        reference_repeats,
        device,
        dtype="float32",
        sample_dt=sample_dt,
        seed_offset=30_000,
        desc=f"T3 ref M={reference_size}",
    )
    reference = np.nanmean(align_trajectories(local_trajectories(reference_paths), grid, "q"), axis=0)
    errors_by_size: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for size_index, M in enumerate(sizes):
        print(f"T3: M={M}, replicates={repeats}", flush=True)
        trajectories = local_trajectories(
            simulate_many(
                M,
                params,
                final_time,
                dt,
                repeats,
                device,
                dtype=args.dtype,
                sample_dt=sample_dt,
                seed_offset=31_000 + size_index * 1000,
                desc=f"T3 M={M}",
            )
        )
        q_values = align_trajectories(trajectories, grid, "q")
        errors_by_size.append(np.abs(q_values - reference[None, :]))
        for replicate in range(q_values.shape[0]):
            for time_index, time in enumerate(grid):
                rows.append(
                    {
                        "M": M,
                        "replicate": replicate,
                        "time": float(time),
                        "abs_q_error": float(errors_by_size[-1][replicate, time_index]),
                        "reference_M": reference_size,
                    }
                )

    def bootstrap_sup_mean(curves: np.ndarray) -> tuple[float, np.ndarray]:
        finite_curves = curves[np.isfinite(curves).all(axis=1)]
        if finite_curves.size == 0:
            return float("nan"), np.full(1000, np.nan)

        def sup_mean(sampled: np.ndarray) -> float:
            return float(np.nanmax(np.nanmean(sampled, axis=0)))

        point = sup_mean(finite_curves)
        if len(finite_curves) == 1:
            return point, np.full(1000, point)
        draws = np.empty(1000)
        for index in range(len(draws)):
            draws[index] = sup_mean(rng.choice(finite_curves, size=len(finite_curves), replace=True))
        return point, draws

    point_errors, bootstrap_errors = [], []
    for curves in errors_by_size:
        point, draws = bootstrap_sup_mean(curves)
        point_errors.append(point)
        bootstrap_errors.append(draws)
    log_x = np.log(np.asarray(sizes, dtype=float))
    log_y = np.log(np.asarray(point_errors))
    log_se = np.asarray(
        [
            np.std(np.log(np.maximum(draws, 1e-15)), ddof=1) if len(draws) > 1 else 1.0
            for draws in bootstrap_errors
        ]
    )
    weights = 1.0 / np.maximum(log_se, 1e-6) ** 2
    design = np.column_stack((np.ones_like(log_x), log_x))

    def fit_slope(values: np.ndarray) -> float:
        coefficients = np.linalg.solve(
            design.T @ (weights[:, None] * design), design.T @ (weights * np.log(values))
        )
        return float(coefficients[1])

    slope = fit_slope(np.asarray(point_errors))
    bootstrap_slopes = []
    for _ in range(1000):
        sampled_errors = np.asarray([draws[rng.integers(len(draws))] for draws in bootstrap_errors])
        if np.all(np.isfinite(sampled_errors)) and np.all(sampled_errors > 0):
            bootstrap_slopes.append(fit_slope(sampled_errors))
    slope_low, slope_high = np.quantile(bootstrap_slopes, [0.025, 0.975])
    summary_rows = []
    error_intervals = []
    for M, point, draws in zip(sizes, point_errors, bootstrap_errors):
        low, high = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
        error_intervals.append((float(low), float(high)))
        summary_rows.append(
            {
                "M": M,
                "sup_mean_abs_q_error": point,
                "ci95_low": low,
                "ci95_high": high,
                "slope": slope,
                "slope_ci95_low": slope_low,
                "slope_ci95_high": slope_high,
                "reference_M": reference_size,
            }
        )

    rust_paths_by_n: dict[int, list[dict[str, np.ndarray]]] = {}
    for path in rust:
        metadata = parse_rust_parameters(path)
        if not metadata_matches(metadata, params) or is_densities_only(metadata):
            continue
        try:
            n = int(float(metadata["n"]))
        except (KeyError, ValueError):
            continue
        _, columns = read_rust_csv(path)
        col = columns.get("q", columns.get("col1"))
        if col is None or len(col) < 2:
            continue
        rust_paths_by_n.setdefault(n, []).append({"time": columns["time"], "q": col})

    rust_summary = []
    for n, paths in sorted(rust_paths_by_n.items()):
        q_mat = align_trajectories(paths, grid, "q")
        valid_curves = q_mat[np.isfinite(q_mat).all(axis=1)]
        if valid_curves.size == 0:
            continue
        point, draws = bootstrap_sup_mean(np.abs(valid_curves - reference[None, :]))
        low, high = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
        rust_summary.append((n, point, float(low), float(high), len(valid_curves)))

    for n, mean, low, high, rust_repeats in rust_summary:
        summary_rows.append(
            {
                "M": n,
                "sup_mean_abs_q_error": mean,
                "ci95_low": low,
                "ci95_high": high,
                "slope": slope,
                "slope_ci95_low": slope_low,
                "slope_ci95_high": slope_high,
                "reference_M": reference_size,
                "series": "(F) Rust Gillespie",
                "replicates": rust_repeats,
            }
        )
    write_rows(RESULTS / "T3_propagation_of_chaos_replicates.csv", rows)
    write_rows(RESULTS / "T3_propagation_of_chaos_summary.csv", summary_rows)
    figure, axis = plt.subplots(figsize=(6.5, 5))
    means = point_errors
    errors = [
        [mean - interval[0] for mean, interval in zip(means, error_intervals)],
        [interval[1] - mean for mean, interval in zip(means, error_intervals)],
    ]
    axis.errorbar(sizes, means, yerr=errors, fmt="o", capsize=3, label="Annealed-edge particles")
    xfit = np.geomspace(min(sizes), max(sizes), 100)
    intercept = float(np.average(log_y - slope * log_x, weights=weights))
    yfit = np.exp(intercept) * xfit**slope
    axis.loglog(xfit, yfit, "--", label=f"WLS slope {slope:.2f} [{slope_low:.2f}, {slope_high:.2f}]")
    if rust_summary:
        axis.errorbar(
            [row[0] for row in rust_summary],
            [row[1] for row in rust_summary],
            yerr=[
                [row[1] - row[2] for row in rust_summary],
                [row[3] - row[1] for row in rust_summary],
            ],
            fmt="s",
            capsize=3,
            label="Rust Gillespie",
        )
    axis.set(
        xlabel="particle count, M",
        ylabel=r"$\sup_{t\leq T}\mathbb{E}|q_M(t)-q_{\mathrm{ref}}(t)|$",
        title=f"Propagation of chaos ({cfg.t3_system})",
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, "T3_propagation_of_chaos.png")
    print(f"T3 weighted log-log slope: {slope:.3f} [{slope_low:.3f}, {slope_high:.3f}]")

    

    def bootstrap_sup_mean(curves: np.ndarray) -> tuple[float, np.ndarray]:
        finite_curves = curves[np.isfinite(curves).all(axis=1)]
        if finite_curves.size == 0:
            return float("nan"), np.full(1000, np.nan)

        def sup_mean(sampled: np.ndarray) -> float:
            return float(np.nanmax(np.nanmean(sampled, axis=0)))

        point = sup_mean(finite_curves)
        if len(finite_curves) == 1:
            return point, np.full(1000, point)
        draws = np.empty(1000)
        for index in range(len(draws)):
            draws[index] = sup_mean(rng.choice(finite_curves, size=len(finite_curves), replace=True))
        return point, draws

    point_errors, bootstrap_errors = [], []
    for curves in errors_by_size:
        point, draws = bootstrap_sup_mean(curves)
        point_errors.append(point)
        bootstrap_errors.append(draws)
    log_x = np.log(np.asarray(sizes, dtype=float))
    log_y = np.log(np.asarray(point_errors))
    log_se = np.asarray(
        [
            np.std(np.log(np.maximum(draws, 1e-15)), ddof=1) if len(draws) > 1 else 1.0
            for draws in bootstrap_errors
        ]
    )
    weights = 1.0 / np.maximum(log_se, 1e-6) ** 2
    design = np.column_stack((np.ones_like(log_x), log_x))

    def fit_slope(values: np.ndarray) -> float:
        coefficients = np.linalg.solve(
            design.T @ (weights[:, None] * design), design.T @ (weights * np.log(values))
        )
        return float(coefficients[1])

    slope = fit_slope(np.asarray(point_errors))
    bootstrap_slopes = []
    for _ in range(1000):
        sampled_errors = np.asarray([draws[rng.integers(len(draws))] for draws in bootstrap_errors])
        if np.all(np.isfinite(sampled_errors)) and np.all(sampled_errors > 0):
            bootstrap_slopes.append(fit_slope(sampled_errors))
    slope_low, slope_high = np.quantile(bootstrap_slopes, [0.025, 0.975])
    summary_rows = []
    error_intervals = []
    for M, point, draws in zip(sizes, point_errors, bootstrap_errors):
        low, high = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
        error_intervals.append((float(low), float(high)))
        summary_rows.append(
            {
                "M": M,
                "sup_mean_abs_q_error": point,
                "ci95_low": low,
                "ci95_high": high,
                "slope": slope,
                "slope_ci95_low": slope_low,
                "slope_ci95_high": slope_high,
                "reference_M": reference_size,
            }
        )
    rust_errors: dict[int, list[np.ndarray]] = {}
    for path in rust:
        metadata = parse_rust_parameters(path)
        if not metadata_matches(metadata, params):
            continue
        _, columns = read_rust_csv(path)
        try:
            n = int(float(metadata["n"]))
        except (KeyError, ValueError):
            continue
        col = columns.get("q", columns.get("col1"))
        if col is None or len(col) < 2:
            continue
        times = columns["time"]
        valid = np.isfinite(times) & np.isfinite(col)
        if valid.sum() < 2:
            continue
        inside = (grid >= times[valid][0] - 1e-9) & (grid <= times[valid][-1] + 1e-9)
        if not inside.all():
            continue
        sampled_q = np.full(grid.shape, np.nan)
        sampled_q[inside] = np.interp(
            np.clip(grid[inside], times[valid][0], times[valid][-1]), times[valid], col[valid]
        )
        rust_errors.setdefault(n, []).append(np.abs(sampled_q - reference))
    rust_summary = []
    for n, curves in sorted(rust_errors.items()):
        point, draws = bootstrap_sup_mean(np.asarray(curves))
        low, high = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
        rust_summary.append((n, point, float(low), float(high), len(curves)))
    for n, mean, low, high, rust_repeats in rust_summary:
        summary_rows.append(
            {
                "M": n,
                "sup_mean_abs_q_error": mean,
                "ci95_low": low,
                "ci95_high": high,
                "slope": slope,
                "slope_ci95_low": slope_low,
                "slope_ci95_high": slope_high,
                "reference_M": reference_size,
                "series": "(F) Rust Gillespie",
                "replicates": rust_repeats,
            }
        )
    write_rows(RESULTS / "T3_propagation_of_chaos_replicates.csv", rows)
    write_rows(RESULTS / "T3_propagation_of_chaos_summary.csv", summary_rows)
    figure, axis = plt.subplots(figsize=(6.5, 5))
    means = point_errors
    errors = [
        [mean - interval[0] for mean, interval in zip(means, error_intervals)],
        [interval[1] - mean for mean, interval in zip(means, error_intervals)],
    ]
    axis.errorbar(sizes, means, yerr=errors, fmt="o", capsize=3, label="Annealed-edge particles")
    xfit = np.geomspace(min(sizes), max(sizes), 100)
    intercept = float(np.average(log_y - slope * log_x, weights=weights))
    yfit = np.exp(intercept) * xfit**slope
    axis.loglog(xfit, yfit, "--", label=f"WLS slope {slope:.2f} [{slope_low:.2f}, {slope_high:.2f}]")
    if rust_summary:
        axis.errorbar(
            [row[0] for row in rust_summary],
            [row[1] for row in rust_summary],
            yerr=[
                [row[1] - row[2] for row in rust_summary],
                [row[3] - row[1] for row in rust_summary],
            ],
            fmt="s",
            capsize=3,
            label="Rust Gillespie",
        )
    axis.set(
        xlabel="particle count, M",
        ylabel=r"$\sup_{t\leq T}\mathbb{E}|q_M(t)-q_{\mathrm{ref}}(t)|$",
        title=f"Propagation of chaos ({cfg.t3_system})",
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, "T3_propagation_of_chaos.png")
    print(f"T3 weighted log-log slope: {slope:.3f} [{slope_low:.3f}, {slope_high:.3f}]")


def test_t4(
    args: argparse.Namespace, cfg: SuiteConfig, device: str, rng: np.random.Generator, rust: Sequence[Path]
) -> None:
    rhos, M = cfg.t4_rhos, cfg.t4_M
    repeats = args.repeats or cfg.t4_repeats
    final_time, sample_dt = cfg.t4_final_time, cfg.t4_sample_dt
    rows: list[dict[str, object]] = []
    time_rows: list[dict[str, object]] = []
    replicate_values: dict[str, list[np.ndarray]] = {
        "closure_sup_error": [],
        "ensemble_closure_sup_error": [],
        "unbiased_variance": [],
        "unbiased_covariance": [],
    }
    signed_values: dict[str, list[np.ndarray]] = {
        "unbiased_variance": [],
        "unbiased_covariance": [],
    }
    for rho_index, rho in enumerate(rhos):
        dt = min(0.01, 0.02 / rho) if not args.quick else 0.04
        params = Parameters(
            eta=1.0,
            beta=cfg.t4_beta,
            gamma=1.0,
            rho=rho,
            sc0=cfg.t4_sc0,
            sc1=cfg.t4_sc1,
            sd0=cfg.t4_sd0,
            sd1=cfg.t4_sd1,
            p1=cfg.t4_p1,
        )
        print(f"T4: rho={rho:g}, M={M}, replicates={repeats}", flush=True)
        grid = np.arange(0.0, final_time + 0.5 * sample_dt, sample_dt)
        results = simulate_many(
            M,
            params,
            final_time,
            dt,
            repeats,
            device,
            dtype=args.dtype,
            sample_dt=sample_dt,
            seed_offset=40_000 + rho_index * 1000,
            desc=f"T4 rho={rho:g}",
        )
        paths = local_trajectories(results)
        qvalues = align_trajectories(paths, grid, "q")
        variance_values = align_trajectories(paths, grid, "n_var_s")
        covariance_values = align_trajectories(paths, grid, "n_cov_s")
        for time_index, time in enumerate(grid):
            for name, values in (
                ("unbiased_variance_mu1_given_susceptible", variance_values),
                ("unbiased_covariance_mu1_mu0_given_susceptible", covariance_values),
            ):
                mean, low, high = bootstrap_mean(values[:, time_index], rng)
                time_rows.append(
                    {
                        "rho": rho,
                        "time": float(time),
                        "observable": name,
                        "mean": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "replicates": repeats,
                    }
                )
        ode = solve_closed_ode(params, grid)
        closure_errors = np.nanmax(np.abs(qvalues - ode[0][None, :]), axis=1)
        # Bootstrap ensemble-mean sup error removes single-trajectory O(M^{-1/2}) shot noise
        ens_draws = np.array(
            [
                float(np.nanmax(np.abs(np.nanmean(qvalues[rng.choice(repeats, repeats, replace=True)], axis=0) - ode[0])))
                for _ in range(200)
            ]
        )
        variances = np.nanmean(variance_values, axis=1)
        covariances = np.nanmean(covariance_values, axis=1)
        replicate_values["closure_sup_error"].append(closure_errors)
        replicate_values["ensemble_closure_sup_error"].append(ens_draws)
        replicate_values["unbiased_variance"].append(np.abs(variances))
        replicate_values["unbiased_covariance"].append(np.abs(covariances))
        signed_values["unbiased_variance"].append(variances)
        signed_values["unbiased_covariance"].append(covariances)
        for rep in range(repeats):
            rows.append(
                {
                    "rho": rho,
                    "replicate": rep,
                    "sup_abs_q_A_minus_4D": float(closure_errors[rep]),
                    "mean_unbiased_var_mu1_given_susceptible": float(variances[rep]),
                    "mean_unbiased_cov_mu1_mu0_given_susceptible": float(covariances[rep]),
                }
            )
    summary: list[dict[str, object]] = []
    slopes: dict[str, tuple[float, float, float]] = {}
    tail_slopes: dict[str, tuple[float, float, float]] = {}
    tail_indices = [i for i, r in enumerate(rhos) if r >= cfg.t4_tail_min_rho]
    for measure, samples in replicate_values.items():
        slopes[measure] = bootstrap_slope(rhos, samples, rng)
        if len(tail_indices) >= 2:
            tail_slopes[measure] = bootstrap_slope(
                [rhos[i] for i in tail_indices],
                [samples[i] for i in tail_indices],
                rng,
            )
        else:
            tail_slopes[measure] = slopes[measure]
    for index, rho in enumerate(rhos):
        row: dict[str, object] = {"rho": rho, "M": M, "replicates": repeats}
        for measure, samples in replicate_values.items():
            mean, low, high = bootstrap_mean(samples[index], rng)
            row.update(
                {
                    f"{measure}_abs_mean": mean,
                    f"{measure}_abs_ci95_low": low,
                    f"{measure}_abs_ci95_high": high,
                    f"{measure}_slope": slopes[measure][0],
                    f"{measure}_slope_ci95_low": slopes[measure][1],
                    f"{measure}_slope_ci95_high": slopes[measure][2],
                    f"{measure}_tail_slope": tail_slopes[measure][0],
                    f"{measure}_tail_slope_ci95_low": tail_slopes[measure][1],
                    f"{measure}_tail_slope_ci95_high": tail_slopes[measure][2],
                }
            )
            if measure in signed_values:
                signed_mean, signed_low, signed_high = bootstrap_mean(signed_values[measure][index], rng)
                row.update(
                    {
                        f"{measure}_mean": signed_mean,
                        f"{measure}_ci95_low": signed_low,
                        f"{measure}_ci95_high": signed_high,
                    }
                )
        matching_params = Parameters(
            eta=1.0,
            beta=cfg.t4_beta,
            gamma=1.0,
            rho=rho,
            sc0=cfg.t4_sc0,
            sc1=cfg.t4_sc1,
            sd0=cfg.t4_sd0,
            sd1=cfg.t4_sd1,
            p1=cfg.t4_p1,
        )
        rust_vars, rust_covs = [], []
        for path in rust:
            metadata = parse_rust_parameters(path)
            if (
                not metadata_matches(metadata, matching_params)
                or "densities_only" not in metadata
                or is_densities_only(metadata)
            ):
                continue
            _, columns = read_rust_csv(path)
            for key, target in (("n_var_s", rust_vars), ("n_cov_s", rust_covs)):
                if key in columns:
                    target.extend(columns[key][np.isfinite(columns[key])].tolist())
        if rust_vars:
            row["rust_n_var_s_mean"] = float(np.mean(rust_vars))
            row["rust_n_var_s_minus_split_half"] = float(
                np.mean(rust_vars) - np.mean(signed_values["unbiased_variance"][index])
            )
        if rust_covs:
            row["rust_n_cov_s_mean"] = float(np.mean(rust_covs))
            row["rust_n_cov_s_minus_split_half"] = float(
                np.mean(rust_covs) - np.mean(signed_values["unbiased_covariance"][index])
            )
        summary.append(row)
    write_rows(RESULTS / "T4_unbiased_closure_audit_replicates.csv", rows)
    write_rows(RESULTS / "T4_unbiased_closure_audit_summary.csv", summary)
    write_rows(RESULTS / "T4_unbiased_closure_audit_timeseries.csv", time_rows)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    columns = ("ensemble_closure_sup_error", "unbiased_variance", "unbiased_covariance")
    labels = (
        r"$\sup_{t\leq T}|\bar{q}_A(t) - q_{4\mathrm{D}}(t)|$",
        r"unbiased $\mathrm{Var}(\mu_1 \mid X=0)$",
        r"unbiased $\mathrm{Cov}(\mu_1, \mu_0 \mid X=0)$",
    )
    for axis, key, label in zip(axes, columns, labels):
        means = [float(np.mean(sample)) for sample in replicate_values[key]]
        axis.loglog(rhos, means, "o-", label=label)
        tslope, tlow, thigh = tail_slopes[key]
        if len(tail_indices) >= 2:
            tail_rhos = np.geomspace(rhos[tail_indices[0]], max(rhos), 80)
            axis.loglog(
                tail_rhos,
                means[tail_indices[0]] * (tail_rhos / rhos[tail_indices[0]]) ** tslope,
                "--",
                label=f"tail slope (rho>={cfg.t4_tail_min_rho:g}): {tslope:.2f} [{tlow:.2f}, {thigh:.2f}]",
            )
        axis.set_xlabel("rewiring rate, rho")
        axis.set_ylabel(label)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8, frameon=False)
    figure.tight_layout()
    save_figure(figure, "T4_unbiased_closure_audit.png")


def test_t5(args: argparse.Namespace, cfg: SuiteConfig, device: str, rng: np.random.Generator) -> None:
    M = cfg.t5_M
    repeats = min(args.repeats or cfg.t5_repeats, cfg.t5_repeats) if args.quick else (args.repeats or cfg.t5_repeats)
    dt, sample_dt = cfg.t5_dt, cfg.t5_sample_dt
    systems = cfg.t5_systems
    rows: list[dict[str, object]] = []
    figure, axes = plt.subplots(len(systems), 3, figsize=(15, 4.5 * len(systems)))
    for system_index, system in enumerate(systems):
        nominal_t, system_conditions = t5_initial_conditions(system)
        t_final = 0.6 if args.quick else nominal_t
        grid = np.arange(0.0, t_final + 0.5 * sample_dt, sample_dt)
        system_params = system_conditions[0][1]
        trajectories_for_system: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
        for ic_index, (label, params) in enumerate(system_conditions):
            print(f"T5: {system} {label}, M={M}", flush=True)
            results = simulate_many(
                M,
                params,
                t_final,
                dt,
                repeats,
                device,
                dtype=args.dtype,
                sample_dt=sample_dt,
                seed_offset=50_000 + system_index * 10_000 + ic_index * 100,
                desc=f"T5 {system} {label}",
            )
            particle_summary = summarize_ensemble(local_trajectories(results), grid, ("q", "p_d"), rng)
            ode = solve_closed_ode(params, grid)
            particle_mean = {key: value[0] for key, value in particle_summary.items()}
            trajectory = {"time": grid, **particle_mean}
            for key, (_, low, high) in particle_summary.items():
                trajectory[f"{key}_low"] = low
                trajectory[f"{key}_high"] = high
            trajectories_for_system.append((label, trajectory, ode))
            for index, time in enumerate(grid):
                rows.append(
                    {
                        "system": system,
                        "initial_condition": label,
                        "model": "A",
                        "time": float(time),
                        "q": float(particle_mean["q"][index]),
                        "q_ci95_low": float(trajectory["q_low"][index]),
                        "q_ci95_high": float(trajectory["q_high"][index]),
                        "p_d": float(particle_mean["p_d"][index]),
                        "p_d_ci95_low": float(trajectory["p_d_low"][index]),
                        "p_d_ci95_high": float(trajectory["p_d_high"][index]),
                        "replicates": repeats,
                    }
                )
                rows.append(
                    {
                        "system": system,
                        "initial_condition": label,
                        "model": "B",
                        "time": float(time),
                        "q": float(ode[0, index]),
                        "q_ci95_low": float(ode[0, index]),
                        "q_ci95_high": float(ode[0, index]),
                        "p_d": float(ode[1, index]),
                        "p_d_ci95_low": float(ode[1, index]),
                        "p_d_ci95_high": float(ode[1, index]),
                        "replicates": 1,
                    }
                )
        pooled_q = np.concatenate([trajectory["q"] for _, trajectory, _ in trajectories_for_system])
        pooled_pd = np.concatenate([trajectory["p_d"] for _, trajectory, _ in trajectories_for_system])
        coefficients = np.polyfit(pooled_q, pooled_pd, deg=2)
        time_spread, speed_spread = [], []
        for time_index, time in enumerate(grid):
            residuals = []
            speeds = []
            for _, trajectory, ode in trajectories_for_system:
                q, pd = trajectory["q"][time_index], trajectory["p_d"][time_index]
                residuals.append(pd - np.polyval(coefficients, q))
                qdot = closed_rhs(time, ode[:, time_index], system_params)[0]
                speeds.append(abs(qdot) / max(system_params.rho, 1e-12))
            time_spread.append(float(np.std(residuals)))
            speed_spread.append((float(np.mean(speeds)), float(np.mean(np.abs(residuals)))))
        for index, time in enumerate(grid):
            rows.append(
                {
                    "system": system,
                    "initial_condition": "transverse_spread",
                    "model": "quadratic-residual across ICs",
                    "time": float(time),
                    "transverse_spread_pd": time_spread[index],
                    "mean_abs_qdot_over_rho": speed_spread[index][0],
                }
            )
        phase_axis = axes[system_index, 0]
        time_axis = axes[system_index, 1]
        speed_axis = axes[system_index, 2]
        for label, trajectory, ode in trajectories_for_system:
            phase_axis.plot(trajectory["q"], trajectory["p_d"], linewidth=1.2, label=f"A {label}")
            phase_axis.fill_betweenx(
                trajectory["p_d"],
                trajectory["q_low"],
                trajectory["q_high"],
                alpha=0.08,
            )
            phase_axis.plot(ode[0], ode[1], linestyle="--", alpha=0.75, linewidth=1.0)
        phase_axis.set(title=f"{system}: phase trajectories", xlabel="q", ylabel="p_d")
        phase_axis.grid(alpha=0.25)
        phase_axis.legend(ncol=2, fontsize=7, frameon=False)
        time_axis.plot(grid, time_spread, color="tab:purple", label="transverse spread")
        time_axis.set(title=f"{system}: spread vs time", xlabel="time", ylabel="spread in p_d")
        time_axis.grid(alpha=0.25)
        time_axis.legend(fontsize=8, frameon=False)
        scatter = np.asarray(speed_spread)
        speed_axis.scatter(scatter[:, 0], scatter[:, 1], color="tab:green", s=18)
        speed_axis.set(title=f"{system}: spread vs |qdot|/rho", xlabel="|qdot| / rho", ylabel="mean |transverse residual|")
        speed_axis.grid(alpha=0.25)
    write_rows(RESULTS / "T5_slow_manifold.csv", rows)
    figure.tight_layout()
    save_figure(figure, "T5_slow_manifold.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=("T1", "T2", "T3", "T4", "T5", "all"), default="all")
    parser.add_argument("--rust-dir", help="Existing Rust CSV directory inside output/")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float64"), default="auto")
    parser.add_argument("--repeats", type=int, help="Override the experiment's default replicate count")
    parser.add_argument("--config", help="Optional JSON file overriding SuiteConfig fields")
    parser.add_argument("--quick", action="store_true", help="Use reduced sizes and durations for smoke testing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        raise ValueError("--repeats must be at least one")
    cfg = load_config(args)
    device = select_device(args.device)
    rust_dir = resolve_rust_dir(args.rust_dir)
    files = rust_files(rust_dir)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)
    tests: dict[str, Callable[..., None]] = {
        "T1": test_t1,
        "T2": test_t2,
        "T3": test_t3,
        "T4": test_t4,
        "T5": test_t5,
    }
    selected = list(tests) if args.test == "all" else [args.test]
    for name in selected:
        if name in {"T1", "T5"}:
            tests[name](args, cfg, device, rng)
        else:
            tests[name](args, cfg, device, rng, files)
    print(f"Validation outputs saved under {RESULTS}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"mv_validation: {error}", file=sys.stderr)
        raise SystemExit(2)