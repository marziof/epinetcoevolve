#!/usr/bin/env python3
"""Launch netcoevolve simulations from an interactive menu or the CLI.

The launcher keeps all generated files below the repository's ``output/``
directory. It does not require pandas or matplotlib.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import math
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"

DEFAULTS: dict[str, Any] = {
    "n": 1000,
    "rho": 1.0,
    "eta": 1.0,
    "beta": 1.0,
    "gamma": 1.0,
    "sd0": 0.05,
    "sd1": 0.9,
    "sc0": 0.9,
    "sc1": 0.05,
    "p1": 0.05,
    "p00": 0.5,
    "p01": 0.5,
    "p11": 0.5,
    "sample_delta": 0.5,
    "t_max": 1.0,
    "seed": "42",
    "diagnostic_fraction": 1.0,
    "burn_in": 10.0,
}

NUMERIC_FLAGS = (
    "n", "rho", "eta", "beta", "gamma", "sd0", "sd1", "sc0", "sc1",
    "p1", "p00", "p01", "p11", "sample_delta", "t_max",
    "diagnostic_fraction", "burn_in",
)
BOOL_FLAGS = ("dump_adj", "stop_at_polarisation", "densities_only")


# Edit this block for repeatable experiments, then run:
#     python scripts/menu.py --manual
# Available modes: "single", "closure", and "sweep".
MANUAL_MODE = "sweep"

MANUAL_VALUES: dict[str, Any] = {
    **DEFAULTS,
    "n": 3000,
    "rho": 1.0,
    "eta": 1.0,
    "beta": 1.0,
    "gamma": 1.0,
    "sd0": 0.1424,
    "sd1": 0.0291,
    "sc0": 0.0056,
    "sc1": 0.0412,
    "p1": 0.5,
    "p00": 0.5,
    "p01": 0.5,
    "p11": 0.5,
    "sample_delta": 0.5,
    "t_max": 200.0,
    "burn_in": 2.0,
    "diagnostic_fraction": 0.25,
    "densities_only": False,
    "seed": "42",
}

system = "S2"
name = "boundary"

mode_string = f"{MANUAL_MODE}"
if MANUAL_MODE == "closure":
    mode_string += f"_diag_frac{MANUAL_VALUES['diagnostic_fraction']}"

MANUAL_REPEATS = 5
MANUAL_JOBS = os.cpu_count() or 4
s_string = f"sd0{MANUAL_VALUES['sd0']}_d1{MANUAL_VALUES['sd1']}_c0{MANUAL_VALUES['sc0']}_c1{MANUAL_VALUES['sc1']}"
MANUAL_FOLDER = f"{system}/{name}_{mode_string}_T{MANUAL_VALUES['t_max']}-runs_rho{MANUAL_VALUES['rho']}"
MANUAL_NAME = f"params_n{MANUAL_VALUES['n']}_beta{MANUAL_VALUES['beta']}_rho{MANUAL_VALUES['rho']}_{s_string}_p1{MANUAL_VALUES['p1']}_p01{MANUAL_VALUES['p01']}_nsim{MANUAL_REPEATS}"

MANUAL_SWEEP = {
    "parameters": {
        # 4 points straddling the analytical Xi = 0 boundary (sc0* ≈ 0.0496)
        "sc0": [0.020, 0.040, 0.055, 0.080],
        # Covers the bistable windows around beta_c ∈ [1.32, 2.46]
        "beta": [1.30, 1.45, 1.60, 1.75, 1.83, 1.95, 2.15, 2.40],
    },
    # Paired IC test: low-start vs high-start (with high p00 to stay above p00* separatrix)
    "initial_conditions": [
        {"p1": 0.03, "p00": 0.2, "p01": 0.1, "p11": 0.2},  # converges to DFE if beta < beta_c
        {"p1": 0.65, "p00": 0.7, "p01": 0.3, "p11": 0.6},  # converges to endemic if beta > beta_sn
    ],
}


def find_binary(requested: str | None, build: bool) -> Path:
    candidates = [
        Path(requested).expanduser() if requested else None,
        PROJECT_ROOT / "target" / "release" / "netcoevolve",
        PROJECT_ROOT / "target" / "debug" / "netcoevolve",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    if build:
        subprocess.run(["cargo", "build", "--release"], cwd=PROJECT_ROOT, check=True)
        release_binary = PROJECT_ROOT / "target" / "release" / "netcoevolve"
        if release_binary.is_file() and os.access(release_binary, os.X_OK):
            return release_binary
    raise FileNotFoundError(
        "No executable found. Run `cargo build --release` or pass --build."
    )


def output_directory(folder: str) -> Path:
    candidate = (OUTPUT_ROOT / folder).resolve()
    try:
        candidate.relative_to(OUTPUT_ROOT.resolve())
    except ValueError as error:
        raise ValueError("--folder must name a directory inside the repository output/ directory") from error
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def simulation_name(values: dict[str, Any], repeat: int) -> str:
    keys = (
        "n", "beta", "rho", "eta", "gamma",
        "sd0", "sd1", "sc0", "sc1",
        "p1", "p00", "p01", "p11",
        "t_max", "sample_delta",
    )
    parameters = "_".join(
        f"{key}{values[key]:g}" if isinstance(values[key], (int, float))
        else f"{key}{values[key]}"
        for key in keys
    )
    return f"{parameters}_r{repeat + 1}"


def output_path(folder: str, name: str | None, reserved: set[Path] | None = None) -> Path:
    directory = output_directory(folder)
    stem = name or f"simulation-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if not stem.endswith(".csv"):
        stem += ".csv"
    path = directory / stem
    counter = 1
    while path.exists() or (reserved is not None and path in reserved):
        path = directory / f"{Path(stem).stem}-{counter:04d}.csv"
        counter += 1
    if reserved is not None:
        reserved.add(path)
    return path


def build_command(binary: Path, values: dict[str, Any], csv_path: Path) -> list[str]:
    command = [str(binary)]
    for key in NUMERIC_FLAGS:
        command.extend([f"--{key}", str(values[key])])
    command.extend(["--seed", str(values["seed"]), "--output", str(csv_path)])
    for key in BOOL_FLAGS:
        if values.get(key, False):
            command.append(f"--{key}")
    return command


def _execute_command(command: list[str], csv_path: Path) -> int:
    environment = os.environ.copy()
    environment.setdefault("NO_COLOR", "1")
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=environment)
    return completed.returncode


def run(values: dict[str, Any], binary_arg: str | None, folder: str,
        name: str | None, build: bool, dry_run: bool) -> int:
    binary = find_binary(binary_arg, build)
    csv_path = output_path(folder, name)
    command = build_command(binary, values, csv_path)
    print("Launching:")
    print("  " + shlex.join(command))
    if dry_run:
        return 0
    rc = _execute_command(command, csv_path)
    if rc == 0:
        print(f"Output: {csv_path}")
    return rc


def run_batch(tasks: list[tuple[dict[str, Any], str]], binary_arg: str | None,
              folder: str, build: bool, dry_run: bool, jobs: int) -> int:
    """Resolve binary and paths upfront, skip existing CSVs, and run concurrently."""
    binary = find_binary(binary_arg, build)
    directory = output_directory(folder)
    reserved: set[Path] = set()
    prepared: list[tuple[list[str], Path]] = []
    skipped = 0

    for task_values, sim_name in tasks:
        stem = sim_name if sim_name.endswith(".csv") else f"{sim_name}.csv"
        existing = directory / stem
        if existing.exists() and existing.stat().st_size > 0:
            skipped += 1
            continue
        csv_path = output_path(folder, sim_name, reserved=reserved)
        command = build_command(binary, task_values, csv_path)
        prepared.append((command, csv_path))

    if skipped:
        print(f"Skipping {skipped} already-completed simulation(s).")
    if not prepared:
        print("All simulations already completed.")
        return 0

    if dry_run:
        for command, _ in prepared:
            print("  " + shlex.join(command))
        return 0

    total = len(prepared)
    workers = max(1, min(jobs, total))
    print(f"Running {total} simulations across {workers} worker(s)...")

    completed_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_path = {
            executor.submit(_execute_command, cmd, path): path
            for cmd, path in prepared
        }
        for future in as_completed(future_to_path):
            path = future_to_path[future]
            rc = future.result()
            completed_count += 1
            if rc != 0:
                print(f"[{completed_count}/{total}] FAILED (exit {rc}): {path.name}", file=sys.stderr)
                executor.shutdown(wait=False, cancel_futures=True)
                return rc
            print(f"[{completed_count}/{total}] Done: {path.name}")

    return 0


def run_manual(binary_arg: str | None, build: bool, dry_run: bool, jobs: int) -> int:
    """Run the experiment selected in the editable MANUAL_* section."""
    if MANUAL_MODE not in {"single", "closure", "sweep"}:
        raise ValueError("MANUAL_MODE must be single, closure, or sweep")

    values = dict(DEFAULTS)
    values.update(MANUAL_VALUES)
    repeats = int(MANUAL_REPEATS)
    if repeats < 1:
        raise ValueError("MANUAL_REPEATS must be at least 1")
    if MANUAL_MODE == "closure":
        values["densities_only"] = False

    tasks: list[tuple[dict[str, Any], str]] = []

    if MANUAL_MODE != "sweep":
        for repeat in range(repeats):
            task_values = dict(values)
            task_values["seed"] = next_seed(values["seed"], repeat)
            tasks.append((task_values, simulation_name(task_values, repeat)))
        return run_batch(tasks, binary_arg, MANUAL_FOLDER, build, dry_run, jobs)

    parameters = MANUAL_SWEEP.get("parameters", {})
    initial_conditions = MANUAL_SWEEP.get("initial_conditions", [{}])

    if not parameters:
        raise ValueError("MANUAL_SWEEP must contain at least one swept parameter")

    for parameter, sweep_values in parameters.items():
        if parameter not in NUMERIC_FLAGS:
            raise ValueError(f"Invalid sweep parameter: {parameter}")
        if not isinstance(sweep_values, (list, tuple)) or not sweep_values:
            raise ValueError(
                f"MANUAL_SWEEP['parameters']['{parameter}'] must be a non-empty list"
            )

    initial_condition_flags = {"p1", "p00", "p01", "p11"}
    if not isinstance(initial_conditions, (list, tuple)) or not initial_conditions:
        raise ValueError("MANUAL_SWEEP['initial_conditions'] must be a non-empty list")

    for index, scenario in enumerate(initial_conditions):
        if not isinstance(scenario, dict):
            raise ValueError(f"Initial-condition scenario {index} must be a dictionary")
        invalid_keys = set(scenario) - initial_condition_flags
        if invalid_keys:
            raise ValueError(
                f"Invalid initial-condition key(s) in scenario {index}: "
                f"{', '.join(sorted(invalid_keys))}"
            )
        for key, probability in scenario.items():
            if not isinstance(probability, (int, float)) or not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"Initial-condition value {key} in scenario {index} "
                    "must be a number between 0 and 1"
                )

    parameter_names = list(parameters)
    parameter_values = list(parameters.values())
    combinations = itertools.product(*parameter_values)

    run_index = 0
    total_runs = (
        len(initial_conditions)
        * repeats
        * math.prod(len(sweep_values) for sweep_values in parameter_values)
    )
    print(
        f"Manual sweep: {len(parameter_values)} parameter(s), "
        f"{total_runs} simulations "
        f"({repeats} repeats × {len(initial_conditions)} initial-condition scenario(s) "
        f"per grid point)."
    )

    for combination in combinations:
        combination_values = dict(zip(parameter_names, combination))
        for scenario in initial_conditions:
            for repeat in range(repeats):
                task_values = dict(values)
                task_values.update(combination_values)
                task_values.update(scenario)
                task_values["seed"] = next_seed(values["seed"], run_index)
                tasks.append((task_values, simulation_name(task_values, repeat)))
                run_index += 1

    return run_batch(tasks, binary_arg, MANUAL_FOLDER, build, dry_run, jobs)


def next_seed(seed: Any, offset: int) -> str:
    """Return deterministic seeds for numeric bases; preserve ``random``."""
    seed_text = str(seed)
    if seed_text.isdigit():
        return str(int(seed_text) + offset)
    return seed_text


def prompt(label: str, default: Any, converter: type = str) -> Any:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return converter(raw)
        except ValueError:
            print(f"Please enter a valid {converter.__name__}.")


def interactive(binary_arg: str | None, build: bool, dry_run: bool) -> int:
    print("netcoevolve simulation menu")
    print("1. Run one simulation")
    print("2. Show Rust help")
    print("3. Exit")
    choice = input("Select an option [1]: ").strip() or "1"
    if choice == "3":
        return 0
    binary = find_binary(binary_arg, build)
    if choice == "2":
        return subprocess.run([str(binary), "--help"], cwd=PROJECT_ROOT).returncode
    if choice != "1":
        print("Unknown option.", file=sys.stderr)
        return 2

    values = dict(DEFAULTS)
    converters = {"n": int, "seed": str}
    for key in DEFAULTS:
        values[key] = prompt(key, DEFAULTS[key], converters.get(key, float))
    values["dump_adj"] = prompt("dump_adj (y/n)", "n").lower() in {"y", "yes"}
    values["stop_at_polarisation"] = prompt("stop_at_polarisation (y/n)", "n").lower() in {"y", "yes"}
    values["densities_only"] = prompt("densities_only (y/n)", "n").lower() in {"y", "yes"}
    folder = prompt("output folder inside output/", "runs")
    name = prompt("file name (blank for timestamp)", "") or None
    return run(values, binary_arg, folder, name, build, dry_run)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", action="store_true", help="run non-interactively instead of opening the menu")
    result.add_argument("--manual", action="store_true", help="run the editable MANUAL_* experiment configuration")
    result.add_argument("--binary", help="path to the compiled netcoevolve executable")
    result.add_argument("--build", action="store_true", help="build the release executable if needed")
    result.add_argument("--dry-run", action="store_true", help="print the command without running it")
    result.add_argument("--jobs", type=int, default=MANUAL_JOBS, help="max concurrent simulations (default: CPU count)")
    result.add_argument("--folder", default="runs", help="subfolder below output/ (default: runs)")
    result.add_argument("--name", help="CSV filename (default: timestamped name)")
    for key in NUMERIC_FLAGS:
        result.add_argument(f"--{key}", type=int if key == "n" else float, default=DEFAULTS[key])
    result.add_argument("--seed", default=DEFAULTS["seed"])
    for key in BOOL_FLAGS:
        result.add_argument(f"--{key}", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.manual:
        try:
            return run_manual(args.binary, args.build, args.dry_run, args.jobs)
        except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
    if not args.run:
        try:
            return interactive(args.binary, args.build, args.dry_run)
        except (FileNotFoundError, ValueError, KeyboardInterrupt) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
    values = {key: getattr(args, key) for key in NUMERIC_FLAGS + ("seed",) + BOOL_FLAGS}
    try:
        return run(values, args.binary, args.folder, args.name, args.build, args.dry_run)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())