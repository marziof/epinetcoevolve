# scripts/mv_validation/plot_error_vs_N.py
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


def read_csv_metadata(p: Path) -> dict[str, str]:
    """Read parameter metadata from leading '#' comment lines and the first CSV data row."""
    meta: dict[str, str] = {}
    with p.open("r", encoding="utf-8") as f:
        header_line = None
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                for k, v in re.findall(r"([A-Za-z0-9_]+)\s*=\s*([^\s,#]+)", stripped):
                    meta[k.lower()] = v
            else:
                header_line = stripped
                break

        if header_line is not None:
            first_data = next(f, "").strip()
            if first_data:
                cols = [c.strip().lower() for c in header_line.split(",")]
                vals = [v.strip() for v in first_data.split(",")]
                for k, v in zip(cols, vals):
                    if v and k not in meta:
                        meta[k] = v
    return meta


def _extract_N(p: Path, meta: dict[str, str]) -> int | None:
    """Extract node count N from CSV metadata first, falling back to path/filename."""
    for col in ("n", "n_nodes", "num_nodes", "nodes"):
        if meta.get(col):
            try:
                return int(float(meta[col]))
            except ValueError:
                pass
    m = re.search(r"(?:^|[/_-])n=?(\d+)(?:[/_.-]|$)", str(p), re.IGNORECASE)
    return int(m.group(1)) if m else None


def matches_file_metadata(
    p: Path,
    meta: dict[str, str],
    params,
    scenario_label: str | None = None,
    param_tol: float = 1e-6,
) -> bool:
    """Filter candidate Rust CSVs using embedded header/column metadata before loading."""
    # If scenario/experiment is recorded in metadata, enforce match
    for key in ("scenario", "experiment", "exp", "tag"):
        if meta.get(key) and scenario_label:
            # Match e.g. 'S3_supercritical' inside 'T2a_S3_supercritical_beta2.5'
            tag_val = meta[key].lower()
            lbl_val = scenario_label.lower()
            if tag_val not in lbl_val and lbl_val not in tag_val:
                return False

    # Enforce all scalar model parameters present in both `params` and `meta`
    for attr in ("beta", "rho", "gamma", "k", "k_avg", "avg_degree", "alpha", "rewire_prob"):
        target = getattr(params, attr, None)
        if target is not None and meta.get(attr) is not None:
            try:
                if abs(float(meta[attr]) - float(target)) > param_tol:
                    return False
            except ValueError:
                pass

    # Enforce string/categorical rule parameters if present in both `params` and `meta`
    for attr in ("rewire_rule", "rewiring", "rule", "topology", "graph_type", "model"):
        target = getattr(params, attr, None)
        if target is not None and meta.get(attr) is not None:
            if str(meta[attr]).lower() != str(target).lower():
                return False

    return True


def matches_initial_condition(
    traj: dict[str, np.ndarray],
    params,
    ref_ics: dict[str, float],
    tol: float = 0.015,
) -> bool:
    """Verify Rust trajectory matches the scenario's initial state across all available observables."""
    obs_to_attr = {
        "q": "q0",
        "p_d": "p_d0",
        "p_c0": "p_c00",
        "p_c1": "p_c10",
    }
    for obs, attr in obs_to_attr.items():
        if obs not in traj or traj[obs].size == 0:
            continue
        target = getattr(params, attr, None)
        if target is None:
            target = ref_ics.get(obs)
        if target is not None and abs(float(traj[obs][0]) - float(target)) > tol:
            return False
    return True


def group_rust_paths_by_N(
    paths: list[Path],
) -> dict[int, list[tuple[Path, dict[str, str]]]]:
    by_N: dict[int, list[tuple[Path, dict[str, str]]]] = defaultdict(list)
    for p in paths:
        meta = read_csv_metadata(p)
        n_nodes = _extract_N(p, meta)
        if n_nodes is not None:
            by_N[n_nodes].append((p, meta))
    return dict(sorted(by_N.items()))


def fit_loglog_slope(N_arr: np.ndarray, err_arr: np.ndarray) -> tuple[float, float, float]:
    """Fit log10(err) = alpha * log10(N) + c; returns (alpha, c, R^2)."""
    valid = np.isfinite(N_arr) & np.isfinite(err_arr) & (N_arr > 0) & (err_arr > 0)
    x = np.log10(N_arr[valid])
    y = np.log10(err_arr[valid])
    if x.size < 2:
        return np.nan, np.nan, np.nan
    alpha, c = np.polyfit(x, y, deg=1)
    y_hat = alpha * x + c
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(alpha), float(c), r2


def load_all_reference_series(
    csv_path: Path,
) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    """Load (A) McKean-Vlasov and (B) 4D closure series across all observables."""
    raw: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            obs = row.get("observable", "q")
            if row["series"].startswith(("(A)", "(B)")):
                raw[(row["experiment"], row["series"], obs)].append(
                    (float(row["time"]), float(row["mean"]))
                )

    out: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    for key, pairs in raw.items():
        pairs.sort(key=lambda x: x[0])
        out[key] = {
            "time": np.asarray([p[0] for p in pairs]),
            "mean": np.asarray([p[1] for p in pairs]),
        }
    return out


def main(
    observable: str = "q",
    burn_in_frac: float = 0.0,
    ic_tol: float = 0.015,
    equalize_reps: bool = True,
    min_reps: int = 3,
) -> None:
    all_ref = load_all_reference_series(RESULTS / "T2_closure_bias.csv")
    all_rust = rust_files(resolve_rust_dir("."))
    rust_by_N = group_rust_paths_by_N(all_rust)
    print(f"Found Rust CSVs across N values: { {k: len(v) for k, v in rust_by_N.items()} }")

    scenarios = t2_scenarios(quick=False)
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 11.5))
    error_rows: list[dict[str, str]] = []

    for ax, (label, params, t_final) in zip(axes.flat, scenarios):
        mv_key = next(
            (exp, s, obs)
            for (exp, s, obs) in all_ref
            if exp == label and s.startswith("(A)") and obs == observable
        )
        ode_key = next(
            (exp, s, obs)
            for (exp, s, obs) in all_ref
            if exp == label and s.startswith("(B)") and obs == observable
        )

        t = all_ref[mv_key]["time"]
        x_mv = all_ref[mv_key]["mean"]
        t_ode = all_ref[ode_key]["time"]
        x_ode = np.interp(t, t_ode, all_ref[ode_key]["mean"])

        # Extract reference t=0 initial conditions for all observables from (B) 4D ODE
        ref_ics: dict[str, float] = {}
        for (exp, s, obs), series_dict in all_ref.items():
            if exp == label and s.startswith("(B)") and series_dict["mean"].size > 0:
                ref_ics[obs] = float(series_dict["mean"][0])

        mask = t >= burn_in_frac * t_final

        # Load and filter trajectories by file metadata + all initial observables
        matched_by_N: dict[int, list[dict[str, np.ndarray]]] = {}
        for n_nodes, path_meta_list in rust_by_N.items():
            candidate_paths = [
                p
                for p, meta in path_meta_list
                if matches_file_metadata(p, meta, params, scenario_label=label)
            ]
            if not candidate_paths:
                continue

            raw_matched = load_rust_trajectories(candidate_paths, params, max_time=t_final)
            ic_matched = [
                tr
                for tr in raw_matched
                if matches_initial_condition(tr, params, ref_ics=ref_ics, tol=ic_tol)
            ]
            if len(ic_matched) >= min_reps:
                matched_by_N[n_nodes] = ic_matched
            elif raw_matched:
                print(
                    f"  [{label} N={n_nodes}] kept {len(ic_matched)}/{len(raw_matched)} "
                    f"after metadata/IC filter (< min_reps={min_reps}), skipping"
                )

        target_reps = (
            min(len(v) for v in matched_by_N.values())
            if (equalize_reps and matched_by_N)
            else None
        )

        Ns: list[int] = []
        rmse_mv_list: list[float] = []
        rmse_ode_list: list[float] = []

        for n_nodes, matched in matched_by_N.items():
            if target_reps is not None:
                matched = matched[:target_reps]

            rust_mat = align_trajectories(matched, t, observable)
            if rust_mat.size == 0:
                continue

            r_mean = np.nanmean(rust_mat, axis=0)
            err_mv_ens = float(np.sqrt(np.nanmean((r_mean[mask] - x_mv[mask]) ** 2)))
            err_ode_ens = float(np.sqrt(np.nanmean((r_mean[mask] - x_ode[mask]) ** 2)))

            Ns.append(n_nodes)
            rmse_mv_list.append(err_mv_ens)
            rmse_ode_list.append(err_ode_ens)

            error_rows.append(
                {
                    "experiment": label,
                    "observable": observable,
                    "N": str(n_nodes),
                    "replicates": str(len(matched)),
                    "rmse_mv": f"{err_mv_ens:.8g}",
                    "rmse_4d": f"{err_ode_ens:.8g}",
                }
            )

        N_arr = np.asarray(Ns, dtype=float)
        mv_arr = np.asarray(rmse_mv_list, dtype=float)
        ode_arr = np.asarray(rmse_ode_list, dtype=float)

        if N_arr.size > 0:
            alpha_mv, c_mv, r2_mv = fit_loglog_slope(N_arr, mv_arr)
            alpha_ode, c_ode, r2_ode = fit_loglog_slope(N_arr, ode_arr)

            rep_tag = f", M={target_reps}" if target_reps is not None else ""
            mv_lbl = (
                f"(A) MV vs Rust (α={alpha_mv:.2f}, R²={r2_mv:.2f}{rep_tag})"
                if np.isfinite(alpha_mv)
                else "(A) MV vs Rust"
            )
            ode_lbl = (
                f"(B) 4D vs Rust (α={alpha_ode:.2f}, R²={r2_ode:.2f}{rep_tag})"
                if np.isfinite(alpha_ode)
                else "(B) 4D vs Rust"
            )

            ax.loglog(N_arr, mv_arr, "o-", lw=2, color="tab:blue", label=mv_lbl)
            ax.loglog(N_arr, ode_arr, "s--", lw=2, color="tab:orange", label=ode_lbl)

            n_grid = np.geomspace(N_arr.min(), N_arr.max(), 100)
            if np.isfinite(alpha_mv):
                ax.loglog(
                    n_grid,
                    10 ** (alpha_mv * np.log10(n_grid) + c_mv),
                    ":",
                    lw=1.2,
                    color="tab:blue",
                    alpha=0.7,
                )
            if np.isfinite(alpha_ode):
                ax.loglog(
                    n_grid,
                    10 ** (alpha_ode * np.log10(n_grid) + c_ode),
                    ":",
                    lw=1.2,
                    color="tab:orange",
                    alpha=0.7,
                )
            if N_arr.size >= 2:
                ref_scale = mv_arr[0] * np.sqrt(N_arr[0])
                ax.loglog(
                    n_grid,
                    ref_scale * n_grid ** (-0.5),
                    "-.",
                    lw=1.1,
                    color="gray",
                    alpha=0.7,
                    label=r"Ref $N^{-1/2}$ ($\alpha=-0.50$)",
                )

        ax.set(
            xlabel="N (nodes)",
            ylabel=f"RMSE({observable})",
            title=f"{label} (beta={params.beta}, rho={params.rho})",
        )
        ax.grid(True, which="both", alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8.5, frameon=True, framealpha=0.85)

    fig.tight_layout()
    write_rows(RESULTS / f"T2_error_vs_N_{observable}.csv", error_rows)
    save_figure(fig, f"T2_error_vs_N_{observable}.png")
    print(f"Saved T2_error_vs_N_{observable}.png and T2_error_vs_N_{observable}.csv!")


if __name__ == "__main__":
    main(observable="q", burn_in_frac=0.0, ic_tol=0.015, equalize_reps=True, min_reps=3)