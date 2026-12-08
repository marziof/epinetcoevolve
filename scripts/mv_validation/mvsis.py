#!/usr/bin/env python3
"""Numerical engines and canonical system definitions for the coevolving SIS MV suite."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import warnings

import numpy as np
from scipy.integrate import solve_ivp

try:
    import torch
except ImportError:  # NumPy remains a supported backend when PyTorch is absent.
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Parameters:
    eta: float = 1.0
    beta: float = 4.0
    gamma: float = 1.0
    rho: float = 1.0
    sd0: float = 0.0
    sd1: float = 1.0
    sc0: float = 1.0
    sc1: float = 0.0
    p1: float = 0.1
    p00: float = 0.5
    p01: float = 0.5
    p11: float = 0.5


# Canonical systems matching Table tab:systems in the thesis:
# - S1, S3: forward transcritical (beta_c = 2.00)
# - S2: backward transition / bistable (beta_sn ~ 2.14, beta_c = 4.47)
# - S4: Hopf oscillations (beta in [10.1, 24.7], beta_c = 4.47)
SYSTEMS: dict[str, dict[str, float]] = {
    "S1": {"rho": 1.0, "sc0": 0.95, "sc1": 0.05, "sd0": 0.05, "sd1": 0.95},
    "S2": {"rho": 0.1, "sc0": 0.056, "sc1": 0.412, "sd0": 1.424, "sd1": 0.291},
    "S3": {"rho": 1.0, "sc0": 1.0, "sc1": 0.0, "sd0": 0.0, "sd1": 1.0},
    "S4": {"rho": 0.63, "sc0": 0.056, "sc1": 0.013, "sd0": 0.003, "sd1": 4.176},
}

OBSERVABLES = ("q", "p_d", "p_c0", "p_c1", "W0", "W1", "n_var_s", "n_cov_s")


def make_params(system: str, **overrides: float) -> Parameters:
    """Construct Parameters from a canonical system label (S1..S4) plus overrides."""
    if system not in SYSTEMS:
        raise KeyError(f"Unknown system {system!r}; expected one of {tuple(SYSTEMS)}")
    return Parameters(**{**SYSTEMS[system], **overrides})


def select_device(requested: str = "auto") -> str:
    """Resolve auto/cuda/mps/cpu, rejecting unavailable explicitly requested devices."""
    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device: {requested}")
    if torch is None:
        if requested not in {"auto", "cpu"}:
            raise RuntimeError(f"Device {requested!r} requires PyTorch, which is unavailable")
        return "cpu"
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    return requested


def resolve_dtype(M: int, dtype: str = "auto") -> Any:
    """Use float64 through M=4000 and float32 for larger matrices by default."""
    if dtype == "auto":
        dtype = "float64" if M <= 4000 else "float32"
    if dtype not in {"float32", "float64"}:
        raise ValueError("dtype must be 'auto', 'float32', or 'float64'")
    if torch is not None:
        return torch.float32 if dtype == "float32" else torch.float64
    return np.float32 if dtype == "float32" else np.float64


def initial_state(params: Parameters) -> np.ndarray:
    """Return the closed four-density initial condition in (q, p_d, p_c0, p_c1) order."""
    q = params.p1
    return np.array(
        [
            q,
            2.0 * q * (1.0 - q) * params.p01,
            (1.0 - q) ** 2 * params.p00,
            q**2 * params.p11,
        ],
        dtype=float,
    )


def closed_rhs(_time: float, state: Sequence[float], params: Parameters) -> np.ndarray:
    """Exact 4D closure RHS used by scripts/run_plots.py."""
    del _time
    q, pd, pc0, pc1 = (float(value) for value in state)
    denominator = max(1.0 - q, 1e-12)
    eta, beta, gamma, rho = params.eta, params.beta, params.gamma, params.rho
    return np.array(
        [
            eta * (beta * pd / 2.0 - gamma * q),
            eta
            * (
                beta * (pd * pc0 / denominator - pd * pd / (2.0 * denominator))
                + gamma * (2.0 * pc1 - pd)
            )
            + rho * (2.0 * q * (1.0 - q) * params.sd0 - (params.sd0 + params.sd1) * pd),
            eta * (gamma * pd - beta * pd * pc0 / denominator)
            + rho
            * (params.sc0 * (1.0 - q) ** 2 - (params.sc0 + params.sc1) * pc0),
            eta * (beta * pd * pd / (2.0 * denominator) - 2.0 * gamma * pc1)
            + rho * (params.sc0 * q**2 - (params.sc0 + params.sc1) * pc1),
        ],
        dtype=float,
    )


def solve_closed_ode(
    params: Parameters,
    times: Sequence[float],
    initial: Sequence[float] | None = None,
) -> np.ndarray:
    """Integrate the four-dimensional closure and return shape (4, len(times))."""
    sample_times = np.asarray(times, dtype=float)
    if sample_times.ndim != 1 or len(sample_times) < 2 or np.any(np.diff(sample_times) <= 0):
        raise ValueError("times must contain at least two strictly increasing values")
    start = initial_state(params) if initial is None else np.asarray(initial, dtype=float)
    if start.shape != (4,):
        raise ValueError("initial must have four entries: q, p_d, p_c0, p_c1")
    solution = solve_ivp(
        lambda time, state: closed_rhs(time, state, params),
        (float(sample_times[0]), float(sample_times[-1])),
        start,
        t_eval=sample_times,
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(f"Closed ODE solver failed: {solution.message}")
    return solution.y


def hierarchy_rhs(
    state: Sequence[float], W0: float, W1: float, params: Parameters
) -> np.ndarray:
    """Exact unclosed Proposition 1 RHS with measured second-order susceptible moments."""
    q, pd, _, pc1 = (float(value) for value in state)
    eta, beta, gamma, rho = params.eta, params.beta, params.gamma, params.rho
    return np.array(
        [
            eta * (beta * pd / 2.0 - gamma * q),
            eta * (2.0 * beta * (W0 - W1) + gamma * (2.0 * pc1 - pd))
            + rho * (2.0 * q * (1.0 - q) * params.sd0 - (params.sd0 + params.sd1) * pd),
            eta * (gamma * pd - 2.0 * beta * W0)
            + rho
            * (params.sc0 * (1.0 - q) ** 2 - (params.sc0 + params.sc1) * state[2]),
            eta * (2.0 * beta * W1 - 2.0 * gamma * pc1)
            + rho * (params.sc0 * q**2 - (params.sc0 + params.sc1) * pc1),
        ],
        dtype=float,
    )


def _validate_simulation(M: int, dt: float, t_final: float) -> None:
    if M < 4 or M % 2:
        raise ValueError("M must be an even integer of at least 4 for split-half diagnostics")
    if dt <= 0 or t_final <= 0:
        raise ValueError("dt and t_final must be positive")


def _pair_update_constants(params: Parameters, step_dt: float) -> tuple[float, float, float, float]:
    """Precompute scalar decay and shift constants for concordant and discordant pairs."""
    sc_alpha = params.rho * params.sc0
    sc_sigma = params.rho * (params.sc0 + params.sc1)
    if sc_sigma > 0.0:
        decay_c = float(np.exp(-sc_sigma * step_dt))
        shift_c = float((sc_alpha / sc_sigma) * (1.0 - decay_c))
    else:
        decay_c = 1.0
        shift_c = float(sc_alpha * step_dt)

    sd_alpha = params.rho * params.sd0
    sd_sigma = params.rho * (params.sd0 + params.sd1)
    if sd_sigma > 0.0:
        decay_d = float(np.exp(-sd_sigma * step_dt))
        shift_d = float((sd_alpha / sd_sigma) * (1.0 - decay_d))
    else:
        decay_d = 1.0
        shift_d = float(sd_alpha * step_dt)

    return decay_c, shift_c, decay_d, shift_d


def simulate_particle_system(
    M: int,
    params: Parameters,
    t_final: float,
    dt: float,
    seed: int,
    *,
    device: str = "auto",
    dtype: str = "auto",
    sample_every: int = 1,
    split_indices: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Simulate the annealed-edge particle system and return sampled diagnostics."""
    _validate_simulation(M, dt, t_final)
    if sample_every < 1:
        raise ValueError("sample_every must be a positive number of integration steps")
    backend = select_device(device)
    precision = resolve_dtype(M, dtype)
    if torch is not None and backend == "mps" and precision == torch.float64:
        if dtype == "float64":
            raise RuntimeError("MPS does not support float64; select --dtype float32 or use CPU/CUDA")
        warnings.warn("MPS does not support float64; using float32 for this run", RuntimeWarning)
        precision = torch.float32

    n_steps = int(np.ceil(t_final / dt))
    if split_indices is None:
        split_rng = np.random.default_rng(seed ^ 0x5EED5EED)
        permutation = split_rng.permutation(M)
        half_a, half_b = permutation[: M // 2], permutation[M // 2 :]
    else:
        half_a, half_b = (np.asarray(index, dtype=int) for index in split_indices)
        if len(half_a) != M // 2 or len(half_b) != M // 2:
            raise ValueError("split_indices must divide nodes into two equal halves")
        if np.intersect1d(half_a, half_b).size or len(np.unique(np.r_[half_a, half_b])) != M:
            raise ValueError("split_indices must be a disjoint partition of all nodes")

    if backend != "cpu" and torch is None:
        raise RuntimeError("PyTorch is required for the selected accelerator")

    nom_decay_c, nom_shift_c, nom_decay_d, nom_shift_d = _pair_update_constants(params, dt)
    nom_rec_prob = float(-np.expm1(-params.eta * params.gamma * dt))

    if torch is not None:
        target = torch.device(backend)
        generator = torch.Generator(device=target)
        generator.manual_seed(seed)
        dtype_t = precision
        x = (
            torch.rand(M, device=target, dtype=dtype_t, generator=generator) < params.p1
        ).to(dtype_t)
        s = 1.0 - x
        K = (
            params.p00 * torch.outer(s, s)
            + params.p01 * (torch.outer(s, x) + torch.outer(x, s))
            + params.p11 * torch.outer(x, x)
        )
        K.fill_diagonal_(0.0)

        idx_a = torch.as_tensor(half_a, device=target)
        idx_b = torch.as_tensor(half_b, device=target)
        mask_a = torch.zeros(M, device=target, dtype=dtype_t)
        mask_b = torch.zeros(M, device=target, dtype=dtype_t)
        mask_a[idx_a] = 1.0
        mask_b[idx_b] = 1.0
        divisor = float(M * (M - 1))

        def diagnostics() -> np.ndarray:
            susceptible = 1.0 - x
            q = x.mean()
            Kx = K @ x
            Ks = K @ susceptible
            pd = (2.0 * torch.dot(susceptible, Kx)) / divisor
            pc0 = torch.dot(susceptible, Ks) / divisor
            pc1 = torch.dot(x, Kx) / divisor

            mu1 = Kx / M
            mu0 = Ks / M
            W0 = (susceptible * mu1 * mu0).mean()
            W1 = (susceptible * mu1.square()).mean()

            mu1_a = (K @ (x * mask_a)) * (2.0 / M)
            mu1_b = (K @ (x * mask_b)) * (2.0 / M)
            mu0_b = (K @ (susceptible * mask_b)) * (2.0 / M)
            mask = x == 0
            n_s = int(mask.sum().item())
            if n_s < 2:
                n_var = float("nan")
                n_cov = float("nan")
            else:
                a = mu1_a[mask]
                b = mu1_b[mask]
                b0 = mu0_b[mask]
                centered_a = a - a.mean()
                n_var = float(((centered_a * (b - b.mean())).sum() / (n_s - 1)).item())
                n_cov = float(((centered_a * (b0 - b0.mean())).sum() / (n_s - 1)).item())

            return np.array(
                [
                    float(q.item()),
                    float(pd.item()),
                    float(pc0.item()),
                    float(pc1.item()),
                    float(W0.item()),
                    float(W1.item()),
                    n_var,
                    n_cov,
                ],
                dtype=float,
            )

        def step(step_dt: float, is_nominal: bool) -> None:
            nonlocal x, K
            if is_nominal:
                dc, sc, dd, sd = nom_decay_c, nom_shift_c, nom_decay_d, nom_shift_d
                p_rec = nom_rec_prob
            else:
                dc, sc, dd, sd = _pair_update_constants(params, step_dt)
                p_rec = float(-np.expm1(-params.eta * params.gamma * step_dt))

            susceptible = 1.0 - x
            concordant = torch.outer(x, x) + torch.outer(susceptible, susceptible)
            decay_mat = concordant * (dc - dd) + dd
            K.mul_(decay_mat)
            K.add_(concordant, alpha=(sc - sd))
            K.add_(sd)
            K.fill_diagonal_(0.0)

            mu1 = (K @ x) / M
            p_inf = -torch.expm1(-params.eta * params.beta * mu1 * step_dt)
            u = torch.rand(M, device=target, dtype=dtype_t, generator=generator)
            newly_inf = (x == 0) & (u < p_inf)
            newly_rec = (x == 1) & (u < p_rec)
            x = torch.where(newly_inf, 1.0, torch.where(newly_rec, 0.0, x))
    else:
        rng = np.random.default_rng(seed)
        x = (rng.random(M) < params.p1).astype(precision)
        s = 1.0 - x
        K = (
            params.p00 * np.outer(s, s)
            + params.p01 * (np.outer(s, x) + np.outer(x, s))
            + params.p11 * np.outer(x, x)
        ).astype(precision)
        np.fill_diagonal(K, 0.0)
        divisor = float(M * (M - 1))

        def diagnostics() -> np.ndarray:
            susceptible = 1.0 - x
            Kx = K @ x
            Ks = K @ susceptible
            pd = (2.0 * np.dot(susceptible, Kx)) / divisor
            pc0 = np.dot(susceptible, Ks) / divisor
            pc1 = np.dot(x, Kx) / divisor
            mu1, mu0 = Kx / M, Ks / M
            W0 = (susceptible * mu1 * mu0).mean()
            W1 = (susceptible * mu1**2).mean()
            mu1_a = (K[:, half_a] @ x[half_a]) * (2.0 / M)
            mu1_b = (K[:, half_b] @ x[half_b]) * (2.0 / M)
            mu0_b = (K[:, half_b] @ susceptible[half_b]) * (2.0 / M)
            mask = x == 0
            if mask.sum() < 2:
                n_var = n_cov = np.nan
            else:
                n_var = np.cov(mu1_a[mask], mu1_b[mask], ddof=1)[0, 1]
                n_cov = np.cov(mu1_a[mask], mu0_b[mask], ddof=1)[0, 1]
            return np.array([x.mean(), pd, pc0, pc1, W0, W1, n_var, n_cov], dtype=float)

        def step(step_dt: float, is_nominal: bool) -> None:
            nonlocal x, K
            if is_nominal:
                dc, sc, dd, sd = nom_decay_c, nom_shift_c, nom_decay_d, nom_shift_d
                p_rec = nom_rec_prob
            else:
                dc, sc, dd, sd = _pair_update_constants(params, step_dt)
                p_rec = float(-np.expm1(-params.eta * params.gamma * step_dt))

            susceptible = 1.0 - x
            concordant = np.outer(x, x) + np.outer(susceptible, susceptible)
            K *= dd + (dc - dd) * concordant
            K += sd + (sc - sd) * concordant
            np.fill_diagonal(K, 0.0)

            mu1 = (K @ x) / M
            p_inf = -np.expm1(-params.eta * params.beta * mu1 * step_dt)
            u = rng.random(M)
            newly_inf = (x == 0) & (u < p_inf)
            newly_rec = (x == 1) & (u < p_rec)
            x = np.where(newly_inf, 1.0, np.where(newly_rec, 0.0, x))

    times = [0.0]
    samples = [diagnostics()]
    current_time = 0.0
    for step_index in range(1, n_steps + 1):
        rem = t_final - current_time
        if rem <= 0.0:
            break
        if rem >= dt - 1e-15:
            step(dt, True)
            current_time += dt
        else:
            step(rem, False)
            current_time = t_final
        if step_index % sample_every == 0 or step_index == n_steps:
            times.append(current_time)
            samples.append(diagnostics())
    values = np.asarray(samples, dtype=float)
    result = {"time": np.asarray(times, dtype=float)}
    result.update({name: values[:, index] for index, name in enumerate(OBSERVABLES)})
    return result