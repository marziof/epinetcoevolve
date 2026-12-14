"""
Numerical validation of the path-space McKean--Vlasov limit for coevolving SIS.

Three objects are simulated on the SAME time grid (step dt), so that the n -> infinity
comparison is free of discretisation mismatch:

  finite(n)  : the microscopic network (vertices X_i, edges A_ij), edge flips sampled
               exactly given the frozen vertex states over a step.
  mv(N)      : "kernel particles": vertices are random, edges are replaced by their
               conditional probabilities W_ij(t) = K_t(X_i, X_j), updated by the exact
               integrating-factor step.  Its hazard is Lambda_i = beta/N sum_j W_ij X_j,
               i.e. the empirical-measure version of the MV hazard in eq. (hazard).
               As N -> infinity it converges to P^* (same proof as Thm "rate", no edge noise).
  closure    : the 4D pair-closure ODE (continuous time).

Per-step update (all quantities use the state at the START of the step):
  s_k = kappa+_k + kappa-_k, a_k = kappa+_k / s_k, e_k = exp(-s_k dt), k = X_i + X_j
  edge:   P(A_new = 1 | A) = a_k + (A - a_k) e_k      (exact for frozen states)
  kernel: W_new            = a_k + (W - a_k) e_k      (= E[A_new | ...], Lemma "kernel")
  vertex: recover w.p. 1 - exp(-dt);  infect w.p. 1 - exp(-Lambda_i dt)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, time, argparse
from dataclasses import dataclass, asdict
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Par:
    beta: float = 4.0
    rho: float = 1.0
    sc: tuple = (0.5, 0.2, 0.0)      # s_{c,0}, s_{c,1}, s_{c,2}
    sd: tuple = (0.5, 2.0, 0.5)      # s_{d,0}, s_{d,1}, s_{d,2}
    q0: float = 0.2
    p0: tuple = (0.5, 0.5, 0.5)      # p_00(0), p_01(0), p_11(0)
    T: float = 10.0
    dt: float = 0.01


def tables(par):
    kp = np.array(par.sc) * par.rho
    km = np.array(par.sd) * par.rho
    s = kp + km
    a = np.where(s > 0, kp / np.where(s > 0, s, 1.0), 0.0)
    e = np.exp(-s * par.dt)
    return a.astype(np.float32), e.astype(np.float32)


def _init(n, par, rng):
    X = (rng.random(n) < par.q0).astype(np.int8)
    P0 = np.array([[par.p0[0], par.p0[1]], [par.p0[1], par.p0[2]]], dtype=np.float32)
    Pm = P0[X[:, None], X[None, :]]
    return X, Pm


def _densities(M, X, Mx):
    """Ordered-pair densities (1/n^2) sum_{ij} M_ij 1{types}; Mx = M @ X (float)."""
    n = len(X)
    Xf = X.astype(np.float32)
    Xc = 1.0 - Xf
    deg = M.sum(axis=1)
    pc1 = float(Xf @ Mx) / n**2
    pd = 2.0 * float(Xc @ Mx) / n**2
    pc0 = float(Xc @ (deg - Mx)) / n**2
    return pc0, pd, pc1


def run(n, par, seed, mode, rec_every=10, shadow=False):
    """mode = 'finite' (stochastic edges A) or 'mv' (kernel W).  Returns dict of arrays."""
    rng = np.random.default_rng(seed)
    a_arr, e_arr = tables(par)
    X, Pm = _init(n, par, rng)
    if mode == "finite":
        U = rng.random((n, n), dtype=np.float32)
        A = np.triu(U < Pm, 1)
        M = (A | A.T).astype(np.float32)
    else:
        M = Pm.copy()
        np.fill_diagonal(M, 0.0)
    W = None
    if shadow and mode == "finite":
        W = Pm.copy()
        np.fill_diagonal(W, 0.0)
    steps = int(round(par.T / par.dt))
    rec = {k: [] for k in ["t", "q", "pc0", "pd", "pc1", "cov0", "cov1", "ell",
                           "Qshadow", "haz_q"]}
    pinf_const = 1.0 - np.exp(-par.dt)
    for k in range(steps + 1):
        Xf = X.astype(np.float32)
        if mode == "memless":
            # negative control: kernel depends on CURRENT states only (a_{x+y}), no memory
            M = a_arr[X[:, None] + X[None, :]]
            np.fill_diagonal(M, 0.0)
        Mx = M @ Xf
        Lam = par.beta / n * Mx
        if k % rec_every == 0:
            pc0, pd, pc1 = _densities(M, X, Mx)
            rec["t"].append(k * par.dt)
            rec["q"].append(float(Xf.mean()))
            rec["pc0"].append(pc0); rec["pd"].append(pd); rec["pc1"].append(pc1)
            sus = X == 0
            ell = float(Lam[sus].mean()) if sus.any() else 0.0
            rec["ell"].append(ell)
            if mode in ("mv", "memless"):
                # h_y = (1/N^2) sum_ij W_ij lam_i 1{X_i=0, X_j=y};  cov_y = h_y - ell*m_{0y}
                Xc = 1.0 - Xf
                h0 = float((Xc * Lam) @ (M @ Xc)) / n**2
                h1 = float((Xc * Lam) @ Mx) / n**2
                rec["cov0"].append(h0 - ell * pc0)
                rec["cov1"].append(h1 - ell * pd / 2.0)
            else:
                rec["cov0"].append(np.nan); rec["cov1"].append(np.nan)
            if W is not None:
                Lh = par.beta / n * (W @ Xf)
                rec["Qshadow"].append(float(np.mean((Lam - Lh) ** 2)))
            else:
                rec["Qshadow"].append(np.nan)
            rec["haz_q"].append(np.quantile(Lam[sus], [0.1, 0.5, 0.9]).tolist()
                                if sus.sum() > 10 else [np.nan] * 3)
        if k == steps:
            break
        Kk = X[:, None] + X[None, :]
        a = a_arr[Kk]
        e = e_arr[Kk]
        if mode == "finite":
            Pn = a + (M - a) * e
            R = rng.random((n, n), dtype=np.float32)
            An = np.triu(R < Pn, 1)
            M = (An | An.T).astype(np.float32)
        elif mode == "mv":
            M = a + (M - a) * e
            np.fill_diagonal(M, 0.0)
        if W is not None:
            W = a + (W - a) * e
            np.fill_diagonal(W, 0.0)
        u = rng.random(n)
        pinf = 1.0 - np.exp(-Lam * par.dt)
        X = np.where(X == 0, u < pinf, u >= pinf_const).astype(np.int8)
    return {k: np.array(v) for k, v in rec.items()}


def closure(par, t_eval):
    """4D pair closure (continuous time).  y = (q, pc0, pd, pc1)."""
    b = par.beta
    kp = np.array(par.sc) * par.rho
    km = np.array(par.sd) * par.rho

    def f(t, y):
        q, pc0, pd, pc1 = y
        om = 1.0 - q
        return [
            0.5 * b * pd - q,
            kp[0] * om**2 - (kp[0] + km[0]) * pc0 + pd - b * pd * pc0 / om,
            2 * kp[1] * q * om - (kp[1] + km[1]) * pd + 2 * pc1 - pd
            + b * pd * pc0 / om - b * pd**2 / (2 * om),
            kp[2] * q**2 - (kp[2] + km[2]) * pc1 - 2 * pc1 + b * pd**2 / (2 * om),
        ]

    q0 = par.q0
    y0 = [q0, (1 - q0) ** 2 * par.p0[0], 2 * q0 * (1 - q0) * par.p0[1], q0**2 * par.p0[2]]
    sol = solve_ivp(f, [0, par.T], y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
    return sol.y  # shape (4, len(t_eval))


def stack(runs, key):
    return np.stack([r[key] for r in runs], axis=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mode", default="mv")
    ap.add_argument("--T", type=float, default=10.0)
    a = ap.parse_args()
    par = Par(T=a.T)
    t0 = time.time()
    r = run(a.n, par, 1, a.mode)
    print("time", time.time() - t0)
    print(r["q"][::10])
