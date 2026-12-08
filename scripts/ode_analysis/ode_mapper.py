"""Closed mean-field ODE for the coevolving SIS model: rhs, Jacobian, DFE module, checks.

State x = (q, p_d, p_c0, p_c1); rates th = (s_c0, s_c1, s_d0, s_d1).
Defaults eta = gamma = rho = 1 (WLOG, see recap).
"""
import numpy as np


# ----------------------------------------------------------------------------
# Step 1: ODE and Jacobian
# ----------------------------------------------------------------------------
def rhs(x, beta, th, rho=1.0, eta=1.0, gamma=1.0):
    q, pd, pc0, pc1 = x
    sc0, sc1, sd0, sd1 = th
    Sc, Sd = sc0 + sc1, sd0 + sd1
    r = 1.0 - q
    dq = eta * (0.5 * beta * pd - gamma * q)
    dpd = (eta * (beta * (pd * pc0 / r - pd**2 / (2 * r)) + gamma * (2 * pc1 - pd))
           + rho * (2 * q * r * sd0 - Sd * pd))
    dpc0 = (eta * (gamma * pd - beta * pd * pc0 / r)
            + rho * (sc0 * r**2 - Sc * pc0))
    dpc1 = (eta * (beta * pd**2 / (2 * r) - 2 * gamma * pc1)
            + rho * (sc0 * q**2 - Sc * pc1))
    return np.array([dq, dpd, dpc0, dpc1])


def jac(x, beta, th, rho=1.0, eta=1.0, gamma=1.0):
    q, pd, pc0, pc1 = x
    sc0, sc1, sd0, sd1 = th
    Sc, Sd = sc0 + sc1, sd0 + sd1
    r = 1.0 - q
    J = np.zeros((4, 4))
    # row q
    J[0] = [-eta * gamma, 0.5 * eta * beta, 0.0, 0.0]
    # row p_d
    J[1, 0] = eta * beta * (pd * pc0 - 0.5 * pd**2) / r**2 + 2 * rho * sd0 * (1 - 2 * q)
    J[1, 1] = eta * (beta * (pc0 - pd) / r - gamma) - rho * Sd
    J[1, 2] = eta * beta * pd / r
    J[1, 3] = 2 * eta * gamma
    # row p_c0
    J[2, 0] = -eta * beta * pd * pc0 / r**2 - 2 * rho * sc0 * r
    J[2, 1] = eta * gamma - eta * beta * pc0 / r
    J[2, 2] = -eta * beta * pd / r - rho * Sc
    J[2, 3] = 0.0
    # row p_c1
    J[3, 0] = eta * beta * pd**2 / (2 * r**2) + 2 * rho * sc0 * q
    J[3, 1] = eta * beta * pd / r
    J[3, 2] = 0.0
    J[3, 3] = -2 * eta * gamma - rho * Sc
    return J


def jac_fd(x, beta, th, h=1e-6, **kw):
    """Central finite-difference Jacobian, for testing jac()."""
    x = np.asarray(x, float)
    J = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        J[:, j] = (rhs(x + e, beta, th, **kw) - rhs(x - e, beta, th, **kw)) / (2 * h)
    return J


def check_jacobian(n=20, seed=0):
    """Compare analytic and FD Jacobians at random interior points."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        q = rng.uniform(0.05, 0.9)
        pd = rng.uniform(0.05, 0.95) * 2 * q * (1 - q)
        pc0 = rng.uniform(0.05, 0.95) * (1 - q) ** 2
        pc1 = rng.uniform(0.05, 0.95) * q**2
        x = (q, pd, pc0, pc1)
        beta = rng.uniform(1, 20)
        th = 10 ** rng.uniform(-2, 1, 4)
        Ja, Jn = jac(x, beta, th), jac_fd(x, beta, th)
        worst = max(worst, np.max(np.abs(Ja - Jn)) / max(1.0, np.max(np.abs(Ja))))
    print(f"max relative Jacobian error over {n} points: {worst:.2e}")
    return worst


# ----------------------------------------------------------------------------
# Step 2: disease-free equilibrium
# ----------------------------------------------------------------------------
def p_c_star(th):
    """DFE density of SS edges (rho > 0)."""
    sc0, sc1, _, _ = th
    return sc0 / (sc0 + sc1)


def dfe_state(th):
    """DFE as a state vector (q, p_d, p_c0, p_c1)."""
    return np.array([0.0, 0.0, p_c_star(th), 0.0])


def beta_c(th, rho=1.0, eta=1.0, gamma=1.0):
    """Transcritical threshold: beta_c/gamma = (1 + k Sd) / (p_c* + k s_d0), k = rho/(eta gamma)."""
    _, _, sd0, sd1 = th
    k = rho / (eta * gamma)
    return gamma * (1 + k * (sd0 + sd1)) / (p_c_star(th) + k * sd0)


def dfe_eigs(beta, th, **kw):
    """Eigenvalues of the 4x4 Jacobian at the DFE, sorted by decreasing real part."""
    lam = np.linalg.eigvals(jac(dfe_state(th), beta, th, **kw))
    return lam[np.argsort(-lam.real)]


def dfe_decay_rate(beta, th, **kw):
    """-max Re(lambda) at the DFE. Positive = stable, negative = unstable."""
    return -dfe_eigs(beta, th, **kw)[0].real


def dfe_stable(beta, th, **kw):
    return dfe_decay_rate(beta, th, **kw) > 0


def check_dfe():
    S1 = (0.95, 0.05, 0.05, 0.95)
    print("max |rhs| at DFE:", np.max(np.abs(rhs(dfe_state(S1), 1.0, S1))))
    print("S1 beta_c:", beta_c(S1), "(expected 2)")
    for b, ref in [(1.0, 0.80), (1.5, 0.44)]:
        print(f"S1 decay rate @ beta={b}: {dfe_decay_rate(b, S1):.3f} (expected {ref})")
    bc = beta_c(S1)
    print("stable just below / above beta_c:",
          dfe_stable(bc * 0.999, S1), dfe_stable(bc * 1.001, S1), "(expected True, False)")
    for rho, ref in [(0.1, 1.15), (0.25, 1.30), (1, 2), (4, 4.35), (10, 7.6)]:
        print(f"S1 beta_c(rho={rho}): {beta_c(S1, rho=rho):.2f} (expected {ref})")




# ----------------------------------------------------------------------------
# Step 3: Endemic equilibrium
# ----------------------------------------------------------------------------


def fixed_point_from_q(q, beta, th, rho, eta, gamma):
    sc0, sc1, sd0, sd1 = th
    Sc, Sd = sc0 + sc1, sd0 + sd1
    pd  = 2*gamma*q/beta
    pc0 = (2*eta*gamma**2*q*(1-q)/beta + rho*sc0*(1-q)**3) / (2*eta*gamma*q + rho*Sc*(1-q))
    pc1 = (2*eta*gamma**2*q**2/(beta*(1-q)) + rho*sc0*q**2) / (2*eta*gamma + rho*Sc)
    return np.array([q, pd, pc0, pc1])


from scipy.optimize import brentq

def _g_over_q(q, beta, th, rho, eta, gamma):
    """p_d-equation residual along the fixed-point curve, divided by q (removes the trivial q=0 root)."""
    x = fixed_point_from_q(q, beta, th, rho, eta, gamma)
    return rhs(x, beta, th, rho, eta, gamma)[1] / q


def _physical(q, beta, th, rho, eta, gamma, tol=1e-9, res_tol=1e-8):
    """Return the full fixed point if q is physical and truly a zero of rhs, else None."""
    if not (tol < q <= 1 - gamma/beta + tol):
        return None
    x = fixed_point_from_q(q, beta, th, rho, eta, gamma)
    _, pd, pc0, pc1 = x
    if pd > 2*q*(1-q) + tol or pc0 > (1-q)**2 + tol or pc1 > q**2 + tol:
        return None
    if np.max(np.abs(rhs(x, beta, th, rho, eta, gamma))) > res_tol:
        return None   # also kills spurious roots introduced by multiplying through denominators
    return x


def poly_coeffs(beta, th, rho=1, eta=1, gamma=1):
    """Cubic coefficients [A, B, C, D] of A q^3 + B q^2 + C q + D, i.e. the p_d-residual along the
    fixed-point curve, times (1-q) * (2*eta*gamma*q + rho*Sc*(1-q)), divided by q.
    Recovered by interpolation (the product is exactly a degree-4 polynomial with zero constant term)."""
    Sc = th[0] + th[1]
    qs = np.linspace(0.05, 0.95, 9)
    P = [rhs(fixed_point_from_q(q, beta, th, rho, eta, gamma), beta, th, rho, eta, gamma)[1]
         * (1 - q) * (2*eta*gamma*q + rho*Sc*(1 - q)) for q in qs]
    c = np.polyfit(qs, P, 4)                 # [A, B, C, D, E], highest power first
    assert abs(c[-1]) < 1e-8 * max(1.0, np.max(np.abs(c))), f"constant term not ~0: {c}"
    return c[:-1]


def _candidates_poly(beta, th, rho, eta, gamma, imag_tol=1e-7):
    r = np.roots(poly_coeffs(beta, th, rho, eta, gamma))
    return [z.real for z in r if abs(z.imag) < imag_tol]


def _candidates_scan(beta, th, rho, eta, gamma, n=4000):
    """Method 2: sign changes of g(q)/q on (0, 1-gamma/beta], refined with brentq."""
    qmax = 1 - gamma/beta
    qs = np.linspace(1e-4*qmax, qmax, n)
    f = np.array([_g_over_q(q, beta, th, rho, eta, gamma) for q in qs])
    out = []
    for i in range(n - 1):
        if f[i] == 0:
            out.append(qs[i])
        elif f[i]*f[i+1] < 0:
            out.append(brentq(_g_over_q, qs[i], qs[i+1], args=(beta, th, rho, eta, gamma), xtol=1e-14))
    if f[-1] == 0:
        out.append(qs[-1])
    return out


def endemic_roots(beta, th, rho=1, eta=1, gamma=1, method="poly"):
    """Physical endemic fixed points at this beta, shape (k, 4), sorted by q. Empty if beta <= gamma."""
    if beta <= gamma:
        return np.empty((0, 4))
    cand = (_candidates_poly if method == "poly" else _candidates_scan)(beta, th, rho, eta, gamma)
    xs = [x for q in cand if (x := _physical(q, beta, th, rho, eta, gamma)) is not None]
    xs.sort(key=lambda x: x[0])
    # drop duplicates (e.g. a double root found twice)
    uniq = []
    for x in xs:
        if not uniq or abs(x[0] - uniq[-1][0]) > 1e-7:
            uniq.append(x)
    return np.array(uniq).reshape(-1, 4)


def check_roots():
    S1 = (0.95, 0.05, 0.05, 0.95)
    S2 = (0.056, 0.412, 1.424, 0.291)
    for name, th, rho, betas in [("S1", S1, 1.0, [2.5, 3.5, 5.0]),
                                 ("S2", S2, 0.1, [2.0, 3.3, 5.0])]:
        for b in betas:
            for m in ["poly", "scan"]:
                r = endemic_roots(b, th, rho=rho, method=m)
                print(f"{name} beta={b} {m:4s}: q = {np.round(r[:, 0], 4)}")
    # cross-check the two methods on random draws
    rng = np.random.default_rng(1)
    bad = 0
    for _ in range(200):
        th = 10 ** rng.uniform(-2, 1, 4)
        b = 10 ** rng.uniform(0.05, 1.5)
        a, s = endemic_roots(b, th, method="poly"), endemic_roots(b, th, method="scan")
        if a.shape != s.shape or (a.size and np.max(np.abs(a - s)) > 1e-6):
            bad += 1
            print("MISMATCH", th, b, a[:, 0], s[:, 0])
    print("mismatches:", bad, "/ 200")


# ----------------------------------------------------------------------------
# Step 4: Stability
# ----------------------------------------------------------------------------

def classify_roots(beta, th, rho=1, eta=1, gamma=1, imag_tol=1e-9):
    out = []
    for x in endemic_roots(beta, th, rho=rho, eta=eta, gamma=gamma):
        ev = np.linalg.eigvals(jac(x, beta, th, rho=rho, eta=eta, gamma=gamma))
        max_re = ev.real.max()
        out.append({
            "q": x[0],
            "max_re": max_re,
            "stable": max_re < 0,
            "focus": bool(np.any(np.abs(ev.imag) > imag_tol)),
        })
    return out


def check_classify():
    S1 = (0.95, 0.05, 0.05, 0.95)
    S2 = (0.056, 0.412, 1.424, 0.291)
    S4 = (0.056, 0.013, 0.003, 4.176)
    for name, th, rho, betas in [("S1", S1, 1.0, [3.5]),
                                 ("S2", S2, 0.1, [3.3]),
                                 ("S4", S4, 0.63, [10, 16.8, 25])]:
        for b in betas:
            for r in classify_roots(b, th, rho=rho):
                print(f"{name} beta={b}: q={r['q']:.4f} max_re={r['max_re']:+.4f} "
                      f"stable={r['stable']} focus={r['focus']}")




# ----------------------------------------------------------------------------
# Step 5: Beta sweep
# ----------------------------------------------------------------------------

def beta_grid(th, rho=1, eta=1, gamma=1, n=300, factor=20):
    bc = beta_c(th, rho, eta, gamma)
    #main = np.geomspace(gamma * 1.001, factor * bc, n)
    main = np.geomspace(gamma * 1.001, min(factor * bc, 1e4), n)
    extra = np.linspace(max(0.5 * bc, gamma * 1.001), bc, 60)   # denser just below beta_c
    return np.unique(np.concatenate([main, extra]))


def has_endemic(beta, th, rho=1, eta=1, gamma=1):
    return endemic_roots(beta, th, rho=rho, eta=eta, gamma=gamma).shape[0] > 0


def is_backward(th, rho=1, eta=1, gamma=1):
    """(endemic root exists just below beta_c, C(beta_c) > 0). Should agree on every draw."""
    bc = beta_c(th, rho, eta, gamma)
    exists = has_endemic(bc * (1 - 1e-3), th, rho, eta, gamma)
    C = poly_coeffs(bc, th, rho, eta, gamma)[2]
    return exists, bool(C > 0)


def _bisect(pred, lo, hi, rtol=1e-9, maxit=200):
    """pred(lo) != pred(hi). Returns the switching point."""
    plo = pred(lo)
    for _ in range(maxit):
        if hi - lo < rtol * hi:
            break
        mid = 0.5 * (lo + hi)
        if pred(mid) == plo:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def find_beta_sn(th, rho=1, eta=1, gamma=1):
    """Smallest beta with an endemic root, below beta_c. NaN if none (forward draw)."""
    bc = beta_c(th, rho, eta, gamma)
    g = beta_grid(th, rho, eta, gamma)
    g = g[g <= bc]
    pred = lambda b: has_endemic(b, th, rho, eta, gamma)
    for i, b in enumerate(g):
        if pred(b):
            return b if i == 0 else _bisect(pred, g[i - 1], b)
    return np.nan


def hopf_indicator(beta, th, rho=1, eta=1, gamma=1, imag_tol=1e-9):
    """True if some endemic root is unstable with a complex leading pair (unstable focus)."""
    for x in endemic_roots(beta, th, rho=rho, eta=eta, gamma=gamma):
        ev = np.linalg.eigvals(jac(x, beta, th, rho=rho, eta=eta, gamma=gamma))
        lead = ev[np.argmax(ev.real)]
        if lead.real > 0 and abs(lead.imag) > imag_tol:
            return True
    return False


def _min_abs_lead_re(beta, th, rho, eta, gamma):
    """Smallest |max Re lambda| over endemic roots at beta (small => genuine Hopf crossing)."""
    vals = []
    for x in endemic_roots(beta, th, rho=rho, eta=eta, gamma=gamma):
        ev = np.linalg.eigvals(jac(x, beta, th, rho=rho, eta=eta, gamma=gamma))
        vals.append(abs(ev.real.max()))
    return min(vals) if vals else np.inf


def hopf_intervals(th, rho=1, eta=1, gamma=1, cross_tol=1e-6):
    """List of (lo, hi, lo_ok, hi_ok). *_ok: True = verified Hopf crossing,
    False = indicator flipped for another reason (e.g. focus<->node), None = grid boundary."""
    g = beta_grid(th, rho, eta, gamma, n=400, factor=30)
    pred = lambda b: hopf_indicator(b, th, rho, eta, gamma)
    ind = np.array([pred(b) for b in g])
    out, i, N = [], 0, len(g)
    while i < N:
        if not ind[i]:
            i += 1
            continue
        j = i
        while j + 1 < N and ind[j + 1]:
            j += 1
        if i == 0:
            lo, lo_ok = g[0], None
        else:
            lo = _bisect(pred, g[i - 1], g[i])
            lo_ok = _min_abs_lead_re(lo, th, rho, eta, gamma) < cross_tol
        if j == N - 1:
            hi, hi_ok = g[-1], None
        else:
            hi = _bisect(pred, g[j], g[j + 1])
            hi_ok = _min_abs_lead_re(hi, th, rho, eta, gamma) < cross_tol
        out.append((lo, hi, lo_ok, hi_ok))
        i = j + 1
    return out


def analyze_draw(th, rho=1, eta=1, gamma=1):
    bc = beta_c(th, rho, eta, gamma)
    probe, c_test = is_backward(th, rho, eta, gamma)
    bsn = find_beta_sn(th, rho, eta, gamma) if c_test else np.nan
    width = bc - bsn if (c_test and not np.isnan(bsn)) else 0.0
    hi = hopf_intervals(th, rho, eta, gamma)
    return {
        "beta_c": bc,
        "p_c_star": p_c_star(th),
        "backward": c_test,
        "backward_probe": probe,
        "beta_sn": bsn,
        "window_width": width,
        "rel_width": width / bc,
        "hopf": len(hi) > 0,
        "hopf_intervals": hi,
    }


def check_analyze():
    cases = [("S1", (0.95, 0.05, 0.05, 0.95), 1.0),
             ("S2", (0.056, 0.412, 1.424, 0.291), 0.1),
             ("S3", (0.032, 0.032, 1.455, 0.022), 0.1),
             ("S4", (0.056, 0.013, 0.003, 4.176), 0.63),
             ("ext", (0.02, 0.0, 0.0, 1.0), 5.0)]
    for name, th, rho in cases:
        r = analyze_draw(th, rho=rho)
        print(name, {k: (np.round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

# ----------------------------------------------------------------------------
# Step 6: Validation checks
# ----------------------------------------------------------------------------

from scipy.integrate import solve_ivp
from scipy.signal import find_peaks


# ---------- helpers ----------
def x_from_edge_probs(q, a00, a01, a11):
    """Consistent state from colour fraction and per-pair-type edge probabilities."""
    return np.array([q, 2*q*(1-q)*a01, (1-q)**2*a00, q**2*a11])


def edge_probs(x):
    q, pd, pc0, pc1 = x
    return pc0/(1-q)**2, pd/(2*q*(1-q)), pc1/q**2


def integrate(x0, beta, th, rho=1, eta=1, gamma=1, t_max=500, q_floor=1e-10, dt=0.05):
    """Returns (t, X) with X of shape (len(t), 4). Stops early if q < q_floor."""
    def extinct(t, x, *a):
        return x[0] - q_floor
    extinct.terminal, extinct.direction = True, -1
    sol = solve_ivp(lambda t, x: rhs(x, beta, th, rho, eta, gamma), (0, t_max), x0,
                    method="LSODA", rtol=1e-9, atol=1e-12,
                    t_eval=np.arange(0, t_max, dt), events=extinct)
    return sol.t, sol.y.T


def check_trajectory_bounds(X, tol=1e-8):
    q, pd, pc0, pc1 = X.T
    return bool(np.all((q >= -tol) & (q <= 1 + tol) & (pd <= 2*q*(1-q) + tol)
                       & (pc0 <= (1-q)**2 + tol) & (pc1 <= q**2 + tol))), 


# ---------- static checks ----------
def check_rho0():
    th = (0.3, 0.3, 0.3, 0.3)          # irrelevant at rho = 0
    for p_total in [0.3, 0.6, 1.0]:
        for beta in [2, 5, 10]:
            if beta*p_total <= 1:
                continue
            q = 1 - 1/(beta*p_total)
            x = fixed_point_from_q(q, beta, th, rho=0, eta=1, gamma=1)
            res = np.max(np.abs(rhs(x, beta, th, rho=0)))
            print(f"rho=0 p={p_total} beta={beta}: |rhs|={res:.1e}, "
                  f"edge sum={x[1]+x[2]+x[3]:.6f} (expected {p_total})")


def check_beta_c_limits():
    for th in [(0.95, 0.05, 0.05, 0.95), (0.3, 1.2, 0.7, 0.1)]:
        p = p_c_star(th)
        print(th, "rho->0+:", beta_c(th, rho=1e-9), "vs", 1/p,
              "| rho->inf:", beta_c(th, rho=1e9), "vs", (th[2]+th[3])/th[2])


def check_below_gamma():
    S2 = (0.056, 0.412, 1.424, 0.291); S4 = (0.056, 0.013, 0.003, 4.176)
    rng = np.random.default_rng(2)
    cases = [(S2, 0.1), (S4, 0.63)] + [(10**rng.uniform(-2, 1, 4), 1.0) for _ in range(20)]
    ok = all(endemic_roots(b, th, rho=rho).shape[0] == 0
             for th, rho in cases for b in (0.5, 0.9, 1.0))
    print("no endemic roots for beta <= gamma:", ok)


# ---------- dynamics checks ----------
def check_S1():
    S1 = (0.95, 0.05, 0.05, 0.95)
    x0 = x_from_edge_probs(0.1, 0.5, 0.5, 0.5)
    t, X = integrate(x0, 3.5, S1, rho=1, t_max=300)
    print("S1 beta=3.5: q(end) =", X[-1, 0].round(4), "(expected 0.3088),",
          "|rhs| =", np.max(np.abs(rhs(X[-1], 3.5, S1, 1))).round(12),
          "bounds ok:", check_trajectory_bounds(X)[0])


def check_S2():
    S2, rho, beta = (0.056, 0.412, 1.424, 0.291), 0.1, 3.3
    q0 = 0.02
    # (i) sparse uniform edges -> expect extinction;  (ii) dense uniform edges -> endemic
    for a in (0.12, 0.5):
        t, X = integrate(x_from_edge_probs(q0, a, a, a), beta, S2, rho=rho, t_max=3000)
        print(f"S2 q0={q0}, uniform edge prob {a}: q(end) = {X[-1,0]:.4g}, t_end = {t[-1]:.0f}")
    # (iii) endemic edge probabilities at q0
    xe = endemic_roots(beta, S2, rho=rho)[-1]
    a00, a01, a11 = edge_probs(xe)
    t, X = integrate(x_from_edge_probs(q0, a00, a01, a11), beta, S2, rho=rho, t_max=3000)
    print(f"S2 q0={q0}, endemic edge probs: q(end) = {X[-1,0]:.4g} (expected 0.5529)")


def check_S4():
    S4, rho = (0.056, 0.013, 0.003, 4.176), 0.63
    # limit cycle at beta = 20: start at the unstable focus, perturb q
    beta = 20.0
    xe = endemic_roots(beta, S4, rho=rho)[0]
    x0 = xe + np.array([1e-3, 0, 0, 0])
    t, X = integrate(x0, beta, S4, rho=rho, t_max=2000)
    q = X[:, 0]
    keep = t > t[-1]/2                              # discard transient
    pk, _ = find_peaks(q[keep]); tp = t[keep][pk]
    print(f"S4 beta={beta}: q in [{q[keep].min():.3f}, {q[keep].max():.3f}] (expected ~[0.039, 0.156]), "
          f"period = {np.mean(np.diff(tp)):.2f} (expected ~10.1), peaks = {len(pk)}, "
          f"bounds ok: {check_trajectory_bounds(X)[0]}")
    # stable foci at beta = 10 and 25: very slow relaxation (max Re ~ -2e-4), so long runs
    for beta, qref in [(10.0, 0.034), (25.0, 0.110)]:
        xe = endemic_roots(beta, S4, rho=rho)[0]
        t, X = integrate(xe*np.array([1.05, 1, 1, 1]), beta, S4, rho=rho, t_max=40000, dt=1.0)
        print(f"S4 beta={beta}: q(end) = {X[-1,0]:.4f} (expected {qref}), "
              f"|rhs| = {np.max(np.abs(rhs(X[-1], beta, S4, rho))):.1e}")

# ----------------------------------------------------------------------------
# Step 7: Sampling loop
# ----------------------------------------------------------------------------



if __name__ == "__main__":
    # check_jacobian()
    # check_dfe()
    # check_roots()
    # check_classify()
    # check_analyze()
    import sys
    which = sys.argv[1:] or ["fast", "dyn", "s4"]

    if "fast" in which:
        print("\n--- step 1: Jacobian ---");   check_jacobian()
        print("\n--- step 2: DFE ---");        check_dfe()
        print("\n--- step 3: roots ---");      check_roots()
        print("\n--- step 4: classify ---");   check_classify()
        print("\n--- step 5: analyze ---");    check_analyze()
        print("\n--- step 6a: static ---")
        check_rho0()
        check_beta_c_limits()
        check_below_gamma()

    if "dyn" in which:
        print("\n--- step 6b: S1, S2 dynamics ---")
        check_S1()
        check_S2()

    if "s4" in which:
        print("\n--- step 6c: S4 limit cycle and slow foci ---")
        check_S4()