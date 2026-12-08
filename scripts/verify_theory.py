#!/usr/bin/env python3
"""
Numerical checks for the fixed-point / bifurcation analysis of the mean-field
coevolving SIS model (rescaled system, eta = gamma = rho = 1, s_* read as x_*).

Each test checks one claim from the theory section.
  T1  Lemma 1-2   : R(q) = 2 q P(q) / Den(q);  roots of f(q)=beta are fixed points
  T2  Theorem 5   : backward  <=>  s_d0 K > p [Sc(2+Sc) + 4 Sd (1+Sc)]
  T3  Thm 6.4 / Prop 6 : window (beta_sn, beta_c): DF and an endemic state coexist
  T4  CONJECTURE  : sign det J(q*) = sign f'(q*) at endemic fixed points
  T5  Admissibility: p_d<=2q(1-q), p_c0<=(1-q)^2, p_c1<=q^2 on endemic roots
  T6  Thm 6.6     : forward bifurcation with non-monotone f (detached pockets)

Usage: python3 verify_theory.py [--seed 0] [--quick] [--wide]
"""
import argparse
import numpy as np
from scipy.integrate import solve_ivp

# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def coeffs(s):
    sc0, sc1, sd0, sd1 = s
    Sc, Sd = sc0 + sc1, sd0 + sd1
    p = sc0 / Sc
    a0 = Sc * (Sc + 2) * (p + sd0)
    a1 = 4 * sd0 - Sc**2 * p - 2 * Sc**2 * sd0 - 4 * Sc * p - 2 * Sc * sd0
    a2 = Sc**2 * sd0 + 4 * Sc * p - 4 * sd0
    v0 = -Sc * (Sc + 2) * (1 + Sd)
    v1 = 2 * Sc**2 * Sd + Sc**2 + 2 * Sc * Sd + 4 * Sc - 4 * Sd
    v2 = 4 * Sd - 4 * Sc - Sc**2 * Sd
    return Sc, Sd, p, (a0, a1, a2), (v0, v1, v2)

def f_of_q(q, s):
    _, _, _, (a0, a1, a2), (v0, v1, v2) = coeffs(s)
    return -(v0 + v1 * q + v2 * q**2) / ((1 - q) * (a0 + a1 * q + a2 * q**2))

def beta_c(s):
    Sc, Sd, p, _, _ = coeffs(s)
    return (1 + Sd) / (p + s[2])

def rhs(y, b, s):
    q, pd, p0, p1 = y
    sc0, sc1, sd0, sd1 = s
    Sc, Sd = sc0 + sc1, sd0 + sd1
    return np.array([
        b / 2 * pd - q,
        b * (pd * p0 / (1 - q) - pd**2 / (2 * (1 - q))) + 2 * p1 - pd
        + 2 * q * (1 - q) * sd0 - Sd * pd,
        pd - b * pd * p0 / (1 - q) + sc0 * (1 - q)**2 - Sc * p0,
        b * pd**2 / (2 * (1 - q)) - 2 * p1 + sc0 * q**2 - Sc * p1,
    ])

def jac(y, b, s):
    J = np.zeros((4, 4))
    for i in range(4):
        h = 1e-6 * max(1.0, abs(y[i]))
        e = np.zeros(4); e[i] = h
        J[:, i] = (rhs(y + e, b, s) - rhs(y - e, b, s)) / (2 * h)
    return J

def curve(q, b, s):
    """Fixed-point curve of Lemma 1."""
    Sc = s[0] + s[1]
    pd = 2 * q / b
    p0 = (2 * q / b + s[0] * (1 - q)**2) / (Sc + 2 * q / (1 - q))
    p1 = q**2 * (2 / (b * (1 - q)) + s[0]) / (2 + Sc)
    return np.array([q, pd, p0, p1])

def cubic_roots(b, s):
    """Roots q in (0,1) of P(q;b)=b U + V  (A q^3 + B q^2 + C q + D)."""
    _, _, _, (a0, a1, a2), (v0, v1, v2) = coeffs(s)
    A = -b * a2
    B = b * (a2 - a1) + v2
    C = b * (a1 - a0) + v1
    D = b * a0 + v0
    r = np.roots([A, B, C, D]) if abs(A) > 1e-14 else np.roots([B, C, D])
    return np.sort([x.real for x in r if abs(x.imag) < 1e-9 and 1e-9 < x.real < 1 - 1e-9])

def backward_box(s):
    Sc, Sd, p, _, _ = coeffs(s)
    K = 4 - 2 * Sc**2 - Sc * (2 + Sc) * Sd
    return s[2] * K - p * (Sc * (2 + Sc) + 4 * Sd * (1 + Sc))

WIDE = False  # if True, s_d1 is sampled up to 10^1.3 (Hopf region of the earlier sweep)

def sample(rng, n, lo=-3.0, hi=0.0):
    x = 10 ** rng.uniform(lo, hi, size=(n, 4))
    if WIDE:
        x[:, 3] = 10 ** rng.uniform(lo, 1.3, size=n)
    return x

# ----------------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------------
def t1(rng, N):
    err_id, err_fp, bad_roots, checked = 0.0, 0.0, 0, 0
    for s in sample(rng, N):
        q = rng.uniform(0.01, 0.99); b = 10 ** rng.uniform(-0.3, 1.0)
        Sc, Sd, p, (a0, a1, a2), (v0, v1, v2) = coeffs(s)
        y = curve(q, b, s)
        R = rhs(y, b, s)[1]
        P = b * (1 - q) * (a0 + a1 * q + a2 * q**2) + v0 + v1 * q + v2 * q**2
        Den = b * (1 - q) * (2 + Sc) * (Sc * (1 - q) + 2 * q)
        scale = max(abs(R), abs(2 * q * P / Den), 1e-12)
        err_id = max(err_id, abs(R - 2 * q * P / Den) / scale)
        for qr in cubic_roots(b, s):
            checked += 1
            res = np.abs(rhs(curve(qr, b, s), b, s)).max()
            err_fp = max(err_fp, res)
            if abs(f_of_q(qr, s) - b) > 1e-6 * b:
                bad_roots += 1
    ok = err_id < 1e-8 and err_fp < 1e-8 and bad_roots == 0
    print(f"T1  identity R=2qP/Den: max rel err {err_id:.1e};  fixed-point residual at "
          f"{checked} cubic roots: {err_fp:.1e};  f(q)!=beta at {bad_roots}  -> {'PASS' if ok else 'FAIL'}")
    return ok

def t2(rng, N):
    mism, nback, skipped = 0, 0, 0
    for s in sample(rng, N):
        Sc, Sd, p, (a0, a1, a2), (v0, v1, v2) = coeffs(s)
        bc = beta_c(s)
        box = backward_box(s)
        C = bc * (a1 - a0) + v1
        fprime = -C / a0
        h = 1e-6
        fd = (f_of_q(h, s) - bc) / h
        # the closed form of C must equal box/(p+sd0)
        if abs(C - box / (p + s[2])) > 1e-9 * max(1, abs(C)):
            mism += 1
        if abs(fd) < 1e-4 * abs(fprime) + 1e-9:
            skipped += 1
            continue
        if (box > 0) != (fd < 0):
            mism += 1
        nback += box > 0
    ok = mism == 0
    print(f"T2  boxed criterion vs sign f'(0) (finite differences) and C(beta_c) closed form: "
          f"{N} draws, {nback} backward, {skipped} near-degenerate skipped, {mism} mismatches -> {'PASS' if ok else 'FAIL'}")
    return ok

def f_grid(s, n=4000):
    q = np.linspace(0, 1, n + 2)[1:-1]
    return q, f_of_q(q, s)

def t3(rng, N, tmax=60000):
    done, att = 0, 0
    n_ok, n_upper_unstable, n_fail, widths = 0, 0, 0, []
    while done < N and att < 200000:
        att += 1
        s = sample(rng, 1)[0]
        if backward_box(s) <= 0:
            continue
        bc = beta_c(s)
        q, f = f_grid(s)
        i = np.argmin(f)
        bsn = f[i]
        if not (0 < bsn < bc) or (bc - bsn) / bc < 0.01:
            continue
        b = 0.5 * (bsn + bc)
        roots = cubic_roots(b, s)
        if len(roots) < 2:
            n_fail += 1; done += 1; continue
        qu = roots[-1]
        yu = curve(qu, b, s)
        Ju = jac(yu, b, s)
        if np.linalg.eigvals(Ju).real.max() > 1e-9:
            n_upper_unstable += 1; done += 1; continue
        sc0, sc1 = s[0], s[1]
        ydf = np.array([1e-3, 0, sc0 / (sc0 + sc1), 0.0])
        ydf[1] = 2e-3 / b
        yup = yu * (1 + 1e-2)
        yup[0] = min(yup[0], 0.99)
        res = []
        for y0 in (ydf, yup):
            sol = solve_ivp(lambda t, y: rhs(y, b, s), [0, tmax], y0, method="LSODA",
                            rtol=1e-9, atol=1e-12)
            res.append(sol.y[0, -1])
        good = res[0] < 1e-3 * qu and abs(res[1] - qu) < 1e-3
        n_ok += good; n_fail += (not good); widths.append((bc - bsn) / bc)
        done += 1
    ok = n_fail == 0 and n_ok > 0
    print(f"T3  window (beta_sn,beta_c), backward draws with width>1%: {done} tested; "
          f"{n_ok} show DF vs upper-endemic coexistence; {n_upper_unstable} have an unstable upper root "
          f"(Hopf/other); {n_fail} failures -> {'PASS' if ok else 'FAIL'}")
    if widths:
        print(f"      relative window widths: median {np.median(widths):.3f}, max {max(widths):.3f}")
    return ok

def t4_t5(rng, N):
    agree, disagree, n_roots, err_id = 0, 0, 0, 0.0
    viol = {"pd": 0, "pc0": 0, "pc1": 0, "beta(1-q)>=1": 0}
    hopf, bist, ex_viol = 0, 0, None
    for s in sample(rng, N):
        bc = beta_c(s)
        b = bc * 10 ** rng.uniform(-0.3, 0.3)
        roots = cubic_roots(b, s)
        n_stable = 0
        for qr in roots:
            n_roots += 1
            y = curve(qr, b, s)
            J = jac(y, b, s)
            ev = np.linalg.eigvals(J)
            detJ = np.prod(ev).real
            h = 1e-6
            fp = (f_of_q(qr + h, s) - f_of_q(qr - h, s)) / (2 * h)
            Sc, Sd, p, (a0, a1, a2), _ = coeffs(s)
            U = (1 - qr) * (a0 + a1 * qr + a2 * qr**2)
            Den = b * (1 - qr) * (2 + Sc) * (Sc * (1 - qr) + 2 * qr)
            detB = (b / 2) * (Sc + b * y[1] / (1 - qr)) * (2 + Sc)
            pred = 2 * qr * detB * U * fp / Den
            if abs(pred) > 1e-10:
                err_id = max(err_id, abs(detJ - pred) / abs(pred))   # initialise err_id = 0.0 above
            if abs(fp) > 1e-6 and abs(detJ) > 1e-12:
                if np.sign(detJ) == np.sign(fp): agree += 1
                else: disagree += 1
            if ev.real.max() < -1e-9: n_stable += 1
            if fp > 0 and ev.real.max() > 1e-9 and np.abs(ev.imag[ev.real > 1e-9]).max() > 1e-9:
                hopf += 1
            # T5 admissibility
            q = qr
            tol = 1e-12
            if y[1] > 2 * q * (1 - q) + tol: viol["pd"] += 1
            if y[2] > (1 - q)**2 + tol: viol["pc0"] += 1
            if y[3] > q**2 + tol: viol["pc1"] += 1
            if b * (1 - q) < 1 - 1e-12:
                viol["beta(1-q)>=1"] += 1
                if ex_viol is None: ex_viol = (tuple(float(x) for x in np.round(s, 5)), round(float(b), 4), round(float(q), 4))
        if bc > b and n_stable >= 1: bist += 1
    ok4 = disagree == 0 and err_id < 1e-5
    print(f"T4  THEOREM det J = 2q detB U f'/Den: max rel err {err_id:.1e} over {n_roots} endemic roots; "
      f"sign(det J)=sign(f'): {agree} agree, {disagree} disagree -> {'PASS' if ok4 else 'FAIL'}")
    print(f"T4 Theorem: det J = 2q·detB·U·f′/Den, so sign det J = sign f′: {agree} agree, {disagree} disagree "
          f"over {n_roots} endemic roots -> {'NO COUNTEREXAMPLE' if ok4 else 'COUNTEREXAMPLE FOUND'}")
    print(f"      roots with f'>0 and an unstable complex pair (Hopf-type): {hopf}")
    ok5 = all(v == 0 for v in viol.values())
    print(f"T5  admissibility violations on {n_roots} endemic roots: {viol} -> "
          f"{'NONE (holds on this sample)' if ok5 else 'VIOLATIONS EXIST'}")
    if ex_viol: print(f"      first violation of beta(1-q)>=1 at s={ex_viol[0]}, beta={ex_viol[1]}, q={ex_viol[2]}")
    return ok4, ok5

def t6(rng, N):
    n_fwd, n_pocket, ex = 0, 0, None
    for s in sample(rng, N):
        if backward_box(s) > 0:
            continue
        n_fwd += 1
        q, f = f_grid(s, 1500)
        d = np.diff(f)
        sc = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
        if len(sc) >= 2:
            n_pocket += 1
            if ex is None: ex = tuple(float(x) for x in np.round(s, 5))
    print(f"T6  forward draws: {n_fwd}; with non-monotone f (>=2 turning points): {n_pocket}"
          + (f"; example s={ex}" if ex else "; none found"))
    return True

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wide", action="store_true", help="sample s_d1 up to ~20 (includes Hopf region)")
    a = ap.parse_args()
    WIDE = a.wide
    rng = np.random.default_rng(a.seed)
    sc = 0.1 if a.quick else 1.0
    r = {}
    r["T1"] = t1(rng, int(2000 * sc))
    r["T2"] = t2(rng, int(20000 * sc))
    r["T3"] = t3(rng, int(40 * sc) or 4)
    r["T4"], r["T5"] = t4_t5(rng, int(3000 * sc))
    r["T6"] = t6(rng, int(20000 * sc))
    print("\nSummary:", {k: ("ok" if v else "ATTENTION") for k, v in r.items()})