"""Analysis of results/<scale>.pkl produced by sis_experiments.py."""
import sys, pickle
import numpy as np
from sis_mv_validation import Par, closure, stack

scale = sys.argv[1] if len(sys.argv) > 1 else "pilot"
D = pickle.load(open(f"results/{scale}.pkl", "rb"))
res, base = D["res"], D["base"]
par = Par(**base)
rng = np.random.default_rng(0)

def get(label, n, key):
    return stack(res[(label, n)], key)

ns_fin = sorted(n for (l, n) in res if l == "finite")
nb = max(n for (l, n) in res if l == "mv" and len(res[(l, n)]) >= 30)
t = res[("mv", nb)][0]["t"]
sel = t >= 1.0                      # pool times in [1, T]
bench = get("mv", nb, "q")          # (R', K)
qstar = bench.mean(0)
nu2 = (bench.var(0, ddof=1) / bench.shape[0])   # variance of the benchmark mean, per time
print(f"== benchmark: kernel particles N'={nb}, R'={bench.shape[0]}; pooled SE of q* = {np.sqrt(nu2[sel].mean()):.4f}")

# ---- A1: benchmark self-consistency in N' and dt
print("\n[A1] benchmark convergence: RMS_t(q_N' - q*_N'max) and its SE-level")
for (l, n) in sorted(res):
    if l == "mv" and n != nb:
        q = get("mv", n, "q"); d = q.mean(0) - qstar
        se2 = q.var(0, ddof=1) / q.shape[0] + nu2
        print(f"  N'={n:5d} R={q.shape[0]:4d}  rms diff={np.sqrt((d[sel]**2).mean()):.4f}  expected-from-noise={np.sqrt(se2[sel].mean()):.4f}  mean diff={d[sel].mean():+.4f}")
q800 = get("mv", 800, "q")
for lab in ("mv_dt0.02", "mv_dt0.005"):
    if (lab, 800) in res:
        r = res[(lab, 800)]; tt = r[0]["t"]; qq = stack(r, "q").mean(0)
        grid = [2.0, 4.0, 6.0, 8.0, 10.0]
        diffs = [np.interp(g, tt, qq) - np.interp(g, t, q800.mean(0)) for g in grid]
        print(f"  {lab}: q(dt)-q(0.01) at t={grid}: " + " ".join(f"{x:+.4f}" for x in diffs))

# ---- A2: scaling in n
print("\n[A2] finite-n vs kernel-particle benchmark (pooled over t in [1,T])")
print("   n    R   mean z^2(bias)   RMS_n   RMS_n corrected  sqrt(n)*RMS_corr")
rows = []
for n in ns_fin:
    q = get("finite", n, "q"); R = q.shape[0]
    bias = q.mean(0) - qstar
    se2 = q.var(0, ddof=1) / R + nu2
    z2 = (bias[sel] ** 2 / se2[sel]).mean()
    mse = ((q - qstar) ** 2)[:, sel].mean()
    corr = max(mse - nu2[sel].mean(), 1e-12)
    rows.append((n, R, z2, np.sqrt(mse), np.sqrt(corr)))
    print(f"{n:5d} {R:4d}   {z2:8.2f}      {np.sqrt(mse):.4f}   {np.sqrt(corr):.4f}          {np.sqrt(n)*np.sqrt(corr):.3f}")

def slope(nsarr, rms):
    return np.polyfit(np.log(nsarr), np.log(rms), 1)[0]

def boot_slope(nmin=100, B=400):
    use = [n for n in ns_fin if n >= nmin]
    out = []
    for _ in range(B):
        rm = []
        for n in use:
            q = get("finite", n, "q"); R = q.shape[0]
            idx = rng.integers(0, R, R)
            mse = ((q[idx] - qstar) ** 2)[:, sel].mean() - nu2[sel].mean()
            rm.append(np.sqrt(max(mse, 1e-12)))
        out.append(slope(use, rm))
    return np.percentile(out, [2.5, 50, 97.5])

for nmin in (50, 100, 200):
    lo, md, hi = boot_slope(nmin)
    print(f"  slope of log RMS vs log n (n>={nmin}): median {md:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]   (theory: -0.5)")

# ---- A3: negative controls (same statistic against wrong limits)
print("\n[A3] same z^2 statistic for the largest n against wrong limits")
nbig = ns_fin[-1]
q = get("finite", nbig, "q"); R = q.shape[0]
cl = closure(par, t)[0]
ml = get("memless", 800, "q")
for name, ref, se_ref in (("kernel particles (MV)", qstar, nu2),
                          ("memoryless kernel", ml.mean(0), ml.var(0, ddof=1) / ml.shape[0]),
                          ("4D closure ODE", cl, np.zeros_like(cl))):
    bias = q.mean(0) - ref
    se2 = q.var(0, ddof=1) / R + se_ref
    print(f"  vs {name:24s}: mean z^2={((bias[sel]**2)/se2[sel]).mean():9.2f}   max|bias|={np.abs(bias[sel]).max():.4f}   mean bias={bias[sel].mean():+.4f}")
print(f"  (closure ODE is continuous-time; dt-offset of the scheme is visible in [A1])")

# ---- A4: hazard concentration (Corollary 'conc')
print("\n[A4] E_i|Lambda_i - Lambdahat_i|^2 pooled over t (shadow kernel along realised paths)")
print("   n      Q_n        n*Q_n")
qs = []
for n in ns_fin:
    Q = get("finite", n, "Qshadow")[:, sel].mean()
    qs.append(Q); print(f"{n:5d}  {Q:.3e}   {n*Q:.4f}")
sl = np.polyfit(np.log(ns_fin), np.log(qs), 1)[0]
print(f"  slope of log Q_n vs log n = {sl:+.3f}   (theory: -1);  bound beta^2(1+8 beta T) = {par.beta**2*(1+8*par.beta*par.T):.0f}")

# ---- A5: hazard distribution among susceptibles (path-dependent degree heterogeneity)
print("\n[A5] hazard quantiles (10/50/90%) among susceptibles, mean over replicas")
for tt in (5.0, 10.0):
    k = int(np.argmin(np.abs(t - tt)))
    print(f" t={tt}:")
    for lab, n in [("mv", nb)] + [("finite", n) for n in ns_fin[2:]] + [("memless", 800)]:
        hq = get(lab, n, "haz_q")[:, k, :]
        print(f"   {lab:8s} n={n:5d}: " + "  ".join(f"{x:.3f}" for x in np.nanmean(hq, 0)))

# ---- A6: covariance diagnostic vs rho; neutral control
print("\n[A6] closure-defect diagnostics in the kernel-particle solver")
print("  label        mean_t cov0/(ell*pc0)   mean_t cov1/(ell*pd/2)   gap |q_MV - q_closure| (mean_t)")
def diag(label, n, p):
    r = res[(label, n)]
    cov0 = stack(r, "cov0")[:, sel]; cov1 = stack(r, "cov1")[:, sel]
    ell = stack(r, "ell")[:, sel]; pc0 = stack(r, "pc0")[:, sel]; pd = stack(r, "pd")[:, sel]
    rel0 = (cov0 / np.maximum(ell * pc0, 1e-12)).mean(); rel1 = (cov1 / np.maximum(ell * pd / 2, 1e-12)).mean()
    qm = stack(r, "q").mean(0)
    clq = closure(p, r[0]["t"])[0]
    return rel0, rel1, np.abs(qm - clq)[sel].mean()
for (l, n) in sorted(res, key=lambda x: (str(x[0]))):
    if l.startswith("rho"):
        p = Par(**dict(base, rho=float(l[3:])))
        a, b, g = diag(l, n, p)
        print(f"  {l:10s}   {a:+.4f}                  {b:+.4f}                  {g:.4f}")
if ("neutral", 600) in res or any(l == "neutral" for l, _ in res):
    n = [n for l, n in res if l == "neutral"][0]
    p = Par(**dict(base, sc=(1.0, 1, 1), sd=(1.0, 1, 1), rho=1.0, p0=(0.5, 0.5, 0.5)))
    a, b, g = diag("neutral", n, p)
    print(f"  {'neutral':10s}   {a:+.2e}              {b:+.2e}              {g:.4f}")

# ---- figure
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    n_arr = np.array([r[0] for r in rows]); rc = np.array([r[4] for r in rows])
    ax[0].loglog(n_arr, rc, "o-", label="vs MV benchmark")
    ax[0].loglog(n_arr, rc[0] * np.sqrt(n_arr[0] / n_arr), "k--", lw=0.8, label=r"$n^{-1/2}$")
    ax[0].set_xlabel("n"); ax[0].set_ylabel(r"RMS error of $q_n(t)$ (noise-corrected)"); ax[0].legend()
    ax[1].loglog(ns_fin, qs, "o-"); ax[1].loglog(ns_fin, qs[0] * ns_fin[0] / np.array(ns_fin), "k--", lw=0.8, label=r"$n^{-1}$")
    ax[1].set_xlabel("n"); ax[1].set_ylabel(r"$E|\Lambda_i-\hat\Lambda_i|^2$"); ax[1].legend()
    rl = sorted([(float(l[3:]), l, n) for (l, n) in res if l.startswith("rho")])
    xs = [x[0] for x in rl]; ys = [abs(diag(l, n, Par(**dict(base, rho=x)))[0]) for x, l, n in rl]
    ax[2].loglog(xs, ys, "o-"); ax[2].set_xlabel(r"$\rho$"); ax[2].set_ylabel(r"|rel. covariance| (closure defect)")
    plt.tight_layout(); plt.savefig(f"results/{scale}_summary.png", dpi=150)
    print("\nfigure saved to results/%s_summary.png" % scale)
except Exception as ex:
    print("figure skipped:", ex)
