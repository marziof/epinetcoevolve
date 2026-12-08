"""Step 8: analysis of sweep.csv (features, hypothesis tables, fits, limit-cycle confirmation).

Usage (from the folder containing ode_mapper.py and sweep.csv):
    python sweep_analysis.py tables          # quintile tables, hypothesis checks, Hopf table
    python sweep_analysis.py fit bist        # univariate AUCs (+ tree / logistic if sklearn is installed)
    python sweep_analysis.py fit hopf
    python sweep_analysis.py cycles 100      # integrate the ODE for 100 Hopf draws, check for a limit cycle
"""
import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ode_mapper import endemic_roots, beta_c, jac, integrate, edge_probs   # <-- your module name

EPS = 1e-300
BIST_THR = 1e-2          # a draw is "bistable" if backward and rel_width > this
REF_FACTOR = 1.5         # reference beta = REF_FACTOR * beta_c (same rule for every draw: no label leakage)

PARAM_FEATS = ["l_sc0", "l_sc1", "l_sd0", "l_sd1", "l_Sc", "l_Sd",
               "l_dc0", "l_d1c0", "l_d0d1", "l_c1c0", "l_pcstar", "l_beta_c"]
REF_FEATS = ["l_pd_over_pcstar", "l_a01_over_a00", "q_ref"]


# ----------------------------------------------------------------------------
# loading and labels
# ----------------------------------------------------------------------------
def load(outfile="scripts_ode_results/sweep.csv", bist_thr=BIST_THR):
    d = pd.read_csv(outfile)
    d = d[d["error"].isna() | (d["error"] == "")].copy()
    for c in ["backward", "hopf", "hopf_lo_ok", "hopf_hi_ok", "beta_cap_hit"]:
        d[c] = d[c].astype(str).eq("True")
    d["bist"] = d.backward & (d.rel_width > bist_thr)
    d["hopf_clean"] = d.hopf & d.hopf_lo_ok & d.hopf_hi_ok & ~d.beta_cap_hit
    d["hopf_other"] = d.hopf & ~d.hopf_clean            # edge-touching, unverified or cap-hit
    for name, num, den in [("l_dc0", "s_d0", "s_c0"), ("l_d1c0", "s_d1", "s_c0"),
                           ("l_d0d1", "s_d0", "s_d1"), ("l_c1c0", "s_c1", "s_c0")]:
        d[name] = np.log10(np.maximum(d[num], EPS) / np.maximum(d[den], EPS))
    for name, col in [("l_sc0", "s_c0"), ("l_sc1", "s_c1"), ("l_sd0", "s_d0"), ("l_sd1", "s_d1"),
                      ("l_Sc", "S_c"), ("l_Sd", "S_d"), ("l_pcstar", "p_c_star"), ("l_beta_c", "beta_c")]:
        d[name] = np.log10(np.maximum(d[col], EPS))
    return d.reset_index(drop=True)


def hopf_subset(d):
    """Rows usable for Hopf statistics: drops cap-hit rows and unverified/edge-touching Hopf rows."""
    return d[~d.beta_cap_hit & ~d.hopf_other]


# ----------------------------------------------------------------------------
# reference state and features that need the fixed point
# ----------------------------------------------------------------------------
def ref_state(th, ref_factor=REF_FACTOR):
    """Endemic fixed point at beta = ref_factor * beta_c (stable root with largest q if any)."""
    bc = beta_c(th)
    b = ref_factor * bc
    roots = endemic_roots(b, th)
    if roots.shape[0] == 0:
        return None
    chosen, stable = roots[-1], False
    for x in roots[::-1]:
        if np.linalg.eigvals(jac(x, b, th)).real.max() < 0:
            chosen, stable = x, True
            break
    q, pd_, pc0, pc1 = chosen
    a00, a01, a11 = edge_probs(chosen)
    return dict(beta_ref=b, q_ref=q, pd_ref=pd_, a00=a00, a01=a01, a11=a11, ref_stable=stable)


def build_features(d, cache="features.csv", ref_factor=REF_FACTOR, recompute=False):
    """Adds the reference-state features to d (cached on disk, keyed by draw_id)."""
    import os
    if os.path.exists(cache) and not recompute:
        f = pd.read_csv(cache)
        if set(d.draw_id) <= set(f.draw_id):
            return d.merge(f, on="draw_id", how="left")
    rows = []
    for r in d.itertuples():
        th = (r.s_c0, r.s_c1, r.s_d0, r.s_d1)
        s = ref_state(th, ref_factor)
        row = dict(draw_id=r.draw_id, q_ref=np.nan, l_pd_over_pcstar=np.nan,
                   l_a01_over_a00=np.nan, ref_stable=np.nan)
        if s is not None:
            row.update(q_ref=s["q_ref"], ref_stable=s["ref_stable"],
                       l_pd_over_pcstar=np.log10(max(s["pd_ref"], EPS) / max(r.p_c_star, EPS)),
                       l_a01_over_a00=np.log10(max(s["a01"], EPS) / max(s["a00"], EPS)))
        rows.append(row)
    f = pd.DataFrame(rows)
    f.to_csv(cache, index=False)
    return d.merge(f, on="draw_id", how="left")


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def auc(score, y):
    """Rank-based AUC (Mann-Whitney) of a single feature for a boolean target."""
    m = ~(pd.isna(score) | pd.isna(y))
    s, y = np.asarray(score)[m], np.asarray(y)[m].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(s).rank().to_numpy()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_report(d, target, feats):
    """Univariate AUCs always; tree + logistic regression (cross-validated) if sklearn is available."""
    d = d.dropna(subset=feats + [target])
    y = d[target].astype(bool).to_numpy()
    print(f"\n=== target '{target}': n = {len(d)}, positives = {int(y.sum())} ({y.mean():.1%}) ===")
    tab = pd.DataFrame({"auc": {f: auc(d[f].to_numpy(), y) for f in feats}})
    tab["|auc-0.5|"] = (tab.auc - 0.5).abs()
    print("univariate AUC (0.5 = no signal; <0.5 = feature is lower for positives):")
    print(tab.sort_values("|auc-0.5|", ascending=False).drop(columns="|auc-0.5|").round(3).to_string())
    if y.sum() < 10:
        print("fewer than 10 positives: skipping multivariate fits")
        return tab
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.tree import DecisionTreeClassifier, export_text
    except ImportError:
        print("scikit-learn not installed: univariate AUCs only")
        return tab
    X = d[feats].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=0)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    for name, model in [("tree (depth 3)", tree), ("logistic", logit)]:
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        print(f"{name}: cross-validated AUC = {roc_auc_score(y, p):.3f}")
    tree.fit(X, y)
    print("\ntree rules (fit on all data):")
    print(export_text(tree, feature_names=feats))
    logit.fit(X, y)
    coef = pd.Series(logit[-1].coef_[0], index=feats).sort_values(key=np.abs, ascending=False)
    print("standardised logistic coefficients:")
    print(coef.round(2).to_string())
    return tab


def quintile_table(d, target, feats, q=5):
    out = {}
    for f in feats:
        try:
            out[f] = d.groupby(pd.qcut(d[f], q, duplicates="drop"), observed=True)[target].mean().round(2).tolist()
        except ValueError:
            pass
    return out


# ----------------------------------------------------------------------------
# tables and hypothesis checks
# ----------------------------------------------------------------------------
def tables(d):
    print(f"rows {len(d)} | backward {int(d.backward.sum())} | bistable (rel_width>{BIST_THR:g}) {int(d.bist.sum())} "
          f"| clean Hopf {int(d.hopf_clean.sum())} | other Hopf {int(d.hopf_other.sum())} | cap hit {int(d.beta_cap_hit.sum())}")

    print("\n-- fraction bistable by quintile (low -> high) --")
    for f, v in quintile_table(d, "bist", ["l_dc0", "l_d0d1", "l_sc0", "l_Sd", "l_pcstar"]).items():
        print(f"{f:10s}", v)

    print("\n-- hypothesis: no strictly homophilous draw is bistable --")
    homo = (d.s_c0 > d.s_d0) & (d.s_c1 < d.s_d1)
    print(homo.sum(), d.bist[homo].sum())   

    print("\n-- hypothesis: with s_c1 < s_c0, bistable draws have s_d0/s_c0 >= 1.81 --")
    sub = d[d.bist & (d.s_c1 < d.s_c0)]
    if len(sub):
        print(f"n = {len(sub)} | min s_d0/s_c0 = {(sub.s_d0 / sub.s_c0).min():.2f}")
    sub0 = d[d.backward & (d.s_c1 < d.s_c0)]
    print(f"(without the width cut: n = {len(sub0)}, min = {(sub0.s_d0 / sub0.s_c0).min():.2f})" if len(sub0) else "")

    h = hopf_subset(d)
    print("\n-- Hopf (clean draws only; cap-hit and unverified Hopf rows excluded from the comparison) --")
    hc = h[h.hopf_clean]
    cols = ["s_c0", "s_c1", "s_d0", "s_d1", "beta_c", "hopf_lo", "hopf_hi", "l_d1c0", "l_Sd"]
    print(hc[cols].round(4).to_string(index=False))
    print(f"median log10(s_d1/s_c0): Hopf {hc.l_d1c0.median():.2f} | others {h[~h.hopf_clean].l_d1c0.median():.2f}")
    print(f"median log10(S_d):       Hopf {hc.l_Sd.median():.2f} | others {h[~h.hopf_clean].l_Sd.median():.2f}")
    thr = np.log10(50)
    big = h[h.l_d1c0 > thr]
    print(f"\nHopf rate overall {h.hopf_clean.mean():.2%} | with s_d1/s_c0 > 50: {big.hopf_clean.mean():.2%} (n = {len(big)}) "
          f"| share of Hopf draws that have s_d1/s_c0 > 50: {(hc.l_d1c0 > thr).mean():.0%}")
    if len(big) >= 10:
        print("Hopf rate within s_d1/s_c0 > 50, by quartile of S_d (the scale plays the role of rho):")
        print(big.groupby(pd.qcut(big.l_Sd, 4, duplicates="drop"), observed=True)["hopf_clean"].mean().round(2).to_string())


# ----------------------------------------------------------------------------
# does a Hopf draw really sustain oscillations?
# ----------------------------------------------------------------------------
def confirm_cycle(th, beta, t_max=2000.0, perturb=1e-3, amp_thr=1e-3):
    """Integrate from the unstable focus + small q-perturbation; report late-time amplitude and period."""
    roots = endemic_roots(beta, th)
    xe = None
    for x in roots:
        ev = np.linalg.eigvals(jac(x, beta, th))
        lead = ev[np.argmax(ev.real)]
        if lead.real > 0 and abs(lead.imag) > 1e-9:
            xe = x
            break
    if xe is None:
        return dict(status="no_unstable_focus", cycle=False, amp=np.nan, period=np.nan)
    t, X = integrate(xe + np.array([perturb, 0, 0, 0]), beta, th, t_max=t_max)
    q = X[:, 0]
    if t[-1] < t_max - 1:
        return dict(status="extinct", cycle=False, amp=np.nan, period=np.nan, t_end=t[-1])
    late = t > t_max / 2
    amp = q[late].max() - q[late].min()
    pk, _ = find_peaks(q[late])
    period = float(np.mean(np.diff(t[late][pk]))) if len(pk) > 2 else np.nan
    return dict(status="ok", cycle=bool(amp > amp_thr), amp=float(amp), period=period)


def cycles(d, n=100, seed=0, t_max=2000.0):
    hc = d[d.hopf_clean]
    if len(hc) == 0:
        print("no clean Hopf draws")
        return
    pick = hc.sample(min(n, len(hc)), random_state=seed)
    res = []
    for r in pick.itertuples():
        th = (r.s_c0, r.s_c1, r.s_d0, r.s_d1)
        beta = float(np.sqrt(r.hopf_lo * r.hopf_hi))                   # geometric middle of the Hopf interval
        out = confirm_cycle(th, beta, t_max=t_max)
        out.update(draw_id=r.draw_id, beta=beta, hopf_lo=r.hopf_lo, hopf_hi=r.hopf_hi)
        res.append(out)
    res = pd.DataFrame(res)
    res.to_csv("cycle_check.csv", index=False)
    print(res.status.value_counts().to_string())
    ok = res[res.status == "ok"]
    print(f"sustained oscillation in {int(ok.cycle.sum())}/{len(res)} tested Hopf draws "
          f"(amplitude threshold 1e-3; unconfirmed draws may just need a longer t_max)")
    print(ok[["amp", "period"]].describe().round(3).to_string())


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tables"
    d = load()
    if cmd == "tables":
        tables(d)
    elif cmd == "fit":
        target = sys.argv[2] if len(sys.argv) > 2 else "bist"
        d = build_features(d)
        if target == "bist":
            fit_report(d, "bist", PARAM_FEATS)
            print("\n(descriptive, fixed-point features at beta = %.1f*beta_c)" % REF_FACTOR)
            fit_report(d, "bist", REF_FEATS)
        elif target == "hopf":
            h = hopf_subset(d)
            fit_report(h, "hopf_clean", PARAM_FEATS)
            fit_report(h, "hopf_clean", REF_FEATS)
    elif cmd == "cycles":
        cycles(d, n=int(sys.argv[2]) if len(sys.argv) > 2 else 100)