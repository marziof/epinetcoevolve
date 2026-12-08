#!/usr/bin/env python3
"""analyze_plan.py: compare simulation outputs of a plan with the closure's prediction.

    python scripts/analyze_plan.py sim_plan.csv --folder plan            # summary table + output/<folder>/summary.csv
    python scripts/analyze_plan.py sim_plan.csv --folder plan --plots    # + output/<folder>/figs/<group>.png
    python scripts/analyze_plan.py sim_plan.csv --folder plan --only S2

Per replicate (output CSV: columns time, q, p_d, p_c0, p_c1, ..., drift_error, ...; '#' comment lines skipped):
  * extinct  = the file stops before 0.98 * t_max (the simulator stops at the absorbing state) or q ends at 0
  * survivor = otherwise; q_end = mean of q over t >= burn_in (burn_in = 0.5 t_max in the plan), q_min/q_max there
  * oscillating = smoothed q has >= 3 peaks and relative amplitude > 0.2 (spectral test, see detect_osc; plots are the real check)
Per configuration: survival fraction, mean +- sd of q_end over SURVIVORS (conditioned on survival), the closure's
ode_status / ode_q_end for the same start, relative deviation, and the mean closure drift_error over survivors.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
for _p in (_here, _here / "ode_analysis"):
    sys.path.insert(0, str(_p))
from menu import OUTPUT_ROOT  # noqa: E402


def load_run(path):
    df = pd.read_csv(path, comment="#")
    return df


def detect_osc(tw, qw, n):
    """Spectral test on the window: oscillating iff (i) sd(q) > 2.5*sqrt(q(1-q)/n) (well above demographic noise),
    (ii) one spectral peak (period <= window/4) holds >= 30% of the variance, (iii) >= 4 cycles fit in the window.
    Returns (osc, period, relative amplitude ~ 2*sqrt(2)*sd/mean)."""
    if len(qw) < 40:
        return False, np.nan, np.nan
    dt = np.median(np.diff(tw))
    qd = qw - qw.mean()
    sd, mean = qd.std(), qw.mean()
    amp_rel = 2 * np.sqrt(2) * sd / max(mean, 1e-12)
    if sd < 2.5 * np.sqrt(mean * (1 - mean) / n):
        return False, np.nan, amp_rel
    f = np.fft.rfftfreq(len(qd), dt)
    P = np.abs(np.fft.rfft(qd * np.hanning(len(qd)))) ** 2
    ok = (f > 0) & (1 / np.maximum(f, 1e-12) <= (tw[-1] - tw[0]) / 4)
    if not ok.any():
        return False, np.nan, amp_rel
    k = np.argmax(np.where(ok, P, 0))
    band = (f > 0.85 * f[k]) & (f < 1.15 * f[k])
    frac = P[band].sum() / P[f > 0].sum()
    return bool(frac >= 0.3), float(1 / f[k]) if frac >= 0.3 else np.nan, amp_rel


def run_stats(df, row):
    t_max, burn = float(row["t_max"]), float(row["burn_in"])
    t, q = df["time"].to_numpy(), df["q"].to_numpy()
    out = dict(t_last=t[-1], q0=q[0], extinct=bool(t[-1] < 0.98 * t_max or q[-1] <= 0))
    if out["extinct"]:
        out["t_ext"] = t[-1]
        return out
    m = t >= burn
    qw, tw = q[m], t[m]
    out.update(q_end=qw.mean(), q_min=qw.min(), q_max=qw.max())
    out["osc"], out["period"], out["amp_rel"] = detect_osc(tw, qw, int(row["n"]))
    for col, key in (("n_var_s", "nvar"), ("n_cov_s", "ncov"), ("n_var_reference", "nvar_ref")):
        if col in df:
            v = df.loc[m, col].dropna()
            out[key] = float(v.mean()) if len(v) else np.nan
    if "drift_error" in df:
        d = df.loc[m, "drift_error"].dropna()
        out["drift_err"] = float(d.abs().mean()) if len(d) else np.nan
    return out


def summarize(rows, folder):
    recs, runs = [], {}
    for r in rows:
        stats = []
        for k in range(int(r["n_seeds"])):
            p = OUTPUT_ROOT / folder / f"{r['id']}-r{k + 1}.csv"
            if not p.exists():
                continue
            df = load_run(p)
            runs[(r["id"], k + 1)] = df
            stats.append(run_stats(df, r))
        if not stats:
            continue
        s = pd.DataFrame(stats)
        surv = s[~s.extinct]
        ode_q = float(r["ode_q_end"]) if r["ode_q_end"] != "" else np.nan
        rec = dict(id=r["id"], group=r["group"], start=r["start"], beta=float(r["beta"]), n=int(r["n"]),
                   pred_class=r["pred_class"], runs=len(s), n_surv=len(surv), surv_frac=len(surv) / len(s),
                   t_ext_med=s[s.extinct].t_ext.median() if s.extinct.any() else np.nan,
                   sim_q_end=surv.q_end.mean() if len(surv) else np.nan,
                   sim_q_sd=surv.q_end.std() if len(surv) > 1 else np.nan,
                   sim_osc=int(surv.osc.sum()) if len(surv) else 0,
                   sim_amp_rel=surv.amp_rel.mean() if len(surv) else np.nan,
                   sim_period=surv.period.mean() if len(surv) else np.nan,
                   q0_realized=s.q0.mean(), ode_status=r["ode_status"], ode_q_end=ode_q,
                   ode_period=float(r["ode_period"]) if r["ode_period"] != "" else np.nan,
                   drift_err=surv.drift_err.mean() if "drift_err" in surv and len(surv) else np.nan,
                   nvar=surv.nvar.mean() if "nvar" in surv and len(surv) else np.nan,
                   ncov=surv.ncov.mean() if "ncov" in surv and len(surv) else np.nan,
                   q_se=surv.q_end.std() / np.sqrt(len(surv)) if len(surv) > 1 else np.nan)
        rec["rel_dev"] = (rec["sim_q_end"] - ode_q) / ode_q if ode_q and ode_q > 1e-3 and len(surv) else np.nan
        recs.append(rec)
    return pd.DataFrame(recs), runs


def plots(rows, runs, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ode_mapper import integrate, x_from_edge_probs
    figdir = OUTPUT_ROOT / folder / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for g, rs in groups.items():
        rs = [r for r in rs if (r["id"], 1) in runs]
        if not rs:
            continue
        ncol = min(3, len(rs))
        nrow = -(-len(rs) // ncol)
        fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.2 * nrow), squeeze=False)
        for ax, r in zip(axs.flat, rs):
            th = (float(r["sc0"]), float(r["sc1"]), float(r["sd0"]), float(r["sd1"]))
            for k in range(1, int(r["n_seeds"]) + 1):
                df = runs.get((r["id"], k))
                if df is not None:
                    ax.plot(df["time"], df["q"], lw=0.7, alpha=0.6, color="tab:blue")
            df = runs[(r["id"], 1)]
            x0 = x_from_edge_probs(float(df["q"].iloc[0]), float(r["p00"]), float(r["p01"]), float(r["p11"]))
            t_max = float(r["t_max"])
            t, X = integrate(x0, float(r["beta"]), th, rho=float(r["rho"]), t_max=t_max, dt=max(0.05, t_max / 4000))
            ax.plot(t, X[:, 0], color="k", lw=1.6, label="closure ODE")
            ax.set_title(f"{r['start']}  beta={float(r['beta']):.3g}  n={r['n']}", fontsize=9)
            ax.set_xlabel("t")
            ax.set_ylabel("q")
        for ax in list(axs.flat)[len(rs):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(g)
        fig.tight_layout()
        fig.savefig(figdir / f"{g}.png", dpi=150)
        plt.close(fig)
    print(f"figures in {figdir}")


def scaling_report(df, folder):
    """error vs n for the 'scale_*' groups: bias of q_end against the closure, its standard error, closure diagnostics."""
    d = df[df.group.str.startswith("scale_")].copy()
    if d.empty:
        return
    d["bias"] = d.sim_q_end - d.ode_q_end
    d["key"] = d.group + " / " + d.start
    cols = ["n", "n_surv", "ode_q_end", "sim_q_end", "bias", "q_se", "drift_err", "nvar", "ncov"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(d.key.unique())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k in keys:
        g = d[d.key == k].sort_values("n")
        print(f"\n{k}")
        print(g[cols].round(4).to_string(index=False))
        ok = g.bias.notna() & (g.bias.abs() > 0)
        if ok.sum() >= 3:
            slope = np.polyfit(np.log(g.n[ok]), np.log(g.bias.abs()[ok]), 1)[0]
            print(f"  log-log slope of |bias| vs n: {slope:.2f}  (noisy: bias is compared with q_se)")
        ax[0].errorbar(g.n, g.bias.abs(), yerr=g.q_se, marker="o", label=k)
        if g.drift_err.notna().any():
            ax[1].plot(g.n, g.drift_err, marker="o", label=k)
    for x_, t_ in zip(ax, ["|q_sim - q_closure|  (error bars: s.e.)", "mean |drift_error| (closure diagnostic)"]):
        x_.set_xscale("log"); x_.set_yscale("log"); x_.set_xlabel("n"); x_.set_title(t_, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    path = OUTPUT_ROOT / folder / "scaling.png"
    fig.savefig(path, dpi=150)
    print(f"\nfigure: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--folder", default="plan")
    ap.add_argument("--only")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    with open(a.plan, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.only:
        rows = [r for r in rows if a.only in r["id"] or a.only in r["group"]]
    df, runs = summarize(rows, a.folder)
    if df.empty:
        print("no output files found")
        return
    out = OUTPUT_ROOT / a.folder / "summary.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 38)
    show = ["id", "ode_status", "ode_q_end", "n_surv", "t_ext_med", "sim_q_end", "sim_q_sd", "rel_dev", "sim_osc", "sim_period", "ode_period"]
    print(df[show].round(3).to_string(index=False))
    print(f"\nwrote {out}")
    scaling_report(df, a.folder)
    if a.plots:
        plots(rows, runs, a.folder)


if __name__ == "__main__":
    main()