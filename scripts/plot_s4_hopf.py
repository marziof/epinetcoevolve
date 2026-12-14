import glob
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

RHO, SC0, SC1, SD0, SD1 = 0.63, 0.056, 0.013, 0.003, 4.176
XC0, XC1 = RHO * SC0, RHO * SC1
XD0, XD1 = RHO * SD0, RHO * SD1
SC = XC0 + XC1
SD = XD0 + XD1
P_BASE = XC0 / SC

SOFT_INIT = [0.08, 0.008, 0.25, 0.005]

DATA_DIR = "output/S4"
TARGET_N = 8000  # set to None to include all n, or 5000 / 3000 to isolate one run
OUT_DIR = "output/S4/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def ode_rhs(t, y, beta):
  q, pd, pc0, pc1 = y
  one_m_q = max(1.0 - q, 1e-12)
  dq = 0.5 * beta * pd - q
  dpd = (
      beta * (pd * pc0 / one_m_q - 0.5 * (pd**2) / one_m_q)
      + 2.0 * pc1
      - pd
      + 2.0 * XD0 * q * one_m_q
      - SD * pd
  )
  dpc0 = pd - beta * pd * pc0 / one_m_q + XC0 * (one_m_q**2) - SC * pc0
  dpc1 = 0.5 * beta * (pd**2) / one_m_q - 2.0 * pc1 + XC0 * (q**2) - SC * pc1
  return [dq, dpd, dpc0, dpc1]


def ode_jacobian(q, beta):
  pd = 2.0 * q / beta
  pc0 = (2.0 * q / beta + XC0 * ((1.0 - q) ** 2)) / (SC + 2.0 * q / (1.0 - q))
  pc1 = (q**2) * (2.0 / (beta * (1.0 - q)) + XC0) / (2.0 + SC)
  y0 = np.array([q, pd, pc0, pc1])
  eps = 1e-7
  J = np.zeros((4, 4))
  for j in range(4):
    dy = np.zeros(4)
    dy[j] = eps
    J[:, j] = (
        np.array(ode_rhs(0, y0 + dy, beta))
        - np.array(ode_rhs(0, y0 - dy, beta))
    ) / (2.0 * eps)
  return J, y0


def closure_f(q):
  a0 = SC * (SC + 2.0) * (P_BASE + XD0)
  a1 = (
      4.0 * XD0
      - SC * P_BASE
      - 2.0 * (SC**2) * XD0
      - 4.0 * SC * P_BASE
      - 2.0 * SC * XD0
  )
  a2 = (SC**2) * XD0 + 4.0 * SC * P_BASE - 4.0 * XD0
  U = (1.0 - q) * (a0 + a1 * q + a2 * (q**2))
  v0 = -SC * (SC + 2.0) * (1.0 + SD)
  v1 = 2.0 * (SC**2) * SD + (SC**2) + 2.0 * SC * SD + 4.0 * SC - 4.0 * SD
  v2 = 4.0 * SD - 4.0 * SC - (SC**2) * SD
  V = v0 + v1 * q + v2 * (q**2)
  return -V / U


def integrate_ode_envelope(beta, y_init=None, t_end=350.0, dt=0.05):
  if y_init is None:
    y_init = SOFT_INIT
  t_eval = np.arange(0.0, t_end + dt, dt)
  sol = solve_ivp(
      ode_rhs,
      (0.0, t_end),
      y_init,
      args=(beta,),
      t_eval=t_eval,
      method="RK45",
      rtol=1e-8,
      atol=1e-10,
  )
  mask = sol.t >= 180.0
  q_tail = sol.y[0, mask]
  t_tail = sol.t[mask]
  q_min, q_max = float(q_tail.min()), float(q_tail.max())
  period = np.nan
  if q_max - q_min > 1e-3:
    peaks, _ = find_peaks(q_tail, distance=int(2.0 / dt))
    if len(peaks) >= 2:
      period = float(np.mean(np.diff(t_tail[peaks])))
  return sol, q_min, q_max, period


FILENAME_RE = re.compile(r"n(?P<n>\d+)_beta(?P<beta>[0-9.]+)_.*_r(?P<rep>\d+)\.csv$")
csv_paths = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True))

records = []
trajs_by_beta = {}

for path in csv_paths:
  m = FILENAME_RE.search(os.path.basename(path))
  if not m:
    continue
  n_val = int(m.group("n"))
  if TARGET_N is not None and n_val != TARGET_N:
    continue
  beta = float(m.group("beta"))
  rep = int(m.group("rep"))
  df = pd.read_csv(path, comment="#")
  t_col = "t" if "t" in df.columns else "time"
  q_col = "colour_1_fraction" if "colour_1_fraction" in df.columns else "q"
  pd_col = "p_d" if "p_d" in df.columns else None

  t = df[t_col].to_numpy()
  q = df[q_col].to_numpy()
  pd_arr = df[pd_col].to_numpy() if pd_col else None
  trajs_by_beta.setdefault(beta, []).append((rep, t, q, pd_arr))

  tail_mask = t >= 80.0
  t_tail = t[tail_mask]
  q_tail = q[tail_mask]
  survived = (len(q_tail) > 0) and (q_tail[-1] > 0.0)

  if not survived:
    records.append({
        "beta": beta,
        "rep": rep,
        "survived": False,
        "q_low": 0.0,
        "q_high": 0.0,
        "period": np.nan,
    })
    continue

  dt_samp = float(np.median(np.diff(t_tail))) if len(t_tail) > 1 else 0.2
  win = max(1, int(round(0.8 / dt_samp)))
  q_smooth = np.convolve(q_tail, np.ones(win) / win, mode="valid")

  prom = 0.008
  pks, _ = find_peaks(q_smooth, distance=max(1, int(4.0 / dt_samp)), prominence=prom)
  trs, _ = find_peaks(-q_smooth, distance=max(1, int(4.0 / dt_samp)), prominence=prom)

  if len(pks) >= 3 and len(trs) >= 3:
    q_high = float(np.mean(q_smooth[pks]))
    q_low = float(np.mean(q_smooth[trs]))
    period = float(np.mean(np.diff(t_tail[: len(q_smooth)][pks])))
  else:
    q_mean = float(np.mean(q_smooth))
    q_high = q_mean
    q_low = q_mean
    period = np.nan

  records.append({
      "beta": beta,
      "rep": rep,
      "survived": True,
      "q_low": q_low,
      "q_high": q_high,
      "period": period,
  })

res = pd.DataFrame(records)
n_label = f"n={TARGET_N}" if TARGET_N else "all n"

# Majority-survival rule: filter to survivors only if > 50% (e.g. >= 3/5) survive;
# otherwise keep all runs (including 0.0 for extinct runs) at that beta.
grp_rows = []
period_rows = []
tot_counts = []

for b_val, sub in res.groupby("beta", sort=True):
  k_s = int(sub["survived"].sum())
  n_t = int(len(sub))
  tot_counts.append({"beta": b_val, "sum": k_s, "count": n_t})

  use_sub = sub[sub["survived"]] if (k_s > 0.5 * n_t) else sub
  grp_rows.append({
      "beta": b_val,
      "high_m": float(use_sub["q_high"].mean()),
      "high_s": float(use_sub["q_high"].std(ddof=1)) if len(use_sub) > 1 else 0.0,
      "low_m": float(use_sub["q_low"].mean()),
      "low_s": float(use_sub["q_low"].std(ddof=1)) if len(use_sub) > 1 else 0.0,
      "majority_surv": k_s > 0.5 * n_t,
  })

  p_sub = use_sub.dropna(subset=["period"])
  if not p_sub.empty:
    period_rows.append({
        "beta": b_val,
        "mean": float(p_sub["period"].mean()),
        "std": float(p_sub["period"].std(ddof=1)) if len(p_sub) > 1 else 0.0,
    })

tot_df = pd.DataFrame(tot_counts)
grp = pd.DataFrame(grp_rows)
p_grp = pd.DataFrame(period_rows)

q_grid = np.linspace(1e-4, 0.25, 5000)
beta_curve = closure_f(q_grid)
stable_mask = np.array([
    np.max(np.real(np.linalg.eigvals(ode_jacobian(q, b)[0]))) < 0.0
    for q, b in zip(q_grid, beta_curve)
])

ode_betas = np.linspace(6.8, 36.0, 90)
ode_mins, ode_maxs, ode_periods = [], [], []
for b in ode_betas:
  _, qmin, qmax, per = integrate_ode_envelope(b)
  if qmax - qmin > 1e-3:
    ode_mins.append(qmin)
    ode_maxs.append(qmax)
    ode_periods.append(per)
  else:
    ode_mins.append(np.nan)
    ode_maxs.append(np.nan)
    ode_periods.append(np.nan)

ode_mins = np.array(ode_mins)
ode_maxs = np.array(ode_maxs)
ode_periods = np.array(ode_periods)
osc_betas = ode_betas[~np.isnan(ode_maxs)]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8.4, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
)

valid = (beta_curve >= 4.47) & (beta_curve <= 38.0)
ax1.plot(
    beta_curve[valid & stable_mask],
    q_grid[valid & stable_mask],
    "tab:blue",
    lw=2.0,
    label="4D closure stable endemic",
)
ax1.plot(
    beta_curve[valid & ~stable_mask],
    q_grid[valid & ~stable_mask],
    "tab:green",
    ls=":",
    lw=2.0,
    label="4D closure unstable focus",
)
ax1.plot(ode_betas, ode_maxs, "k--", lw=1.4, label="4D ODE limit-cycle envelope")
ax1.plot(ode_betas, ode_mins, "k--", lw=1.4)

if len(osc_betas) > 0:
  win_lo, win_hi = 6.72, float(osc_betas.max())
  ax1.axvspan(
      win_lo,
      win_hi,
      color="tab:green",
      alpha=0.10,
      label="4D ODE oscillatory regime",
  )
  ax2.axvspan(win_lo, win_hi, color="tab:green", alpha=0.10)

ax1.axhspan(0.0, 0.025, color="tab:gray", alpha=0.10, label="Finite-$n$ trough extinction zone")

if not grp.empty:
  maj = grp[grp["majority_surv"]]
  min_s = grp[~grp["majority_surv"]]
  if not maj.empty:
    ax1.errorbar(
        maj["beta"],
        maj["high_m"],
        yerr=maj["high_s"].fillna(0),
        fmt="o",
        color="tab:red",
        markersize=6,
        capsize=3,
        lw=1.3,
        zorder=5,
        label=f"Gillespie ({n_label}, $\\geq 3/5$ surv.)",
    )
    ax1.errorbar(
        maj["beta"],
        maj["low_m"],
        yerr=maj["low_s"].fillna(0),
        fmt="o",
        color="tab:red",
        markersize=6,
        capsize=3,
        lw=1.3,
        zorder=5,
    )
  if not min_s.empty:
    ax1.errorbar(
        min_s["beta"],
        min_s["high_m"],
        yerr=min_s["high_s"].fillna(0),
        fmt="o",
        mfc="white",
        mec="tab:red",
        mew=1.4,
        ecolor="tab:red",
        markersize=6,
        capsize=3,
        lw=1.3,
        zorder=5,
        label=f"Gillespie ({n_label}, $<3/5$ surv., all runs)",
    )
    ax1.errorbar(
        min_s["beta"],
        min_s["low_m"],
        yerr=min_s["low_s"].fillna(0),
        fmt="o",
        mfc="white",
        mec="tab:red",
        mew=1.4,
        ecolor="tab:red",
        markersize=6,
        capsize=3,
        lw=1.3,
        zorder=5,
    )

for _, row in tot_df.iterrows():
  b_val = row["beta"]
  k_s, n_t = int(row["sum"]), int(row["count"])
  sub_g = grp[grp["beta"] == b_val]
  y_txt = (
      (sub_g["high_m"].iloc[0] + sub_g["high_s"].fillna(0).iloc[0] + 0.008)
      if not sub_g.empty
      else 0.008
  )
  ax1.text(
      b_val,
      min(y_txt, 0.232),
      f"{k_s}/{n_t}",
      ha="center",
      va="bottom",
      fontsize=8,
      color="dimgray",
  )

ax1.set_ylabel(r"Infected fraction $q$", fontsize=11)
ax1.set_title(
    rf"S4 Hopf Bubble: Finite-$n$ ({n_label}) Limit Cycles vs. 4D Closure",
    fontsize=12,
)
ax1.set_xlim(4.5, 37.5)
ax1.set_ylim(-0.005, 0.25)
ax1.grid(True, alpha=0.25)
ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

ax2.plot(ode_betas, ode_periods, "k--", lw=1.6, label="4D ODE cycle period")
if not p_grp.empty:
  ax2.errorbar(
      p_grp["beta"],
      p_grp["mean"],
      yerr=p_grp["std"].fillna(0),
      fmt="s",
      color="tab:purple",
      markersize=5.5,
      capsize=3,
      lw=1.3,
      label="Gillespie dominant period",
  )
ax2.set_xlabel(r"Infection rate $\beta$", fontsize=11)
ax2.set_ylabel(r"Period $T$", fontsize=11)
ax2.grid(True, alpha=0.25)
ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "S4_hopf_bubble.png"), dpi=300)

target_beta = 20.0
sol_20, _, _, _ = integrate_ode_envelope(
    target_beta, y_init=SOFT_INIT, t_end=250.0, dt=0.05
)

fig2, (ax_ts, ax_pp) = plt.subplots(1, 2, figsize=(11.5, 4.6))
surv_trajs = [
    (rep, t, q, pd_arr)
    for rep, t, q, pd_arr in trajs_by_beta.get(target_beta, [])
    if q[-1] > 0
]
for idx, (rep, t, q, pd_arr) in enumerate(surv_trajs[:3]):
  is_primary = idx == 0
  ax_ts.plot(
      t,
      q,
      color="tab:green" if is_primary else "tab:gray",
      lw=1.2 if is_primary else 0.7,
      alpha=0.9 if is_primary else 0.35,
      label=(
          f"Gillespie ({n_label}, run {rep})"
          if is_primary
          else ("Other runs" if idx == 1 else None)
      ),
  )
  if pd_arr is not None:
    m_tr = t >= 80.0
    ax_pp.plot(
        q[m_tr],
        pd_arr[m_tr],
        color="tab:green" if is_primary else "tab:gray",
        lw=1.1 if is_primary else 0.5,
        alpha=0.85 if is_primary else 0.25,
        label=f"Gillespie ({n_label}, run {rep})" if is_primary else None,
    )

ax_ts.plot(sol_20.t, sol_20.y[0], "k--", lw=1.8, label="4D closure ODE")
ax_ts.set_xlabel(r"Time $t$", fontsize=11)
ax_ts.set_ylabel(r"Infected fraction $q(t)$", fontsize=11)
ax_ts.set_title(
    rf"Surviving Time Series at $\beta = {target_beta}$ ({n_label})", fontsize=11
)
ax_ts.set_xlim(0, 200)
ax_ts.set_ylim(0, 0.24)
ax_ts.grid(True, alpha=0.25)
ax_ts.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

m_ode = sol_20.t >= 230.0
q_lc = sol_20.y[0, m_ode]
pd_lc = sol_20.y[1, m_ode]
ax_pp.plot(q_lc, pd_lc, "k-", lw=2.3, zorder=5, label="4D ODE limit cycle")

for frac in [0.22, 0.72]:
  k = int(frac * (len(q_lc) - 2))
  ax_pp.annotate(
      "",
      xy=(q_lc[k + 1], pd_lc[k + 1]),
      xytext=(q_lc[k], pd_lc[k]),
      arrowprops=dict(arrowstyle="->", color="k", lw=2.0),
      zorder=6,
  )

q_focus = q_grid[np.argmin(np.abs(beta_curve - target_beta))]
ax_pp.scatter(
    [q_focus],
    [2.0 * q_focus / target_beta],
    color="tab:red",
    marker="x",
    s=75,
    linewidths=2.0,
    zorder=7,
    label="Unstable focus",
)
ax_pp.set_xlabel(r"Infected fraction $q$", fontsize=11)
ax_pp.set_ylabel(r"Discordant edge density $p_d$", fontsize=11)
ax_pp.set_title(
    rf"Limit-Cycle Phase Portrait ($t \geq 80$, $\beta = {target_beta}$)",
    fontsize=11,
)
ax_pp.grid(True, alpha=0.25)
ax_pp.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

plt.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "S4_hopf_trajectories.png"), dpi=300)
print("Clean S4 figures saved!")