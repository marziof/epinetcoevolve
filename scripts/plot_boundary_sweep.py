import glob
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Fixed S2 slice parameters (rescaled to rho = 1)
# ---------------------------------------------------------
SC1 = 0.0412
SD0 = 0.1424
SD1 = 0.0291
SD = SD0 + SD1

DATA_DIRS = [
    "output/S2/boundary_sweep_p006",
    "output/S2/boundary_sweep_T200.0-runs_rho1.0",
]
LOW_P1 = 0.06
HIGH_P1 = 0.65

OUT_DIR = "output/S2/figures"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# 2. Analytical 4D Closure Curves (Lemmas 2.1-2.2, Prop 2.4)
# ---------------------------------------------------------
def closure_f(q, sc0):
  Sc = sc0 + SC1
  p = sc0 / Sc
  a0 = Sc * (Sc + 2.0) * (p + SD0)
  a1 = (
      4.0 * SD0
      - Sc * p
      - 2.0 * (Sc**2) * SD0
      - 4.0 * Sc * p
      - 2.0 * Sc * SD0
  )
  a2 = (Sc**2) * SD0 + 4.0 * Sc * p - 4.0 * SD0
  U = (1.0 - q) * (a0 + a1 * q + a2 * (q**2))

  v0 = -Sc * (Sc + 2.0) * (1.0 + SD)
  v1 = 2.0 * (Sc**2) * SD + (Sc**2) + 2.0 * Sc * SD + 4.0 * Sc - 4.0 * SD
  v2 = 4.0 * SD - 4.0 * Sc - (Sc**2) * SD
  V = v0 + v1 * q + v2 * (q**2)
  return -V / U


def closure_thresholds(sc0):
  Sc = sc0 + SC1
  p = sc0 / Sc
  beta_c = (1.0 + SD) / (p + SD0)
  K = 4.0 - 2.0 * (Sc**2) - Sc * (2.0 + Sc) * SD
  Xi = SD0 * K - p * (Sc * (2.0 + Sc) + 4.0 * SD * (1.0 + Sc))

  q_grid = np.linspace(1e-6, 0.999, 50000)
  f_vals = closure_f(q_grid, sc0)
  idx_min = int(np.argmin(f_vals))
  beta_sn = float(f_vals[idx_min])
  q_sn = float(q_grid[idx_min])
  return beta_c, beta_sn, q_sn, Xi


# ---------------------------------------------------------
# 3. Parse Gillespie CSVs (low IC p1=0.06 + high IC p1=0.65)
# ---------------------------------------------------------
FILENAME_RE = re.compile(
    r"n(?P<n>\d+)_beta(?P<beta>[0-9.]+)_.*_sc0(?P<sc0>[0-9.]+)_sc1[0-9.]+_p1(?P<p1>[0-9.]+)_.*_r(?P<rep>\d+)\.csv$"
)

csv_paths = []
for d in DATA_DIRS:
  csv_paths.extend(sorted(glob.glob(os.path.join(d, "*.csv"))))

if not csv_paths:
  raise FileNotFoundError(f"No CSV files found in {DATA_DIRS}")

records = []
for path in csv_paths:
  m = FILENAME_RE.search(os.path.basename(path))
  if not m:
    continue
  p1_val = float(m.group("p1"))
  if not (np.isclose(p1_val, LOW_P1) or np.isclose(p1_val, HIGH_P1)):
    continue

  df = pd.read_csv(path, comment="#")
  t_col = "t" if "t" in df.columns else "time"
  q_col = "colour_1_fraction" if "colour_1_fraction" in df.columns else "q"

  if df[t_col].iloc[-1] < 95.0 or df[q_col].iloc[-1] == 0.0:
    q_star = 0.0
  else:
    tail = df[df[t_col] >= 90.0][q_col]
    q_star = float(tail.mean())

  records.append({
      "sc0": float(m.group("sc0")),
      "beta": float(m.group("beta")),
      "p1": LOW_P1 if np.isclose(p1_val, LOW_P1) else HIGH_P1,
      "rep": int(m.group("rep")),
      "q_star": q_star,
      "survived": q_star > 0.02,
  })

res = pd.DataFrame(records)
print(f"Loaded {len(res)} total runs (p1={LOW_P1} and p1={HIGH_P1}).")

low_summary = (
    res[np.isclose(res["p1"], LOW_P1)]
    .groupby(["sc0", "beta"])["survived"]
    .agg(survived="sum", total="count", frac="mean")
    .reset_index()
)
print(f"\nLow-IC (p1={LOW_P1}) survival counts:")
print(low_summary.to_string(index=False))

# ---------------------------------------------------------
# 4. Figure 1: Bifurcation Slices q*(beta) vs. 4D Closure
# ---------------------------------------------------------
sc0_vals = sorted(res["sc0"].unique())
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)

for ax, sc0 in zip(axes.flat, sc0_vals):
  beta_c, beta_sn, q_sn, Xi = closure_thresholds(sc0)
  q_grid = np.linspace(0.0, 0.85, 2000)
  f_vals = closure_f(q_grid, sc0)

  if Xi > 0 and beta_sn < beta_c:
    upper = q_grid >= q_sn
    lower = (q_grid > 0) & (q_grid < q_sn)
    ax.plot(
        f_vals[upper], q_grid[upper], "k-", lw=1.8, label="4D closure (stable)"
    )
    ax.plot(
        f_vals[lower], q_grid[lower], "k--", lw=1.3, label="4D closure (saddle)"
    )
    ax.axvspan(
        beta_sn, beta_c, color="tab:blue", alpha=0.10, label="MF bistable window"
    )
  else:
    ax.plot(f_vals, q_grid, "k-", lw=1.8, label="4D closure (forward)")

  ax.axvline(beta_c, color="gray", ls=":", lw=1.1)
  ax.axhline(0.0, color="gray", lw=0.8)

  sub = res[np.isclose(res["sc0"], sc0)]
  for p1_val, color, marker, lbl in [
      (LOW_P1, "tab:blue", "o", f"Gillespie low IC ($p_1={LOW_P1}$)"),
      (HIGH_P1, "tab:orange", "s", f"Gillespie high IC ($p_1={HIGH_P1}$)"),
  ]:
    s_ic = sub[np.isclose(sub["p1"], p1_val)]
    jitter = -0.008 if p1_val < 0.1 else 0.008
    ax.scatter(
        s_ic["beta"] + jitter,
        s_ic["q_star"],
        color=color,
        alpha=0.30,
        s=20,
        marker=marker,
    )
    grp = s_ic.groupby("beta")["q_star"].agg(["mean", "std"]).reset_index()
    ax.errorbar(
        grp["beta"] + jitter,
        grp["mean"],
        yerr=grp["std"].fillna(0),
        fmt=marker,
        color=color,
        markersize=5.5,
        capsize=3,
        lw=1.2,
        label=lbl,
    )

  ax.set_title(
      f"$s_{{c,0}} = {sc0:.3f}$  ($\\beta_{{sn}}={beta_sn:.2f},\\;"
      f" \\beta_c={beta_c:.2f},\\; \\Xi={Xi:+.3f}$)",
      fontsize=10.5,
  )
  ax.set_xlim(1.22, 2.48)
  ax.set_ylim(-0.04, 0.62)
  ax.grid(True, alpha=0.25)

axes[0, 0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
for ax in axes[1, :]:
  ax.set_xlabel(r"Infection rate $\beta$", fontsize=11)
for ax in axes[:, 0]:
  ax.set_ylabel(r"Stationary infected fraction $q^*$", fontsize=11)

fig.suptitle(
    r"Finite-$n$ ($n=3000$) Hysteresis vs. 4D Closure Across the Bistability"
    r" Boundary ($s_{c,0}$)",
    fontsize=12.5,
)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "S2_bistability_slices.png"), dpi=300)

# ---------------------------------------------------------
# 5. Figure 2: (s_c0, beta) Phase Map Overlay
# ---------------------------------------------------------
sc0_fine = np.linspace(0.01, 0.11, 250)
bc_curve, bsn_curve = [], []
for s in sc0_fine:
  bc, bsn, _, _ = closure_thresholds(s)
  bc_curve.append(bc)
  bsn_curve.append(bsn)
bc_curve = np.array(bc_curve)
bsn_curve = np.array(bsn_curve)

fig2, ax2 = plt.subplots(figsize=(7.6, 5.8))
ax2.fill_between(
    sc0_fine,
    bsn_curve,
    bc_curve,
    color="tab:blue",
    alpha=0.18,
    label="4D Closure Bistable Region",
)
ax2.plot(
    sc0_fine, bc_curve, "k-", lw=1.8, label=r"Transcritical $\beta_c(s_{c,0})$"
)
ax2.plot(
    sc0_fine,
    bsn_curve,
    "k--",
    lw=1.5,
    label=r"Saddle-node $\beta_{\mathrm{sn}}(s_{c,0})$",
)

summary = (
    res.groupby(["sc0", "beta", "p1"])["survived"]
    .mean()
    .unstack("p1")
    .reset_index()
)

style_map = {
    "df": ("lightgray", "o", "Disease-free only (0% survival)"),
    "bistable": ("tab:blue", "D", r"Bistable ($\beta < \beta_c$, 0% low-IC)"),
    "supercrit_ext": (
        "#9ecae1",
        "^",
        r"Supercritical ($\beta > \beta_c$, 0% low-IC survival)",
    ),
    "endemic_partial": (
        "#ffbb78",
        "s",
        r"Endemic ($\beta > \beta_c$, partial low-IC survival)",
    ),
    "endemic_full": ("tab:orange", "s", "Endemic (100% low & high IC)"),
}
plotted_labels = set()

for _, row in summary.iterrows():
  low_frac = row.get(LOW_P1, 0.0)
  high_frac = row.get(HIGH_P1, 0.0)
  beta_c, _, _, _ = closure_thresholds(row["sc0"])

  if high_frac < 0.5 and low_frac == 0.0:
    cat = "df"
  elif high_frac >= 0.5 and low_frac == 0.0:
    cat = "bistable" if row["beta"] < beta_c else "supercrit_ext"
  elif low_frac < 1.0:
    cat = "endemic_partial"
  else:
    cat = "endemic_full"

  c, m, lbl = style_map[cat]
  ax2.scatter(
      row["sc0"],
      row["beta"],
      color=c,
      marker=m,
      s=85,
      edgecolors="k",
      linewidths=0.7,
      zorder=4,
      label=lbl if lbl not in plotted_labels else None,
  )
  plotted_labels.add(lbl)

ax2.set_xlabel(r"Concordant-SS edge creation rate $s_{c,0}$", fontsize=11)
ax2.set_ylabel(r"Infection rate $\beta$", fontsize=11)
ax2.set_title(
    r"Empirical vs. Mean-Field Bistable Boundary ($n=3000$)",
    fontsize=12,
    pad=58,
)
ax2.set_xlim(0.012, 0.095)
ax2.set_ylim(1.22, 2.48)
ax2.grid(True, alpha=0.25)
ax2.legend(
    bbox_to_anchor=(0.5, 1.02),
    loc="lower center",
    ncol=2,
    fontsize=8.5,
    framealpha=0.95,
)

plt.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "S2_phase_boundary_map.png"), dpi=300)
print(f"\nSaved updated figures to {OUT_DIR}/")