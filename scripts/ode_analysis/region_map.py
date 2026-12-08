"""Region maps of the closed mean-field ODE (rho = eta = gamma = 1; only the four rates s vary).

Two kinds of map, for two default slices of s-space:

  plane : 2D grid over two of the s's (log axes), the other two fixed at a base point.
          Each cell runs analyze_draw and gets one class (beta is integrated out):
              forward only | marginal backward | bistable | Hopf | bistable + Hopf
          Hatched cells = result uncertain: the beta scan hit the cap (Hopf may be missed)
          or a Hopf edge is unverified / touches the grid boundary.
  line  : (parameter, beta) phase diagram along one parameter (log x, log y = beta).
          Shows beta_c(p), beta_sn(p) and the Hopf edges as curves and the regions between them:
              disease-free only | bistable | stable endemic only | Hopf (unstable focus)

Slices (base points are S2 and S4 rescaled to rho = 1, i.e. s -> rho * s):
  A : bistability.  x = s_c0, y = s_d0.  base = (0.0056, 0.0412, 0.1424, 0.0291)  (= S2)
  B : Hopf.         x = s_c0, y = s_d1.  base = (0.03528, 0.00819, 0.00189, 2.6309) (= S4)
  line A varies s_d0, line B varies s_d1.

"bistable" = backward AND window width (beta_c - beta_sn)/beta_c > --cut (default 0.01).
The cut is applied only when plotting, so changing it does not recompute anything.

Usage (same folder as ode_mapper.py):
    python region_map.py                       # both slices, plane + line, 60x60 grid
    python region_map.py --slice A --what line # one map only
    python region_map.py --n 30 --nline 80     # coarse and fast
    python region_map.py --cut 0.003           # replot with a different cut (uses cached .npz)
    python region_map.py --recompute           # ignore cached .npz
Outputs: region_plane_<A|B>.{npz,png}, region_line_<A|B>.{npz,png}
Not included: limit-cycle confirmation, basins, the finite-n chain. This is the closure's fixed-point map.
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from ode_mapper import analyze_draw   # <-- your module name

KEYS = ["s_c0", "s_c1", "s_d0", "s_d1"]
LABEL = {"s_c0": r"$s_{c,0}$", "s_c1": r"$s_{c,1}$", "s_d0": r"$s_{d,0}$", "s_d1": r"$s_{d,1}$"}
BETA_CAP = 1e4            # hopf_intervals scans up to min(30*beta_c, BETA_CAP)

SLICES = {
    "A": dict(name="A: bistability (base = S2 at rho=1)",
              base=dict(s_c0=0.0056, s_c1=0.0412, s_d0=0.1424, s_d1=0.0291),
              x="s_c0", xr=(1e-4, 1.0), y="s_d0", yr=(1e-3, 10.0),
              line="s_d0", line_range=(1e-3, 10.0), ref181=True),
    "B": dict(name="B: Hopf (base = S4 at rho=1)",
              base=dict(s_c0=0.03528, s_c1=0.00819, s_d0=0.00189, s_d1=2.6309),
              x="s_c0", xr=(1e-4, 1.0), y="s_d1", yr=(0.1, 100.0),
              line="s_d1", line_range=(0.1, 100.0), ref181=False),
}

CLASS_NAMES = ["forward only", "marginal backward", "bistable", "Hopf", "bistable + Hopf"]
CLASS_COLORS = ["#EDEDED", "#CFE3F2", "#0072B2", "#009E73", "#CC79A7"]

FIELDS = ["ok", "backward", "rel_width", "beta_c", "beta_sn", "hopf", "hopf_ok",
          "hopf_lo", "hopf_hi", "n_hopf", "cap_hit"]


# ----------------------------------------------------------------------------
# computing
# ----------------------------------------------------------------------------
def eval_cell(args):
    idx, th = args
    out = {f: np.nan for f in FIELDS}
    out.update(ok=0.0, backward=0.0, hopf=0.0, hopf_ok=0.0, cap_hit=0.0, n_hopf=0.0)
    try:
        r = analyze_draw(th, rho=1.0)
        hi = r["hopf_intervals"]
        out.update(ok=1.0, backward=float(bool(r["backward"])), rel_width=float(r["rel_width"]),
                   beta_c=float(r["beta_c"]), beta_sn=float(r["beta_sn"]),
                   hopf=float(len(hi) > 0), n_hopf=float(len(hi)),
                   cap_hit=float(30 * float(r["beta_c"]) > BETA_CAP))
        if hi:
            lo, hi_, lo_ok, hi_ok = hi[0]
            out.update(hopf_lo=float(lo), hopf_hi=float(hi_), hopf_ok=float(bool(lo_ok) and bool(hi_ok)))
    except Exception:
        pass                                   # cell stays ok = 0 and is masked in the plots
    return idx, out


def run_cells(thetas, jobs):
    N = len(thetas)
    res = {f: np.full(N, np.nan) for f in FIELDS}
    t0 = time.time()
    step = max(1, N // 10)
    with Pool(jobs) as pool:
        for k, (i, out) in enumerate(pool.imap_unordered(eval_cell, list(enumerate(thetas)), chunksize=8), 1):
            for f in FIELDS:
                res[f][i] = out[f]
            if k % step == 0:
                print(f"    {k}/{N} cells ({time.time() - t0:.0f} s)", flush=True)
    return res


def theta(base, **over):
    p = dict(base)
    p.update(over)
    return tuple(p[k] for k in KEYS)


def plane_data(key, n, jobs, recompute, outdir):
    sl = SLICES[key]
    path = os.path.join(outdir, f"region_plane_{key}.npz")
    if os.path.exists(path) and not recompute:
        z = np.load(path)
        if int(z["n"]) == n:
            print(f"  loaded {path}")
            return {k: z[k] for k in z.files}
    xs, ys = np.geomspace(*sl["xr"], n), np.geomspace(*sl["yr"], n)
    thetas = [theta(sl["base"], **{sl["x"]: xv, sl["y"]: yv}) for yv in ys for xv in xs]
    print(f"  computing plane {key}: {n}x{n} cells")
    res = run_cells(thetas, jobs)
    data = {f: res[f].reshape(n, n) for f in FIELDS}          # data[f][j, i]: j along y, i along x
    data.update(xs=xs, ys=ys, n=np.array(n))
    np.savez(path, **data)
    return data


def line_data(key, nline, jobs, recompute, outdir):
    sl = SLICES[key]
    path = os.path.join(outdir, f"region_line_{key}.npz")
    if os.path.exists(path) and not recompute:
        z = np.load(path)
        if int(z["n"]) == nline:
            print(f"  loaded {path}")
            return {k: z[k] for k in z.files}
    ps = np.geomspace(*sl["line_range"], nline)
    thetas = [theta(sl["base"], **{sl["line"]: pv}) for pv in ps]
    print(f"  computing line {key}: {nline} points along {sl['line']}")
    res = run_cells(thetas, jobs)
    data = dict(res)
    data.update(ps=ps, n=np.array(nline))
    np.savez(path, **data)
    return data


# ----------------------------------------------------------------------------
# plotting
# ----------------------------------------------------------------------------
def classify(d, cut):
    ok = d["ok"] > 0.5
    back = d["backward"] > 0.5
    wide = back & (d["rel_width"] > cut)
    marg = back & ~wide
    hopf = d["hopf"] > 0.5
    cls = np.zeros(ok.shape, int)
    cls[marg] = 1
    cls[wide] = 2
    cls[hopf & ~wide] = 3
    cls[hopf & wide] = 4
    unc = ((d["cap_hit"] > 0.5) | (hopf & ~(d["hopf_ok"] > 0.5))) & ok
    return np.ma.masked_where(~ok, cls), unc, ok


def subtitle(sl):
    fixed = ", ".join(f"{k} = {sl['base'][k]:g}" for k in KEYS if k not in (sl["x"], sl["y"]))
    return f"{sl['name']}\nfixed: {fixed}   (rho = 1)"


def plot_plane(key, d, cut, outdir):
    sl = SLICES[key]
    cls, unc, ok = classify(d, cut)
    xs, ys = d["xs"], d["ys"]
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    cmap = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, len(CLASS_COLORS), 1.0), cmap.N)
    ax.pcolormesh(xs, ys, cls, cmap=cmap, norm=norm, shading="nearest")
    if unc.any():
        plt.rcParams["hatch.linewidth"] = 0.6
        X, Y = np.meshgrid(xs, ys)
        ax.contourf(X, Y, unc.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    handles = []
    present = np.unique(cls.compressed())
    for c in present:
        handles.append(Patch(facecolor=CLASS_COLORS[c], edgecolor="gray", label=CLASS_NAMES[c]))
    if unc.any():
        handles.append(Patch(facecolor="white", edgecolor="gray", hatch="////", label="uncertain (cap hit / unverified Hopf)"))
    base = sl["base"]
    ax.plot(base[sl["x"]], base[sl["y"]], ls="", marker="*", ms=15, mfc="white", mec="black")
    handles.append(plt.Line2D([], [], ls="", marker="*", ms=12, mfc="white", mec="black", label="base point"))
    if sl.get("ref181"):
        ax.plot(xs, 1.81 * xs, "k--", lw=1)
        ax.axvline(base["s_c1"], color="k", ls=":", lw=1)
        handles.append(plt.Line2D([], [], color="k", ls="--", label=r"$s_{d,0}=1.81\,s_{c,0}$"))
        handles.append(plt.Line2D([], [], color="k", ls=":", label=r"$s_{c,0}=s_{c,1}$ (1.81 claim: right of this line)"))
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_xlabel(LABEL[sl["x"]])
    ax.set_ylabel(LABEL[sl["y"]])
    ax.set_title(subtitle(sl) + f"\nbistable = window > {cut:g} of beta_c", fontsize=9)
    ax.legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    path = os.path.join(outdir, f"region_plane_{key}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    tot = ok.sum()
    print(f"  plane {key}: saved {path}")
    print(f"    cells ok {int(tot)}/{ok.size} | hatched (uncertain) {int(unc.sum())}")
    for c in present:
        print(f"    {CLASS_NAMES[c]:20s} {np.mean(cls.compressed() == c):6.1%}")


def plot_line(key, d, cut, outdir):
    sl = SLICES[key]
    p = d["ps"]
    ok = d["ok"] > 0.5
    back = (d["backward"] > 0.5) & ok & ~np.isnan(d["beta_sn"])
    wide = back & (d["rel_width"] > cut)
    hopf = (d["hopf"] > 0.5) & ok & ~np.isnan(d["hopf_lo"])
    bc, bsn = d["beta_c"], d["beta_sn"]
    lo, hi = d["hopf_lo"], d["hopf_hi"]

    fin = np.concatenate([bc[ok & np.isfinite(bc)], hi[hopf]])
    ymin, ymax = 1.0, min(BETA_CAP, 1.4 * np.nanmax(fin)) if fin.size else 10.0
    bc0 = np.where(ok & np.isfinite(bc), bc, np.nan)
    floor = np.where(back, bsn, bc0)

    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    ax.set_xscale("log")
    ax.set_yscale("log")
    g = np.isfinite(floor)
    ax.fill_between(p, ymin, np.where(g, floor, ymin), where=g, color="#EDEDED", lw=0)
    ax.fill_between(p, np.where(back, bsn, ymin), np.where(back, bc0, ymin), where=back, color="#CFE3F2", lw=0)
    ax.fill_between(p, np.where(wide, bsn, ymin), np.where(wide, bc0, ymin), where=wide, color="#0072B2", alpha=0.55, lw=0)
    gb = np.isfinite(bc0)
    ax.fill_between(p, np.where(gb, bc0, ymax), ymax, where=gb, color="#FFF4D6", lw=0)
    ax.fill_between(p, np.where(hopf, lo, ymin), np.where(hopf, hi, ymin), where=hopf, color="#009E73", alpha=0.5, lw=0)
    ax.plot(p, bc0, "k-", lw=1.4)
    ax.plot(p, np.where(back, bsn, np.nan), "k--", lw=1.2)
    ax.plot(p, np.where(hopf, lo, np.nan), color="#00674d", ls=":", lw=1.4)
    ax.plot(p, np.where(hopf, hi, np.nan), color="#00674d", ls=":", lw=1.4)
    ax.axvline(sl["base"][sl["line"]], color="gray", lw=0.8, ls="-.")

    handles = [Patch(facecolor="#EDEDED", edgecolor="gray", label="disease-free only"),
               Patch(facecolor="#CFE3F2", edgecolor="gray", label="bistable, narrow (window <= cut)"),
               Patch(facecolor="#0072B2", alpha=0.55, label="bistable (window > cut)"),
               Patch(facecolor="#FFF4D6", edgecolor="gray", label="stable endemic only"),
               Patch(facecolor="#009E73", alpha=0.5, label="Hopf: unstable focus"),
               plt.Line2D([], [], color="k", ls="-", label=r"$\beta_c$ (transcritical)"),
               plt.Line2D([], [], color="k", ls="--", label=r"$\beta_{sn}$ (saddle-node)"),
               plt.Line2D([], [], color="#00674d", ls=":", label="Hopf edges"),
               plt.Line2D([], [], color="gray", ls="-.", label="base value")]
    ax.set_xlim(p[0], p[-1])
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(LABEL[sl["line"]])
    ax.set_ylabel(r"$\beta/\gamma$")
    fixed = ", ".join(f"{k} = {sl['base'][k]:g}" for k in KEYS if k != sl["line"])
    ax.set_title(f"{sl['name']}: vary {sl['line']}\nfixed: {fixed}   (rho = 1)", fontsize=9)
    ax.legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    path = os.path.join(outdir, f"region_line_{key}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  line {key}: saved {path} | points ok {int(ok.sum())}/{ok.size}, "
          f"backward {int(back.sum())}, Hopf {int(hopf.sum())}, "
          f"cap-hit {int((d['cap_hit'] > 0.5).sum())}, >1 Hopf interval {int((d['n_hopf'] > 1).sum())}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", choices=["A", "B", "both"], default="both")
    ap.add_argument("--what", choices=["plane", "line", "both"], default="both")
    ap.add_argument("--n", type=int, default=60, help="plane grid is n x n")
    ap.add_argument("--nline", type=int, default=200)
    ap.add_argument("--cut", type=float, default=0.01, help="bistable if window/beta_c > cut (plot-time only)")
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    keys = ["A", "B"] if a.slice == "both" else [a.slice]
    for k in keys:
        if a.what in ("plane", "both"):
            plot_plane(k, plane_data(k, a.n, a.jobs, a.recompute, a.outdir), a.cut, a.outdir)
        if a.what in ("line", "both"):
            plot_line(k, line_data(k, a.nline, a.jobs, a.recompute, a.outdir), a.cut, a.outdir)


if __name__ == "__main__":
    main()