"""Bifurcation diagrams of the closed mean-field ODE: endemic fixed points q*(beta).

Three archetypes, each with its own rho and the raw s's from the recap:
    S1  forward transcritical              rho = 1,    s = (0.95, 0.05, 0.05, 0.95)
    S2  backward (bistable window)         rho = 0.1,  s = (0.056, 0.412, 1.424, 0.291)
    S4  Hopf bubble + limit cycle          rho = 0.63, s = (0.056, 0.013, 0.003, 4.176)

Usage (same folder as ode_mapper.py):
    python bifurcation_diagram.py              # all three panels, with the S4 limit-cycle envelope
    python bifurcation_diagram.py --no-cycles  # skip the ODE integrations (a few seconds instead of ~1 min)
Output: bifurcation_diagrams.png, and a table of the transitions printed to the terminal.

Reading the plot:
    blue   = stable endemic fixed point           (solid)
    red    = unstable saddle (real leading eigenvalue)
    green  = unstable focus (complex leading pair, i.e. inside the Hopf window)
    q = 0  = disease-free state: solid where stable (beta < beta_c), dashed where unstable
    black dots (S4 only) = min / max of q on the limit cycle, from integrating the ODE
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.ode_analysis.ode_mapper import endemic_roots, beta_c, jac, integrate, analyze_draw   # <-- your module name

CASES = [
    dict(name="S1: forward", th=(0.95, 0.05, 0.05, 0.95), rho=1.0, bmax=6.0),
    dict(name="S2: backward (bistable window)", th=(0.056, 0.412, 1.424, 0.291), rho=0.1, bmax=6.0),
    dict(name="S4: Hopf bubble", th=(0.056, 0.013, 0.003, 4.176), rho=0.63, bmax=30.0),
]
COL = dict(stable="#0072B2", saddle="#D55E00", focus="#009E73")


def classify_point(x, beta, th, rho):
    ev = np.linalg.eigvals(jac(x, beta, th, rho=rho))
    lead = ev[np.argmax(ev.real)]
    if lead.real < 0:
        return "stable"
    return "focus" if abs(lead.imag) > 1e-9 else "saddle"


def branch_points(th, rho, betas):
    """All physical endemic fixed points on a beta grid: list of (beta, q, kind)."""
    pts = []
    for b in betas:
        for x in endemic_roots(b, th, rho=rho):
            pts.append((b, x[0], classify_point(x, b, th, rho)))
    return pts


def cycle_envelope(th, rho, lo, hi, n=25, t_max=3000.0):
    """Late-time min/max of q when integrating from the unstable focus, for betas inside the Hopf window.
    The outer 10% of the window is skipped (growth is too slow there to converge)."""
    out = []
    for b in np.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), n):
        xe = None
        for x in endemic_roots(b, th, rho=rho):
            if classify_point(x, b, th, rho) == "focus":
                xe = x
                break
        if xe is None:
            continue
        t, X = integrate(xe + np.array([1e-3, 0, 0, 0]), b, th, rho=rho, t_max=t_max)
        if t[-1] < t_max - 1:                       # went extinct
            continue
        q = X[t > t_max / 2, 0]
        out.append((b, q.min(), q.max()))
    return out


def beta_grid_for(info, bmax):
    """Linear grid plus extra points packed around each transition so branch ends are drawn accurately."""
    g = [np.linspace(1.001, bmax, 500)]
    marks = [info["beta_c"]]
    if info["backward"]:
        marks.append(info["beta_sn"])
    for lo, hi, *_ in info["hopf_intervals"]:
        marks += [lo, hi]
    for m in marks:
        if 1.001 < m < bmax:
            g.append(m * (1 + np.linspace(-0.03, 0.03, 61)))
    g = np.unique(np.concatenate(g))
    return g[(g > 1.0005) & (g <= bmax)]


def draw_panel(ax, case, cycles):
    th, rho, bmax = case["th"], case["rho"], case["bmax"]
    info = analyze_draw(th, rho=rho)
    bc = info["beta_c"]

    # shaded regions
    if info["backward"] and not np.isnan(info["beta_sn"]):
        ax.axvspan(info["beta_sn"], bc, color="#0072B2", alpha=0.10, lw=0)
    for lo, hi, *_ in info["hopf_intervals"]:
        ax.axvspan(lo, hi, color="#009E73", alpha=0.12, lw=0)

    # disease-free state
    ax.hlines(0, 1.0, min(bc, bmax), color=COL["stable"], lw=2.2)
    ax.hlines(0, bc, bmax, color=COL["saddle"], lw=1.6, linestyles="dashed")

    # endemic branches
    pts = branch_points(th, rho, beta_grid_for(info, bmax))
    for kind, label in [("stable", "stable endemic"), ("saddle", "unstable (saddle)"), ("focus", "unstable focus")]:
        sel = [(b, q) for b, q, k in pts if k == kind]
        if sel:
            b, q = zip(*sel)
            ax.plot(b, q, ".", ms=2.5, color=COL[kind], label=label)

    # limit-cycle envelope
    if cycles and info["hopf_intervals"]:
        lo, hi = info["hopf_intervals"][0][:2]
        env = cycle_envelope(th, rho, lo, hi)
        if env:
            b, qmin, qmax = zip(*env)
            ax.plot(b, qmin, "ko", ms=3, label="limit cycle (min / max q)")
            ax.plot(b, qmax, "ko", ms=3)

    # transition markers
    ax.axvline(bc, color="gray", lw=0.8, ls=":")
    ax.set_title(f"{case['name']}\n(rho = {rho:g}, s = {th})", fontsize=9)
    ax.set_xlabel(r"$\beta/\gamma$")
    ax.set_xlim(1.0, bmax)
    ax.set_ylim(-0.02, None)
    return info


def main(cycles=True):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    infos = []
    for ax, case in zip(axes, CASES):
        infos.append(draw_panel(ax, case, cycles))
    axes[0].set_ylabel(r"fixed-point infected fraction $q^*$")
    for ax in axes:
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig("bifurcation_diagrams.png", dpi=150)
    print("saved bifurcation_diagrams.png\n")

    print(f"{'case':36s} {'beta_c':>8s} {'beta_sn':>9s} {'window':>8s}   Hopf interval(s)")
    for case, a in zip(CASES, infos):
        hopf = "; ".join(f"[{lo:.2f}, {hi:.2f}]" for lo, hi, *_ in a["hopf_intervals"]) or "-"
        bsn = f"{a['beta_sn']:.3f}" if a["backward"] else "-"
        win = f"{a['window_width']:.3f}" if a["backward"] else "-"
        print(f"{case['name']:36s} {a['beta_c']:8.3f} {bsn:>9s} {win:>8s}   {hopf}")


if __name__ == "__main__":
    main(cycles="--no-cycles" not in sys.argv)