import numpy as np, pandas as pd
from scripts.ode_analysis.ode_mapper import endemic_roots, beta_c, poly_coeffs

d = pd.read_csv("sweep.csv")
bad = d[d.backward != d.backward_C_test]
print(bad[["draw_id", "s_c0", "s_c1", "s_d0", "s_d1", "beta_c",
           "backward", "backward_C_test", "beta_sn", "window_width"]].to_string())

for _, r in bad.iterrows():
    th = (r.s_c0, r.s_c1, r.s_d0, r.s_d1)
    bc = beta_c(th)
    C = poly_coeffs(bc, th)[2]
    print(f"\ndraw {int(r.draw_id)}: backward={r.backward}, C-test={r.backward_C_test}, "
          f"beta_c={bc:.4g}, C(beta_c)={C:.3e}")
    for f in [0.5, 0.8, 0.95, 0.99, 0.999, 0.9999, 1.0001]:
        n = endemic_roots(bc * f, th).shape[0]
        print(f"   beta = {f:6.4f} * beta_c -> {n} endemic root(s)")


from scripts.ode_analysis.ode_mapper import analyze_draw
for _, r in bad.iterrows():
    a = analyze_draw((r.s_c0, r.s_c1, r.s_d0, r.s_d1))
    print(int(r.draw_id), "beta_sn:", a["beta_sn"], "rel_width:", a["rel_width"])