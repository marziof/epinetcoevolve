

import numpy as np
from scipy.optimize import brentq

RHO, SC0, SC1, SD0, SD1 = 0.63, 0.056, 0.013, 0.003, 4.176
XC0, XC1 = RHO * SC0, RHO * SC1
XD0, XD1 = RHO * SD0, RHO * SD1
SC, SD = XC0 + XC1, XD0 + XD1
P_BASE = XC0 / SC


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
  v1 = 2.0 * (Sc := SC) ** 2 * SD + Sc**2 + 2.0 * Sc * SD + 4.0 * Sc - 4.0 * SD
  v2 = 4.0 * SD - 4.0 * Sc - (Sc**2) * SD
  V = v0 + v1 * q + v2 * (q**2)
  return -V / U


def endemic_jacobian(q):
  beta = closure_f(q)
  pd = 2.0 * q / beta
  pc0 = (2.0 * q / beta + XC0 * ((1.0 - q) ** 2)) / (SC + 2.0 * q / (1.0 - q))
  pc1 = (q**2) * (2.0 / (beta * (1.0 - q)) + XC0) / (2.0 + SC)
  omq = 1.0 - q
  return np.array([
      [-1.0, 0.5 * beta, 0.0, 0.0],
      [
          beta * (pd * pc0 - 0.5 * pd**2) / (omq**2) + 2.0 * XD0 * (1.0 - 2.0 * q),
          beta * (pc0 - pd) / omq - 1.0 - SD,
          beta * pd / omq,
          2.0,
      ],
      [
          -beta * pd * pc0 / (omq**2) - 2.0 * XC0 * omq,
          1.0 - beta * pc0 / omq,
          -beta * pd / omq - SC,
          0.0,
      ],
      [
          0.5 * beta * (pd**2) / (omq**2) + 2.0 * XC0 * q,
          beta * pd / omq,
          0.0,
          -2.0 - SC,
      ],
  ])


def routh_hurwitz_H3(q):
  J = endemic_jacobian(q)
  tr1 = np.trace(J)
  J2 = J @ J
  tr2 = np.trace(J2)
  tr3 = np.trace(J2 @ J)
  c1 = -tr1
  c2 = 0.5 * (tr1**2 - tr2)
  c3 = -(tr1**3 - 3.0 * tr1 * tr2 + 2.0 * tr3) / 6.0
  c4 = np.linalg.det(J)
  H3 = c1 * c2 * c3 - c3**2 - (c1**2) * c4
  omega2 = c3 / c1 if c1 != 0 else -1.0
  return H3, c1, c3, c4, omega2


# Scan q in (0, 0.3) and polish roots of H3(q) = 0
qs = np.linspace(1e-4, 0.30, 2000)
h3_vals = np.array([routh_hurwitz_H3(q)[0] for q in qs])
for i in range(len(qs) - 1):
  if h3_vals[i] * h3_vals[i + 1] < 0:
    q_H = brentq(lambda x: routh_hurwitz_H3(x)[0], qs[i], qs[i + 1])
    _, c1, c3, c4, w2 = routh_hurwitz_H3(q_H)
    if c1 > 0 and c4 > 0 and w2 > 0:
      b_H = closure_f(q_H)
      T_H = 2.0 * np.pi / np.sqrt(w2)
      print(
          f"Hopf root: q_H = {q_H:.6f}, beta_H = {b_H:.6f}, omega = {np.sqrt(w2):.6f}, T_H = {T_H:.4f}"
      )


import numpy as np
from scipy.optimize import brentq
# reuse closure_f, endemic_jacobian, routh_hurwitz_H3 from oscillations_verif.py
#from scripts.ode_analysis.oscillations_verif import closure_f, endemic_jacobian, routh_hurwitz_H3

qs = np.linspace(1e-4, 0.25, 20000)
h3 = np.array([routh_hurwitz_H3(q)[0] for q in qs])
for i in range(len(qs) - 1):
  if h3[i] * h3[i + 1] <= 0:
    q_H = brentq(lambda x: routh_hurwitz_H3(x)[0], qs[i], qs[i + 1])
    J = endemic_jacobian(q_H)
    eigs = np.linalg.eigvals(J)
    print(f"q_H={q_H:.6f}, beta_H={closure_f(q_H):.6f}, eigs={np.round(eigs, 5)}")


import numpy as np
from scipy.optimize import brentq
##from scripts.ode_analysis.oscillations_verif import closure_f, endemic_jacobian


def max_re_eig(q):
  return float(np.max(np.real(np.linalg.eigvals(endemic_jacobian(q)))))


qs = np.linspace(1e-4, 0.25, 2000)
vals = np.array([max_re_eig(q) for q in qs])
for i in range(len(qs) - 1):
  if vals[i] * vals[i + 1] <= 0:
    q_H = brentq(max_re_eig, qs[i], qs[i + 1])
    eigs = np.linalg.eigvals(endemic_jacobian(q_H))
    w = np.max(np.abs(np.imag(eigs)))
    print(
        f"Hopf: q_H={q_H:.6f}, beta_H={closure_f(q_H):.6f}, omega={w:.6f},"
        f" T_H={2*np.pi/w:.4f}"
    )