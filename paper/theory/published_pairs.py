"""
Published thin-shell solutions under the two loading histories, in one notation.

Excavation loading : Einstein & Schwartz (1979), as transcribed by Carranza-Torres et al. (2013,
                     Eqs. 143-164); the term restored by Carranza-Torres et al. affects only the
                     uniform (n = 0) moment, not the ovalizing terms used here.
External loading   : Hoeg (1968) bonded (manuscript Eqs. 10-12, A.5-A.7) and the inextensional
                     full-slip shell (manuscript Eq. 13; Wang 1993, Peck et al. 1972).
Both use C = E R (1-nu_l^2) / (E_l t (1-nu^2)),  F = E R^3 (1-nu_l^2) / (E_l I (1-nu^2)).
Ovalizing amplitudes are normalised by s = (sigma_v - sigma_h)/2:  T2/(sR), M2/(sR^2).

Prints the external/excavation ratios divided by lambda = 4(1-nu)/(3-4nu) symbolically and over
a grid of C, F, nu.
"""
import sympy as sp
import numpy as np

C, F, v = sp.symbols("C F nu", positive=True)
lam = 4 * (1 - v) / (3 - 4 * v)

# ---- Einstein & Schwartz (1979), excavation loading
beta = ((6 + F) * C * (1 - v) + 2 * F * v) / (3 * F + 3 * C + 2 * C * F * (1 - v))
b2 = C * (1 - v) / (2 * (C * (1 - v) + 4 * v - 6 * beta - 3 * beta * C * (1 - v)))
a2 = beta * b2
ES_ns_T = 1 + 2 * a2                      # T2/(sR)    no slip
ES_ns_M = (1 - 2 * a2 + 2 * b2) / 2       # M2/(sR^2)  no slip
a2fs = (F + 6) * (1 - v) / (2 * F * (1 - v) + 6 * (5 - 6 * v))
ES_fs_T = 1 - 2 * a2fs                    # full slip
ES_fs_M = 1 - 2 * a2fs

# ---- external loading
N2 = (1 - v)**2 * C + (1 - v) - 3 / F * ((1 - v) * C + 4)
D2 = (1 - v)**2 * C + (1 - v) * (3 - 2 * v) + 3 / F * ((1 - v) * (5 - 6 * v) * C + 4 * (3 - 4 * v))
C2 = -2 * N2 / D2
C3 = ((1 - v) * C - 2 - C2 * ((1 - v) * C + 4 * v)) / (3 * ((1 - v) * C + 2))
H_T = 1 - C3
H_M = (1 + C2 + C3) / 2
S_M = 12 * (1 - v) / ((1 - v) * F + 3 * (5 - 6 * v))
S_T = S_M

pairs = {"no slip, thrust": (H_T, ES_ns_T), "no slip, moment": (H_M, ES_ns_M),
         "full slip, thrust": (S_T, ES_fs_T), "full slip, moment": (S_M, ES_fs_M)}

if __name__ == "__main__":
    for name, (ext, exc) in pairs.items():
        r = sp.simplify(sp.together(ext / exc / lam))
        print(f"{name:18s} (external/excavation)/lambda = {sp.factor(r)}")
    print()
    f = {k: sp.lambdify((C, F, v), (e / x / lam), "numpy") for k, (e, x) in pairs.items()}
    for nu in (0.25, 0.34, 0.45):
        for Fv, Cv in ((0.0, 0.0), (4.2, 0.05), (25, 0.02), (204, 0.042), (1630, 0.02), (1e5, 0.005)):
            Fv_ = max(Fv, 1e-9); Cv_ = max(Cv, 1e-9)
            vals = "  ".join(f"{k.split(',')[0][:2]}{k.split(',')[1][1]}={float(fn(Cv_, Fv_, nu)):.4f}" for k, fn in f.items())
            print(f"nu={nu} F={Fv:<7g} C={Cv:<6g} {vals}")
