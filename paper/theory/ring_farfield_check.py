"""
Ring forces under external and excavation loading for the two regular far-field terms of mode n:
  Airy r^n      (displacement ~ r^(n-1)):  ratio = 4(1-nu)/(3-4nu) exactly  (Proposition 3)
  Airy r^(n+2)  (displacement ~ r^(n+1)):  no common factor
Exact thick ring (reference lining: E = 48 MPa, nu' = 0.34, E_l = 25 GPa, nu_l = 0.15, R = 5 m,
t = 0.25 m), bonded and full-slip interfaces, n = 2 and 3.  Prints (ratio / lambda) for T_n and M_n.
"""
import sys
from pathlib import Path
import sympy as sp

sys.path.insert(0, str(Path(__file__).parent))
from exact_ring import r, G, nu
from n3_ring import general_n


def ring_forces(n, term, interface, loading, E_s=48e6, nu_s=0.34, E_l=25e9, nu_l=0.15, R=5.0, t=0.25):
    Ri, Ro = R - t / 2, R + t / 2
    Gs, Gl = E_s / (2 * (1 + nu_s)), E_l / (2 * (1 + nu_l))
    L, M_ = general_n(n, "L", odd=(n % 2 == 1)), general_n(n, "M", odd=(n % 2 == 1))
    subL, subM = {G: Gl, nu: nu_l}, {G: Gs, nu: nu_s}
    aL, aM = L["a"], M_["a"]
    fr, ft = L["fr"], L["ft"]
    keep, other = aM[term], aM[1 - term]            # term 0: r^(n-1) displacement, 1: r^(n+1)
    sM = {k: M_[k].subs(subM) for k in ("s_rr", "s_rt", "ur", "ut")}
    if loading == "excavation":
        for k in ("ur", "ut"):
            sM[k] = sM[k].subs(keep, 0)
    at = lambda e, x: e.subs(r, x)
    eqs = [sp.simplify(at(L["s_rr"].subs(subL), Ri) / fr), sp.simplify(at(L["s_rt"].subs(subL), Ri) / ft),
           sp.simplify(at(L["s_rr"].subs(subL) - sM["s_rr"], Ro) / fr),
           sp.simplify(at(L["ur"].subs(subL) - sM["ur"], Ro) / fr)]
    if interface == "bonded":
        eqs += [sp.simplify(at(L["s_rt"].subs(subL) - sM["s_rt"], Ro) / ft),
                sp.simplify(at(L["ut"].subs(subL) - sM["ut"], Ro) / ft)]
    else:
        eqs += [sp.simplify(at(L["s_rt"].subs(subL), Ro) / ft), sp.simplify(at(sM["s_rt"], Ro) / ft)]
    eqs += [keep - 1.0, other]
    sol = sp.solve(eqs, list(aL) + list(aM), dict=True)[0]
    stt = sp.simplify(L["s_tt"].subs(subL).subs(sol) / fr)
    return float(-sp.integrate(stt, (r, Ri, Ro))), float(sp.integrate(stt * (r - R), (r, Ri, Ro)))


if __name__ == "__main__":
    lam = 4 * (1 - 0.34) / (3 - 4 * 0.34)
    for n in (2, 3):
        for term, name in ((0, "Airy r^n    "), (1, "Airy r^(n+2)")):
            for itf in ("bonded", "smooth"):
                Te, Me = ring_forces(n, term, itf, "external")
                Tx, Mx = ring_forces(n, term, itf, "excavation")
                print(f"n={n} {name} {itf:6s}  T ratio/lambda = {Te / Tx / lam:.4f}   M ratio/lambda = {Me / Mx / lam:.4f}")
