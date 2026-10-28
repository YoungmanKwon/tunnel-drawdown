"""
Loading-type factor for a general circumferential mode n (Appendix A.2).

Far field derived from the Airy function  phi = A r^n cos(n theta),  n >= 2, acting on an unlined
circular opening of radius a.  The traction-free opening adds
    phi_d = A a^(2n-2) [ (n-1) a^2 r^(-n) - n r^(2-n) ] cos(n theta).
With kappa = 3 - 4 nu (plane strain), the displacements at r = a are
    2G (u_r, u_t)^ff = n A a^(n-1) (-cos, sin),     2G (u_r, u_t)^d = kappa n A a^(n-1) (-cos, sin),
so external loading (ff + d) imposes (1 + 1/kappa) times the excavation-loading displacement (d)
in both components, i.e. lambda = 4(1-nu)/(3-4nu), for every n.

For phi = A r^(n+2) cos(n theta) the radial and tangential ratios are
    n (kappa+1) / ((n+1) kappa - 1)   and   (n+2)(kappa+1) / ((n+1) kappa + 1),
which differ from lambda and from each other.

Displacements of each Michell term are derived from Hooke's law for n = 2..8 and checked
against the closed forms used below; the traction-free conditions and the displacement ratio are
then solved with n symbolic.  The r^(n+2) case is evaluated for n = 2..8.
"""
import sympy as sp

r, th, G, A = sp.symbols("r theta G A", positive=True)
n = sp.Symbol("n", positive=True, integer=True)
nu = sp.Symbol("nu")
kappa = 3 - 4 * nu


def stresses(phi):
    srr = sp.diff(phi, r) / r + sp.diff(phi, th, 2) / r**2
    stt = sp.diff(phi, r, 2)
    srt = -sp.diff(sp.diff(phi, th) / r, r)
    return srr, stt, srt


def displacement(power, nv):
    """u_r = a r^(power-1) cos(n th), u_t = b r^(power-1) sin(n th) for phi = r^power cos(n th)."""
    a, b = sp.symbols("a b")
    p = power - 1
    ur, ut = a * r**p * sp.cos(nv * th) / (2 * G), b * r**p * sp.sin(nv * th) / (2 * G)
    err = sp.diff(ur, r); ett = ur / r + sp.diff(ut, th) / r
    ert = (sp.diff(ur, th) / r + sp.diff(ut, r) - ut / r) / 2
    lam = 2 * G * nu / (1 - 2 * nu); tr = err + ett
    s_ = (lam * tr + 2 * G * err, lam * tr + 2 * G * ett, 2 * G * ert)
    t_ = stresses(r**power * sp.cos(nv * th))
    eqs = [sp.simplify((s_[i] - t_[i]) / (sp.cos(nv * th) if i < 2 else sp.sin(nv * th)) / r**(power - 2))
           for i in range(3)]
    sol = sp.solve(eqs, [a, b], dict=True)
    assert len(sol) == 1, (power, nv, sol)
    return sp.simplify(sol[0][a]), sp.simplify(sol[0][b])


def ratios(ff_power, nv):
    """(radial, tangential) ratio of external- to excavation-loading displacement at r = 1."""
    B, C = sp.symbols("B C")
    phis = {"ff": r**ff_power, "B": r**(-nv), "C": r**(2 - nv)}
    s_ff, s_B, s_C = (stresses(f * sp.cos(nv * th)) for f in phis.values())
    eqs = [sp.simplify((s_ff[0] + B * s_B[0] + C * s_C[0]).subs(r, 1) / sp.cos(nv * th)),
           sp.simplify((s_ff[2] + B * s_B[2] + C * s_C[2]).subs(r, 1) / sp.sin(nv * th))]
    sol = sp.solve(eqs, [B, C], dict=True)[0]
    dff, dB, dC = displacement(ff_power, nv), displacement(-nv, nv), displacement(2 - nv, nv)
    ud = [sol[B] * dB[i] + sol[C] * dC[i] for i in (0, 1)]
    return [sp.simplify((dff[i] + ud[i]) / ud[i]) for i in (0, 1)]


def general_n_proof():
    """Closed-form Michell displacements (2G u_r, 2G u_t coefficients) and the ratio for symbolic n."""
    k = sp.Symbol("kappa")
    coef = {"pos": (-n, n), "neg": (n, n), "two_m": (k + n - 1, n - 1 - k)}
    for nv in range(2, 9):     # the closed forms agree with Hooke's law
        for key, pw in (("pos", nv), ("neg", -nv), ("two_m", 2 - nv)):
            a, b = displacement(pw, nv)
            a, b = sp.simplify(a.subs(nu, (3 - k) / 4)), sp.simplify(b.subs(nu, (3 - k) / 4))
            assert sp.simplify(a - coef[key][0].subs(n, nv)) == 0 and sp.simplify(b - coef[key][1].subs(n, nv)) == 0
    B, C = sp.symbols("B C")
    srr = lambda q: q - n**2                    # sigma_rr / (r^(q-2) cos)  for phi = r^q cos(n th)
    srt = lambda q: n * (q - 1)                 # sigma_rt / (r^(q-2) sin)
    sol = sp.solve([srr(n) + B * srr(-n) + C * srr(2 - n), srt(n) + B * srt(-n) + C * srt(2 - n)], [B, C])
    assert sp.simplify(sol[B] - (n - 1)) == 0 and sp.simplify(sol[C] + n) == 0
    ud = [sol[B] * coef["neg"][i] + sol[C] * coef["two_m"][i] for i in (0, 1)]
    ratio = [sp.simplify((coef["pos"][i] + ud[i]) / ud[i]) for i in (0, 1)]
    assert all(sp.simplify(x - (1 + 1 / k)) == 0 for x in ratio), ratio
    return ratio


if __name__ == "__main__":
    print("general n: external/excavation =", general_n_proof(), " (= 1 + 1/kappa = 4(1-nu)/(3-4nu))")
    lam = sp.simplify(4 * (1 - nu) / (3 - 4 * nu))
    for nv in range(2, 9):
        rr, rt = ratios(nv, nv)
        assert sp.simplify(rr - lam) == 0 and sp.simplify(rt - lam) == 0, (nv, rr, rt)
    print("phi ~ r^n cos(n theta): external/excavation = 4(1-nu)/(3-4nu) in both components, n = 2..8")
    k = sp.Symbol("kappa")
    for nv in range(2, 9):
        rr, rt = ratios(nv + 2, nv)
        rr, rt = sp.simplify(rr.subs(nu, (3 - k) / 4)), sp.simplify(rt.subs(nu, (3 - k) / 4))
        assert sp.simplify(rr - nv * (k + 1) / ((nv + 1) * k - 1)) == 0
        assert sp.simplify(rt - (nv + 2) * (k + 1) / ((nv + 1) * k + 1)) == 0
        print(f"phi ~ r^(n+2) cos(n theta), n = {nv}: radial {rr}, tangential {rt}")
