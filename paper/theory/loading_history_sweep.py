"""
Direct comparison of external and excavation loading for the same ring (reviewer request).

For each lining, the exact thick ring is solved twice under otherwise identical conditions:
  external   -- ring and ground stress-free before the far field is applied
  excavation -- ground carries the far field before the ring is installed
for modes n = 2 and 3, bonded and full-slip interfaces, and two far-field terms:
  r^n      Airy term (uniform deviator for n = 2, linear depth gradient for n = 3)
  r^(n+2)  Airy term (more rapidly varying far field)
Ratios T_ext/T_exc and M_ext/M_exc are reported divided by lambda = 4(1-nu)/(3-4nu).

Also reported: the published thin-shell excavation solution (Einstein & Schwartz 1979) multiplied
by lambda, compared with the exact external-loading ring, to show where the thin-shell pair
stops being adequate (thick linings).

Output: loading_history_sweep.json
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ring_farfield_check import ring_forces
from interface_compare import solve_mode

NU_S, NU_L, E_L, R = 0.34, 0.15, 25e9, 5.0
LAM = 4 * (1 - NU_S) / (3 - 4 * NU_S)

# linings: thickness sweep at the reference ground, plus ground-stiffness sweep at t/R = 0.1
LININGS = [dict(E_s=48e6, t=tR * R) for tR in (0.0125, 0.025, 0.05, 0.10, 0.20)] + \
          [dict(E_s=Es, t=0.5) for Es in (8e6, 200e6)]


def CF(E_s, t, nu_s=NU_S):
    I = t**3 / 12
    C = E_s * R * (1 - NU_L**2) / (E_L * t * (1 - nu_s**2))
    F = E_s * R**3 * (1 - NU_L**2) / (E_L * I * (1 - nu_s**2))
    return C, F


def es_thin(C, F, v):
    """Einstein & Schwartz (1979) excavation thin shell, ovalizing amplitudes per s."""
    beta = ((6 + F) * C * (1 - v) + 2 * F * v) / (3 * F + 3 * C + 2 * C * F * (1 - v))
    b2 = C * (1 - v) / (2 * (C * (1 - v) + 4 * v - 6 * beta - 3 * beta * C * (1 - v)))
    a2 = beta * b2
    a2fs = (F + 6) * (1 - v) / (2 * F * (1 - v) + 6 * (5 - 6 * v))
    return dict(bonded=(1 + 2 * a2, (1 - 2 * a2 + 2 * b2) / 2), smooth=(1 - 2 * a2fs, 1 - 2 * a2fs))


def main():
    out = dict(lambda_=LAM, nu_s=NU_S, rows=[])
    for lin in LININGS:
        C, F = CF(lin["E_s"], lin["t"])
        thin = es_thin(C, F, NU_S)
        for itf in ("bonded", "smooth"):
            for n in (2, 3):
                for term in (0, 1):
                    kw = dict(E_s=lin["E_s"], nu_s=NU_S, E_l=E_L, nu_l=NU_L, R=R, t=lin["t"])
                    Te, Me = ring_forces(n, term, itf, "external", **kw)
                    Tx, Mx = ring_forces(n, term, itf, "excavation", **kw)
                    row = dict(E_s=lin["E_s"], t=lin["t"], tR=lin["t"] / R, C=C, F=F, interface=itf,
                               n=n, farfield="r^n" if term == 0 else "r^(n+2)",
                               T_ext=Te, M_ext=Me, T_exc=Tx, M_exc=Mx,
                               rT=Te / Tx / LAM, rM=Me / Mx / LAM)
                    if n == 2 and term == 0:
                        # exact external ring for unit deviator s = 1 (thrust as magnitude)
                        Ts, Ms = solve_mode(2, lin["E_s"], NU_S, E_L, NU_L, R - lin["t"] / 2,
                                            R + lin["t"] / 2, 1.0, itf, "external")
                        tT, tM = thin[itf]
                        row.update(T_ext_sR=abs(Ts) / R, M_ext_sR2=abs(Ms) / R**2,
                                   thin_exc_T=tT, thin_exc_M=tM,
                                   err_thinlam_T=LAM * tT * R / abs(Ts) - 1,
                                   err_thinlam_M=LAM * tM * R**2 / abs(Ms) - 1)
                    out["rows"].append(row)
                    print(f"t/R={lin['t']/R:6.4f} E={lin['E_s']/1e6:5.0f} F={F:9.1f} {itf:6s} n={n} "
                          f"{row['farfield']:7s} T/lam={row['rT']:.6f} M/lam={row['rM']:.6f}", flush=True)
    Path(__file__).with_name("loading_history_sweep.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
