"""
Finite element check of the loading-history relation (reviewer request): the same lined opening
in an infinite elastic medium is loaded twice under otherwise identical conditions,
  external   -- lining and ground stress-free, far-field stresses then applied,
  excavation -- ground pre-stressed, lining installed, initial stress released at the opening,
for four linings spanning F = 4 to 1600.  Section forces by direct Gauss-point quadrature.
Reports T2_ext/T2_exc and M2_ext/M2_exc divided by lambda = 4(1-nu)/(3-4nu), and the uniform-mode
ratio T0_ext/T0_exc divided by 2(1-nu), the corresponding factor of the uniform mode.
A domain-size check (L/R_o = 12.5, 25, 50) shows the small residual decaying as (R/L)^2.

    python loading_ratio_fe.py      ->  loading_ratio_fe.json
"""
import json, sys
from pathlib import Path
import numpy as np, pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_verif as ev
import thick_ip_check as tic          # patches ev.PRJ to write sigma_ip; provides direct()

NU = 0.34
LAM = 4 * (1 - NU) / (3 - 4 * NU)
base = dict(E=48e6, nu=NU, K=0.5152, P=100e3, El=25e9, nul=0.15, R=5.0, n_r=6)
LININGS = {"t0.125": dict(t=0.125), "t0.25": dict(t=0.25), "t0.50": dict(t=0.50),
           "t0.50_E8": dict(t=0.50, E=8e6)}


def forces(c):
    d = ev.WORK / c.name
    if not (d / "out").exists():
        r = ev.run_case(c)
        if not r["ok"]:
            raise RuntimeError(c.name + " failed: " + r["msg"][-300:])
    mesh = pv.read(sorted((d / "out").glob("es_ts_*_t_*.vtu"))[-1])
    mid = np.asarray(pv.read(d / "domain.vtu").cell_data["MaterialIDs"])
    return tic.direct(c, mesh, mid)


if __name__ == "__main__":
    out = dict(lambda_=LAM, rows={})
    for key, lin in LININGS.items():
        kw = {**base, **lin}
        ext = forces(ev.Case(f"LR_{key}_ext", **kw, loading="external"))
        exc = forces(ev.Case(f"LR_{key}_exc", **kw, loading="excavation"))
        c = ev.Case("tmp", **kw)
        row = dict(F=c.F, C=c.C, ext=ext, exc=exc,
                   rT2=ext["T2"] / exc["T2"] / LAM, rM2=ext["M2"] / exc["M2"] / LAM,
                   rT0=ext["T0"] / exc["T0"] / (2 * (1 - NU)))
        out["rows"][key] = row
        print(f"{key:9s} F={c.F:8.1f}  T2 ext/exc/lam = {row['rT2']:.4f}   M2 ext/exc/lam = {row['rM2']:.4f}"
              f"   T0 ext/exc/2(1-nu) = {row['rT0']:.4f}", flush=True)
        (HERE / "loading_ratio_fe.json").write_text(json.dumps(out, indent=1, default=float))
    out["domain"] = {}
    for LR in (12.5, 25.0, 50.0):
        kw = {**base, "t": 0.25, "L_over_R": LR}
        sfx = "" if LR == 25.0 else f"_L{LR}"
        e = forces(ev.Case(f"LR_t0.25{sfx}_ext", **kw, loading="external"))
        x = forces(ev.Case(f"LR_t0.25{sfx}_exc", **kw, loading="excavation"))
        out["domain"][LR] = dict(rT2=e["T2"] / x["T2"] / LAM, rM2=e["M2"] / x["M2"] / LAM,
                                 rT0=e["T0"] / x["T0"] / (2 * (1 - NU)))
        print(f"L/Ro={LR:5.1f}  T2/lam = {out['domain'][LR]['rT2']:.5f}  M2/lam = {out['domain'][LR]['rM2']:.5f}", flush=True)
    (HERE / "loading_ratio_fe.json").write_text(json.dumps(out, indent=1, default=float))
