"""
Finite-layer cases in which the local external-loading approximation is expected to weaken:
stiff rings (low F) combined with a shallow tunnel (large R/z_t) and a close lower boundary
(small (H - z_t - R)/R).  Every case is post-processed twice:
  * fit   : nodal-stress fit over the inner 70 % of the thickness (as in the paper),
  * direct: Gauss-quadrature integration of the integration-point stresses (ip_post.py),
and compared with the exact infinite-medium solid-ring solution evaluated with the local drawdown
du_l = du z_t / H (paper/theory/interface_compare.py).

    python layer_cases.py            # runs the missing cases, then writes layer_cases.json
"""
from __future__ import annotations
import json, re, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "paper" / "theory"))
import drawdown_3d as dd
import ip_post

dd.PRJ = dd.PRJ.replace("<variable>sigma</variable></variables>",
                        "<variable>sigma</variable><variable>sigma_ip</variable></variables>")

base = dd.Case3d("tun_step")
CASES = {
    # stiff rings combined with a shallow tunnel and/or a close lower boundary
    "L_F204_ref":   dict(E=48e6, t=0.50 / 2, z_t=15.0, H=40.0),
    "L_F25_ref":    dict(E=48e6, t=0.50, z_t=15.0, H=40.0),
    "L_F4_ref":     dict(E=8e6, t=0.50, z_t=15.0, H=40.0),
    "L_F4_shallow": dict(E=8e6, t=0.50, z_t=10.0, H=40.0),
    "L_F4_bottom":  dict(E=8e6, t=0.50, z_t=15.0, H=25.0),
    "L_F4_both":    dict(E=8e6, t=0.50, z_t=10.0, H=20.0),
    "L_F25_both":   dict(E=48e6, t=0.50, z_t=10.0, H=20.0),
    "L_F204_both":  dict(E=48e6, t=0.25, z_t=10.0, H=20.0),
    # remaining cases of the parameter sweep (Table 3), for direct integration
    "S_t0.125":     dict(t=0.125),
    "S_nu0.25":     dict(nu=0.25),
    "S_nu0.45":     dict(nu=0.45),
    "S_zt10":       dict(z_t=10.0),
    "S_zt20":       dict(z_t=20.0),
    "S_R2.5":       dict(R=2.5, t=0.125),
    # worked example of Section 5 (Table 6)
    "X_example":    dict(E=10e6, nu=0.30, El=30e9, t=0.30, R=3.0, z_t=20.0, H=40.0, du=147e3),
}


def make(name):
    return replace(base, name=name, **CASES[name])


def last_vtu(name):
    out = dd.WORK / name / "out"
    files = sorted(out.glob("dd3d_ts_*_t_*.vtu"),
                   key=lambda f: float(re.search(r"_t_([0-9.e+-]+)\.vtu", f.name).group(1)))
    return files[-1]


def exact(c):
    from interface_compare import case as ic_case
    r = ic_case(c.t, E_s=c.E, nu_s=c.nu, E_l=c.El, nu_l=c.nul, R=c.R, z_t=c.z_t, du_l=c.du_local)["bonded"]
    return dict(T2=abs(r["T2"]), M2=abs(r["M2"]), aT=r["aT"], aM=r["aM"])


def analyse(c, prev=None):
    mesh = pv.read(last_vtu(c.name))
    m0 = pv.read(sorted((dd.WORK / c.name / "out").glob("dd3d_ts_0_*.vtu"))[0])
    st = dd.state(c, mesh, dd.corner_ids(m0))
    ip = ip_post.analyse(c, last_vtu(c.name))
    ex = prev["exact"] if prev and "exact" in prev else exact(c)
    Rz = c.R / c.z_t
    fit = dict(T2=abs(st["T2"]), M2=abs(st["M2"]), aT=-(st["T3"] / st["T2"]) / Rz, aM=-(st["M3"] / st["M2"]) / Rz)
    dirc = dict(T2=abs(ip["T2"]), M2=abs(ip["M2"]), aT=-(ip["T3"] / ip["T2"]) / Rz, aM=-(ip["M3"] / ip["M2"]) / Rz)
    return dict(name=c.name, E=c.E, t=c.t, z_t=c.z_t, H=c.H, R=c.R, F=c.F, C=c.C, R_over_zt=Rz,
                bottom_over_R=(c.H - c.z_t - c.R) / c.R, top_over_R=(c.z_t - c.R) / c.R,
                du_l=c.du_local, exact=ex, fit=fit, direct=dirc,
                modes_direct={k: ip[k] for k in ip if k[0] in "TM" and k[1:].isdigit()},
                peak_direct=dict(T_inv=abs(ip["T0"] - ip["T1"] - ip["T2"] + ip["T3"] + ip["T4"]),
                                 M_inv=abs(ip["M0"] - ip["M1"] - ip["M2"] + ip["M3"] + ip["M4"])),
                peak_exact=dict(T_inv=ex["T2"] * (1 + ex["aT"] * Rz), M_inv=ex["M2"] * (1 + ex["aM"] * Rz)),
                T0_direct=ip["T0"], ip_orientation_error=min(ip["orientation_errors"]))


if __name__ == "__main__":
    dd.WORK.mkdir(exist_ok=True)
    out = HERE / "layer_cases.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    for nm in (names or list(CASES)):
        c = make(nm)
        if nm in res and "--force" not in sys.argv:
            continue
        try:
            last_vtu(nm); have = (dd.WORK / nm / "out").exists() and len(list((dd.WORK / nm / "out").glob("*.vtu"))) >= 29
        except Exception:
            have = False
        if not have:
            r = dd.run(c)
            if not r["ok"]:
                print(nm, "FAILED", r["msg"]); continue
        res[nm] = analyse(c, res.get(nm))
        out.write_text(json.dumps(res, indent=1, default=float))
        e, d = res[nm]["exact"], res[nm]["direct"]
        print(f"{nm}: F={c.F:.1f} R/zt={c.R/c.z_t:.2f} bot/R={(c.H-c.z_t-c.R)/c.R:.1f} | "
              f"T2 {d['T2']/e['T2']-1:+.3f} M2 {d['M2']/e['M2']-1:+.3f} aT {d['aT']/e['aT']-1:+.3f} aM {d['aM']/e['aM']-1:+.3f}", flush=True)
