"""
Infinite-medium external loading (quarter model) for thick linings: nodal-stress fit versus direct
Gauss-point quadrature, both against the exact solid-ring solution.  Settles which extraction is
biased for t/R = 0.1.

    python thick_ip_check.py      ->  thick_ip_check.json
"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, pyvista as pv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "paper" / "theory"))
sys.path.insert(0, str(ROOT / "proj" / "drawdown_3d"))
import es_verif as ev
from exact_ring import solve_external
from ip_post import quad9, BASE, SYMS

ev.PRJ = ev.PRJ.replace("<variable>sigma</variable>", "<variable>sigma</variable>\n                <variable>sigma_ip</variable>")

base = dict(E=48e6, nu=0.34, K=0.5152, P=100e3, El=25e9, nul=0.15, R=5.0, loading="external")
cases = [ev.Case("IP_t0.25_nr6", **base, t=0.25, n_r=6),
         ev.Case("IP_t0.50_nr6", **base, t=0.50, n_r=6),
         ev.Case("IP_t0.50_nr12", **base, t=0.50, n_r=12),
         ev.Case("IP_t0.50_E8_nr6", **{**base, "E": 8e6}, t=0.50, n_r=6)]


def fit(c, mesh, order=2, frac=0.70):
    Ri = c.R - c.t / 2
    r = np.linspace(Ri + 0.03 * c.t, Ri + frac * c.t, 15)
    th = np.linspace(0.0, np.pi / 2, 19); th[0] += 1e-4; th[-1] -= 1e-4
    TH, RR = np.meshgrid(th, r, indexing="ij")
    pts = np.column_stack([(RR * np.cos(TH)).ravel(), (RR * np.sin(TH)).ravel(), np.zeros(RR.size)])
    pr = pv.PolyData(pts).sample(mesh, tolerance=1e-4)
    s_ = np.asarray(pr.point_data["sigma"]); ct, st = np.cos(TH.ravel()), np.sin(TH.ravel())
    s_tt = (s_[:, 0] * st**2 + s_[:, 1] * ct**2 - 2 * s_[:, 3] * st * ct).reshape(TH.shape)
    A = np.column_stack([np.ones_like(r), r - c.R, (r - c.R) ** 2])
    T = np.empty(len(th)); M = np.empty(len(th))
    for i in range(len(th)):
        a, b, cq = np.linalg.lstsq(A, s_tt[i], rcond=None)[0]
        T[i] = -(a * c.t + cq * c.t**3 / 12); M[i] = b * c.t**3 / 12
    A2 = np.column_stack([np.ones_like(th), np.cos(2 * th)])
    T0, T2 = np.linalg.lstsq(A2, T, rcond=None)[0]
    M2 = np.linalg.lstsq(np.cos(2 * th)[:, None], M, rcond=None)[0][0]
    return dict(T0=T0, T2=T2, M2=M2)


def direct(c, mesh, mid):
    sip = np.asarray(mesh.field_data["sigma_ip"]).reshape(mesh.n_cells, 9, 4)
    # orientation from ground cells
    cc = mesh.cell_centers().points; rc = np.hypot(cc[:, 0], cc[:, 1])
    test = np.where((mid == 0) & (rc > 2 * c.R) & (rc < 4 * c.R))[0][:60]
    errs = []
    for k in range(8):
        P = []
        for ci in test:
            X = mesh.points[mesh.get_cell(ci).point_ids][:, :2]
            for xi0, eta0, w in BASE:
                N, _ = quad9(*SYMS[k](xi0, eta0)); P.append(N @ X)
        P = np.array(P)
        pr = pv.PolyData(np.column_stack([P, np.zeros(len(P))])).sample(mesh, tolerance=1e-6)
        sn = np.asarray(pr.point_data["sigma"]); errs.append(float(np.linalg.norm(sn - sip[test].reshape(-1, 4)) / np.linalg.norm(sn)))
    k = int(np.argmin(errs))
    acc = dict(T0=0.0, T2=0.0, M2=0.0); area = 0.0
    for ci in np.where(mid == 1)[0]:
        X = mesh.points[mesh.get_cell(ci).point_ids][:, :2]
        for g, (xi0, eta0, w) in enumerate(BASE):
            N, dN = quad9(*SYMS[k](xi0, eta0)); x, y = N @ X
            dA = abs(np.linalg.det(dN.T @ X)) * w; area += dA
            r = np.hypot(x, y); th = np.arctan2(y, x); ct, st = np.cos(th), np.sin(th)
            sxx, syy, szz, sxy = sip[ci, g]
            stt = sxx * st**2 + syy * ct**2 - 2 * sxy * st * ct
            f = dA / r
            acc["T0"] += -stt * f * 2 / np.pi
            acc["T2"] += -stt * np.cos(2 * th) * f * 4 / np.pi
            acc["M2"] += stt * (r - c.R) * np.cos(2 * th) * f * 4 / np.pi
    acc["orientation_error"] = min(errs); acc["area_ratio"] = area / (np.pi / 4 * ((c.R + c.t / 2)**2 - (c.R - c.t / 2)**2))
    return acc


if __name__ == "__main__":
    out = {}
    for c in cases:
        d = ev.WORK / c.name
        if not (d / "out").exists():
            r = ev.run_case(c)
            if not r["ok"]:
                print(c.name, "FAILED", r["msg"][-300:]); continue
        mesh = pv.read(sorted((d / "out").glob("es_ts_*_t_*.vtu"))[-1])
        mid = np.asarray(pv.read(d / "domain.vtu").cell_data["MaterialIDs"])
        ex = solve_external(c.E, c.nu, c.El, c.nul, c.R - c.t / 2, c.R + c.t / 2, -(1 + c.K) * c.P / 2, (1 - c.K) * c.P / 2)
        fi, di = fit(c, mesh), direct(c, mesh, mid)
        out[c.name] = dict(F=c.F, exact={k: float(ex[k]) for k in ("T0", "T2", "M2")}, fit=fi, direct=di)
        print(f"{c.name:16s} F={c.F:7.1f}  fit T2 {fi['T2']/ex['T2']-1:+.4f} M2 {fi['M2']/ex['M2']-1:+.4f} | "
              f"direct T2 {di['T2']/ex['T2']-1:+.4f} M2 {di['M2']/ex['M2']-1:+.4f} T0 {di['T0']/ex['T0']-1:+.4f} "
              f"(orient err {di['orientation_error']:.1e}, area {di['area_ratio']:.6f})", flush=True)
    (HERE / "thick_ip_check.json").write_text(json.dumps(out, indent=1, default=float))
