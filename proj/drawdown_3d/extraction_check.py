"""
Sensitivity of the lining-force extraction for the finite-layer reference case (tun_step, F = 204).

Compares, on the drained end state:
  (a) the nodal-stress fit used in the paper (inner fraction of the thickness, quadratic profile)
      for fit fractions 0.5-0.9 and linear/quadratic profiles;
  (b) direct Gauss-quadrature integration of the integration-point stresses of the lining
      elements (no nodal averaging, no fit), projected on cos 2θ and sin 3θ (ip_post.py);
  (c) the same for a mesh with twice as many elements through the thickness.

    python extraction_check.py                  # runs tun_step with n_r = 6 and n_r = 12
    python extraction_check.py tun_step_nr12    # runs only the named case, post-processes both
Output: extraction_check.json
"""
from __future__ import annotations
import json, re, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drawdown_3d as dd

# also write the integration-point stresses (needed for the direct quadrature)
dd.PRJ = dd.PRJ.replace("<variable>sigma</variable></variables>",
                        "<variable>sigma</variable><variable>sigma_ip</variable></variables>")


def last_vtu(name):
    out = dd.WORK / name / "out"
    files = sorted(out.glob("dd3d_ts_*_t_*.vtu"),
                   key=lambda f: float(re.search(r"_t_([0-9.e+-]+)\.vtu", f.name).group(1)))
    return files[-1]


def nodal_fit(c, mesh, frac, order):
    th = np.linspace(-np.pi / 2, np.pi / 2, 73); th[0] += 1e-4; th[-1] -= 1e-4
    r = np.linspace(c.Ri + 0.03 * c.t, c.Ri + frac * c.t, 15)
    TH, RR = np.meshgrid(th, r, indexing="ij")
    pts = np.column_stack([(RR * np.cos(TH)).ravel(), -c.z_t + (RR * np.sin(TH)).ravel(), np.zeros(RR.size)])
    pr = pv.PolyData(pts).sample(mesh, tolerance=1e-4)
    s = np.asarray(pr.point_data["sigma"]); ct, st = np.cos(TH.ravel()), np.sin(TH.ravel())
    stt = (s[:, 0] * st**2 + s[:, 1] * ct**2 - 2 * s[:, 3] * st * ct).reshape(TH.shape)
    cols = [np.ones_like(r), r - c.R] + ([(r - c.R) ** 2] if order == 2 else [])
    A = np.column_stack(cols)
    T = np.empty(len(th)); M = np.empty(len(th))
    for i in range(len(th)):
        co = np.linalg.lstsq(A, stt[i], rcond=None)[0]
        cq = co[2] if order == 2 else 0.0
        T[i] = -(co[0] * c.t + cq * c.t**3 / 12); M[i] = co[1] * c.t**3 / 12
    cT, cM = dd.fourier(th, T), dd.fourier(th, M)
    return dict(T2=cT[2], M2=cM[2], T3=cT[3], M3=cM[3])


def analyse(c):
    mesh = pv.read(last_vtu(c.name))
    out = dict(name=c.name, n_r=c.n_r, F=c.F, field_data=list(mesh.field_data.keys()))
    for frac in (0.5, 0.6, 0.7, 0.8, 0.9):
        for order in (1, 2):
            out[f"fit_{frac:.1f}_o{order}"] = nodal_fit(c, mesh, frac, order)
    import ip_post
    out["ip"] = ip_post.analyse(c, last_vtu(c.name))
    return out


if __name__ == "__main__":
    dd.WORK.mkdir(exist_ok=True)
    base = dd.Case3d("tun_step")
    cases = [base, replace(base, name="tun_step_nr12", n_r=12)]
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    run_names = set(only) if only else {c.name for c in cases}
    results = []
    for c in cases:
        if "--post" not in sys.argv and c.name in run_names:
            r = dd.run(c)
            if not r["ok"]:
                print(c.name, "FAILED", r["msg"]); continue
        results.append(analyse(c))
        print(json.dumps(results[-1], indent=1, default=float)[:3000])
    (HERE / "extraction_check.json").write_text(json.dumps(results, indent=1, default=float))
