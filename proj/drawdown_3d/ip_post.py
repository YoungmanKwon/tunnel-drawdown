"""
Direct quadrature of the lining forces from integration-point stresses (sigma_ip).

The 3x3 Gauss points of each QUAD9 cell are mapped to physical positions with the VTK node
order. The orientation of the solver's local coordinates relative to that order is identified
by matching sigma_ip against the nodal stress interpolated at the mapped points in the ground
far from the lining (the 8 symmetries of the square are tested); the best mapping is then used.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drawdown_3d as dd

G3 = np.sqrt(3 / 5); GP = [-G3, 0.0, G3]; GW = [5 / 9, 8 / 9, 5 / 9]
BASE = [(GP[i], GP[j], GW[i] * GW[j]) for i in range(3) for j in range(3)]   # second index fastest
SYMS = [lambda x, y: (x, y), lambda x, y: (-x, y), lambda x, y: (x, -y), lambda x, y: (-x, -y),
        lambda x, y: (y, x), lambda x, y: (-y, x), lambda x, y: (y, -x), lambda x, y: (-y, -x)]


def quad9(xi, eta):
    l = lambda x: np.array([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2])
    dl = lambda x: np.array([x - 0.5, -2 * x, x + 0.5])
    idx = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (1, 1)]   # VTK order
    Lx, Ly, dLx, dLy = l(xi), l(eta), dl(xi), dl(eta)
    return (np.array([Lx[i] * Ly[j] for i, j in idx]),
            np.array([[dLx[i] * Ly[j], Lx[i] * dLy[j]] for i, j in idx]))


def ip_points(mesh, cells, sym):
    P, W = [], []
    for ci in cells:
        X = mesh.points[mesh.get_cell(ci).point_ids][:, :2]
        for xi0, eta0, w in BASE:
            xi, eta = SYMS[sym](xi0, eta0)
            N, dN = quad9(xi, eta)
            P.append(N @ X); W.append(abs(np.linalg.det(dN.T @ X)) * w)
    return np.array(P), np.array(W)


def analyse(c: dd.Case3d, vtu: Path):
    mesh = pv.read(vtu)
    mid = np.asarray(pv.read(dd.WORK / c.name / "domain.vtu").cell_data["MaterialIDs"])
    sip = np.asarray(mesh.field_data["sigma_ip"]).reshape(mesh.n_cells, 9, 4)
    # orientation test on ground cells between 2R and 4R from the axis
    cc = mesh.cell_centers().points
    rc = np.hypot(cc[:, 0], cc[:, 1] + c.z_t)
    test = np.where((mid == 0) & (rc > 2 * c.R) & (rc < 4 * c.R))[0][:60]
    errs = []
    for k in range(8):
        P, _ = ip_points(mesh, test, k)
        pr = pv.PolyData(np.column_stack([P, np.zeros(len(P))])).sample(mesh, tolerance=1e-6)
        s_nod = np.asarray(pr.point_data["sigma"])
        errs.append(float(np.linalg.norm(s_nod - sip[test].reshape(-1, 4)) / np.linalg.norm(s_nod)))
    k = int(np.argmin(errs))
    lin = np.where(mid == 1)[0]
    P, W = ip_points(mesh, lin, k)
    s = sip[lin].reshape(-1, 4)
    x, y = P[:, 0], P[:, 1] + c.z_t
    r, th = np.hypot(x, y), np.arctan2(y, x)
    ct, st = np.cos(th), np.sin(th)
    stt = s[:, 0] * st**2 + s[:, 1] * ct**2 - 2 * s[:, 3] * st * ct
    f = W / r * 2 / np.pi          # dr dθ = dA / r ; projection over the half ring θ ∈ (-π/2, π/2)
    out = dict(orientation=k, orientation_errors=errs,
               area_ratio=float(W.sum() / (np.pi / 2 * (c.Ro**2 - c.Ri**2))))
    # x-symmetric half ring: basis 1, sin th, cos 2th, sin 3th, cos 4th (orthogonal on (-pi/2, pi/2))
    basis = {0: np.ones_like(th) / 2, 1: np.sin(th), 2: np.cos(2 * th), 3: np.sin(3 * th), 4: np.cos(4 * th)}
    for nn, b_ in basis.items():
        out[f"T{nn}"] = float(np.sum(-stt * b_ * f))
        out[f"M{nn}"] = float(np.sum(stt * (r - c.R) * b_ * f))
    return out


if __name__ == "__main__":
    from dataclasses import replace
    import extraction_check as ec
    base = dd.Case3d("tun_step")
    res = {}
    for c in (base, replace(base, name="tun_step_nr12", n_r=12)):
        try:
            v = ec.last_vtu(c.name)
        except Exception as e:
            print(c.name, "missing", e); continue
        res[c.name] = analyse(c, v)
        print(c.name, json.dumps(res[c.name], indent=1))
    (HERE / "ip_post.json").write_text(json.dumps(res, indent=1))
