"""
Finite-layer analyses added in the revision.

  interface : reference case (tun_step geometry): drained and transient decomposition of the total
              radial interface pressure into effective-stress and pore-pressure parts, by mode,
              Delta q_n = Delta sigma'_n + Delta p_n  (compression positive)
  ramp      : drawdown applied linearly over t_d = 0.1 T_ref and 1.0 T_ref (the free_field runs are
              unlined openings, kept for reference; I_s and Psi use the far column at axis depth)
  ramp_summary : overshoot factors, I_s and Psi for the step and ramp histories
  grid      : F in {204, 25, 4.2} x cover (z_t - R)/R in {1, 2, 3} x base (H - z_t - R)/R in {1, 2, 4},
              R = 5 m, compared with the exact infinite-medium ring at the local drawdown du z_t/H

    python revision_cases.py interface | ramp | grid [names...]     ->  revision_<key>.json
"""
from __future__ import annotations
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drawdown_3d as dd
import ip_post
import layer_cases as lc          # also patches dd.PRJ to write sigma_ip

base = dd.Case3d("tun_step")

LININGS = {"F204": dict(E=48e6, t=0.25), "F25": dict(E=48e6, t=0.50), "F4": dict(E=8e6, t=0.50)}
# existing layer_cases runs that coincide with grid points (reused)
REUSE = {("F204", 2, 4): "L_F204_ref", ("F25", 2, 4): "L_F25_ref", ("F4", 2, 4): "L_F4_ref",
         ("F4", 2, 1): "L_F4_bottom", ("F4", 1, 1): "L_F4_both", ("F25", 1, 1): "L_F25_both",
         ("F204", 1, 1): "L_F204_both"}


def grid_cases():
    out = {}
    for lk, lin in LININGS.items():
        for cov in (1, 2, 3):
            for bot in (1, 2, 4):
                z_t = base.R * (1 + cov)
                H = z_t + base.R * (1 + bot)
                nm = REUSE.get((lk, cov, bot), f"G_{lk}_c{cov}_b{bot}")
                out[nm] = (dict(lining=lk, cover=cov, base=bot), replace(base, name=nm, z_t=z_t, H=H, **lin))
    return out


def ramp_cases():
    T = base.T_ref
    return {nm: replace(base, name=nm, ramp=f * T, free_field=ff)
            for f, tag in ((0.1, "0.1"), (1.0, "1.0"))
            for ff, nm in ((False, f"tun_ramp{tag}"), (True, f"ff_ramp{tag}"))}


# ----------------------------------------------------------------------------
def interface_modes(c, mesh, sym):
    """Total radial pressure on the extrados from lining integration-point stresses (biot = 0 in
    the lining, so these are total stresses), extrapolated to r = R_o; pore pressure on the ground
    side of the extrados.  Modes on the x-symmetric half ring."""
    mid = np.asarray(pv.read(dd.WORK / c.name / "domain.vtu").cell_data["MaterialIDs"])
    sip = np.asarray(mesh.field_data["sigma_ip"]).reshape(mesh.n_cells, 9, 4)
    lin = np.where(mid == 1)[0]
    P, W = ip_post.ip_points(mesh, lin, sym)
    s = sip[lin].reshape(-1, 4)
    x, y = P[:, 0], P[:, 1] + c.z_t
    r, th = np.hypot(x, y), np.arctan2(y, x)
    ct, st = np.cos(th), np.sin(th)
    srr = s[:, 0] * ct**2 + s[:, 1] * st**2 + 2 * s[:, 3] * st * ct
    srt = (s[:, 1] - s[:, 0]) * st * ct + s[:, 3] * (ct**2 - st**2)
    # radial levels of the Gauss points (structured lining mesh)
    lev = np.round((r - c.Ri) / c.t * 3 * c.n_r - 0.5).astype(int)
    basis = lambda t_: np.column_stack([np.ones_like(t_), np.sin(t_), np.cos(2 * t_), np.sin(3 * t_), np.cos(4 * t_)])
    # shear traction is antisymmetric about the vertical axis: cos th, sin 2th, cos 3th, sin 4th
    basis_t = lambda t_: np.column_stack([np.cos(t_), np.sin(2 * t_), np.cos(3 * t_), np.sin(4 * t_)])
    rl, q, tau = [], [], []
    for L in np.unique(lev):
        sel = lev == L
        A = basis(th[sel]); w = W[sel] / r[sel]
        co = np.linalg.lstsq(A * w[:, None] ** 0.5, -srr[sel] * w ** 0.5, rcond=None)[0]
        cs = np.linalg.lstsq(basis_t(th[sel]) * w[:, None] ** 0.5, srt[sel] * w ** 0.5, rcond=None)[0]
        rl.append(r[sel].mean()); q.append(co); tau.append(cs)
    rl, q, tau = np.array(rl), np.array(q), np.array(tau)
    k = max(4, len(rl) // 2)                     # outer half of the levels, quadratic extrapolation
    V = np.column_stack([np.ones(k), rl[-k:] - c.Ro, (rl[-k:] - c.Ro) ** 2])
    q_Ro = np.linalg.lstsq(V, q[-k:], rcond=None)[0][0]
    tau_Ro = np.linalg.lstsq(V, tau[-k:], rcond=None)[0][0]
    # pore pressure on the ground side of the extrados
    tt = np.linspace(-np.pi / 2, np.pi / 2, 181)
    rr = c.Ro + 0.01
    pr = pv.PolyData(np.column_stack([rr * np.cos(tt), -c.z_t + rr * np.sin(tt), np.zeros_like(tt)])).sample(
        linear_pressure_mesh(mesh), tolerance=1e-4)
    p = np.asarray(pr.point_data["pressure"])
    p_n = np.linalg.lstsq(basis(tt), p, rcond=None)[0]
    names = ["0", "1", "2", "3", "4"]
    return {f"q{n}": float(q_Ro[i]) for i, n in enumerate(names)} | \
           {f"p{n}": float(p_n[i]) for i, n in enumerate(names)} | \
           {f"sp{n}": float(q_Ro[i] - p_n[i]) for i, n in enumerate(names)} | \
           {f"tau{n}": float(tau_Ro[i]) for i, n in enumerate(["1", "2", "3", "4"])}


def linear_pressure_mesh(mesh):
    """Pressure is interpolated linearly from the corner nodes only (the mid-side nodes of the
    QUAD9 output carry no pressure value)."""
    import vtk
    cells = np.array([mesh.get_cell(i).point_ids[:4] for i in range(mesh.n_cells)])
    lin = pv.UnstructuredGrid(np.column_stack([np.full(len(cells), 4), cells]).ravel(),
                              np.full(len(cells), vtk.VTK_QUAD, dtype=np.uint8), mesh.points)
    lin.point_data["pressure"] = np.asarray(mesh.point_data["pressure"])
    return lin


def history(c, every=1):
    import re
    files = sorted((dd.WORK / c.name / "out").glob("dd3d_ts_*_t_*.vtu"),
                   key=lambda f: float(re.search(r"_t_([0-9.e+-]+)\.vtu", f.name).group(1)))
    m0 = pv.read(files[0]); corners = dd.corner_ids(m0)
    sym = None; hist = []
    for f in files[::every] if every > 1 else files:
        tt = float(re.search(r"_t_([0-9.e+-]+)\.vtu", f.name).group(1))
        mesh = pv.read(f)
        st = dd.state(c, mesh, corners)
        if not c.free_field and tt > 0:
            ip = ip_post.analyse(c, f)
            sym = ip["orientation"]
            st.update({f"{k}_ip": ip[k] for k in ip if k[0] in "TM" and k[1:].isdigit()})
            st.update(interface_modes(c, mesh, sym))
        st["t"] = tt; st["t_over_Tref"] = tt / c.T_ref
        hist.append(st)
    return hist


def ensure(c):
    d = dd.WORK / c.name / "out"
    if not (d.exists() and len(list(d.glob("*.vtu"))) >= 20):
        r = dd.run(c)
        if not r["ok"]:
            raise RuntimeError(c.name + " failed: " + r["msg"])


def save(key, nm, val):
    out = HERE / f"revision_{key}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res[nm] = val
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    dd.WORK.mkdir(exist_ok=True)
    what, names = sys.argv[1], sys.argv[2:]
    if what == "interface":
        # q_n: total radial pressure, p_n: pore pressure, sp_n = q_n - p_n: effective radial stress,
        # tau_n: shear traction on the extrados (all on the lining, compression positive)
        for c in (base, replace(base, name="ff_step", free_field=True)):
            ensure(c)
        h = history(base)
        save("interface", "tun_step", dict(du_local=base.du_local, R=base.R, Ro=base.Ro, hist=h))
        e = h[-1]
        print("drained, /du_l:", {k: round(e[k] / base.du_local, 4) for k in
                                  ("q0", "p0", "sp0", "q1", "p1", "sp1", "q2", "p2", "sp2", "q3", "p3", "sp3")})
    elif what == "ramp":
        cs = ramp_cases()
        for nm in names or list(cs):
            ensure(cs[nm]); h = history(cs[nm])
            save("ramp", nm, dict(ramp_over_Tref=cs[nm].ramp / cs[nm].T_ref, hist=h))
            print(nm, "done", flush=True)
    elif what == "ramp_summary":
        import re
        keys = ["T2_ip", "M2_ip", "T3_ip", "M3_ip", "T_crn", "T_spr", "T_inv", "M_crn", "M_spr", "M_inv", "uy_centre"]
        summ = {}
        for nm, ramp in (("tun_step", 0.0), ("tun_ramp0.1", 0.1), ("tun_ramp1.0", 1.0)):
            src = json.loads((HERE / ("revision_interface.json" if ramp == 0 else "revision_ramp.json")).read_text())[nm]["hist"]
            files = sorted((dd.WORK / nm / "out").glob("dd3d_ts_*_t_*.vtu"),
                           key=lambda f: float(re.search(r"_t_([0-9.e+-]+)\.vtu", f.name).group(1)))
            far = [float(np.asarray(pv.PolyData(np.array([[0.8 * base.W, -base.z_t, 0.0]])).sample(pv.read(f), tolerance=1e-4)
                                    .point_data["displacement"])[0, 1]) for f in files]
            for h, w in zip(src, far):
                h["uy_far_axis"] = w
                for k in keys + ["T0_ip"]: h.setdefault(k, 0.0)
            th = {k: dd.overshoot(src, k)[0] for k in keys}
            summ[nm] = dict(ramp_over_Tref=ramp, Theta=th, Theta_max=max(th.values()),
                            I_s=src[-1]["uy_centre"] / src[-1]["uy_far_axis"],
                            t50_tun=dd.t50(src, "uy_centre"), t50_ff=dd.t50(src, "uy_far_axis"),
                            Psi=dd.t50(src, "uy_centre") / dd.t50(src, "uy_far_axis"),
                            t50_T2=dd.t50(src, "T2_ip"), T2_end=src[-1]["T2_ip"], M2_end=src[-1]["M2_ip"],
                            t_end_over_Tref=src[-1]["t_over_Tref"],
                            T0_extreme_over_T2=min(x.get("T0_ip", 0.0) for x in src) / src[-1]["T2_ip"])
            print(nm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ[nm].items() if k != "Theta"}, flush=True)
        (HERE / "revision_ramp_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    elif what == "grid":
        cs = grid_cases()
        for nm in names or list(cs):
            meta, c = cs[nm]
            ensure(c)
            r = lc.analyse(c)
            r.update(meta)
            save("grid", nm, r)
            e, d = r["exact"], r["direct"]
            print(f"{nm}: F={c.F:.1f} cover={meta['cover']} base={meta['base']} | T2 {d['T2']/e['T2']-1:+.3f} "
                  f"M2 {d['M2']/e['M2']-1:+.3f} aT {d['aT']/e['aT']-1:+.3f} aM {d['aM']/e['aM']-1:+.3f}", flush=True)
