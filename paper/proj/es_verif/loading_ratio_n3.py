"""
Finite element check of the loading-history relation for the third mode (reviewer request).

The far field is the self-equilibrated n = 3 field of the Airy function r^3 sin 3theta,
    sigma_xx = -s y/R,   sigma_yy = s y/R,   sigma_xy = -s x/R,
the mode-3 part of a stress that varies linearly with depth.  The same lined opening in an
infinite elastic medium is loaded twice under otherwise identical conditions:
  external   -- lining and ground stress-free, boundary tractions of the far field applied,
  excavation -- ground carries the far field as initial stress, lining installed stress-free.
Half model (x >= 0, symmetric about the vertical axis), bonded interface, plane strain.
Section forces T3, M3 by direct Gauss-point quadrature, reported divided by
lambda = 4(1-nu)/(3-4nu).

    python loading_ratio_n3.py      ->  loading_ratio_n3.json
"""
from __future__ import annotations
import json, shutil, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "proj" / "drawdown_3d"))
from ip_post import quad9, BASE, SYMS

WORK = HERE / "runs"
NU = 0.34
LAM = 4 * (1 - NU) / (3 - 4 * NU)


@dataclass
class Case:
    name: str
    t: float
    E: float = 48e6
    nu: float = NU
    El: float = 25e9
    nul: float = 0.15
    R: float = 5.0
    s: float = 100e3            # far-field amplitude: |sigma| = s at r = R
    loading: str = "external"
    L_over_R: float = 25.0
    n_theta: int = 120          # elements along the half arc
    n_r: int = 6
    h_far_over_R: float = 1.5

    @property
    def Ri(self): return self.R - self.t / 2
    @property
    def Ro(self): return self.R + self.t / 2
    @property
    def F(self):
        return self.E * self.R**3 * (1 - self.nul**2) / (self.El * self.t**3 / 12 * (1 - self.nu**2))


def build_mesh(c: Case, d: Path):
    import gmsh
    from ogstools import Meshes
    Ri, Ro = c.Ri, c.Ro
    L = c.L_over_R * Ro
    h_lin = np.pi * Ro / c.n_theta
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add("n3")
    g = gmsh.model.geo
    O = g.addPoint(0, 0, 0)
    pi = (g.addPoint(0, Ri, 0), g.addPoint(Ri, 0, 0), g.addPoint(0, -Ri, 0))
    po = (g.addPoint(0, Ro, 0), g.addPoint(Ro, 0, 0), g.addPoint(0, -Ro, 0))
    A, B, Cc, D = g.addPoint(0, L, 0), g.addPoint(L, L, 0), g.addPoint(L, -L, 0), g.addPoint(0, -L, 0)
    ai = (g.addCircleArc(pi[0], O, pi[1]), g.addCircleArc(pi[1], O, pi[2]))
    ao = (g.addCircleArc(po[0], O, po[1]), g.addCircleArc(po[1], O, po[2]))
    top, right, bottom = g.addLine(A, B), g.addLine(B, Cc), g.addLine(Cc, D)
    g_dn, g_up = g.addLine(D, po[2]), g.addLine(po[0], A)
    l_up, l_dn = g.addLine(pi[0], po[0]), g.addLine(po[2], pi[2])
    ground = g.addPlaneSurface([g.addCurveLoop([top, right, bottom, g_dn, -ao[1], -ao[0], g_up])])
    lining = g.addPlaneSurface([g.addCurveLoop([ai[0], ai[1], -l_dn, -ao[1], -ao[0], -l_up])])
    nq = c.n_theta // 2 + 1
    for a in ai + ao: g.mesh.setTransfiniteCurve(a, nq)
    for l in (l_up, l_dn): g.mesh.setTransfiniteCurve(l, c.n_r + 1)
    g.mesh.setTransfiniteSurface(lining, cornerTags=[pi[0], pi[2], po[2], po[0]])
    g.mesh.setRecombine(2, lining); g.mesh.setRecombine(2, ground)
    g.synchronize()
    fd = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(fd, "CurvesList", list(ao)); gmsh.model.mesh.field.setNumber(fd, "Sampling", 300)
    ft = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(ft, "InField", fd)
    gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_lin); gmsh.model.mesh.field.setNumber(ft, "SizeMax", c.h_far_over_R * Ro)
    gmsh.model.mesh.field.setNumber(ft, "DistMin", 0.5 * Ro); gmsh.model.mesh.field.setNumber(ft, "DistMax", 0.6 * L)
    gmsh.model.mesh.field.setAsBackgroundMesh(ft)
    for opt, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                   ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 8), ("Mesh.RecombinationAlgorithm", 1)):
        gmsh.option.setNumber(opt, v)
    gmsh.model.addPhysicalGroup(2, [ground], name="ground")
    gmsh.model.addPhysicalGroup(2, [lining], name="lining")
    gmsh.model.addPhysicalGroup(1, [top], name="top")
    gmsh.model.addPhysicalGroup(1, [right], name="right")
    gmsh.model.addPhysicalGroup(1, [bottom], name="bottom")
    gmsh.model.addPhysicalGroup(1, [g_up, g_dn, l_up, l_dn], name="sym_x")
    gmsh.model.addPhysicalGroup(1, list(ai), name="inner")
    gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2)
    d.mkdir(parents=True, exist_ok=True); gmsh.write(str(d / "n3.msh")); gmsh.finalize()
    ms = Meshes.from_gmsh(d / "n3.msh", dim=2, reindex=True, log=False)
    dom = ms["domain"]
    rc = np.linalg.norm(dom.cell_centers().points[:, :2], axis=1)
    mid = np.where(rc < Ro, 1, 0).astype(np.int32)
    dom.cell_data["MaterialIDs"] = mid
    ms.save(d, overwrite=True)
    # single-node mesh fixing the vertical rigid-body translation (the far field is self-equilibrated)
    i = int(np.argmin(np.hypot(dom.points[:, 0], dom.points[:, 1] + L)))
    pin = pv.UnstructuredGrid(np.array([1, 0]), np.array([pv.CellType.VERTEX], dtype=np.uint8),
                              dom.points[i:i + 1].copy())
    pin.point_data["bulk_node_ids"] = np.array([i], dtype=np.uint64)
    pin.cell_data["bulk_element_ids"] = np.array([0], dtype=np.uint64)
    pin.save(d / "pin.vtu")
    return dict(n_cells=int(dom.n_cells), n_lining=int((mid == 1).sum()), L=L)


PRJ = """<?xml version="1.0" encoding="ISO-8859-1"?>
<OpenGeoSysProject>
    <meshes>
        <mesh>domain.vtu</mesh><mesh>sym_x.vtu</mesh><mesh>top.vtu</mesh>
        <mesh>right.vtu</mesh><mesh>bottom.vtu</mesh><mesh>pin.vtu</mesh>
    </meshes>
    <processes>
        <process>
            <name>SD</name><type>SMALL_DEFORMATION</type><integration_order>3</integration_order>
            <constitutive_relation id="0"><type>LinearElasticIsotropic</type>
                <youngs_modulus>E_ground</youngs_modulus><poissons_ratio>nu_ground</poissons_ratio></constitutive_relation>
            <constitutive_relation id="1"><type>LinearElasticIsotropic</type>
                <youngs_modulus>E_lining</youngs_modulus><poissons_ratio>nu_lining</poissons_ratio></constitutive_relation>
            <specific_body_force>0 0</specific_body_force>
{initial_stress_tag}
            <process_variables><process_variable>displacement</process_variable></process_variables>
            <secondary_variables><secondary_variable internal_name="sigma" output_name="sigma"/></secondary_variables>
        </process>
    </processes>
    <time_loop>
        <processes>
            <process ref="SD">
                <nonlinear_solver>basic_newton</nonlinear_solver>
                <convergence_criterion><type>DeltaX</type><norm_type>NORM2</norm_type><abstol>1e-10</abstol></convergence_criterion>
                <time_discretization><type>BackwardEuler</type></time_discretization>
                <time_stepping><type>FixedTimeStepping</type><t_initial>0</t_initial><t_end>1</t_end>
                    <timesteps><pair><repeat>1</repeat><delta_t>1</delta_t></pair></timesteps></time_stepping>
            </process>
        </processes>
        <output>
            <type>VTK</type><prefix>n3</prefix>
            <timesteps><pair><repeat>1</repeat><each_steps>1</each_steps></pair></timesteps>
            <variables><variable>displacement</variable><variable>sigma</variable><variable>sigma_ip</variable></variables>
            <suffix>_ts_{{:timestep}}_t_{{:time}}</suffix>
        </output>
    </time_loop>
    <media>
        <medium id="0"><phases><phase><type>Solid</type><properties>
            <property><name>density</name><type>Constant</type><value>2000</value></property></properties></phase></phases></medium>
        <medium id="1"><phases><phase><type>Solid</type><properties>
            <property><name>density</name><type>Constant</type><value>2500</value></property></properties></phase></phases></medium>
    </media>
    <parameters>
        <parameter><name>E_ground</name><type>Constant</type><value>{E}</value></parameter>
        <parameter><name>nu_ground</name><type>Constant</type><value>{nu}</value></parameter>
        <parameter><name>E_lining</name><type>Constant</type><value>{El}</value></parameter>
        <parameter><name>nu_lining</name><type>Constant</type><value>{nul}</value></parameter>
        <parameter><name>zero</name><type>Constant</type><value>0</value></parameter>
        <parameter><name>u0</name><type>Constant</type><values>0 0</values></parameter>
        <parameter><name>tx_right</name><type>Function</type><expression>-{k}*y</expression></parameter>
        <parameter><name>ty_right</name><type>Function</type><expression>-{k}*x</expression></parameter>
        <parameter><name>tx_top</name><type>Function</type><expression>-{k}*x</expression></parameter>
        <parameter><name>ty_top</name><type>Function</type><expression>{k}*y</expression></parameter>
        <parameter><name>tx_bottom</name><type>Function</type><expression>{k}*x</expression></parameter>
        <parameter><name>ty_bottom</name><type>Function</type><expression>-{k}*y</expression></parameter>
        <parameter>
            <name>sigma0</name><type>Function</type>
            <expression>if (sqrt(x^2+y^2) &gt; {Ro}) -{k}*y; else 0.0</expression>
            <expression>if (sqrt(x^2+y^2) &gt; {Ro}) {k}*y; else 0.0</expression>
            <expression>0.0</expression>
            <expression>if (sqrt(x^2+y^2) &gt; {Ro}) -{k}*x; else 0.0</expression>
        </parameter>
    </parameters>
    <process_variables>
        <process_variable>
            <name>displacement</name><components>2</components><order>2</order>
            <initial_condition>u0</initial_condition>
            <boundary_conditions>
                <boundary_condition><mesh>sym_x</mesh><type>Dirichlet</type><component>0</component><parameter>zero</parameter></boundary_condition>
                <boundary_condition><mesh>pin</mesh><type>Dirichlet</type><component>1</component><parameter>zero</parameter></boundary_condition>
                <boundary_condition><mesh>right</mesh><type>Neumann</type><component>0</component><parameter>tx_right</parameter></boundary_condition>
                <boundary_condition><mesh>right</mesh><type>Neumann</type><component>1</component><parameter>ty_right</parameter></boundary_condition>
                <boundary_condition><mesh>top</mesh><type>Neumann</type><component>0</component><parameter>tx_top</parameter></boundary_condition>
                <boundary_condition><mesh>top</mesh><type>Neumann</type><component>1</component><parameter>ty_top</parameter></boundary_condition>
                <boundary_condition><mesh>bottom</mesh><type>Neumann</type><component>0</component><parameter>tx_bottom</parameter></boundary_condition>
                <boundary_condition><mesh>bottom</mesh><type>Neumann</type><component>1</component><parameter>ty_bottom</parameter></boundary_condition>
            </boundary_conditions>
        </process_variable>
    </process_variables>
    <nonlinear_solvers><nonlinear_solver><name>basic_newton</name><type>Newton</type><max_iter>10</max_iter>
        <linear_solver>general_linear_solver</linear_solver></nonlinear_solver></nonlinear_solvers>
    <linear_solvers><linear_solver><name>general_linear_solver</name>
        <eigen><solver_type>SparseLU</solver_type><scaling>true</scaling></eigen></linear_solver></linear_solvers>
</OpenGeoSysProject>
"""
# boundary tractions t = sigma . n of the far field
#   right  (n = +x): t = (sigma_xx, sigma_xy) = (-k y, -k x)
#   top    (n = +y): t = (sigma_xy, sigma_yy) = (-k x,  k y)
#   bottom (n = -y): t = (-sigma_xy, -sigma_yy) = (k x, -k y)
# with k = s/R; the initial stress of the excavation case is the same field (sigma_zz = nu(sxx+syy) = 0).


def run(c: Case):
    d = WORK / c.name
    if (d / "out").exists() and list((d / "out").glob("n3_ts_1_*.vtu")):
        return
    if d.exists(): shutil.rmtree(d)
    build_mesh(c, d)
    tag = "            <initial_stress>sigma0</initial_stress>" if c.loading == "excavation" else ""
    (d / "n3.prj").write_text(PRJ.format(E=repr(c.E), nu=repr(c.nu), El=repr(c.El), nul=repr(c.nul),
                                         k=repr(c.s / c.R), Ro=repr(c.Ro), initial_stress_tag=tag))
    (d / "out").mkdir()
    r = subprocess.run(["ogs", "-o", str((d / "out").resolve()), "-l", "error", "n3.prj"],
                       cwd=str(d.resolve()), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(c.name + " failed: " + (r.stdout + r.stderr)[-800:])


def forces(c: Case):
    """Modal forces on the half ring theta in (-pi/2, pi/2) from the springline (theta from +x)."""
    d = WORK / c.name
    mesh = pv.read(sorted((d / "out").glob("n3_ts_1_*.vtu"))[-1])
    mid = np.asarray(pv.read(d / "domain.vtu").cell_data["MaterialIDs"])
    sip = np.asarray(mesh.field_data["sigma_ip"]).reshape(mesh.n_cells, 9, 4)
    cc = mesh.cell_centers().points; rc = np.hypot(cc[:, 0], cc[:, 1])
    test = np.where((mid == 0) & (rc > 2 * c.R) & (rc < 4 * c.R))[0][:60]
    errs = []
    for k in range(8):
        P = np.array([quad9(*SYMS[k](a, b))[0] @ mesh.points[mesh.get_cell(ci).point_ids][:, :2]
                      for ci in test for a, b, _ in BASE])
        pr = pv.PolyData(np.column_stack([P, np.zeros(len(P))])).sample(mesh, tolerance=1e-6)
        sn = np.asarray(pr.point_data["sigma"])
        errs.append(float(np.linalg.norm(sn - sip[test].reshape(-1, 4)) / np.linalg.norm(sn)))
    k = int(np.argmin(errs))
    out = {key: 0.0 for key in ("T1", "M1", "T3", "M3", "T0", "T2")}
    for ci in np.where(mid == 1)[0]:
        X = mesh.points[mesh.get_cell(ci).point_ids][:, :2]
        for gpt, (a, b, w) in enumerate(BASE):
            N, dN = quad9(*SYMS[k](a, b)); x, y = N @ X
            dA = abs(np.linalg.det(dN.T @ X)) * w
            r = np.hypot(x, y); th = np.arctan2(y, x); ct, st = np.cos(th), np.sin(th)
            sxx, syy, szz, sxy = sip[ci, gpt]
            stt = sxx * st**2 + syy * ct**2 - 2 * sxy * st * ct
            f = dA / r * 2 / np.pi
            out["T1"] += -stt * np.sin(th) * f; out["M1"] += stt * (r - c.R) * np.sin(th) * f
            out["T3"] += -stt * np.sin(3 * th) * f; out["M3"] += stt * (r - c.R) * np.sin(3 * th) * f
            out["T0"] += -stt * f / 2; out["T2"] += -stt * np.cos(2 * th) * f
    out["orientation_error"] = min(errs)
    return out


LININGS = {"t0.125": dict(t=0.125), "t0.25": dict(t=0.25), "t0.50": dict(t=0.50),
           "t0.50_E8": dict(t=0.50, E=8e6)}

if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    res = dict(lambda_=LAM, rows={}, domain={})
    outp = HERE / "loading_ratio_n3.json"
    for key, lin in LININGS.items():
        fr = {}
        for ld in ("external", "excavation"):
            c = Case(f"N3_{key}_{ld[:3]}", **lin, loading=ld); run(c); fr[ld] = forces(c)
        e, x = fr["external"], fr["excavation"]
        row = dict(F=c.F, ext=e, exc=x, rT3=e["T3"] / x["T3"] / LAM, rM3=e["M3"] / x["M3"] / LAM)
        res["rows"][key] = row
        print(f"{key:9s} F={c.F:8.1f}  T3 ext/exc/lam = {row['rT3']:.4f}  M3 ext/exc/lam = {row['rM3']:.4f}"
              f"   (|T1|/|T3| {abs(e['T1']/e['T3']):.1e}, orient err {e['orientation_error']:.1e})", flush=True)
        outp.write_text(json.dumps(res, indent=1, default=float))
    for LR in (50.0,):
        fr = {}
        for ld in ("external", "excavation"):
            c = Case(f"N3_t0.25_L{LR}_{ld[:3]}", t=0.25, L_over_R=LR, loading=ld); run(c); fr[ld] = forces(c)
        res["domain"][LR] = dict(rT3=fr["external"]["T3"] / fr["excavation"]["T3"] / LAM,
                                 rM3=fr["external"]["M3"] / fr["excavation"]["M3"] / LAM)
        print(f"L/Ro={LR:5.1f}  T3/lam = {res['domain'][LR]['rT3']:.5f}  M3/lam = {res['domain'][LR]['rM3']:.5f}", flush=True)
        outp.write_text(json.dumps(res, indent=1, default=float))
