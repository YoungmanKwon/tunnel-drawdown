"""
Full-slip interface in the coupled finite-layer model (reviewer request).

A thin annulus R_o < r < R_o + delta outside the lining is given a very small shear modulus G_b and
a Poisson ratio close to 1/2.  Its shear compliance delta/G_b is much larger than the ground's,
so it transmits almost no shear traction, while its constrained modulus 2 G_b (1 - nu_b)/(1 - 2 nu_b)
keeps the normal compliance small.  The band is hydraulically identical to the ground (same
permeability, Biot coefficient 1), so the water pressure still acts on the extrados.
The drained ovalizing forces are compared with the exact smooth-interface ring evaluated with the
local drawdown (paper/theory/interface_compare.py), and with the bonded reference.

    python slip_band.py      ->  slip_band.json
"""
from __future__ import annotations
import json, re, shutil, subprocess, sys
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "paper" / "theory"))
import drawdown_3d as dd
import ip_post
import layer_cases as lc            # patches dd.PRJ to write sigma_ip


@dataclass
class Band(dd.Case3d):
    delta: float = 0.05          # band thickness [m]
    shear_ratio: float = 50.0    # (delta/G_b) / (R/G): shear compliance of band relative to ground
    nu_b: float = 0.4999
    n_b: int = 3                 # elements across the band

    @property
    def Rb(self): return self.Ro + self.delta
    @property
    def G(self): return self.E / (2 * (1 + self.nu))
    @property
    def G_b(self): return self.G * self.delta / (self.shear_ratio * self.R)
    @property
    def E_b(self): return 2 * self.G_b * (1 + self.nu_b)
    @property
    def normal_ratio(self):
        """(delta/M_b)/(R/G): normal compliance of the band relative to the ground."""
        M_b = 2 * self.G_b * (1 - self.nu_b) / (1 - 2 * self.nu_b)
        return (self.delta / M_b) / (self.R / self.G)


def build_mesh(c: Band, d: Path) -> dict:
    import gmsh
    from ogstools import Meshes
    Ri, Ro, Rb, zt, H, W = c.Ri, c.Ro, c.Rb, c.z_t, c.H, c.W
    h_lin = np.pi * Ro / c.n_theta
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add("band")
    g = gmsh.model.geo
    O = g.addPoint(0, -zt, 0)
    A, B, Cc, D = g.addPoint(0, 0, 0), g.addPoint(W, 0, 0), g.addPoint(W, -H, 0), g.addPoint(0, -H, 0)
    pts = {}
    for key, rr in (("i", Ri), ("o", Ro), ("b", Rb)):
        pts[key] = (g.addPoint(0, -zt + rr, 0), g.addPoint(rr, -zt, 0), g.addPoint(0, -zt - rr, 0))
    arcs = {k: (g.addCircleArc(p[0], O, p[1]), g.addCircleArc(p[1], O, p[2])) for k, p in pts.items()}
    top, right, bottom = g.addLine(A, B), g.addLine(B, Cc), g.addLine(Cc, D)
    gnd_dn, gnd_up = g.addLine(D, pts["b"][2]), g.addLine(pts["b"][0], A)
    lin_up, lin_dn = g.addLine(pts["i"][0], pts["o"][0]), g.addLine(pts["o"][2], pts["i"][2])
    bnd_up, bnd_dn = g.addLine(pts["o"][0], pts["b"][0]), g.addLine(pts["b"][2], pts["o"][2])
    ground = g.addPlaneSurface([g.addCurveLoop([top, right, bottom, gnd_dn, -arcs["b"][1], -arcs["b"][0], gnd_up])])
    lining = g.addPlaneSurface([g.addCurveLoop([arcs["i"][0], arcs["i"][1], -lin_dn, -arcs["o"][1], -arcs["o"][0], -lin_up])])
    band = g.addPlaneSurface([g.addCurveLoop([arcs["o"][0], arcs["o"][1], -bnd_dn, -arcs["b"][1], -arcs["b"][0], -bnd_up])])
    nq = c.n_theta // 2 + 1
    for k in arcs:
        for a in arcs[k]: g.mesh.setTransfiniteCurve(a, nq)
    for l in (lin_up, lin_dn): g.mesh.setTransfiniteCurve(l, c.n_r + 1)
    for l in (bnd_up, bnd_dn): g.mesh.setTransfiniteCurve(l, c.n_b + 1)
    g.mesh.setTransfiniteSurface(lining, cornerTags=[pts["i"][0], pts["i"][2], pts["o"][2], pts["o"][0]])
    g.mesh.setTransfiniteSurface(band, cornerTags=[pts["o"][0], pts["o"][2], pts["b"][2], pts["b"][0]])
    for s in (lining, band, ground): g.mesh.setRecombine(2, s)
    g.synchronize()
    fd = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(fd, "CurvesList", list(arcs["b"]))
    gmsh.model.mesh.field.setNumber(fd, "Sampling", 300)
    ft = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(ft, "InField", fd)
    gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_lin); gmsh.model.mesh.field.setNumber(ft, "SizeMax", c.h_far)
    gmsh.model.mesh.field.setNumber(ft, "DistMin", 0.6 * Ro); gmsh.model.mesh.field.setNumber(ft, "DistMax", 5.0 * Ro)
    gmsh.model.mesh.field.setAsBackgroundMesh(ft)
    for opt, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                   ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 8), ("Mesh.RecombinationAlgorithm", 1)):
        gmsh.option.setNumber(opt, v)
    gmsh.model.addPhysicalGroup(2, [ground, band], name="ground")
    gmsh.model.addPhysicalGroup(2, [lining], name="lining")
    gmsh.model.addPhysicalGroup(1, [top], name="top")
    gmsh.model.addPhysicalGroup(1, [right], name="right")
    gmsh.model.addPhysicalGroup(1, [bottom], name="bottom")
    gmsh.model.addPhysicalGroup(1, [gnd_up, gnd_dn, lin_up, lin_dn, bnd_up, bnd_dn], name="sym_x")
    gmsh.model.addPhysicalGroup(1, list(arcs["i"]), name="inner")
    gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2)
    d.mkdir(parents=True, exist_ok=True); gmsh.write(str(d / "dd3d.msh")); gmsh.finalize()
    ms = Meshes.from_gmsh(d / "dd3d.msh", dim=2, reindex=True, log=False)
    dom = ms["domain"]
    cc = dom.cell_centers().points
    rc = np.hypot(cc[:, 0], cc[:, 1] + zt)
    mid = np.where(rc < Ro, 1, np.where(rc < Rb, 2, 0)).astype(np.int32)
    dom.cell_data["MaterialIDs"] = mid
    ms.save(d, overwrite=True)
    return dict(n_cells=int(dom.n_cells), n_lining=int((mid == 1).sum()), n_band=int((mid == 2).sum()))


def band_prj() -> str:
    s = dd.PRJ
    s = s.replace("""            <process_variables>""", """            <constitutive_relation id="2">
                <type>LinearElasticIsotropic</type>
                <youngs_modulus>E_band</youngs_modulus><poissons_ratio>nu_band</poissons_ratio>
            </constitutive_relation>
            <process_variables>""", 1)
    m0 = s[s.index('        <medium id="0">'):s.index('        <medium id="1">')]
    s = s.replace("    </media>", m0.replace('<medium id="0">', '<medium id="2">') + "    </media>", 1)
    s = s.replace("""        <parameter><name>zero</name>""", """        <parameter><name>E_band</name><type>Constant</type><value>{E_b}</value></parameter>
        <parameter><name>nu_band</name><type>Constant</type><value>{nu_b}</value></parameter>
        <parameter><name>zero</name>""", 1)
    return s


def run(c: Band) -> dict:
    d = dd.WORK / c.name
    if d.exists(): shutil.rmtree(d)
    info = build_mesh(c, d)
    pairs, t_end = dd.time_pairs(c)
    (d / "dd3d.prj").write_text(band_prj().format(
        E=repr(c.E), nu=repr(c.nu), El=repr(c.El), nul=repr(c.nul), k=repr(c.k), k_lin=repr(1e-30),
        biot_lin=repr(0.0), mu=repr(c.mu), t_end=repr(t_end), pairs=pairs, p_base_expr=f"-{c.du!r}",
        E_b=repr(c.E_b), nu_b=repr(c.nu_b)))
    out = d / "out"; out.mkdir()
    r = subprocess.run(["ogs", "-o", str(out.resolve()), "-l", "error", "dd3d.prj"],
                       cwd=str(d.resolve()), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(c.name + " failed: " + (r.stdout + r.stderr)[-900:])
    return info


def analyse(c: Band, info) -> dict:
    from interface_compare import case as ic_case
    v = lc.last_vtu(c.name)
    ip = ip_post.analyse(c, v)
    ex = ic_case(c.t, E_s=c.E, nu_s=c.nu, E_l=c.El, nu_l=c.nul, R=c.R, z_t=c.z_t, du_l=c.du_local)
    mesh = pv.read(v)
    m0 = pv.read(sorted((dd.WORK / c.name / "out").glob("dd3d_ts_0_*.vtu"))[0])
    st = dd.state(c, mesh, dd.corner_ids(m0))
    return dict(name=c.name, delta=c.delta, shear_ratio=c.shear_ratio, normal_ratio=c.normal_ratio,
                G_b=c.G_b, nu_b=c.nu_b, mesh=info, F=c.F,
                fe=dict(T2=abs(ip["T2"]), M2=abs(ip["M2"]), T0=ip["T0"], T3=ip["T3"], M3=ip["M3"]),
                smooth=dict(T2=abs(ex["smooth"]["T2"]), M2=abs(ex["smooth"]["M2"])),
                bonded=dict(T2=abs(ex["bonded"]["T2"]), M2=abs(ex["bonded"]["M2"])),
                uy_centre=st["uy_centre"], oval=st["oval"])


if __name__ == "__main__":
    dd.WORK.mkdir(exist_ok=True)
    out = HERE / "slip_band.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    base = Band("slip_ref")
    cases = [base, replace(base, name="slip_ref_sr500", shear_ratio=500.0),
             replace(base, name="slip_ref_sr500_nu", shear_ratio=500.0, nu_b=0.49999),
             replace(base, name="slip_F4", E=8e6, t=0.50)]
    for c in cases if len(sys.argv) < 2 else [x for x in cases if x.name in sys.argv[1:]]:
        info = run(c)
        res[c.name] = analyse(c, info)
        out.write_text(json.dumps(res, indent=1, default=float))
        r = res[c.name]
        print(f"{c.name}: G_b={c.G_b:.3g} normal_ratio={c.normal_ratio:.4f} | T2 FE/smooth {r['fe']['T2']/r['smooth']['T2']:.4f} "
              f"M2 FE/smooth {r['fe']['M2']/r['smooth']['M2']:.4f} | smooth/bonded T2 {r['smooth']['T2']/r['bonded']['T2']:.3f} "
              f"M2 {r['smooth']['M2']/r['bonded']['M2']:.3f}", flush=True)
