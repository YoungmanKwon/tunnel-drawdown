# tunnel-drawdown

Code, input files and results accompanying

> Hwang, H.-J., & Kwon, Y.-M. (2026). *An exact relation between external and excavation loading of tunnel linings: application to groundwater drawdown.* Manuscript submitted.

This repository holds the code, input files and result files referred to by the manuscript's data availability statement. It contains no manuscript text. The snapshot corresponds to the first revision (R1) of the manuscript submitted to IJNAMG.

Everything in the paper — the inertness of the uniform mode, the reduction of the ovalizing mode to classical external loading, the loading-type factor 4(1−ν′)/(3−4ν′) relating external and excavation loading, the bonded and full-slip interface comparison, the third-harmonic correction, the exact solid-ring solution, the verification chain, the coupled hydro-mechanical (HM) finite element runs and the design chart — can be regenerated with open-source tools only ([OpenGeoSys 6](https://www.opengeosys.org), [ogstools](https://ogstools.opengeosys.org), [gmsh](https://gmsh.info), [SymPy](https://www.sympy.org), [PyVista](https://pyvista.org)).

## Quick start

```bash
# Linux / macOS / WSL
bash setup.sh          # creates .venv and installs pinned requirements (~1.5 GB of wheels, no compilation)
bash verify.sh         # runs the short verification chain (~5 min)
```

```powershell
# Windows (PowerShell); Python 3.11–3.14
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\verify.ps1
```

All scripts resolve their inputs relative to the repository root, taken from the location of the
script itself; set `TD_ROOT` to override it if the tree is split up.

Every `*_results.json` and `*_sweep*.json` file is committed, so all figures and tables reproduce **without** re-running the finite element models. The OGS output folders (`runs/`) are not committed; each script recreates them.

## Where each result in the paper comes from

Section, figure and table numbers are those of the manuscript submitted to IJNAMG (v5).

| Paper item | Script / file | Runtime (2 cores) |
|---|---|---|
| §3.1 Uniform-mode response, Eq. (4)–(5) | analytic; FE check `proj/drawdown_3b/drawdown_3b.py` → `dd_results.json` | ~7 min |
| §3.2 Proposition 1 (cancellation under lateral constraint), Eq. (6)–(8) | analytic; FE check `proj/drawdown_k0/drawdown_k0.py` → `k0_results.json` | ~5 min |
| §3.3 Proposition 2, thin-shell solution Eq. (12)–(14), coefficients Eq. (A.5)–(A.7) | `paper/theory/hoeg_check.py` → `hoeg_check.json` | < 1 min |
| §3.3 Proposition 3, loading-type factor, Eq. (10)–(11); full-slip thin shell Eq. (15); Appendix A.2, Eq. (A.10) | `paper/theory/interface_compare.py` → `n3_interface.json` | < 2 min |
| §3.3 and Appendix A.3, Table A.2: published thin-shell pairs, Einstein & Schwartz (excavation) vs Höeg / full-slip shell (external), differ by exactly λ | `paper/theory/published_pairs.py` | < 1 min |
| Appendix A.2, Eq. (A.8)–(A.9): general-*n* proof of the factor; ratios for *r*<sup>*n*+2</sup> far fields | `paper/theory/lambda_general.py` | < 1 min |
| §3.3 / Appendix A.2 ring forces for *r*<sup>*n*</sup> and *r*<sup>*n*+2</sup> far fields (1.22λ, 0.63λ) | `paper/theory/ring_farfield_check.py` | < 2 min |
| §3.3 Table 1 exact columns: external vs excavation loading of the same ring, *t*/*R* = 0.0125–0.20, *n* = 2, 3, bonded and full slip, *r*<sup>*n*</sup> and *r*<sup>*n*+2</sup> far fields | `paper/theory/loading_history_sweep.py` → `loading_history_sweep.json` | < 2 min |
| §3.3 Table 1 FE column (*n* = 2); Appendix B.2 loading-history check (λ for *n* = 2, 2(1−ν′) for *n* = 0, outer-boundary study) | `proj/es_verif/loading_ratio_fe.py` → `loading_ratio_fe.json` | ~5 min |
| §3.3 Table 1 FE column (*n* = 3); Appendix B.2 third-mode check, far field of the Airy function *r*<sup>3</sup> sin 3θ, half model | `proj/es_verif/loading_ratio_n3.py` → `loading_ratio_n3.json` | ~10 min |
| §3.2 Fig. 3 sensitivity of the uniform mode to the incremental lateral stress ratio *K* | `paper/figs/make_figs.py` (`fig_ksens`) | < 1 min |
| Fig. 1 drawdown conditions (I)(II)(III); Fig. 2 mechanisms | `paper/figs/make_figs.py` (`fig_configs`, `fig_theory`) | < 1 min |
| §4.1 Fig. 4, Table 2 verification under uniform drawdown, (I) and (II) | `proj/drawdown_3b/`, `proj/drawdown_k0/` → `make_figs.py` (`fig_n0`) | – |
| §4.2 Tables 3–5: mode decomposition, parameter sweep, coupled *a*<sub>T</sub>, *a*<sub>M</sub> (forces by direct Gauss-point quadrature) | `proj/drawdown_3d/layer_cases.py` (+ `ip_post.py`) → `layer_cases.json` (cases `L_*`, `S_*`) | ~60 min |
| §4.2 Fig. 5 interface pressure split into pore pressure and effective stress, drained and transient; *I*<sub>s</sub>, Ψ (Eq. 16) | `proj/drawdown_3d/revision_cases.py interface` → `revision_interface.json`; drawn by `make_figs.py` (`fig_interface`) | ~15 min |
| §4.3 Fig. 7, Table 6: three linings × crown cover (1–3 *R*) × distance to the layer base (1–4 *R*) | `proj/drawdown_3d/revision_cases.py grid` → `revision_grid.json`; drawn by `make_figs.py` (`fig_grid`) | ~2.5 h |
| Transient histories (Fig. 9 and §4.5 statements) | `proj/drawdown_3d/drawdown_3d.py` → `dd3d_results.json`; `n3_sweep_b.json`, `lowF_result.json` (fitted extraction, normalised histories) | ~40 min |
| §4.3 Table 5, Eq. (17)–(18): exact *n* = 3 coefficients *a*<sub>T</sub>, *a*<sub>M</sub> | `paper/theory/n3_ring.py` → `n3_ring_sweep.json` | < 2 min |
| §4.3 Fig. 6 section forces around the ring (direct Gauss-point quadrature, same extraction as Tables 3–6); Fig. 8 crown–invert pore-pressure difference | `make_figs.py` (`fig_ring` via `proj/drawdown_3d/ip_post.py`; `fig_pressure`) | < 1 min |
| §4.4 Table 7, Eq. (19) bonded and full-slip, exact and thin shell | `paper/theory/interface_compare.py` → `n3_interface.json` | < 2 min |
| §4.4 coupled full-slip interface (thin soft band), Appendix B.1 band convergence | `proj/drawdown_3d/slip_band.py` → `slip_band.json` | ~25 min |
| §4.5 Fig. 9 transient overshoot factor Θ; time-step convergence | `paper/sweeps/run_sweeps.py` → `sweep_results.json` (resumable) | ~45 min |
| §4.5 ramped drawdown (*τ*<sub>d</sub> = 0.1 and 1.0 *τ*<sub>ref</sub>): Θ, *I*<sub>s</sub>, Ψ; Appendix B.2 end-time check | `proj/drawdown_3d/revision_cases.py ramp`, then `ramp_summary` → `revision_ramp.json`, `revision_ramp_summary.json` | ~30 min |
| §5 Fig. 10 normalized ovalizing forces | `paper/theory/exact_ring.py` → `chart_data.json`; extended range by `extend_chart.py`; drawn by `make_figs.py` (`fig_chart`) | < 1 min |
| §5 Table 8 illustrative application (analytical column, analytical *a*<sub>T</sub>, *a*<sub>M</sub>) | `paper/theory/interface_compare.py` `case(0.30, E_s=10e6, nu_s=0.30, E_l=30e9, R=3.0, z_t=20.0)` and Eq. (17) | < 1 min |
| Table 8 coupled column (idealized continuous lining in a finite clay layer) | `proj/drawdown_3d/layer_cases.py` case `X_example` → `layer_cases.json` | ~5 min |
| §5 ovalization and settlement of the example (state history incl. `oval`, `uy_far_axis`) | `drawdown_3d.run(layer_cases.make("X_example"))` → `proj/drawdown_3d/example_rerun.json` | ~5 min |
| Appendix A.1 exact plane-strain solid-ring solution; Table A.1 thin-shell error | `paper/theory/exact_ring.py` (SymPy) → `exact_ring_results.json` | < 1 min |
| Appendix B.1 mesh, time stepping, Taylor–Hood | `proj/*/` mesh generators and `.prj` templates | – |
| Appendix B.2 Terzaghi consolidation, mesh and time convergence | `proj/terzaghi/convergence.py` → `convergence_results.json` | ~3 min |
| Appendix B.2 Mandel–Cryer effect | `benchmarks/ogs/HydroMechanics/StaggeredScheme/MandelCryer/mandelcryer.py` | ~2 min |
| Appendix B.2, Table B.1 Einstein–Schwartz and external-loading checks | `proj/es_verif/es_verif.py` → `es_results.json`; thick-lining check `thick_check.py` | ~4 min |
| Appendix B.2, Table B.1 extraction checks: infinite medium, quadrature vs exact | `proj/es_verif/thick_ip_check.py` → `thick_ip_check.json` | ~6 min |
| Appendix B.2, Table B.1 extraction checks: finite layer, fit window vs quadrature, 6 and 12 elements | `proj/drawdown_3d/extraction_check.py` (+ `ip_post.py`) → `extraction_check.json` | ~15 min |
| Appendix B.2 OGS HM regression set (10 cases) | `benchmarks/ogs/HydroMechanics/Verification/`, run by `verify.*` | ~1 min |
| All figures (vector PDF) | `paper/figs/make_figs.py` → `paper/figs/out/` | < 1 min |

## Layout

```
proj/            HM and dry finite element models (gmsh mesh generators, OGS .prj templates, post-processing)
paper/theory/    exact plane-strain solid-ring + medium solution (SymPy), interface and loading-type comparison, thin-shell comparison, chart data
paper/sweeps/    time-step convergence and transient sweeps
paper/figs/      figure generation (all ten figures)
benchmarks/ogs/  OpenGeoSys HM benchmark inputs used in the verification chain (see licence note below)
```

## Software versions

Pinned in `requirements.txt`: OpenGeoSys 6.5.8 (pip wheel, MFront, serial), ogstools 0.8.2, gmsh 4.15.2, PyVista 0.49, SymPy 1.14, NumPy 2.x. Results in the paper were produced with these versions on Linux (x86-64) and reproduced on Windows 11 with Python 3.14.

## Modelling notes

* Taylor–Hood elements (quadratic displacement, linear pressure): meshes must be quadratic (QUAD8/9); the mesh generators do this.
* OGS HM offers only backward Euler in time. It is dissipative, so transient peaks are underestimated at coarse steps; the monotonicity result of §4.5 is therefore checked under time refinement (`run_sweeps.py`, P2 cases).
* Sign convention in the post-processing: depth enters as *z* = *z*<sub>t</sub> − *R* sin θ, so the invert sits at θ = −π/2. The third-harmonic ratios *T*<sub>3</sub>/*T*<sub>2</sub> and *M*<sub>3</sub>/*M*<sub>2</sub> are consequently negative, and the two modes add at the invert. See `lining_forces_half` in `proj/drawdown_3d/drawdown_3d.py`.
* Einstein & Schwartz (1979) solve a ring installed in a medium already under the in-situ stress; Burns & Richard (1964) / Höeg (1968) solve a stress-free ring loaded from infinity, which is the external-loading problem used throughout the paper. For the uniform mode the two differ by the factor 2(1−ν′); for every mode *n* ≥ 2 whose far field derives from an Airy function ∝ *r*<sup>*n*</sup> (uniform deviator for *n* = 2, linear depth gradient for *n* = 3) the external-loading forces are 4(1−ν′)/(3−4ν′) times the excavation-loading forces, for either interface condition and any ring thickness (`interface_compare.py` checks this to 1e-8; `lambda_general.py` proves it for general *n*). Far fields with *r*<sup>*n*+2</sup> terms have no common factor (`ring_farfield_check.py`). Using the wrong reference gives an apparent 27–70 % "error".
* The design chart is limited to *F* ≤ 10⁴. Above that, *C* = *F t*²/(12*R*²) rather than *F* governs the ovalizing thrust, and a single *F* no longer fixes the curve.

## Licence

Code and data in this repository: MIT Licence (see `LICENSE`).
The files under `benchmarks/ogs/` are copied from the OpenGeoSys test suite (`Tests/Data/HydroMechanics`), © OpenGeoSys Community, BSD 3-Clause licence.

## Citation

See `CITATION.cff`.
