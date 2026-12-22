"""V6: layered conservative HM with restored V5 fracture springs, b^2/12 and WI."""
from __future__ import annotations
import argparse
import csv
import json
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
from layer_config import LayerConfig
from material_fields import MaterialFields
from mesh_tools import load_mesh, audit_mesh
from examples import box_mesh, synthetic_config
from fracture_contact import ContactParams
from v5_fracture import V5Mechanics
from solver import HMSimulator, TimeParams
from relperm import RelPermParams
from numerics import StepRejected, configure_linear_solver
from phase_inventory import densities

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE/"config"/"layers.json")
    p.add_argument("--mesh", type=Path, help="override portable NPZ mesh")
    p.add_argument("--preflight", action="store_true", help="check full mesh and fields without solving")
    p.add_argument("--smoke", action="store_true", help="run a small, explicitly synthetic demonstration")
    p.add_argument("--days", type=float)
    p.add_argument("--dt-days", type=float)
    p.add_argument("--p-wf", type=float, help="V5 distributed WI target pressure, MPa")
    p.add_argument("--WI-per-fracture", type=float, help="total V5 WI per fracture, m3 (default 1e-12)")
    p.add_argument("--aperture-mode", choices=["effective_stress", "geometric"], help="V5 aperture update law")
    p.add_argument("--Sw-init", type=float)
    p.add_argument("--boundary-Sw", type=float, help="saturation of exterior inflow")
    p.add_argument("--outer-boundary", choices=["pressure", "sealed"])
    p.add_argument("--K_n_h", type=float, help="empirical hydraulic closure stiffness, Pa/m")
    p.add_argument("--max-iter", type=int)
    p.add_argument("--linear-solver", choices=["auto", "scipy", "pardiso"], default="auto")
    p.add_argument("--no-plasticity", action="store_true")
    p.add_argument("--out", type=Path, help="new output directory (never overwrite an earlier run)")
    return p.parse_args(argv)


def build_model(cfg, mesh, args):
    mat = MaterialFields.from_config(cfg, mesh)
    g = cfg.global_params
    fm, fl, controls = g["fracture_mech"], g["fluid"], g.get("v6", {})
    if not 0 <= fm.get("alpha_f", 1) <= 1 or not 0 <= fm.get("psi_deg", 0) < 90:
        raise ValueError("Invalid V5 fracture Biot coefficient or dilation angle")
    cp = ContactParams(fm["K_n_Pa_per_m"], fm["K_s_Pa_per_m"], fm["mu_f"], not args.no_plasticity)
    phase_params = {"rho_o": fl["rho_kg_per_m3"]}
    phase_params.update(g.get("two_phase", {}))
    rp = RelPermParams(**phase_params)
    mech = V5Mechanics(mesh, mat, cfg, cp, alpha_f=fm.get("alpha_f", 1))
    dt_days = args.dt_days if args.dt_days is not None else (.001 if args.smoke else g["time"]["dt_days"])
    iterations = args.max_iter if args.max_iter is not None else controls.get("max_iter", 100)
    time_params = TimeParams(dt=dt_days*86400, max_iter=iterations,
                              max_cutbacks=controls.get("max_cutbacks", 12))
    pwf = args.p_wf if args.p_wf is not None else (19.5 if args.smoke else fl["p_wf_MPa"])
    sw = args.Sw_init if args.Sw_init is not None else controls.get("Sw_init", .4)
    exterior = args.outer_boundary if args.outer_boundary is not None else controls.get("outer_boundary", "pressure")
    stiffness = args.K_n_h if args.K_n_h is not None else controls.get("K_n_hydraulic", 1e9)
    wi = args.WI_per_fracture if args.WI_per_fracture is not None else controls.get("WI_per_fracture_m3", 1e-12)
    aperture_mode = args.aperture_mode or controls.get("aperture_mode", "effective_stress")
    sim = HMSimulator(mesh, mat, mech, rp, fl["p_0_MPa"]*1e6, pwf*1e6, sw0=sw,
                      outer_boundary=exterior, boundary_sw=args.boundary_Sw,
                      time_params=time_params, hydraulic_stiffness=stiffness,
                      aperture_min=fm["a_min_m"], aperture_max=fm["a_max_m"],
                      WI_per_fracture=wi, aperture_mode=aperture_mode,
                      psi=np.deg2rad(fm.get("psi_deg", 0)))
    return sim


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_linear_solver(args.linear_solver)
    cfg = LayerConfig.from_json(args.config)
    if args.smoke:
        mesh = box_mesh()
        cfg = synthetic_config(cfg)
    else:
        mesh = load_mesh(args.mesh or cfg.resolve_mesh_path())
    audit = audit_mesh(mesh)
    mat = MaterialFields.from_config(cfg, mesh)
    if not audit["valid_displacement_topology"]:
        raise ValueError("Mesh displacement topology failed acceptance")
    if args.preflight:
        result = {"mesh": audit, "materials": mat.audit(),
                  "boundary_model": "V5 full-fracture distributed WI on adjacent matrix cells; no wellbore",
                  "production_solve_performed": False}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    from datetime import datetime
    out = args.out or HERE/"cases"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_smoke" if args.smoke else "_production"))
    out.mkdir(parents=True, exist_ok=False)
    days = args.days if args.days is not None else (.005 if args.smoke else cfg.global_params["time"]["T_total_days"])
    if not np.isfinite(days) or days <= 0:
        raise ValueError("--days must be positive")
    print(f"V6: {mesh.n_cells} tetrahedra; {mesh.n_tris} V5 fracture triangles", flush=True)
    print("Building layered mechanics and geostatic reference...", flush=True)
    start = perf_counter()
    try:
        sim = build_model(cfg, mesh, args)
    except StepRejected as exc:
        (out/"failure.json").write_text(json.dumps({"stage": "geostatic_initialization",
                                                   "error": str(exc), "completed": False}, indent=2), encoding="utf-8")
        print(f"Initialization failed: {exc}", flush=True)
        return 2
    settings = {"version": "6.0.0", "synthetic": args.smoke, "days_requested": days,
                "model_revision": "v5_fracture_restore_20260909",
                "linear_solver": args.linear_solver,
                "p0_Pa": sim.p0, "WI_target_pressure_Pa": sim.p_wf,
                "time_controls": vars(sim.time), "fluid_relperm": vars(sim.rp),
                "layers": cfg.layers, "mechanical_bc": cfg.bc,
                "config_source": str(args.config.resolve()),
                "mesh_source": "synthetic generated 4m box" if args.smoke else str((args.mesh or cfg.resolve_mesh_path()).resolve()),
                "outer_boundary": sim.grid.outer_boundary,
                "contact": vars(sim.mechanics.contact.params),
                "fracture_alpha_f": sim.mechanics.contact.alpha_f,
                "fracture_dilation_angle_rad": sim.psi,
                "hydraulic_stiffness_Pa_per_m": sim.hydraulic_stiffness,
                "hydraulic_aperture_bounds_m": [sim.a_min, sim.a_max],
                "WI_per_fracture_m3": sim.grid.WI_per_fracture.tolist(),
                "aperture_mode": sim.aperture_mode,
                "boundary_Sw": sim.boundary_sw, "initial_Sw": float(sim.state.Sw[0]),
                "boundary_model": "V5 distributed WI at every fracture-adjacent matrix cell; no wellbore",
                "fracture_pressure": "mean of the two neighboring matrix-cell pressures",
                "fracture_storage": "none, as in V5; Sw_frac is a diagnostic mean",
                "hydraulic_aperture_law": "V5 bounded effective-stress/geometric law; k_f=b^2/12; C_f=b^3/12",
                "aperture_coupling": "start-of-step aperture sets cross-face permeability; new aperture used next step",
                "rate_volume_basis": "well_*_m3 uses V5 local donor conditions; *_at_BHP converts phase mass at p_wf; neither is a surface-standard volume",
                "synthetic_changes": "4m box; per-layer matrix permeability multiplied by 1000" if args.smoke else None,
                "mesh_audit": audit, "material_audit": mat.audit(),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(HERE.glob('*.py'))},
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()}
    (out/"resolved_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out/"initial_state.npz", **vars(sim.state))
    np.savez_compressed(out/"fracture_reference.npz", aperture_input=mesh.tri_aperture,
                        normal_jump=sim.mechanics.contact.un0, tangential_jump=sim.mechanics.contact.ut0,
                        normal_total_stress=sim.mechanics.contact.sigma_n0)
    history = []
    end = days*86400
    rho_w_bhp, rho_o_bhp = densities(np.array([sim.p_wf]), sim.p0, sim.rp)
    try:
        while sim.state.t < end-1e-8:
            diag = sim.advance(min(sim.time.dt, end-sim.state.t))
            diag["surface_water_m3_day_at_BHP"] = diag["surface_water_kg_s"]/float(rho_w_bhp[0])*86400
            diag["surface_oil_m3_day_at_BHP"] = diag["surface_oil_kg_s"]/float(rho_o_bhp[0])*86400
            history.append(diag)
            (out/"step_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"step {sim.state.step}: t={sim.state.t/86400:.6g}d, iterations={diag['iterations']}, "
                  f"cutbacks={diag['cutbacks']}, mass residual={diag['local_mass_residual']:.2e}", flush=True)
    except StepRejected as exc:
        np.savez_compressed(out/"last_accepted_state.npz", **vars(sim.state))
        (out/"failure.json").write_text(json.dumps({"error": str(exc), "accepted_time_days": sim.state.t/86400,
                                                   "completed": False}, indent=2), encoding="utf-8")
        print(f"Run stopped at last accepted state: {exc}", flush=True)
        return 2
    np.savez_compressed(out/"final_state.npz", **vars(sim.state))
    scalar_fields = [k for k, v in history[0].items() if not isinstance(v, list)]
    with (out/"step_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    inv_m, inv_f = sim.inventories(sim.state)
    balance = inv_m.total()+inv_f.total()+sim.state.cumulative_surface_mass+sim.state.cumulative_boundary_mass-sim.initial_mass
    summary = {"completed": True, "synthetic": args.smoke, "duration_days": sim.state.t/86400,
               "accepted_steps": sim.state.step, "elapsed_seconds": perf_counter()-start,
               "initial_total_mass_kg_water_oil": sim.initial_mass.tolist(),
               "final_total_mass_kg_water_oil": (inv_m.total()+inv_f.total()).tolist(),
               "cumulative_surface_mass_kg_water_oil": sim.state.cumulative_surface_mass.tolist(),
               "cumulative_well_volume_m3_water_oil": sim.state.cumulative_well_volume.tolist(),
               "cumulative_surface_volume_m3_at_BHP_water_oil":
                   (sim.state.cumulative_surface_mass/np.array([rho_w_bhp[0], rho_o_bhp[0]])).tolist(),
               "cumulative_boundary_mass_kg_water_oil": sim.state.cumulative_boundary_mass.tolist(),
               "global_balance_error_kg_water_oil": balance.tolist(),
               "geostatic_residual": sim.initial_geostatic_residual}
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
