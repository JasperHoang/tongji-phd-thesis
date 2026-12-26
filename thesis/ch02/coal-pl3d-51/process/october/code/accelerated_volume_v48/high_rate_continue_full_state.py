"""Continue an independently certified full fracture with finer time steps.

This is a new, explicitly identified continuation harness. It does not claim to
be the original fresh-seed harness. Fracture, arrival, closure, width-history and
cumulative leakoff fields are restored exactly; material and elasticity objects
are rebuilt from the pinned configuration. The native PDE, all v15 guards and
the original seed-based mass balance remain in force.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
PROJECT = Path(r"G:\thesis_code\Fortran转Python_sr311")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_serializer():
    path = PROJECT / "research/b106_scan_20261008/u013_guard_repro/observer.py"
    spec = importlib.util.spec_from_file_location("continuation_numeric_serializer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_prefix(source: Path, results: Path, old, serializer, config: dict, np):
    """Copy only the actual accepted prefix; never reinterpret a later branch."""
    old_results = source / "results"
    summary = read(old_results / "summary.json")
    with (old_results / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    prefix = [row for row in rows if float(row["time_s"]) <= float(old.time)]
    if not prefix or float(prefix[-1]["time_s"]) != float(old.time):
        raise ValueError("Checkpoint is not on the source's current accepted branch")
    if any(float(b["time_s"]) <= float(a["time_s"]) for a, b in zip(prefix, prefix[1:])):
        raise ValueError("Non-monotonic source prefix")
    actual_volume = float(np.sum(old.w) * old.mesh.EltArea)
    if abs(actual_volume - float(prefix[-1]["volume_m3"])) > 1.e-11:
        raise ValueError("Full-state width does not match the source branch")
    if abs(float(np.sum(old.LkOffTotal)) - float(prefix[-1]["leakoff_m3"])) > 1.e-11:
        raise ValueError("Full-state cumulative leakoff does not match the source branch")
    certificates = [json.loads(line) for line in
        (source / "patch_evidence/accepted_supply_guard/accepted_supply.jsonl").read_text("utf-8").splitlines()]
    matches = [c for c in certificates if float(c["time_s"]) == float(old.time)
        and c.get("width_sha256") == hashlib.sha256(old.w.tobytes()).hexdigest()
        and c.get("fluid_pressure_sha256") == hashlib.sha256(old.pFluid.tobytes()).hexdigest()
        and c.get("front_sha256") == hashlib.sha256(old.Ffront.tobytes()).hexdigest()
        and c.get("actual_leakoff_sha256") == hashlib.sha256(old.LkOff.tobytes()).hexdigest()
        and c.get("passed") is True]
    # Repeated native output calls can write byte-identical certificates.
    # Require exactly one unique record; differing certificates still reject.
    if not matches or len({json.dumps(c, sort_keys=True) for c in matches}) != 1:
        raise ValueError("Need one unique exact supply certificate for checkpoint")
    for row in prefix[1:]:
        certs = [c for c in certificates if float(c["time_s"]) == float(row["time_s"])
                 and c.get("passed") is True and c.get("minimum_fluid_pressure_pa", -1) >= 0]
        if not certs:
            raise ValueError("An accepted prefix row has no nonnegative pressure certificate")
        from volume_schedule import pumped
        total = summary["seed_volume_m3"] + pumped(config, float(row["time_s"]), summary["seed_time_s"])
        if abs(float(row["volume_m3"]) + float(row["leakoff_m3"]) - total) / total > 1.e-6:
            raise ValueError("Source prefix violates original seed-based mass conservation")
    copied = {}
    names = ["seed_state.npz", "seed_state_front.csv", "seed_checks.json",
             "coordinate_metadata.json", "geology_metadata.json"]
    names.extend(p.name for p in old_results.glob("state_*.npz")
                 if float(np.load(p, allow_pickle=False)["time_s"]) <= float(old.time))
    names.extend(Path(name).stem + "_front.csv" for name in list(names) if name.startswith("state_") and name.endswith(".npz"))
    for name in names:
        src = old_results / name
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, results / name)
        copied[str(src.resolve())] = sha(src)
        if sha(results / name) != copied[str(src.resolve())]:
            raise RuntimeError("Prefix copy digest mismatch")
    write(results.parent / "prefix_certificate.json", {
        "source_run": str(source.resolve()), "checkpoint_time_s": float(old.time),
        "history_rows": len(prefix), "original_seed_time_s": summary["seed_time_s"],
        "original_seed_volume_m3": summary["seed_volume_m3"],
        "source_history_sha256": sha(old_results / "history.csv"),
        "source_supply_journal_sha256": sha(source / "patch_evidence/accepted_supply_guard/accepted_supply.jsonl"),
        "copied_source_files": copied, "exact_checkpoint_supply_certificate": matches[0],
        "all_prefix_rows_pressure_and_global_mass_checked": True})
    write(results.parent / "prefix_history.json", {"rows": prefix})
    return prefix, summary, matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="Relative full-state NPZ path inside source run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-dt", type=float, required=True)
    parser.add_argument("--tail-rate", type=float, required=True, help="Authorized added tail rate, m3/min")
    parser.add_argument("--stop-elapsed", type=float, default=120.)
    parser.add_argument('--initial-dt',type=float,default=.02)
    args = parser.parse_args()
    if not 0 < args.max_dt <= 1. or not 0 < args.stop_elapsed <= 120.:
        raise ValueError("Declare a positive refined time limit and a target no later than 120s")
    source = args.source.resolve()
    checkpoint = (source / args.checkpoint).resolve()
    checkpoint.relative_to(source)
    schema_path = checkpoint.with_name(checkpoint.stem + "_schema.json")
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    results = output / "results"
    results.mkdir()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache")
    import numpy as np
    sys.path.insert(0, str(PROJECT / "single_fracture"))
    import run as native
    from mesh_config import make_mesh
    from geology_factory import load_geology
    from solver_compat import keep_matvec_vector
    from cellwise_material_adapter import install_cellwise_material_adapter
    from front_state_consistency import install_front_state_guard
    from scheduled_time_steps import install_scheduled_time_steps
    from ehl_operator_cache import install_ehl_operator_cache
    from active_index_cache import install_active_index_cache
    from ssd_v15.repairs import Composite
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from actual_attempt_limit import ActualAttemptLimit
    from globalized_front import GlobalizedFront
    from coupling_certificate import CouplingCertificate
    from wet_flux import WetFlux
    from direct_observer import DirectAssemblyObserver
    from trial_supply import TrialSupply
    from contact_cycle import ContactCycle
    from exact_partial_identity import ExactPartialIdentity
    from exact_wet_faces import ExactWetFaces
    from formal_geometry import StrictRoots
    from exact_history import ExactPersistence, schema_identity

    serializer = load_serializer()
    with np.load(checkpoint, allow_pickle=False) as saved:
        restored = serializer.thaw_object({k: saved[k].copy() for k in saved.files}, read(schema_path))
    # Restore native methods without invoking an initializer or changing arrays.
    fracture = object.__new__(native.Fracture)
    fracture.__dict__.update(vars(restored))
    cfg = read(source / "config.json")
    original_cfg = json.loads(json.dumps(cfg))
    mesh = make_mesh(cfg["mesh"])
    for key, value in vars(fracture.mesh).items():
        other = getattr(mesh, key)
        if isinstance(value, np.ndarray):
            same = np.array_equal(value, other, equal_nan=True)
        else:
            same = value == other
        if not same:
            raise ValueError("Reconstructed mesh differs: " + key)
    fracture.mesh = mesh
    rows, parent_summary, cert = prepare_prefix(source, results, fracture, serializer, cfg, np)
    seed_time = float(parent_summary["seed_time_s"])
    seed_volume = float(parent_summary["seed_volume_m3"])
    from volume_schedule import install_measure
    from authorized_schedule import retained_schedule
    cfg, requested_target = retained_schedule(original_cfg, seed_time, float(fracture.time), args.tail_rate)
    measure_original = install_measure(native)
    # The original seed rate remains in cfg for exact seed validation; PDE uses
    # the explicit two-row native injection schedule below.
    config_path = output / "config.json"
    write(config_path, cfg)
    write(results / "config.json", cfg)
    native.record_run_provenance(results, config_path)
    protected = [checkpoint, schema_path, source / "config.json", source / "results/history.csv",
                 ROOT / "inputs/heterogeneous_q030/stress_field.npz"]
    source_hash_manifest = source / "source_sha256.json"
    for relative, expected in read(source_hash_manifest).items():
        sealed = (source / relative).resolve()
        sealed.relative_to(source)
        if sha(sealed) != expected:
            raise ValueError("Sealed source digest mismatch: " + relative)
        protected.append(sealed)
    protected.append(source_hash_manifest)
    sources = [Path(__file__).resolve(), Path(__file__).with_name("actual_attempt_limit.py"), Path(__file__).with_name("globalized_front.py"), Path(__file__).with_name("coupling_certificate.py"), *list((ROOT / "code/ssd_v15").rglob("*.py")),
               PROJECT / "single_fracture/run.py"]
    sources.extend(Path(__file__).with_name(name) for name in
                   ('wet_flux.py','wet_geometry.py','authorized_schedule.py','unique_retries.py','adaptive_start.py',
                    'direct_observer.py','trial_supply.py','geometry_check.py','contact_cycle.py'))
    sources.extend([ROOT / "code/volume_schedule.py", Path(__file__).with_name("validate_variable_results.py")])
    sources.extend(Path(__file__).with_name(name) for name in
                   ('exact_partial_identity.py','exact_wet_faces.py','formal_geometry.py',
                    'interval_edge_front.py','root_certificate.py','exact_geometry.py','exact_history.py',
                    'authorized_audit_full_continuation.py'))
    sources.extend([ROOT / "code/verify_delivery.py",
                    PROJECT / "single_fracture/output_history.py",
                    PROJECT / "research/b106_scan_20261008/u013_guard_repro/observer.py"])
    frozen = {str(p): sha(p) for p in [*protected, *sources]}
    manifest = {"mode": "accelerated_volume_v48_exact_geometry_authorized_rate", "started_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "source": str(source), "checkpoint": str(checkpoint),
        "checkpoint_time_s": float(fracture.time), "target_time_s": requested_target,
        "max_dt_s": args.max_dt, "verified_initial_dt_s": args.initial_dt, "actual_step_cap_enforced": True, "preserved_original_seed": True,
        "controller_rollback_queue_rebuilt": True, "native_PDE_and_contact_tolerances_unchanged": True,
        "outer_trial_backtracking": True, "additional_unrelaxed_width_residual": True,
        "physical_configuration_unchanged": cfg == original_cfg, "sources_sha256": frozen,
        "completion_claimed": False}
    branch_manifest = source / "recovery_branch_manifest.json"
    if branch_manifest.is_file():
        manifest["explicit_recovery_branch"] = read(branch_manifest)
        manifest["recovery_branch_manifest_sha256"] = sha(branch_manifest)
    manifest.update(rate_schedule=cfg["injection_schedule"], target_added_volume_m3=3.6,
                    actual_switch_elapsed_s=cfg["accelerated_switch_elapsed_s"],
                    original_history_and_seed_unchanged=True,
                    rate_change_explicitly_authorized=True)
    manifest.update(spatial_discretization='midpoint_wet_area_and_face_fraction',
                    linear_solver='native_direct',
                    mobility_width='whole_cell_average / actual_wet_fraction',
                    storage_width='unchanged_whole_cell_average',
                    every_step_independent_front_geometry=True,
                    changed_discretization_start_time_s=float(fracture.time),
                    validated_for_publication=False)
    manifest['exact_repeated_contact_system_early_failure']=True
    manifest.update(executed_prefix_pumping_history_retained=True, distinct_halved_retries=True,
                    wet_geometry_algorithm='numeric_rectangle_clipping_plus_exact_certified_partial_full_faces')
    manifest.update(implementation_variant='accelerated_volume_v48',
                    strict_interval_nonroot_rejection=True,
                    exact_partial_identity_correct_rounding=True,
                    exact_shared_partial_wet_face_certificates=True,
                    accepted_state_identity='binary64 absolute time plus complete schema/array hash',
                    original_nine_acceptance_checks_retained=True)
    manifest.update(accelerated_tail_rate_m3_min=args.tail_rate,
                    accelerated_switch_time_s=float(fracture.time),
                    original_accepted_pumping_history_preserved=True)
    write(output / "continuation_manifest.json", manifest)
    geology = load_geology(cfg, config_path)
    fields = geology.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
    eprime = cfg["young_modulus_pa"] / (1 - cfg["poisson_ratio"] ** 2)
    mat = native.MaterialProperties(mesh, eprime, toughness=fields["toughness_pa_sqrt_m"],
        confining_stress=fields["stress_pa"], Carters_coef=fields["carter_m_sqrt_s"], minimum_width=1.e-8)
    material = install_cellwise_material_adapter(mat, geology)
    fluid = native.FluidProperties(viscosity=cfg["viscosity_pa_s"])
    schedule=cfg['injection_schedule']
    injection = native.InjectionProperties(np.asarray([[0.]+[s['start_time_s'] for s in schedule[1:]],
        [s['rate_m3_s'] for s in schedule]]), mesh, source_coordinates=[0., 0.])
    sim = native.SimulationProperties()
    sim.finalTime = requested_target
    sim.terminating_criterion = lambda fr: fr.time < sim.finalTime
    sim.set_solTimeSeries(np.asarray(cfg["snapshot_times_s"]))
    sim.plotFigure = False
    sim.plotVar = []
    sim.saveToDisk = True
    sim.set_outputFolder(str(results / "upstream"))
    sim.log2file = False
    sim.frontAdvancing = "implicit"
    sim.projMethod = "LS_continousfront"
    sim.useBlockToeplizCompression = True
    sim.EHL_iter_lin_solve = False
    sim.maxFrontItrs = 50
    sim.enableRemeshing = False
    sim.tmStpPrefactor = cfg.get("time_step_prefactor", .5)
    sim.timeStepLimit = args.max_dt
    sim.forceTmStpLmtANDLmtAdvTo2cells = True
    sim.maxTimeSteps = cfg.get("max_time_steps", 4000)
    C = native.load_isotropic_elasticity_matrix_toepliz(mesh, eprime, C_precision=np.float64, Kernel="R0")
    keep_matvec_vector(C)
    capture_dir = output / "capture"
    capture_dir.mkdir()
    (capture_dir / "accepted_states").mkdir()

    class ContinuationController(native.ExportController):
        def output(self, fr):
            frozen_state = serializer.freeze_object(fr)
            self.output_history.bind_state(float(fr.time), schema_identity(frozen_state[1]))
            before = self.output_history.journal_count
            super().output(fr)
            if self.output_history.journal_count != before:
                name = f"output_{self.output_history.journal_count:06d}"
                record = serializer.save_state(capture_dir / "accepted_states", name, frozen_state)
                for suffix in (".npz", "_schema.json"):
                    shutil.copyfile(capture_dir / "accepted_states" / (name + suffix),
                                    capture_dir / ("last_accepted_full" + suffix))
                with (capture_dir / "accepted_full_index.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"time_s": float(fr.time), "time_hex": float(fr.time).hex(), "state_identity_sha256": schema_identity(frozen_state[1]), "full_state": record, **self.output_history.last_record_identity}) + "\n")
                write(output / "progress.json", {"updated_utc": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(), "time_s": float(fr.time), "elapsed_from_seed_s": float(fr.time) - seed_time,
                    "remaining_s": requested_target - float(fr.time), "accepted_tail_rows": self.output_history.journal_count,
                    "mass_relative_error": self.history[-1]["mass_relative_error"], "completion_claimed": False})

    persistence = ExactPersistence(native).install()
    controller = ContinuationController(fracture, mat, fluid, injection, sim, C=C,
        config=cfg, output_dir=results, initial_volume=seed_volume, initial_time=seed_time)
    controller.output_history.rows[:] = rows
    controller.history = controller.output_history.rows
    controller.output_history.register_state(float(fracture.time), schema_identity(serializer.freeze_object(fracture)[1]))
    controller.write_history()
    controller.geology_provider = geology
    controller.material_refresh_adapter = material
    guard = install_front_state_guard()
    controller.front_state_guard = guard
    scheduler = install_scheduled_time_steps(cfg["snapshot_times_s"], sim.finalTime)
    controller.scheduled_time_steps = scheduler
    cache = install_ehl_operator_cache()
    indices = install_active_index_cache()
    patch = Composite(output / "patch_evidence")
    failure = None
    actual_limit = None
    coupling = None
    coupling_certificate = None
    direct = wet = trial_supply = None
    contact_cycle = None
    retries = None
    adaptive = None
    strict_roots = exact_partial = exact_faces = None
    started = time.perf_counter()
    logging.basicConfig(level=logging.WARNING)
    try:
        patch.install()
        strict_roots = StrictRoots(output / 'strict_root_certificates.jsonl').install()
        exact_partial = ExactPartialIdentity(output / 'exact_partial_identity').install()
        contact_cycle = ContactCycle(patch.native.base, output / 'contact_cycle').install()
        direct = DirectAssemblyObserver(patch.supply).install()
        wet = WetFlux(output / 'wet_flux', patch.native.geometry).install()
        import wet_flux as wet_module
        exact_faces = ExactWetFaces(wet_module, output / 'exact_wet_faces').install()
        trial_supply = TrialSupply(patch.supply, patch.native.geometry,
                                   output / 'provisional_supply.jsonl').install()
        # Copy the exact original certificate, bound to all four saved arrays.
        module = sys.modules[type(patch.accepted).__module__]
        patch.supply.certificates[module.state_key(fracture.time, fracture.w, fracture.pFluid)] = cert
        coupling = GlobalizedFront(patch.native.geometry, patch.output / "globalized_front", relaxation=.5, decrease=True).install()
        actual_limit = ActualAttemptLimit(args.max_dt).install()
        from unique_retries import UniqueRetries
        retries = UniqueRetries(args.max_dt).install()
        from adaptive_start import AdaptiveStart
        adaptive = AdaptiveStart(args.initial_dt,args.max_dt,output/'adaptive_steps.jsonl').install()
        coupling_certificate = CouplingCertificate(coupling, output / "coupled_acceptance.jsonl").install()
        controller.run()
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        failure = error
        write(output / "failure.json", {"type": type(error).__name__, "message": str(error),
              "traceback": traceback.format_exc()})
    finally:
        controller.export_state(controller.fracture, "last_accepted_state")
        serializer.save_state(capture_dir, "last_accepted_full", serializer.freeze_object(controller.fracture))
        if coupling_certificate is not None:
            coupling_certificate.uninstall()
        if adaptive is not None:
            adaptive.uninstall()
        if retries is not None:
            retries.uninstall()
        if actual_limit is not None:
            actual_limit.uninstall()
            write(output / "actual_step_limit.json", {"maximum_s": args.max_dt,
                "every_actual_attempt_capped": True, "events": actual_limit.events,
                "successful_duration_checked": True})
        if trial_supply is not None:
            trial_supply.uninstall()
        if exact_faces is not None:
            exact_faces.uninstall()
        if wet is not None:
            wet.uninstall()
        if direct is not None:
            direct.uninstall()
        if contact_cycle is not None:
            contact_cycle.uninstall()
        if coupling is not None:
            coupling.uninstall()
        if exact_partial is not None:
            exact_partial.uninstall()
        if strict_roots is not None:
            strict_roots.uninstall()
        patch.uninstall()
        persistence.uninstall()
        indices.uninstall()
        cache.uninstall()
        scheduler.export(results / "scheduled_time_steps.json")
        scheduler.uninstall()
        guard.export(results / "front_state_guard.json")
        guard.uninstall()
        material.export(results / "material_refresh_adapter.json")
        material.uninstall()
    final = controller.fracture
    summary = {key: value for key, value in parent_summary.items() if key not in {
        "failure", "final", "output_history", "successful_time_steps", "reached_final_time", "wall_time_s"}}
    reached = abs(float(final.time) - requested_target) <= 1.e-7
    summary.update(config=cfg, wall_time_s=time.perf_counter() - started,
        reached_final_time=reached, successful_time_steps=int(controller.successfulTimeSteps),
        final=native.measure(final, seed_volume, seed_time, cfg),
        max_mass_relative_error=max(float(row["mass_relative_error"]) for row in controller.history),
        output_history=controller.output_history.report(),
        continuation=manifest, failure=None if failure is None else {"type": type(failure).__name__, "message": str(failure)})
    if not reached and failure is None:
        summary["failure"] = {"type": "IncompleteContinuation", "message": "Native solver stopped before requested target"}
    for key, filename in (("coordinates","coordinate_metadata.json"), ("seed_checks","seed_checks.json")):
        summary[key] = read(results / filename)
    if (results / "run_provenance.json").exists():
        summary["solver_commit"] = read(results / "run_provenance.json").get("solver_commit")
    summary["target_added_volume_m3"] = 3.6
    summary["injection_schedule"] = cfg["injection_schedule"]
    write(results / "summary.json", summary)
    controller.write_history()
    sources_unchanged = all(sha(Path(path)) == digest for path, digest in frozen.items())
    validation = None
    if reached and failure is None and sources_unchanged:
        from validate_variable_results import validate
        validation = validate(results)
        write(results / "validation.json", validation)
    accepted = reached and failure is None and sources_unchanged and validation is not None and validation["passed"] is True
    write(output / "execution.json", {"finished_utc": datetime.now(timezone.utc).isoformat(),
        "native_reached_target": reached, "sources_unchanged": sources_unchanged,
        "native_validation_passed": bool(validation and validation["passed"]),
        "independent_continuation_audit_still_required": True,
        "completion_claimed": False, "return_code": 0 if accepted else 1,
        "elapsed_from_seed_s": float(final.time) - seed_time, "wall_s": time.perf_counter() - started})
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())


