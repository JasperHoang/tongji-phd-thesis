"""Independent continuation audit: decode raw arrays without importing a solver."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def decode(path):
    schema = read(path.with_name(path.stem + "_schema.json"))
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}

    def field(node):
        kind = node["kind"]
        if kind in ("array", "numpy_scalar"):
            a = arrays[node["key"]]
            if a.dtype.str != node["dtype"] or list(a.shape) != node["shape"] or array_sha(a) != node["sha256_bytes"]:
                raise ValueError("Independent full-state digest mismatch")
            return a if kind == "array" else a[()]
        if kind == "literal":
            return node["value"]
        if kind == "float":
            return float.fromhex(node["hex"])
        if kind in ("list", "tuple"):
            value = [field(n) for n in node["items"]]
            return tuple(value) if kind == "tuple" else value
        if kind == "dict":
            return {field(k): field(v) for k, v in node["items"]}
        if kind == "object":
            return SimpleNamespace(**{k: field(v) for k, v in node["attributes"].items()})
        raise ValueError(kind)

    return field(schema)


def audit_base(run: Path, require_terminal: bool):
    from verify_delivery import Audit, independent_front_geometry, load_state
    from volume_schedule import pumped, rate_at
    checks = Audit()
    scope = run.name
    manifest = read(run / "continuation_manifest.json")
    cfg = read(run / "config.json")
    source = Path(manifest["source"])
    parent = read(source / "config.json")
    source_summary = read(source / "results/summary.json")
    if "explicit_recovery_branch" in manifest:
        branch_path = source / "recovery_branch_manifest.json"
        checks.check(branch_path.is_file() and sha(branch_path) == manifest.get("recovery_branch_manifest_sha256") and read(branch_path) == manifest["explicit_recovery_branch"], scope, "exact_declared_recovery_branch_retained")
    summary = read(run / "results/summary.json")
    prefix = read(run / "prefix_certificate.json")
    checks.check(manifest["mode"] == "accelerated_volume_v85_current_mobility_release", scope, "explicit_continuation_mode")
    mobility_path=Path(__file__).with_name('young_contact_mobility.py')
    mobility_installation=read(run/'young_contact_mobility/installation.json')
    checks.check(manifest.get('young_contact_mobility_scope') == 'all_free_current_unknown_original_contact_bound'
                 and manifest.get('young_contact_bound') == 'min_original_wHist_and_wc'
                 and manifest.get('accepted_width_pressure_clipping') is False,
                 scope,'declared_reviewed_current_free_mobility')
    checks.check(manifest.get('young_contact_mobility_candidate_sha256') == sha(mobility_path)
                 and manifest['sources_sha256'].get(str(mobility_path)) == sha(mobility_path)
                 and mobility_installation['candidate_sha256'] == sha(mobility_path),
                 scope,'exact_installed_young_contact_source')
    # Independent provenance of the only added supply-ordering correction.
    import ast
    from release_consistent_supply import transform, PINNED_NATIVE_SHA256
    release_path=Path(__file__).with_name('release_consistent_supply.py')
    native_path=Path(__file__).resolve().parents[1]/'ssd_v15/pressure_supply.py'
    release_installation=read(run/'release_consistent_supply/installation.json')
    original_tree=ast.parse(native_path.read_text('utf-8'))
    supply_class=next(n for n in original_tree.body if isinstance(n,ast.ClassDef) and n.name=='PressureSupply')
    solve_node=next(n for n in supply_class.body if isinstance(n,ast.FunctionDef) and n.name=='solve')
    expected_effective=transform(ast.unparse(solve_node))
    actual_effective=run/'release_consistent_supply/effective_solve.py'
    checks.check(manifest.get('release_consistent_supply_scope') == 'defer_negative_required_only_when_native_cap_release_changes_active_set'
        and manifest.get('original_supply_48_limit_and_final_bounds_retained') is True,
        scope,'declared_release_consistent_supply_scope')
    checks.check(manifest.get('release_consistent_supply_sha256') == sha(release_path)
        and manifest['sources_sha256'].get(str(release_path)) == sha(release_path)
        and release_installation.get('installed') is True
        and release_installation.get('candidate_sha256') == sha(release_path)
        and release_installation.get('native_supply_sha256') == sha(native_path) == PINNED_NATIVE_SHA256
        and release_installation.get('original_48_limit_cycle_and_final_bounds_retained') is True
        and release_installation.get('effective_solve_sha256') == sha(actual_effective)
        and actual_effective.read_text('utf-8') == expected_effective,
        scope,'exact_installed_release_consistent_supply_source')
    from authorized_schedule import retained_schedule
    expected_cfg,_=retained_schedule(parent,source_summary['seed_time_s'],
                                     manifest['checkpoint_time_s'],manifest['accelerated_tail_rate_m3_min'])
    checks.check(cfg == expected_cfg, scope, 'authorized_new_tail_and_exact_prefix_schedule')
    checks.check(abs(manifest['actual_switch_elapsed_s'] - (manifest['checkpoint_time_s'] - source_summary['seed_time_s'])) < 1.e-12, scope, 'actual_switch_matches_restored_checkpoint')
    checks.check(manifest.get('executed_prefix_pumping_history_retained') is True
                 and manifest.get('distinct_halved_retries') is True, scope, 'declared_recovery_protocol')
    checks.check(manifest.get('exact_repeated_contact_system_early_failure') is True, scope, 'declared_cycle_acceleration')
    checks.check(all(Path(path).is_file() and sha(Path(path)) == digest
        for path, digest in manifest["sources_sha256"].items()), scope, "all_sources_and_checkpoint_unchanged")
    # A short preflight may change only its declared target and requested times.
    physical = {k: v for k, v in cfg.items() if k not in ("final_time_s", "snapshot_times_s", "injection_schedule", "continuation_rate_m3_s", "target_added_volume_m3", "switch_time_s", "switch_elapsed_s", "added_volume_before_switch_m3", "original_seed_time_s")}
    physical_parent = {k: v for k, v in parent.items() if k not in ("final_time_s", "snapshot_times_s", "injection_schedule", "continuation_rate_m3_s", "target_added_volume_m3", "switch_time_s", "switch_elapsed_s", "added_volume_before_switch_m3", "original_seed_time_s")}
    physical={k:v for k,v in physical.items() if not k.startswith('accelerated_')}
    physical_parent={k:v for k,v in physical_parent.items() if not k.startswith('accelerated_')}
    checks.check(physical == physical_parent, scope, "original_physical_configuration")
    checks.check(summary["seed_time_s"] == source_summary["seed_time_s"]
        and summary["seed_volume_m3"] == source_summary["seed_volume_m3"], scope, "original_seed_clock_and_volume")
    checks.check(all(sha(Path(path)) == digest and sha(run / "results" / Path(path).name) == digest
        for path, digest in prefix["copied_source_files"].items()), scope, "prefix_snapshots_copied_byte_exact")
    prefix_rows = read(run / "prefix_history.json")["rows"]
    with (source / "results/history.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected_rows = [row for row in csv.DictReader(stream)
            if float(row["time_s"]) <= prefix["checkpoint_time_s"] + 1.e-9]
    checks.check(prefix_rows == expected_rows, scope, "unaltered_actual_source_history_prefix")
    prior = decode(Path(manifest["checkpoint"]))
    certificates = [json.loads(line) for line in
        (run / "patch_evidence/accepted_supply_guard/accepted_supply.jsonl").read_text("utf-8").splitlines()]
    full_states = sorted((run / "capture/accepted_states").glob("output_*.npz"))
    # Initial one-step preflight used the last-state recorder only.
    if not full_states:
        full_states = [run / "capture/last_accepted_full.npz"]
    previous_states = {round(float(prior.time), 9): prior}
    max_mass = 0.
    min_pressure = np.inf
    checked = 0
    for path in full_states:
        fr = decode(path)
        if abs(float(fr.time) - float(prior.time)) < 1.e-9:
            continue
        crack = np.asarray(fr.EltCrack, dtype=int)
        pf = fr.pFluid[crack]
        min_pressure = min(min_pressure, float(np.min(pf)))
        certs = [c for c in certificates if abs(c["time_s"] - float(fr.time)) < 1.e-9
            and c["width_sha256"] == array_sha(fr.w) and c["fluid_pressure_sha256"] == array_sha(fr.pFluid)
            and c["front_sha256"] == array_sha(fr.Ffront)
            and c.get("actual_leakoff_sha256") == array_sha(fr.LkOff) and c.get("passed") is True]
        checks.check(bool(certs), scope, "raw_tail_state_has_exact_supply_certificate:" + path.stem)
        if not certs:
            continue
        c = certs[-1]
        old = previous_states.get(round(c["old_time_s"], 9))
        checks.check(old is not None, scope, "old_full_state_for_step:" + path.stem)
        if old is None:
            continue
        from geometry_check import inspect as inspect_geometry
        geometry=inspect_geometry(old,fr)
        checks.check(geometry['passed'],scope,'independent_every_step_geometry:'+path.stem,str(geometry))
        dt = float(fr.time) - float(old.time)
        checks.check(0 < dt <= manifest["max_dt_s"] + 1.e-9, scope, "declared_refined_time_limit:" + path.stem)
        checks.check(np.all(np.isfinite(pf)) and np.all(pf >= 0), scope, "raw_pressure_finite_nonnegative:" + path.stem)
        checks.check(np.all(np.isfinite(fr.w)) and np.min(fr.w) >= -1.e-10, scope, "raw_aperture_admissible:" + path.stem)
        volume = float(np.sum(fr.w) * fr.mesh.EltArea)
        old_volume = float(np.sum(old.w) * old.mesh.EltArea)
        actual_leak = float(np.sum(fr.LkOff))
        mass = abs(volume - old_volume - rate_at(cfg, float(old.time)) * dt + actual_leak) / max(volume, 1.e-12)
        max_mass = max(max_mass, mass)
        checks.check(mass <= 1.e-6, scope, "independent_raw_step_mass:" + path.stem)
        # Native LkOffTotal is a scalar; LkOff is the per-cell last-step array.
        checks.check(abs(float(fr.LkOffTotal) - float(old.LkOffTotal) - actual_leak) <= 1.e-12,
            scope, "cumulative_leakoff_continuity:" + path.stem)
        checks.check(actual_leak >= -1.e-13 and actual_leak <= c["potential_Carter_volume_m3"] + 1.e-13
            and c["maximum_leakoff_bound_excess_m3"] <= 1.e-13
            and c["maximum_limited_pressure_error_pa"] <= .01, scope, "actual_Carter_supply_bounds:" + path.stem)
        checks.check(fr.mesh.hx == old.mesh.hx and fr.mesh.hy == old.mesh.hy
            and np.array_equal(fr.mesh.CenterCoor, old.mesh.CenterCoor), scope, "unmodified_mesh:" + path.stem)
        previous_states[round(float(fr.time), 9)] = fr
        checked += 1
    validation = read(run / "results/validation.json")
    checks.check(validation.get("passed") is True, scope, "native_full_history_snapshot_validation")
    target = float(cfg["final_time_s"])
    last = decode(run / "capture/last_accepted_full.npz")
    checks.check(abs(float(last.time) - target) < 1.e-7, scope, "real_full_state_at_target")
    final_files = [p for p in (run / "results").glob("state_*.npz")
        if abs(float(load_state(p)["time_s"]) - target) < 1.e-7]
    checks.check(len(final_files) == 1, scope, "one_actual_target_snapshot")
    if final_files:
        _, geometry = independent_front_geometry(load_state(final_files[0]))
        checks.check(geometry["passed"], scope, "true_polygon_area_matches_FillF", str(geometry))
    if require_terminal:
        checks.check(abs(pumped(cfg, target, source_summary["seed_time_s"]) - 3.6) < 1.e-10,
            scope, "actual_3p6_m3_added_volume")
        checks.check(cfg["injection_rate_m3_s"] == .03
                     and np.isfinite(cfg['accelerated_tail_rate_m3_s']) and cfg['accelerated_tail_rate_m3_s'] > 0. and cfg['accelerated_tail_rate_m3_s']*60 == manifest['accelerated_tail_rate_m3_min'],
                     scope, "requested_explicit_high_rate_tail")
    limit = read(run / "actual_step_limit.json")
    events = limit["events"]
    checks.check(manifest.get("actual_step_cap_enforced") is True
        and limit.get("every_actual_attempt_capped") is True and bool(events),
        scope, "strict_actual_attempt_protocol_explicit")
    checks.check(all(0 < event["forwarded_dt_s"] <= manifest["max_dt_s"] + 1.e-12 for event in events),
        scope, "every_rejected_and_accepted_attempt_capped")
    checks.check(all(0 < event["actual_returned_duration_s"] <= manifest["max_dt_s"] + 1.e-9
        for event in events if event.get("returned_status") == 1), scope, "every_successful_attempt_duration_capped")
    checks.check(checked > 0, scope, "actual_tail_steps_checked")
    return {"passed": not checks.errors, "check_count": checks.check_count, "errors": checks.errors,
        "accepted_tail_steps_independently_checked": checked,
        "maximum_raw_step_mass_relative_error": max_mass,
        "minimum_raw_tail_pressure_pa": float(min_pressure) if np.isfinite(min_pressure) else None,
        "elapsed_from_original_seed_s": float(last.time) - source_summary["seed_time_s"],
        "require_terminal": require_terminal, "source": str(source), "run": str(run)}



def audit(run: Path, require_terminal: bool):
    report = audit_base(run, require_terminal)
    manifest=read(run/'continuation_manifest.json')
    records=[json.loads(line) for line in (run/'coupled_acceptance.jsonl').read_text('utf-8').splitlines()]
    errors=[]
    count=0
    initial=decode(Path(manifest['checkpoint']))
    by_time={round(float(initial.time),9):initial}
    for path in sorted((run/'capture/accepted_states').glob('output_*.npz')):
        fr=decode(path)
        if float(fr.time)<=float(initial.time)+1.e-9:
            continue
        matches=[r for r in records if abs(r['time_s']-float(fr.time))<1.e-9
                 and r['width_sha256']==array_sha(fr.w) and r['pressure_sha256']==array_sha(fr.pFluid)
                 and r['front_sha256']==array_sha(fr.Ffront) and r['leakoff_sha256']==array_sha(fr.LkOff)]
        count+=1
        if not matches:
            errors.append('No exact coupling certificate: '+path.name)
            continue
        row=matches[-1]
        old=by_time.get(round(row['old_time_s'],9))
        if old is None:
            errors.append('Missing previous state for coupling certificate: '+path.name)
        elif row['kind']=='native_stagnant_same_footprint':
            if not np.array_equal(old.Ffront,fr.Ffront):
                errors.append('Native stagnant candidate changed its front: '+path.name)
        elif row['kind']=='converged_extended_front':
            ids=np.asarray(row['ribbon_ids'],dtype=int)
            if not np.array_equal(ids,old.EltRibbon):
                errors.append('Coupling ribbon differs from fixed accepted reference: '+path.name)
            a=np.asarray(row['trial_ribbon_width_m']);b=fr.w[ids]
            scale=1.e-10+1.e-3*np.maximum(np.maximum(np.abs(a),np.abs(b)),1.e-8)
            residual=float(np.max(np.abs(a-b)/scale))
            if not np.isfinite(residual) or residual>1. or abs(residual-row['unrelaxed_width_residual'])>1.e-10:
                errors.append('Unrelaxed width residual does not pass independently: '+path.name)
            if row['width_rtol']!=1.e-3 or row['width_atol_m']!=1.e-10:
                errors.append('Altered coupling tolerance: '+path.name)
        else:
            errors.append('Unknown coupling certificate kind: '+path.name)
        by_time[round(float(fr.time),9)]=fr
    if count!=report['accepted_tail_steps_independently_checked'] or count<1:
        errors.append('Coupling certificates do not cover every accepted tail state')
    report['check_count']+=count+1
    report['errors'].extend(errors)
    report['passed']=bool(report['passed'] and not errors)
    report['additional_coupling_states_checked']=count
    report['native_base_checks_preserved']=True
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--require-terminal", action="store_true")
    args = parser.parse_args()
    result = audit(args.run.resolve(), args.require_terminal)
    (args.run / "independent_continuation_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


