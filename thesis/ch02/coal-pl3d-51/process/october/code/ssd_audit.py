"""Independent checks for the declared v13 supply/pressure coupling; imports no solver code."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import inspect as std_inspect
import json
from pathlib import Path

import numpy as np

MODE = "implicit_incremental_contact_supply_ordered_ssd_v15"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def expected_assembly(original: ast.FunctionDef) -> tuple[str, str]:
    """Independently describe the only allowed change to three native functions."""
    count = 0

    class Preserve(ast.NodeTransformer):
        def visit_BinOp(self, node):
            nonlocal count
            if (isinstance(node.op, ast.Mult) and isinstance(node.left, ast.Constant)
                and node.left.value == 0. and ast.dump(node.right) == ast.dump(
                    ast.parse("LeakOff[active]", mode="eval").body)):
                count += 1
                return node.right
            return self.generic_visit(node)

    changed = Preserve().visit(original)
    if count != 1:
        raise ValueError(f"Unexpected active Carter expression count: {count}")
    return canonical_function(changed)


def canonical_function(function):
    # inspect.getsource + dedent changes indentation inside a method docstring.
    # Compare its cleaned text and every executable AST node independently.
    doc = ast.get_docstring(function)
    if (function.body and isinstance(function.body[0], ast.Expr)
        and isinstance(function.body[0].value, ast.Constant)
        and isinstance(function.body[0].value.value, str)):
        function.body = function.body[1:]
    return (std_inspect.cleandoc(doc or ""), ast.dump(function, include_attributes=False))


def identity(run: Path, audit, scope: str) -> dict:
    """Check actual frozen files and generated assembly, beyond a mode label."""
    manifest = read(run / "launch_manifest.json")
    declared = read(run / "coal_adapter_identity.json")
    composition = read(run / "patch_evidence/deep_retry_composition.json")
    audit.check(manifest.get("mode") == declared.get("mode") == MODE,
                scope, "recovery:mode_matches_manifest")
    audit.check(declared.get("physical_parameters_changed") is True
                and declared.get("layer_Carter_coefficients_changed") is False
                and declared.get("user_authorized_supply_and_pressure_constraints") is True
                and declared.get("source_project_mutated") is False,
                scope, "recovery:physical_source_unchanged_declaration")
    expected = {
        "mode": MODE, "front_scheme": "implicit", "maxReattempts": 24,
        "reAttemptFactor": .8, "upstream_v11_dependency_files_byte_identical": True,
        "active_contact_Carter_mass_source_retained": True,
        "FMM_interpolation_support_added_center_rings": 1,
        "causal_domain_local_ordered_FMM": True,
        "diagnostic_IO_spooled_to_SSD": True,
        "negative_absolute_pressure_candidates_rejected": True,
        "native_advance_time_step_body_changed": False,
        "PDE_and_contact_tolerances_changed": False,
        "stock_rollback_counter_changed": False, "physics_changed": True,
        "layer_Carter_coefficients_changed": False,
        "pressure_leakoff_complementarity_added": True,
        "user_authorized_supply_and_pressure_constraints": True,
    }
    for key, value in expected.items():
        audit.check(composition.get(key) == value, scope, "recovery:composition:" + key)
    sources = manifest.get("sources", [])
    patches = [r for r in sources if "ssd_v15" in Path(r.get("path", "")).parts]
    audit.check(len(patches) == 19, scope, "recovery:all_19_frozen_patch_dependencies", str(len(patches)))
    matched = 0
    for row in patches:
        path, snapshot = Path(row["path"]), Path(row["snapshot"])
        audit.check(snapshot.is_file() and sha(snapshot) == row["sha256"],
                    scope, "recovery:snapshot_hash:" + snapshot.name)
        audit.check(path.is_file() and sha(path) == row["sha256"],
                    scope, "recovery:source_still_frozen:" + path.name)
        if path.parent.name == "upstream_v11":
            baseline = ROOT / "code/deep_retry/upstream_v11" / path.name
            audit.check(baseline.is_file() and sha(baseline) == row["sha256"],
                        scope, "recovery:unchanged_v11:" + path.name)
            matched += 1
    audit.check(matched == 11, scope, "recovery:eleven_original_v11_dependency_files", str(matched))
    mapping = read(run/'patch_evidence/ssd_spool.json')
    transfer = read(run/'patch_evidence/ssd_spool_sync.json')
    audit.check(mapping.get('diagnostics_only') is True
                and mapping.get('scientific_outputs_redirected') is False
                and mapping.get('simulation_arrays_modified') is False
                and mapping.get('evidence_discarded') is False
                and mapping.get('sync_finished') is True,scope,'SSD:diagnostic_only_finished_mapping')
    stage=Path(mapping.get('SSD_stage','__missing__'))
    allowed=Path(r'C:\Users\CJHoang\.codex\visualizations\2026\10\27\01a17cf0-de28-79f3-aa3f-7e6f01d3e2cb\coal_pl3d_evidence_spool')
    safe=stage.is_relative_to(allowed) and stage.is_dir()
    audit.check(safe,scope,'SSD:retained_stage_within_declared_root')
    audit.check(transfer.get('passed') is True and transfer.get('all_files_copied_and_sha256_verified') is True,
                scope,'SSD:finished_transfer_receipt')
    if safe:
        rows=transfer.get('files',[])
        actual={p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}
        audit.check({row['file'] for row in rows}==actual and len(rows)==len(actual),scope,'SSD:complete_file_inventory')
        failures=[]
        for row in rows:
            source=stage/row['file']; destination=run/'patch_evidence'/row['file']
            if (not source.is_relative_to(stage) or not destination.is_relative_to(run/'patch_evidence')
                    or not source.is_file() or not destination.is_file()
                    or sha(source)!=row['sha256'] or sha(destination)!=row['sha256']):
                failures.append(row['file'])
        audit.check(not failures,scope,'SSD:independent_cross_disk_sha256',str(failures[:8]))
        retry=run/'actual_retry_settings.json'
        audit.check(retry.is_file() and (stage/'actual_retry_settings.json').is_file()
                    and sha(retry)==sha(stage/'actual_retry_settings.json'),scope,'SSD:case_root_retry_report_mirrored')
        controls=read(retry)
        audit.check(controls.get('observed_advance_calls',0)>0
                    and controls.get('first_call',{}).get('actual_maxReattempts')==24
                    and controls.get('last_call',{}).get('actual_reAttemptFactor')==.8,
                    scope,'SSD:real_native_retry_controls_observed')
    fmm_model = read(run/'patch_evidence/ordered_fmm/model.json')
    implementations = [row for row in patches if Path(row['path']).name=='correct_fmm.py']
    audit.check(len(implementations)==1, scope, 'ordered:implementation_in_frozen_manifest')
    if implementations:
        audit.check(fmm_model.get('implementation_sha256')==implementations[0]['sha256'],
                    scope, 'ordered:effective_implementation_matches_manifest')
    audit.check(fmm_model.get('native_sha256')=='54c731bcd5787e4d2629aaa9d7d903908d452e885ba13b957ac1fff9cd11a227',
                scope, 'ordered:pinned_native_FMM_source')
    for name, expected_value in (('accepted_neighbors_only',True),('causal_upwind_root',True),
                                ('lazy_keyed_priority_queue',True),('reset_domain_status_each_solve',True),
                                ('fixed_seeds_modified',False),('signed_increments_clipped',False),
                                ('physical_parameters_changed_by_FMM',False)):
        audit.check(fmm_model.get(name)==expected_value,scope,'ordered:model:'+name)
    native = [r for r in sources if Path(r.get("path", "")).name == "make_sys_back_subst_EHL.py"]
    if audit.check(len(native) == 1, scope, "recovery:native_assembly_source_found"):
        tree = ast.parse(Path(native[0]["snapshot"]).read_text(encoding="utf-8-sig"))
        for cls, name in ((None, "MakeEquationSystem_ViscousFluid_pressure_substituted_deltaP_sparse"),
                          (None, "make_local_elast_sys"), ("EHL_sys_obj", "_update_sys")):
            body = tree.body if cls is None else next(x.body for x in tree.body
                if isinstance(x, ast.ClassDef) and x.name == cls)
            function = next(x for x in body if isinstance(x, ast.FunctionDef) and x.name == name)
            generated = run / "patch_evidence/consistent_carter" / (name + ".py")
            if audit.check(generated.is_file(), scope, "recovery:effective_assembly_present:" + name):
                actual = ast.parse(generated.read_text(encoding="utf-8")).body[0]
                audit.check(canonical_function(actual) == expected_assembly(function),
                            scope, "recovery:only_active_Carter_source_expression_changed:" + name)
    return {"mode": MODE, "frozen_patch_files": len(patches), "original_dependencies": matched,
            "observer_local_contact_mass_residual_is_legacy": True,
            "independent_history_and_pressure_checks_required": True}


def accepted_pressure(run: Path, audit, scope: str) -> dict:
    path = run / "capture/accepted_pressure_front.jsonl"
    minimum, bad, count = np.inf, 0, 0
    if audit.check(path.is_file(), scope, "recovery:all_accepted_pressure_journal_present"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            values = row["state"]["fields_on_crack"]["pFluid"]
            count += 1
            minimum = min(minimum, values["min"])
            bad += values["nonfinite_count"] > 0 or values["min"] < 0.
        audit.check(count > 0 and bad == 0, scope, "recovery:all_output_accepted_pressures_finite_nonnegative", str(bad))
    return {"accepted_output_records": count, "invalid_pressure_records": int(bad),
            "minimum_accepted_fluid_pressure_pa": float(minimum) if np.isfinite(minimum) else None}


def accepted_supply(run: Path, audit, scope: str) -> dict:
    """Join actual accepted outputs with the separately captured supply solve.

    Volume is recomputed from the independent native output journal and its
    preceding accepted state, rather than trusting a reported relative error.
    Rollbacks remain in both journals and are audited as recorded.
    """
    path = run/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl'
    model = read(run/'patch_evidence/pressure_supply/model.json')
    audit.check(model.get('layer_Carter_coefficients_changed') is False
                and model.get('pressure_clipping') is False
                and model.get('void_storage_added') is False
                and model.get('infeasible_tip_storage_rejected') is True
                and model.get('pressure_floor_pa') == 1., scope, 'supply:declared_constraint_model')
    if not audit.check(path.is_file(), scope, 'supply:actual_output_certificates_present'):
        return {'supply_output_records': 0}
    certificates = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    indexed = {}
    for c in certificates:
        indexed.setdefault((round(float(c['time_s']),9),c['front_sha256']),[]).append(c)
    native = run/'capture/accepted_pressure_front.jsonl'
    if not audit.check(native.is_file(),scope,'supply:independent_native_output_journal_present'):
        return {'supply_output_records':len(certificates)}
    observations = [json.loads(line) for line in native.read_text(encoding='utf-8').splitlines()]
    prior_volumes = {}
    maximum_mass, limited_outputs, checked, errors = 0., 0, 0, []
    for observation in observations:
        state = observation['state']
        time = float(state['time_s'])
        key = (round(time,9),state['front_sha256'])
        matches = indexed.get(key,[])
        if not matches:
            errors.append(f'No exact time/front certificate at {time}')
            continue
        volume = float(state['whole_cell_volume_m3'])
        # Repeated output calls can precede journal deduplication; require a
        # matching valid certificate, while all native accepted states are read.
        candidates = [c for c in matches if c.get('passed') is True
                      and (c.get('seed') or abs(float(c['actual_volume_m3'])-volume)<=1.e-10)]
        if not candidates:
            errors.append(f'Certificate volume or status mismatch at {time}')
            continue
        c = candidates[-1]
        if c.get('seed'):
            if abs(time-.344488330205279)>1.e-9:
                errors.append(f'Unexpected seed certificate at {time}')
        else:
            values = [float(c[k]) for k in ('dt_s','actual_leakoff_m3','potential_Carter_volume_m3',
                      'maximum_leakoff_bound_excess_m3','maximum_limited_pressure_error_pa')]
            if not np.all(np.isfinite(values)):
                errors.append(f'Nonfinite supply certificate at {time}')
                continue
            dt, leak, cap, excess, pressure_error = values
            if dt<=0 or abs(time-float(c['old_time_s'])-dt)>1.e-8:
                errors.append(f'Invalid step duration at {time}')
            if leak<0 or leak>cap+1.e-13 or excess>1.e-13 or pressure_error>.01:
                errors.append(f'Carter bounds or pressure complementarity violated at {time}')
            before = prior_volumes.get(round(float(c['old_time_s']),9),[])
            residual = min((abs(volume-(v+.03*dt-leak))/max(abs(volume),1.e-12)
                            for v in before),default=float('inf'))
            maximum_mass=max(maximum_mass,residual)
            if residual>1.e-6:
                errors.append(f'Independent step mass balance failed at {time}: {residual}')
            pressure_min = state['fields_on_crack']['pFluid']['min']
            if abs(float(c['minimum_fluid_pressure_pa'])-pressure_min)>1.e-6:
                errors.append(f'Independent pressure observation mismatch at {time}')
            limited_outputs += bool(c.get('limited_ids'))
        prior_volumes.setdefault(round(time,9),[]).append(volume)
        checked += 1
    audit.check(checked == len(observations) and not errors,scope,
                'supply:every_native_accepted_output_independently_matched',str(errors[:8]))
    audit.check(maximum_mass<=1.e-6,scope,'supply:independent_step_volume_conservation',str(maximum_mass))
    return {'supply_output_records':len(certificates),'native_outputs_matched':checked,
            'pressure_limited_accepted_outputs':limited_outputs,
            'maximum_independent_step_mass_relative_error':maximum_mass,
            'supply_audit_errors':errors}


def inspect(run: Path, require_terminal: bool) -> dict:
    from verify_delivery import Audit, independent_front_geometry, load_state
    audit = Audit()
    result = identity(run, audit, run.name)
    result.update(accepted_pressure(run, audit, run.name))
    result.update(accepted_supply(run, audit, run.name))
    cfg = read(run / "config.json")
    execution = read(run / "execution.json")
    results = run / "results"
    history = list(csv.DictReader((results / "history.csv").open(encoding="utf-8")))
    mass = [float(r["mass_relative_error"]) for r in history]
    audit.check(bool(mass) and max(mass) <= 1e-6, run.name, "recovery:every_history_mass_balance", str(max(mass, default=None)))
    states = sorted(results.glob("state_*.npz"))
    target = [p for p in states if abs(float(load_state(p)["time_s"]) - cfg["final_time_s"]) < 1e-7]
    finished = (execution.get("return_code") == 0 and execution.get("timed_out") is False
                and execution.get("sources_and_inputs_unchanged") is True)
    validation = read(results / "validation.json")
    duration = float(history[-1]["elapsed_from_seed_s"]) if history else None
    completed = (finished and validation.get("passed") is True and len(target) == 1
                 and abs(cfg.get("final_time_s", 0.) - 120.34448833020528) < 1e-8
                 and duration is not None and abs(duration - 120.) < 1e-8)
    if require_terminal:
        audit.check(completed, run.name, "recovery:genuine_finished_120s_with_native_validation")
    if target:
        state = load_state(target[0])
        _, geometry = independent_front_geometry(state)
        audit.check(geometry["passed"], run.name, "recovery:terminal_geometry_matches_FillF", str(geometry))
        pf = state["fluid_pressure_pa"][state["active"].astype(bool)]
        audit.check(np.all(np.isfinite(pf)) and np.all(pf >= 0.), run.name, "recovery:terminal_pressure_admissible")
    result.update(passed=not audit.errors, completed=completed, check_count=audit.check_count,
                  errors=audit.errors, maximum_mass_relative_error=max(mass, default=None),
                  actual_injection_s=float(history[-1]["elapsed_from_seed_s"]) if history else None,
                  source_run=str(run), physical_validation_claimed=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--require-terminal", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inspect(args.run, args.require_terminal)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
