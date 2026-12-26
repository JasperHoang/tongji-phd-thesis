"""Explicit numeric qualification for a completed strict continuation.

The original child/exit records are retained. A new qualification type binds
the independent full-state audit to the actual 120 s file and its provenance.
This module never changes a solver field or relaxes the existing verifier.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODE = "strict_actual_step_continuation_v17"
KIND = "independent_strict_continuation_audit"
PROTOCOLS = {
    MODE: "strict_v17",
    "globalized_front_continuation_v18": "coupled_v18",
    "wet_area_face_direct_continuation_v24": "wet_coupled_v24",
    "wet_area_face_cycle_continuation_v26": "cycle_wet_v26",
}
WET_MODES = ('wet_area_face_direct_continuation_v24', 'wet_area_face_cycle_continuation_v26')


def read(path: Path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    temporary.replace(path)


def completion_record_path(run: Path) -> Path:
    """Keep a repaired postprocessing outcome distinct from a solver exit."""
    execution=run/'execution.json'
    if execution.exists():return execution
    recovery=run/'postprocessing_completion.json'
    return recovery if recovery.exists() else execution


def checked_completion(run: Path) -> tuple[Path, dict]:
    path=completion_record_path(run)
    record=read(path)
    if path.name=='postprocessing_completion.json':
        assert record['kind']=='terminal_metadata_revalidation' and record['passed'] is True
        assert record['original_solver_successful_exit_claimed'] is False
        assert record['original_execution_record_created'] is False
        assert record['physical_arrays_modified'] is False
        assert record['summary_fields_added']==['solver_commit','coordinates','seed_checks']
        assert Path(record['run']).resolve()==run.resolve()
        assert record['bound_files_sha256'] and all(sha(Path(p))==h for p,h in record['bound_files_sha256'].items())
    return path,record


def terminal_publication_snapshot(run: Path, target_time: float) -> Path:
    """Bind the same final export the renderer selects, only if arrays agree."""
    import numpy as np
    snapshots=[]
    for path in (run/'results').glob('state_*.npz'):
        with np.load(path,allow_pickle=False) as state:
            if abs(float(state['time_s'])-target_time)<1.e-7:snapshots.append(path)
    assert len(snapshots)==1
    scheduled=snapshots[0]
    last=run/'results/last_accepted_state.npz'
    if not last.exists():return scheduled
    with np.load(scheduled,allow_pickle=False) as a,np.load(last,allow_pickle=False) as b:
        assert set(a.files)==set(b.files), 'Terminal export fields differ'
        assert all(np.array_equal(a[k],b[k],equal_nan=a[k].dtype.kind in 'fc') for k in a.files), 'Terminal export arrays differ'
    return last


def qualify(root: Path, entry: dict, run: Path, selected: Path) -> dict:
    requested = entry.get("strict_continuation_certificate")
    result = {"requested": bool(requested), "passed": False, "errors": [], "certificate": None}
    if not requested:
        return result
    try:
        path = (root / requested).resolve()
        path.relative_to(root.resolve())
        certificate = read(path)
        assert certificate["passed"] is True and certificate["kind"] == KIND
        assert Path(certificate["run"]).resolve() == run.resolve()
        assert Path(certificate["target_snapshot"]).resolve() == selected.resolve()
        assert certificate["elapsed_s"] == 120. and certificate["rate_m3_s"] == .03
        assert certificate["mode"] in PROTOCOLS and certificate["case_id"] == entry["case_id"]
        assert read(run / "continuation_manifest.json")["mode"] == certificate["mode"]
        assert all(Path(p).is_file() and sha(Path(p)) == value
                   for p, value in certificate["display_bound_files_sha256"].items())
        report = read(Path(certificate["independent_audit"]))
        assert report["passed"] is True and report["require_terminal"] is True
        assert Path(report["run"]).resolve() == run.resolve() and not report["errors"]
        assert abs(report["elapsed_from_original_seed_s"] - 120.) < 1.e-7
        assert report["accepted_tail_steps_independently_checked"] > 0
        assert report["minimum_raw_tail_pressure_pa"] >= 0
        assert report["maximum_raw_step_mass_relative_error"] <= 1.e-6
        if certificate["mode"] in ("globalized_front_continuation_v18", *WET_MODES):
            assert report.get("native_base_checks_preserved") is True
            assert report.get("additional_coupling_states_checked") == report["accepted_tail_steps_independently_checked"]
        if certificate['mode'] in WET_MODES:
            assert certificate.get('changed_spatial_discretization_disclosed') is True
            assert report.get('wet_area_face_geometry_audit_passed') is True
        if certificate.get('completion_record_kind')=='terminal_metadata_revalidation':
            _,completion=checked_completion(run)
            assert completion['kind']=='terminal_metadata_revalidation'
        result.update(passed=True, certificate=str(path), sha256=sha(path))
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        result["errors"].append(type(error).__name__ + ": " + str(error))
    return result


def certify(root: Path, case: dict, run: Path) -> Path:
    execution_path,execution = checked_completion(run)
    manifest = read(run / "continuation_manifest.json")
    mode = manifest["mode"]
    assert mode in PROTOCOLS and manifest.get("actual_step_cap_enforced") is True
    assert execution["return_code"] == 0 and execution["native_reached_target"] is True
    assert execution["native_validation_passed"] is True and execution["sources_unchanged"] is True
    config = read(run / "config.json")
    from run_accelerated120_pipeline import normalize
    normalize(root, case["case_id"], config)
    source = Path(manifest["source"])
    recovery = source / "prefix_recovery_audit.json"
    if recovery.exists():
        record = read(recovery)
        assert record["passed"] is True
        assert all(sha(Path(p)) == value for p, value in record["original_source_sha256"].items())
        assert all(sha(source / p) == value for p, value in record["derived_files_sha256"].items())
    else:
        import ssd_audit
        assert ssd_audit.inspect(source, False)["passed"] is True
    audit_path = root / "code" / PROTOCOLS[mode] / "audit_full_continuation.py"
    spec = importlib.util.spec_from_file_location("publication_strict_audit", audit_path)
    module = importlib.util.module_from_spec(spec)
    audit_directory = str(audit_path.parent)
    inserted = audit_directory not in sys.path
    if inserted:
        sys.path.insert(0, audit_directory)
    try:
        spec.loader.exec_module(module)
        report = module.audit(run, True)
    finally:
        if inserted:
            sys.path.remove(audit_directory)
    if mode in WET_MODES:
        # The v24 audit independently checks polygon/FillF/non-recession for
        # every stored tail state, in addition to the original mass/pressure checks.
        assert manifest.get('every_step_independent_front_geometry') is True
        assert manifest.get('spatial_discretization') == 'midpoint_wet_area_and_face_fraction'
        report['wet_area_face_geometry_audit_passed'] = report['passed'] is True
    write(run / "publication_independent_audit.json", report)
    if report["passed"] is not True:
        raise ValueError("Strict terminal audit rejected: " + str(report["errors"][:3]))
    target=terminal_publication_snapshot(run,config['final_time_s'])
    names = ["config.json", "continuation_manifest.json", execution_path.relative_to(run).as_posix(), "prefix_certificate.json",
             "prefix_history.json", "actual_step_limit.json", "publication_independent_audit.json",
             "results/summary.json", "results/validation.json", "results/history.csv",
             "capture/last_accepted_full.npz", "capture/last_accepted_full_schema.json",
             "patch_evidence/accepted_supply_guard/accepted_supply.jsonl"]
    if mode in ("globalized_front_continuation_v18", *WET_MODES):
        names += ["coupled_acceptance.jsonl", "patch_evidence/globalized_front/installation.json",
                  "patch_evidence/globalized_front/trials.jsonl", "patch_evidence/globalized_front/effective_dispatch.py"]
    if mode in WET_MODES:
        names += ['wet_flux/model.json', 'wet_flux/report.json']
    if mode == 'wet_area_face_cycle_continuation_v26':
        names += ['contact_cycle/installation.json', 'contact_cycle/effective_ehl.py']
    files = [run / name for name in names] + [target, audit_path, Path(__file__)]
    if recovery.exists():
        files.append(recovery)
    bound = {str(path.resolve()): sha(path) for path in files}
    bound.update(manifest["sources_sha256"])
    if execution_path.name=='postprocessing_completion.json':
        bound.update(execution['bound_files_sha256'])
    certificate = {"kind": KIND, "mode": mode, "passed": True, "case_id": case["case_id"],
                   "run": str(run.resolve()), "target_snapshot": str(target.resolve()),
                   "elapsed_s": 120., "rate_m3_s": .03,
                   "independent_audit": str((run / "publication_independent_audit.json").resolve()),
                   "display_bound_files_sha256": bound,
                   "native_child_execution_fabricated": False, "physical_validation_claimed": False}
    certificate['completion_record_kind']=execution.get('kind','original_execution')
    if mode in WET_MODES:
        certificate.update(changed_spatial_discretization_disclosed=True,
                           spatial_discretization=manifest['spatial_discretization'],
                           changed_discretization_start_time_s=manifest['changed_discretization_start_time_s'],
                           whole_history_recomputed_with_new_scheme=False)
    path = run / "strict_publication_certificate.json"
    write(path, certificate)
    assert qualify(root, {**case, "strict_continuation_certificate": path.relative_to(root).as_posix()}, run, target)["passed"]
    return path


def adopt_finished(root: Path) -> list[str]:
    campaign_path = root / "campaign.json"
    campaign = read(campaign_path)
    before = sha(campaign_path)
    summary = read(root / "summary.json")
    completed = {row["case_id"] for row in summary["cases"] if row["status"] == "completed"}
    receipts = []
    for name in ("strict_v17_launches.json", "strict_v17_supplement_launches.json", "wet_v24_launches.json", "cycle_v26_launches.json"):
        path = root / "verification" / name
        if path.exists():
            receipts.extend(read(path))
    adopted = []
    for job in receipts:
        identifier = job["case_id"]
        if identifier in completed:
            continue
        run = Path(job["output"])
        execution_path = completion_record_path(run)
        if not execution_path.exists():
            continue
        try:
            execution = read(execution_path)
        except (OSError, ValueError, TypeError) as error:
            # A power interruption can leave a nonempty, NUL-filled JSON file.
            # An unreadable exit record is never evidence of completion and
            # must not block unrelated, intact figure sources.
            write(run / "publication_rejection.json", {
                "passed": False, "reason": "Unreadable execution record: " + type(error).__name__,
                "execution_sha256": sha(execution_path), "other_case_figures_may_continue": True,
                "source_fields_modified": False})
            continue
        if execution.get("return_code") != 0:
            continue
        index = next(i for i, c in enumerate(campaign["cases"]) if c["case_id"] == identifier)
        old = campaign["cases"][index]
        relative = run.relative_to(root).as_posix()
        identity_files = [execution_path, run / "config.json", run / "results/history.csv", Path(__file__),
                          root / "code/strict_v17/audit_full_continuation.py"]
        input_signature = hashlib.sha256("".join(sha(p) for p in identity_files if p.exists()).encode()).hexdigest()
        rejection_path = run / "publication_rejection.json"
        if rejection_path.exists() and read(rejection_path).get("input_signature") == input_signature:
            continue
        replacement = {k: v for k, v in old.items() if k not in
                       ("terminal_snapshot_audit", "completion_basis", "completion_qualification", "strict_continuation_certificate")}
        try:
            if (run / "continuation_manifest.json").exists():
                path = certify(root, old, run)
                actual_mode = read(run / "continuation_manifest.json")["mode"]
                replacement.update(strict_continuation_certificate=path.relative_to(root).as_posix(),
                                   numerical_variant=actual_mode,
                                   solver_adapter_effective="code/" + PROTOCOLS[actual_mode] + "/continue_full_state.py")
            else:
                import ssd_audit
                if ssd_audit.inspect(run, True)["passed"] is not True:
                    raise ValueError("Native terminal supply audit rejected this candidate")
                replacement.update(numerical_variant="implicit_supply_ordered_ssd_v15",
                                   solver_adapter_effective="code/solve_ssd_v15.py")
        except Exception as error:
            write(rejection_path, {"passed": False, "input_signature": input_signature,
                                  "reason": type(error).__name__ + ": " + str(error),
                                  "other_case_figures_may_continue": True, "source_fields_modified": False})
            continue
        replacement.update(run_directory=relative, config=relative + "/config.json",
                           source_run_config=relative + "/config.json", selected_by="continuation_publication.py",
                           selection_is_completion_claim=False,
                           previous_duration_runs=[*old.get("previous_duration_runs", []),
                               *([{"run_directory": old["run_directory"], "target_config": old["config"],
                                "replaced_after_independent_terminal_check": True}]
                                 if old.get('run_directory')!=relative else [])])
        campaign["cases"][index] = replacement
        adopted.append(identifier)
        completed.add(identifier)
    if adopted:
        if sha(campaign_path) != before:
            raise RuntimeError("Concurrent campaign selection; no overwrite")
        write(campaign_path, campaign)
    return adopted
