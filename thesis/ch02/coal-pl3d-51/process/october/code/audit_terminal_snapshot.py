"""Audit a real saved duration prefix without running or relabelling its PDE run.

The original validator has only validate(results). Its full-run completion checks
are retained, reported, and excluded explicitly from this narrower prefix audit.
Raw files and original process status are never edited. No Fracture is rebuilt.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
for _key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

TOL = 1e-7
ENDPOINT_CHECKS = {
    "solver_reported_no_failure", "final_time_reached",
    "all_requested_snapshots_exported", "final_snapshot_matches_final_time",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return digest(path.read_bytes())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, value) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def rows_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        lines = path.read_bytes().splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                # Only a currently appended incomplete final line is omitted.
    return rows


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def time_key(value: float) -> float:
    return round(float(value), 7)


def current_history(data: bytes) -> tuple[bytes, list[tuple[bytes, dict]]]:
    """Rebuild the current branch if a source log retains rollback rows."""
    lines = data.splitlines(keepends=True)
    parsed = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if len(lines) != len(parsed) + 1:
        raise ValueError("History is not a simple one-record-per-line CSV")
    branch = []
    for line, row in zip(lines[1:], parsed):
        t = float(row["time_s"])
        while branch and float(branch[-1][1]["time_s"]) >= t:
            branch.pop()
        branch.append((line, row))
    return lines[0], branch


def history_prefix(data: bytes, target: float) -> tuple[bytes, list[dict]]:
    # Retained records preserve their original CSV bytes, including BOM/header.
    header, branch = current_history(data)
    if not branch or float(branch[-1][1]["time_s"]) < target-TOL:
        raise ValueError("Current branch has not reached target (historical maximum is ineligible)")
    selected = [(line,row) for line,row in branch if float(row["time_s"]) <= target+TOL]
    if not selected:
        raise ValueError("No valid current history prefix")
    if not np.isclose(float(selected[-1][1]["time_s"]), target, rtol=0, atol=TOL):
        raise ValueError("Requested target is not an actual accepted current-history time")
    return header+b"".join(line for line,_ in selected), [row for _,row in selected]


def same_row(saved: dict, current: dict) -> bool:
    for key, value in current.items():
        if key not in saved:
            return False
        if value in ("True", "False"):
            if saved[key] is not (value == "True"):
                return False
        elif not np.isclose(float(saved[key]), float(value), rtol=1e-12, atol=1e-12):
            return False
    return True


def capture_identity(run: Path, states: list[tuple[Path, dict]], history: list[dict], mappings: list) -> dict:
    """Link each copied snapshot to a current accepted output and safe NPZ evidence."""
    journal = rows_jsonl(run / "results/accepted_output_journal.jsonl")
    captures = {r["output_index"]: r for r in rows_jsonl(run / "capture/accepted_pressure_front.jsonl")}
    full = {r["output_index"]: r for r in rows_jsonl(run / "capture/full_state_index.jsonl")}
    by_time = {time_key(r["time_s"]): r for r in history}
    reports = []
    for path, state in states:
        t = float(state["time_s"])
        current = by_time[time_key(t)]
        matching = [r for r in journal if time_key(r["row"]["time_s"]) == time_key(t) and same_row(r["row"], current)]
        if not matching:
            raise ValueError(f"{path.name}: no matching current accepted output journal row")
        output = matching[-1]
        index = output["output_index"]
        cap = captures.get(index)
        evidence = full.get(index)
        if cap is None or evidence is None or cap["branch_number"] != output["branch_number"]:
            raise ValueError(f"{path.name}: missing matching accepted capture/full-state evidence")
        ref = evidence["full_state"]
        raw = Path(ref["path"])
        schema_path = raw.with_name(raw.stem + "_schema.json")
        if sha(raw) != ref["sha256"] or sha(schema_path) != ref["schema_sha256"]:
            raise ValueError(f"{path.name}: full-state evidence hash mismatch")
        mappings.extend([{"source": str(raw), "sha256": sha(raw), "role": "read_only_capture_arrays"},
                         {"source": str(schema_path), "sha256": sha(schema_path), "role": "read_only_capture_schema"}])
        schema = read_json(schema_path)["attributes"]
        arrays = load_npz(raw)

        def field(name):
            item = schema[name]
            if item["kind"] in ("array", "numpy_scalar"):
                return arrays[item["key"]]
            if item["kind"] == "float":
                return float.fromhex(item["hex"])
            if item["kind"] == "literal":
                return item["value"]
            if item["kind"] == "list" and not item["items"]:
                return np.array([], dtype=int)
            raise ValueError(f"Unsupported safe capture field {name}; no object deserialization used")

        checks = {}
        for native, exported in (("w", "aperture_m"), ("pNet", "net_pressure_pa"), ("pFluid", "fluid_pressure_pa")):
            checks[exported] = bool(np.array_equal(field(native), state[exported], equal_nan=True))
        checks["time_s"] = float(field("time")) == t
        count = state["active"].size
        for native, exported in (("EltCrack", "active"), ("EltChannel", "channel"), ("closed", "closed"), ("fully_traversed", "fully_traversed")):
            mask = np.zeros(count, dtype=bool)
            mask[np.asarray(field(native), dtype=int)] = True
            checks[exported] = bool(np.array_equal(mask, state[exported]))
        front = np.asarray(field("Ffront")).copy()
        checks["capture_front_sha"] = digest(front.tobytes()) == cap["state"]["front_sha256"]
        front[:, [1, 3]] = float(state["depth_reference_m"]) - front[:, [1, 3]]
        checks["front_segments_m"] = bool(np.array_equal(front, state["front_segments_m"]))
        fraction = np.zeros(count)
        fraction[np.asarray(field("EltChannel"), dtype=int)] = 1.0
        fraction[np.asarray(field("EltTip"), dtype=int)] = field("FillF")
        checks["fill_fraction"] = bool(np.array_equal(fraction, state["fill_fraction"]))
        checks["volume_matches_current_history"] = bool(np.isclose(np.sum(state["aperture_m"])*float(state["hx_m"])*float(state["hy_m"]), float(current["volume_m3"]), rtol=1e-12, atol=1e-12))
        if not all(checks.values()):
            raise ValueError(f"{path.name}: accepted capture identity failed: {[k for k,v in checks.items() if not v]}")
        reports.append({"raw_npz_rel": str(path.relative_to(run)), "output_index": index,
                        "branch_number": output["branch_number"], "checks": checks})
    return {"passed": True, "states": reports, "scope": "Read-only array/schema comparison; no Fracture instantiation or restart"}


def pressure_risk(run: Path, states, history, seed: float, target: float) -> dict:
    current = {time_key(row["time_s"]) for row in history}
    accepted = {}
    for row in rows_jsonl(run / "capture/accepted_pressure_front.jsonl"):
        if time_key(row["state"]["time_s"]) in current:
            accepted[time_key(row["state"]["time_s"])] = row
    negative = []
    for row in accepted.values():
        state = row["state"]
        fluid = state.get("fields_on_crack", {}).get("pFluid", {})
        if fluid.get("min", 0) < 0:
            negative.append({"model_time_s": state["time_s"], "injection_elapsed_s": state["time_s"]-seed,
                             "minimum_active_fluid_pressure_pa": fluid["min"], "negative_cell_count": None,
                             "minimum_tip_fluid_pressure_pa": state.get("tip_pressure", {}).get("pFluid", {}).get("min"),
                             "full_locations_available": False, "source": "capture/accepted_pressure_front.jsonl",
                             "output_index": row["output_index"], "branch_number": row["branch_number"]})
    snapshots = []
    for path, state in states:
        active = state["active"].astype(bool)
        cells = np.flatnonzero(active & (state["fluid_pressure_pa"] < 0))
        locations = []
        counts = {"tip": 0, "channel": 0, "contact": 0}
        for cell in cells:
            group = "contact" if state["closed"][cell] else "channel" if state["channel"][cell] else "tip"
            counts[group] += 1
            locations.append({"cell_id": int(cell), "x_m": float(state["x_m"][cell]), "depth_m": float(state["depth_m"][cell]),
                              "fluid_pressure_pa": float(state["fluid_pressure_pa"][cell]), "net_pressure_pa": float(state["net_pressure_pa"][cell]), "primary_group": group})
        snapshots.append({"raw_npz_rel": str(path.relative_to(run)), "model_time_s": float(state["time_s"]),
                          "negative_active_cell_count": int(cells.size), "negative_counts_by_group": counts,
                          "minimum_active_fluid_pressure_pa": float(np.min(state["fluid_pressure_pa"][active])), "negative_cells": locations})
    existing_path = run / "pressure_risk.json"
    return {"physical_pressure_risk_observed_in_prefix": bool(negative or any(r["negative_active_cell_count"] for r in snapshots)),
            "target_duration_s": target-seed, "accepted_prefix_steps_with_negative_pressure": len(negative),
            "negative_steps_summary_only": negative, "saved_full_field_frames": snapshots,
            "source_pressure_risk": {"path": str(existing_path), "sha256": sha(existing_path), "report": read_json(existing_path)} if existing_path.exists() else None,
            "coverage_limit": "Exact counts/locations only for copied full NPZ frames; accepted-step extrema do not reconstruct missing cell arrays. Existing source risk may include times after this prefix and is retained separately.",
            "pressure_or_arrays_clipped": False, "physical_validation_claimed": False}


def audit(args) -> dict:
    run, target_config, output = args.source_run.resolve(), args.target_config.resolve(), args.output.resolve()
    if output == run or run in output.parents:
        raise ValueError("Audit output must be separate from the raw source run")
    if output.exists():
        previous = read_json(output / "audit.json")
        compatible = (previous.get("passed") is True and previous.get("checks", {}).get("current_branch_reached_target") is True
                      and previous.get("source_run") == str(run)
                      and previous.get("new_config_sha256") == sha(target_config)
                      and previous.get("source_config_sha256") == sha(run / "config.json")
                      and previous.get("target_duration_s") == args.target_duration
                      and previous.get("raw_npz_sha256") == sha(run / previous["raw_npz_rel"]))
        if compatible:
            for entry in read_json(output / previous["source_hash_mapping_rel"]):
                if entry["role"] == "byte_identical_current_history_prefix":
                    data, _ = history_prefix(Path(entry["source"]).read_bytes(), previous["target_model_time_s"])
                    compatible &= digest(data) == entry["sha256"]
                else:
                    compatible &= sha(Path(entry["source"])) == entry["sha256"]
                if "copy" in entry:
                    compatible &= sha(output / entry["copy"]) == entry["sha256"]
            validator_ref = previous["original_validator"]
            compatible &= sha(output / validator_ref["report_rel"]) == validator_ref["report_sha256"]
            compatible &= all(sha(output / r["report_rel"]) == r["report_sha256"] for r in previous["per_state_reports"])
        if compatible:
            return previous  # Idempotent derived audit reuse; no raw/status writes.
        raise FileExistsError(f"Existing audit identity or evidence differs; use a fresh directory: {output}")
    source_config_path = run / "config.json"
    source_data, new_data = source_config_path.read_bytes(), target_config.read_bytes()
    config, new = json.loads(source_data), json.loads(new_data)
    allowed = {"final_time_s", "snapshot_times_s"}
    if {k:v for k,v in config.items() if k not in allowed} != {k:v for k,v in new.items() if k not in allowed}:
        raise ValueError("Target config differs outside final_time_s/snapshot_times_s")
    if not np.isclose(new["injection_rate_m3_s"], .03, rtol=0, atol=1e-12):
        raise ValueError("This adoption requires Q=0.03 m3/s")
    if new.get("geology", {}).get("provider") != "tabulated_layered":
        raise ValueError("This adoption requires the frozen tabulated_layered provider")
    results = run / "results"
    if read_json(results / "config.json") != config:
        raise ValueError("Run and exported results config meanings disagree")
    seed_state = load_npz(results / "seed_state.npz")
    seed = float(seed_state["time_s"])
    target = seed + args.target_duration
    if args.target_duration <= 0 or not np.isclose(new["final_time_s"], target, rtol=0, atol=TOL):
        raise ValueError("New final_time_s is not actual seed time plus requested duration")
    requested = np.asarray(new["snapshot_times_s"], dtype=float)
    if requested.size == 0 or np.any(requested <= seed) or np.any(requested > target+TOL) or not np.any(np.isclose(requested, target, atol=TOL, rtol=0)):
        raise ValueError("Target snapshots must be real post-seed times through the requested terminal time")
    original_history = (results / "history.csv").read_bytes()
    prefix_bytes, history = history_prefix(original_history, target)
    states = [(results / "seed_state.npz", seed_state)]
    for path in sorted(results.glob("state_*.npz")):
        state = load_npz(path)
        if seed < float(state["time_s"]) <= target+TOL:
            states.append((path, state))
    terminals = [(p,s) for p,s in states if np.isclose(float(s["time_s"]), target, atol=TOL, rtol=0)]
    if len(terminals) != 1:
        raise ValueError("Exactly one genuine saved terminal NPZ is required; no interpolation permitted")
    if not all(any(np.isclose(float(s["time_s"]), t, atol=TOL, rtol=0) for _,s in states) for t in requested):
        raise ValueError("A requested prefix snapshot is missing")
    manifest_path = run / "launch_manifest.json"
    manifest = read_json(manifest_path)
    rows = manifest["sources"] + manifest["inputs"]
    source_hashes = [{"path": r["path"], "expected_sha256": r["sha256"], "matches": sha(Path(r["path"])) == r["sha256"]} for r in rows]
    if not all(r["matches"] for r in source_hashes):
        raise ValueError("Frozen source/input identity check failed")
    field = Path(config["geology"]["field_file"])
    if not field.is_absolute():
        field = source_config_path.parent / field
    if sha(field) != config["geology"]["field_sha256"]:
        raise ValueError("Frozen field SHA does not match config")
    output.mkdir(parents=True)
    args._owns_output = True
    os.environ["NUMBA_CACHE_DIR"] = str(output / "temp" / "numba")
    view = output / "view"
    view.mkdir()
    mappings = []

    def copy_file(source: Path, destination: Path, role="byte_identical_copy"):
        data = source.read_bytes()
        destination.write_bytes(data)
        mappings.append({"source": str(source), "copy": str(destination.relative_to(output)), "sha256": digest(data), "role": role})

    copy_file(source_config_path, view / "config.json")
    copy_file(results / "config.json", output / "source_exported_config.json")
    copy_file(target_config, output / "target_config.json")
    for name in ("seed_checks.json", "coordinate_metadata.json", "run_provenance.json"):
        copy_file(results / name, view / name)
    for path, state in states:
        copy_file(path, view / path.name)
        front_csv = path.with_name(path.stem + "_front.csv")
        if front_csv.exists():
            copy_file(front_csv, view / front_csv.name)
    (view / "history.csv").write_bytes(prefix_bytes)
    mappings.append({"source": str(results / "history.csv"), "source_read_sha256": digest(original_history),
                     "copy": "view/history.csv", "sha256": digest(prefix_bytes), "role": "byte_identical_current_history_prefix", "prefix_row_count": len(history)})
    execution = read_json(run / "execution.json") if (run / "execution.json").exists() else {}
    state = "timed_out" if execution.get("timed_out") else "finished_succeeded" if execution.get("return_code") == 0 else "finished_failed" if execution.get("return_code") is not None else "still_running_or_interrupted"
    atomic_json(output / "source_run_execution_status.json", {"source_execution_state": state, "execution": execution,
                "child_execution": read_json(run / "child_execution.json") if (run / "child_execution.json").exists() else None,
                "source_child_success_claimed": False})
    if (results / "summary.json").exists():
        copy_file(results / "summary.json", view / "summary.json")
        summary_kind = "byte_identical_source_summary"
    else:
        provenance = read_json(results / "run_provenance.json")
        summary = {"solver_commit": provenance["solver_commit"], "seed_time_s": seed,
                   "seed_volume_m3": float(np.sum(seed_state["aperture_m"])*float(seed_state["hx_m"])*float(seed_state["hy_m"])),
                   "seed_checks": read_json(results / "seed_checks.json"), "coordinates": read_json(results / "coordinate_metadata.json"),
                   "reached_final_time": False, "failure": {"type": "SourceRunHasNoFinalSummary", "source_execution_state": state},
                   "audit_view_only": True, "note": "Derived metadata from identified raw seed, checks, coordinates and launch provenance. Source run summary is absent; no source success or terminal completion is invented."}
        atomic_json(view / "summary.json", summary)
        summary_kind = "truthful_derived_audit_metadata_source_summary_absent"
    identity = capture_identity(run, states, history, mappings)
    project = args.source_project.resolve()
    validator_path = project / "single_fracture/validate_results.py"
    expected = [r for r in manifest["sources"] if Path(r["path"]).resolve() == validator_path]
    if len(expected) != 1 or sha(validator_path) != expected[0]["sha256"]:
        raise ValueError("Original validator is not identified by source manifest")
    sys.path.insert(0, str(validator_path.parent))
    spec = importlib.util.spec_from_file_location("original_prefix_audit_validator", validator_path)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    original_report = validator.validate(view)
    failures = [k for k,v in original_report["checks"].items() if not v]
    numerical_failures = [k for k in failures if k not in ENDPOINT_CHECKS]
    per_states = []
    state_dir = output / "per_state"
    state_dir.mkdir()
    for item in [original_report["seed"]] + original_report["states"]:
        report_path = state_dir / (Path(item["file"]).stem + ".json")
        atomic_json(report_path, item)
        raw_path = results / item["file"]
        per_states.append({"raw_npz_rel": str(raw_path.relative_to(run)), "raw_npz_sha256": sha(raw_path),
                           "report_rel": str(report_path.relative_to(output)), "report_sha256": sha(report_path),
                           "passed": all(item["checks"].values())})
    risk = pressure_risk(run, states, history, seed, target)
    atomic_json(output / "pressure_risk.json", risk)
    # A live source may append past the target, but the adopted prefix cannot change.
    latest_prefix, _ = history_prefix((results / "history.csv").read_bytes(), target)
    immutable_checks = [sha(Path(row["source"])) == row["sha256"] for row in mappings if "copy" in row and row["role"] == "byte_identical_copy"]
    gates = {"physical_config_equal_except_schedule": True, "Q_is_003": True, "frozen_field_hash_matches": True,
             "frozen_sources_inputs_match_manifest": True, "source_config_matches_results": True,
             "actual_seed_and_terminal_saved": True, "all_new_requested_snapshots_exist": True,
             "current_branch_reached_target": True,
             "current_accepted_capture_identity": identity["passed"], "current_history_prefix_still_identical": latest_prefix == prefix_bytes,
             "copied_immutable_source_bytes_still_identical": all(immutable_checks),
             "all_prefix_numerical_checks_pass": not numerical_failures}
    terminal = terminals[0][0]
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "path_base": "audit_json_parent", "raw_npz_path_base": "source_run",
              "passed": bool(all(gates.values())), "adoption_kind": "actual_saved_terminal_snapshot_prefix_numeric_audit",
              "meaning_of_passed": "Real saved target-duration state and prefix history passed independent numerical consistency checks; not original child success or physical validation.",
              "target_duration_s": args.target_duration, "target_model_time_s": target, "seed_time_s": seed,
              "injection_rate_m3_s": config["injection_rate_m3_s"], "nominal_added_volume_m3": args.target_duration*config["injection_rate_m3_s"],
              "source_run": str(run), "source_execution_state": state, "source_run_execution_status_rel": "source_run_execution_status.json",
              "source_current_last_accepted_model_time_s": float(current_history(original_history)[1][-1][1]["time_s"]),
              "history_branch_rule": "On a non-increasing accepted clock, discard retained rows at or after that clock, append the new row, then adopt only the resulting current branch through target; preserve retained record bytes.",
              "source_run_child_success_claimed": False, "source_run_terminal_time_relabelled": False,
              "physical_validation_claimed": False, "no_interpolated_states": True, "PDE_launched": False,
              "raw_npz_rel": str(terminal.relative_to(run)), "raw_npz_sha256": sha(terminal),
              "source_config_sha256": digest(source_data), "source_exported_config_sha256": sha(results / "config.json"),
              "source_and_exported_config_semantically_equal": True,
              "new_config_sha256": digest(new_data), "target_config_source": str(target_config),
              "original_validator": {"path": str(validator_path), "sha256": sha(validator_path), "original_passed": original_report["passed"],
                                     "report_rel": "view/validation.json", "report_sha256": sha(view / "validation.json"),
                                     "all_failed_checks": failures, "excluded_long_run_checks": sorted(ENDPOINT_CHECKS),
                                     "failed_prefix_numerical_checks": numerical_failures},
              "audit_view_summary_kind": summary_kind, "checks": gates, "accepted_prefix_history_rows": len(history),
              "per_state_reports": per_states, "source_hash_mapping_rel": "source_hash_mapping.json",
              "source_manifest_checks": source_hashes, "capture_identity_rel": "capture_identity.json",
              "pressure_risk_rel": "pressure_risk.json", "physical_pressure_risk_observed_in_prefix": risk["physical_pressure_risk_observed_in_prefix"],
              "limitations": ["Original validator has no target/states API and writes its report only into this isolated view.",
                              "Four named full-run status/schedule checks are retained as failures and excluded from prefix scope; every other numerical check remains mandatory.",
                              "A source timeout/failure or ongoing process after this saved prefix is retained; it is not converted to exit 0 or a solver termination at target.",
                              "No temporal interpolation, PDE restart, pressure clipping, force closure, material change or new PDE solve was performed.",
                              "Pressure-risk evidence is an independent flag; numerical passed does not assert physical validity, mesh convergence or field calibration."]}
    atomic_json(output / "source_hash_mapping.json", mappings)
    atomic_json(output / "capture_identity.json", identity)
    atomic_json(output / "audit.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-duration", type=float, default=120.0)
    parser.add_argument("--source-project", type=Path, default=Path(r"G:\thesis_code\Fortran转Python_sr311"))
    args = parser.parse_args()
    try:
        report = audit(args)
    except Exception as error:
        report = {"passed": False, "PDE_launched": False, "physical_validation_claimed": False,
                  "error": {"type": type(error).__name__, "message": str(error)}, "traceback": traceback.format_exc()}
        # Never write to a preexisting audit or the source run after preflight failure.
        if getattr(args, "_owns_output", False) and not (args.output / "audit.json").exists():
            atomic_json(args.output / "audit.json", report)
        print(json.dumps(report, ensure_ascii=False))
        return 2
    print(json.dumps({"audit": str(args.output.resolve() / "audit.json"), "passed": report["passed"],
                      "source_execution_state": report["source_execution_state"], "physical_pressure_risk_observed_in_prefix": report["physical_pressure_risk_observed_in_prefix"],
                      "failed_prefix_checks": report["original_validator"]["failed_prefix_numerical_checks"]}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
