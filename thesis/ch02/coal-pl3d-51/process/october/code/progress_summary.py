"""Read current immutable run evidence without changing any solver state."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import verify_delivery as verifier
from run_duration120_pipeline import Processes

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    return verifier.load_json(path) if path.exists() else {}


def main() -> None:
    campaign = read(ROOT / "campaign.json")
    counts = Counter()
    active = []
    stopped = []
    complete = []
    processes = Processes(ROOT)
    errors = []
    for case in campaign["cases"]:
        directory = ROOT / case["run_directory"]
        execution = read(directory / "execution.json")
        validation = read(directory / "results/validation.json")
        child = read(directory / "child_execution.json")
        summary = read(directory / "results/summary.json")
        counts["prepared"] += int(directory.exists())
        counts["PDE_started"] += int(bool(execution))
        last = {}
        history = directory / "results/history.csv"
        if history.exists():
            try:
                with history.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        if row.get("elapsed_from_seed_s"):
                            try:
                                float(row["elapsed_from_seed_s"])
                                last = row
                            except (TypeError, ValueError):
                                pass
            except OSError:
                pass
        source_elapsed = float(last["elapsed_from_seed_s"]) if last else None
        target = float(case["target_time_s"])
        elapsed = min(source_elapsed, target) if source_elapsed is not None else None
        pids = processes.for_run(directory)
        ended = execution.get("return_code") is not None
        source_config = read(directory / "config.json")
        seed_time = float(case.get("seed_time_s", campaign["metadata"].get("seed_time_s", 0)))
        native_target = abs(float(source_config.get("final_time_s", -1)) - seed_time - target) < 1e-7
        accepted = (native_target and ended and execution.get("return_code") == 0 and execution.get("timed_out") is False
                    and validation.get("passed") is True and child.get("passed") is True
                    and source_elapsed is not None and abs(source_elapsed - target) < 1e-6)
        qualification = "original_child_execution_and_validation" if accepted else None
        if case.get("terminal_snapshot_audit"):
            audit = verifier.Audit()
            try:
                result = verifier.audit_terminal_qualification(ROOT, case, ROOT / case["config"], audit, case["case_id"])
                if result["qualified"]:
                    accepted, qualification = True, "independent_saved_snapshot_prefix_audit"
                else:
                    errors.extend(audit.errors)
            except Exception as error:
                errors.append({"case_id": case["case_id"], "error": str(error), "qualification": "not_accepted"})
        counts["finished"] += int(ended)
        counts["completed"] += int(accepted)
        counts["running"] += int(bool(pids) and not accepted)
        counts["source_processes_running"] += int(bool(pids))
        counts["pending"] += int(not directory.exists())
        record = {"case_id": case["case_id"], "elapsed_s": None if elapsed is None else round(elapsed, 3),
                  "uncapped_source_elapsed_s": source_elapsed, "progress_capped_at_target": source_elapsed is not None and source_elapsed > target,
                  "return_code": execution.get("return_code"), "active_pids": pids, "completion_qualification": qualification,
                  "original_validation_passed": validation.get("passed"), "physical_validation_claimed": False}
        if accepted:
            complete.append(case["case_id"])
        elif ended or (execution and not pids and processes.host_visibility):
            record["failure"] = summary.get("failure") or read(directory / "coal_adapter_error.json").get("message")
            stopped.append(record)
        elif pids:
            active.append(record)
    document = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                "rate_m3min": round(campaign["metadata"]["injection_rate_m3_s"] * 60, 9),
                "target_injection_duration_s": campaign["metadata"]["target_time_s"],
                "case_count": len(campaign["cases"]), "counts": dict(counts),
                "host_process_visibility": processes.host_visibility, "qualification_errors": errors,
                "completed_ids": complete, "running": active, "stopped_incomplete": stopped}
    output = ROOT / "verification/current_progress.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(document, ensure_ascii=False))


if __name__ == "__main__":
    main()
