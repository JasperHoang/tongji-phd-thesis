"""Read-only inventory of the stopped 120 s campaign, with reproducible evidence."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def main() -> None:
    campaign = read(ROOT / "campaign.json")
    status = read(ROOT / "verification/pipeline120_status.json")
    rows = []
    for case in campaign["cases"]:
        run = ROOT / case["run_directory"]
        execution = read(run / "execution.json")
        summary = read(run / "results/summary.json")
        validation = read(run / "results/validation.json")
        failure = read(run / "results/failure.json")
        log = (run / "solver.log").read_text(encoding="utf-8", errors="replace") if (run / "solver.log").is_file() else ""
        before_json = log.split('{\n  "config"')[0]
        messages = [line for line in before_json.splitlines() if re.search(
            r"(did not converge|Time step failed|Reattempt|re-attempt|Reattempt|Reverting|reverting|too small|failed|Time step size|Time:|Time =|time =)", line, re.I)]
        contact = run / "patch_evidence/contact_traction/iterations.jsonl"
        contact_rows = [json.loads(line) for line in contact.read_text(encoding="utf-8").splitlines() if line.strip()] if contact.is_file() else []
        row = {
            "case_id": case["case_id"], "run": case["run_directory"],
            "return_code": execution.get("return_code"), "timed_out": execution.get("timed_out"),
            "failure": failure or summary.get("failure"), "summary_keys": list(summary),
            "last_time_s": summary.get("final_time_s", summary.get("actual_final_time_s")),
            "validation_passed": validation.get("passed"),
            "contact_warning_count": log.count("Contact traction active set did not converge"),
            "last_contact": contact_rows[-1] if contact_rows else None,
            "last_solver_messages": messages[-16:],
        }
        rows.append(row)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "pipeline_status": status.get("status"), "completed_count": status.get("completed_count"),
              "cases": rows, "raw_modified": False}
    target = ROOT / "diagnostics/recovery_20261028"
    target.mkdir(exist_ok=True, parents=True)
    (target / "failure_inventory.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        last = row["last_contact"] or {}
        print(json.dumps({k:row[k] for k in ("case_id", "timed_out", "validation_passed", "contact_warning_count")}
              | {"contact": last, "messages": row["last_solver_messages"][-3:]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
