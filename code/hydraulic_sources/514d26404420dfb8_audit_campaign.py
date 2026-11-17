"""Summarize actual accepted hydraulic endpoints, including failed attempts."""
from __future__ import annotations
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from live_report import read_json, read_rows, update


def main() -> None:
    report = ROOT / "运行记录"
    report.mkdir(exist_ok=True)
    records = []
    for folder in sorted((ROOT / "runs").iterdir()):
        rows = read_rows(folder / "history.csv")
        if not rows:
            continue
        summary = read_json(folder / "summary.json") or {}
        failure = read_json(folder / "failure.json")
        interruption = read_json(folder / "interruption.json")
        final, seed = rows[-1], rows[0]
        complete = bool(summary.get("reached_final_time")) and abs(float(final["time_s"]) - 120) < 1e-8
        state = ("failed" if failure else "interrupted" if interruption else "complete_120s" if complete
                 else "short_diagnostic_complete" if summary.get("reached_final_time")
                 else "stopped_short" if summary else "running")
        records.append({"case": folder.name, "status": state,
                        "last_accepted_time_s": float(final["time_s"]), "accepted_states": len(rows),
                        "complete_120s": complete, "injected_since_seed_m3": float(final["pumped_since_seed_m3"]),
                        "total_input_including_seed_m3": float(seed["volume_m3"]) + float(final["pumped_since_seed_m3"]),
                        "fracture_volume_m3": float(final["volume_m3"]), "leakoff_m3": float(final["leakoff_m3"]),
                        "length_m": float(final["length_m"]), "height_m": float(final["height_m"]),
                        "max_global_mass_relative_error": max(float(r["mass_relative_error"]) for r in rows),
                        "history_sha256": hashlib.sha256((folder / "history.csv").read_bytes()).hexdigest(),
                        "error": (failure or interruption or {}).get("message")})
    (report / "先导案例审计.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
    cohort = read_json(ROOT / "pilot_cohort_rules.json") or {}
    cases = [f"u{u:03d}_{scenario}_pi" for u in (20, 52, 72) for scenario in ("zero", "layered")]
    mapping = read_json(ROOT / "pilot_results_registry.json") or {}
    by_directory = {r["case"]: r for r in records}
    primary = []
    for case in cases:
        directory = Path(mapping.get(case, str(ROOT / "runs" / case)))
        row = dict(by_directory[directory.name])
        row["canonical_case"] = case
        row["hydraulic_directory"] = str(directory)
        primary.append(row)
    with (report / "主先导进度与收支.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(primary[0]))
        writer.writeheader(); writer.writerows(primary)
    (report / "主先导进度与收支.json").write_text(json.dumps({
        "updated_local": datetime.now().astimezone().isoformat(), "cases": primary,
        "formal134_started": (ROOT / "formal134/launch.json").exists(),
        "interpretation": "Rejected trials excluded; endpoints have different times. These are numerical diagnostic histories, not a completed common-120s leakoff comparison."
    }, ensure_ascii=False, indent=2), "utf-8")
    update()
    print(json.dumps({"attempts": len(records), "primary_complete_120s": sum(r["complete_120s"] for r in primary),
                      "formal134_started": (ROOT / "formal134/launch.json").exists()}))


if __name__ == "__main__":
    main()
