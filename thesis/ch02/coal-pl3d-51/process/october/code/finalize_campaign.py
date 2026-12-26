"""Freeze the chosen common rate and a full 180s injection after the saved seed."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from prepare_campaign import ROOT, write_json


def finalize(rate: float, seed_file: Path, adapter: str, reuse_campaign: Path | None = None) -> dict:
    if any((ROOT / "runs").glob("*/launch_manifest.json")):
        raise ValueError("A formal run has already been frozen; do not rewrite this campaign")
    with np.load(seed_file, allow_pickle=False) as seed:
        seed_time = float(seed["time_s"])
        seed_volume = float(np.sum(seed["aperture_m"]) * float(seed["hx_m"]) * float(seed["hy_m"]))
    total = 180.0 + seed_time
    campaign_path = ROOT / "campaign.json"
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    metadata = campaign["metadata"]
    metadata.update(injection_rate_m3_s=rate, nominal_injected_volume_m3=rate * 180,
                    target_time_s=180.0, target_injection_duration_s=180.0,
                    time_display_mode="elapsed_from_seed", seed_time_s=seed_time,
                    seed_volume_m3=seed_volume, solver_target_time_s=total,
                    solver_adapter=adapter, rate_selection_status="selected_after_pilots")
    if "v11" in adapter:
        metadata["numerical_method"] = "Pinned PyFrac PL3D with existing v11 implicit_incremental_contact patch"
    metadata["time_note"] = "Raw NPZ solver time is unchanged. Displayed time is solver time minus the actual seed time; each formal case injects for 180s after its seed."
    metadata["assumptions"] = [text for text in metadata["assumptions"] if not text.startswith("正式注液时长")]
    metadata["assumptions"].append("正式注液时长从预置种子起累计180s；种子之前不是异质介质真实注入历史。")
    pilots = json.loads(reuse_campaign.read_text(encoding="utf-8"))["cases"] if reuse_campaign is not None else []
    reused = []
    for case in campaign["cases"]:
        path = ROOT / case["config"]
        config = json.loads(path.read_text(encoding="utf-8"))
        config.update(injection_rate_m3_s=rate, final_time_s=total,
                      snapshot_times_s=[seed_time + t for t in (3, 30, 60, 90, 120, 150, 180)])
        config["scan_metadata"].update(time_display_mode="elapsed_from_seed", planned_seed_time_s=seed_time,
                                      target_injection_duration_s=180.0, selected_rate_m3_s=rate)
        write_json(path, config)
        case.update(target_time_s=180.0, solver_target_time_s=total, seed_time_s=seed_time,
                    time_display_mode="elapsed_from_seed", injection_rate_m3_s=rate,
                    nominal_injected_volume_m3=rate * 180)
        for pilot in pilots:
            if pilot["injection_depth_m"] != case["injection_depth_m"] or pilot.get("injection_rate_m3_s") != rate:
                continue
            run = ROOT / pilot["run_directory"]
            validation_path = run / "results/validation.json"
            execution_path = run / "execution.json"
            if not validation_path.exists() or not execution_path.exists():
                continue
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
            execution = json.loads(execution_path.read_text(encoding="utf-8"))
            if not validation.get("passed") or execution.get("return_code") != 0:
                continue
            original = json.loads((ROOT / pilot["config"]).read_text(encoding="utf-8"))
            ignored = {"name", "description", "scan_metadata"}
            if {k: v for k, v in original.items() if k not in ignored} != {k: v for k, v in config.items() if k not in ignored}:
                continue
            case.update(config=pilot["config"], run_directory=pilot["run_directory"], reused_validated_pilot=True,
                        original_pilot_case_id=pilot["case_id"])
            reused.append(case["case_id"])
            break
    metadata["reused_validated_pilot_cases"] = reused
    write_json(campaign_path, campaign)
    write_json(ROOT / "inputs/physical_assumptions.json", metadata)
    provenance = {"seed_file": str(seed_file.resolve()), "seed_sha256": hashlib.sha256(seed_file.read_bytes()).hexdigest(),
                  "selected_rate_m3_s": rate, "seed_time_s": seed_time, "seed_volume_m3": seed_volume,
                  "solver_target_time_s": total, "injection_duration_s": 180,
                  "new_injection_volume_m3": rate * 180, "solver_adapter": adapter,
                  "reused_validated_pilot_cases": reused,
                  "note": "Selection reasoning and all pilot outcomes are retained separately; this is a comparison condition, not a field-validated optimum."}
    write_json(ROOT / "inputs/final_selection.json", provenance)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed-file", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--reuse-campaign", type=Path)
    args = parser.parse_args()
    print(json.dumps(finalize(args.rate, args.seed_file, args.adapter, args.reuse_campaign), ensure_ascii=False))
