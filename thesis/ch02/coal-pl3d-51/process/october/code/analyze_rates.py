"""Audit actual saved states for the injection-rate pilot cases."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def clean_json(value: object) -> object:
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def inspect_case(case: dict) -> dict:
    directory = ROOT / case["run_directory"]
    result = directory / "results"
    summary = read_json(result / "summary.json")
    validation = read_json(result / "validation.json")
    execution = read_json(directory / "execution.json")
    child = read_json(directory / "child_execution.json")
    adapter_error = read_json(directory / "coal_adapter_error.json")
    record = {**case, "status": "pending", "last_time_s": None, "validation_passed": validation.get("passed"),
              "return_code": execution.get("return_code"), "wall_s": execution.get("process_wall_s"),
              "seed_time_s": summary.get("seed_time_s", case.get("seed_time_s")),
              "max_mass_relative_error": summary.get("max_mass_relative_error"),
              "failure_reason": adapter_error.get("message") or summary.get("failure") or child.get("error")}
    snapshots = []
    unreadable = []
    for path in list(result.glob("state_*.npz")) + list(result.glob("last_accepted_state.npz")):
        try:
            with np.load(path, allow_pickle=False) as state:
                snapshots.append((float(state["time_s"]), path))
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
            unreadable.append({"file": path.relative_to(ROOT).as_posix(), "error": str(error)})
    if unreadable:
        record["unreadable_snapshots"] = unreadable
    if snapshots:
        time_s, path = max(snapshots, key=lambda pair: pair[0])
        with np.load(path, allow_pickle=False) as state:
            active = state["active"].astype(bool)
            opened = active & state["channel"].astype(bool) & ~state["closed"].astype(bool)
            pnet = state["net_pressure_pa"]
            pfluid = state["fluid_pressure_pa"]
            front = state["front_segments_m"]
            darea = float(state["hx_m"]) * float(state["hy_m"])
            x = front[:, (0, 2)].ravel() if len(front) else np.array([])
            depth = front[:, (1, 3)].ravel() if len(front) else np.array([])
            seed_time = record.get("seed_time_s")
            injection_duration = time_s - seed_time if seed_time is not None else None
            elapsed_mode = case.get("time_display_mode") == "elapsed_from_seed"
            record.update(last_time_s=injection_duration if elapsed_mode else time_s,
                          solver_time_s=time_s, injection_duration_s=injection_duration,
                          post_seed_injected_volume_m3=injection_duration * case["injection_rate_m3_s"] if injection_duration is not None else None,
                          raw_npz=path.relative_to(ROOT).as_posix(),
                          area_m2=float(np.sum(state["fill_fraction"]) * darea),
                          volume_m3=float(np.sum(state["aperture_m"]) * darea),
                          max_aperture_mm=float(np.max(state["aperture_m"]) * 1000),
                          length_m=float(np.ptp(x)) if len(x) else None,
                          height_m=float(np.ptp(depth)) if len(depth) else None,
                          pnet_min_mpa=float(np.min(pnet[active])) / 1e6,
                          pnet_max_mpa=float(np.max(pnet[active])) / 1e6,
                          negative_fluid_cells=int(np.sum(pfluid[active] < 0)),
                          abs_pnet_gt100mpa_cells=int(np.sum(np.abs(pnet[active]) > 1e8)),
                          abs_pnet_gt1000mpa_cells=int(np.sum(np.abs(pnet[active]) > 1e9)),
                          open_channel_negative_fluid_cells=int(np.sum(pfluid[opened] < 0)),
                          open_channel_abs_pnet_gt100mpa_cells=int(np.sum(np.abs(pnet[opened]) > 1e8)),
                          nonfinite_pressure_cells=int(np.sum(~np.isfinite(pnet[active])) + np.sum(~np.isfinite(pfluid[active]))),
                          x_front_margin_m=float(80 - np.max(np.abs(x))) if len(x) else None,
                          vertical_front_margin_m=float(40 - np.max(np.abs(depth - case["injection_depth_m"]))) if len(depth) else None)
        completed = abs(time_s - case.get("solver_target_time_s", case["target_time_s"])) < 1e-7
        ended = execution.get("return_code") is not None or adapter_error or summary.get("failure")
        record["status"] = "completed" if completed and validation.get("passed") and execution.get("return_code") == 0 else ("partial" if ended else "running")
    elif directory.exists():
        record["status"] = "failed" if adapter_error or execution.get("return_code") is not None else "running"
    if summary.get("final"):
        record["final_measure"] = summary["final"]
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", default="rate_trials_r2/campaign.json")
    args = parser.parse_args()
    campaign_path = ROOT / args.campaign
    campaign = read_json(campaign_path)
    records = [inspect_case(case) for case in campaign["cases"]]
    out = campaign_path.parent
    (out / "rate_comparison.json").write_text(json.dumps(clean_json({"metadata": campaign["metadata"], "cases": records}), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    fields = sorted({key for record in records for key in record if key != "final_measure"})
    with (out / "rate_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    concise = [{k: r.get(k) for k in ("case_id", "status", "last_time_s", "area_m2", "height_m", "max_mass_relative_error", "negative_fluid_cells", "pnet_min_mpa", "pnet_max_mpa", "failure_reason")} for r in records]
    print(json.dumps(clean_json(concise), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
