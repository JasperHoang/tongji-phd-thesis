"""Recover certified snapshot prefixes from interrupted runs, never final results.

Original files and retained SSD evidence stay unchanged. A derived summary
explicitly records the interruption and only supplies the original seed clock
and volume to the continuation harness. Every prefix row must have an actual
nonnegative-pressure certificate and conserve mass from that original seed.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from audit_full_continuation import decode
from verify_delivery import independent_front_geometry, load_state


def read(path: Path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def recover(case: dict) -> dict:
    original = ROOT / case["run_directory"]
    destination = ROOT / "recovered_prefixes_v17" / case["case_id"]
    if destination.exists():
        audit = read(destination / "prefix_recovery_audit.json")
        assert audit["passed"] is True
        assert all(sha(Path(p)) == v for p, v in audit["original_source_sha256"].items())
        return audit["continuation_job"]
    mapping = read(original / "patch_evidence/ssd_spool.json")
    stage = Path(mapping["SSD_stage"])
    allowed = Path(r"C:\Users\CJHoang\.codex\visualizations\2026\10\27\01a17cf0-de28-79f3-aa3f-7e6f01d3e2cb\coal_pl3d_evidence_spool")
    assert stage.is_relative_to(allowed) and stage.is_dir()
    config = read(original / "config.json")
    assert config["injection_rate_m3_s"] == .03
    certificates_path = stage / "accepted_supply_guard/accepted_supply.jsonl"
    certificates = [json.loads(line) for line in certificates_path.read_text("utf-8").splitlines()]
    with (original / "results/history.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        history = list(reader)
    seed = load_state(original / "results/seed_state.npz")
    seed_time = float(seed["time_s"])
    seed_volume = float(np.sum(seed["aperture_m"]) * seed["hx_m"] * seed["hy_m"])
    assert abs(float(history[0]["time_s"]) - seed_time) < 1.e-12
    assert abs(float(history[0]["volume_m3"]) - seed_volume) < 1.e-12
    assert abs(config["final_time_s"] - seed_time - 120.) < 1.e-9
    index_path = original / "capture/full_state_index.jsonl"
    entries = [json.loads(line) for line in index_path.read_text("utf-8").splitlines()]
    entries = sorted(entries, key=lambda row: row["state"]["time_s"], reverse=True)
    selected = None
    for entry in entries:
        time_s = entry["state"]["time_s"]
        if not seed_time < time_s < seed_time + 120.:
            continue
        rows = [row for row in history if float(row["time_s"]) <= time_s + 1.e-9]
        if not rows or abs(float(rows[-1]["time_s"]) - time_s) > 1.e-9:
            continue
        checkpoint = Path(entry["full_state"]["path"])
        assert checkpoint.is_relative_to(original.resolve())
        assert sha(checkpoint) == entry["full_state"]["sha256"]
        schema = checkpoint.with_name(checkpoint.stem + "_schema.json")
        assert sha(schema) == entry["full_state"]["schema_sha256"]
        fracture = decode(checkpoint)
        matches = [c for c in certificates if abs(c["time_s"] - time_s) < 1.e-9
                   and c.get("width_sha256") == array_sha(fracture.w)
                   and c.get("fluid_pressure_sha256") == array_sha(fracture.pFluid)
                   and c.get("front_sha256") == array_sha(fracture.Ffront)
                   and c.get("actual_leakoff_sha256") == array_sha(fracture.LkOff)
                   and c.get("passed") is True]
        if not matches:
            continue
        assert np.all(fracture.pFluid[fracture.EltCrack] >= 0)
        assert abs(np.sum(fracture.w) * fracture.mesh.EltArea - float(rows[-1]["volume_m3"])) < 1.e-11
        assert abs(float(fracture.LkOffTotal) - float(rows[-1]["leakoff_m3"])) < 1.e-11
        assert all(float(b["time_s"]) > float(a["time_s"]) for a, b in zip(rows, rows[1:]))
        for row in rows[1:]:
            expected = seed_volume + .03 * (float(row["time_s"]) - seed_time)
            assert abs(float(row["volume_m3"]) + float(row["leakoff_m3"]) - expected) / expected < 1.e-6
            assert any(abs(c["time_s"] - float(row["time_s"])) < 1.e-9
                       and c.get("passed") is True and c.get("minimum_fluid_pressure_pa", -1) >= 0
                       for c in certificates)
        selected = checkpoint, schema, fracture, rows, matches[-1]
        break
    if selected is None:
        raise ValueError("No certified full snapshot on the current accepted prefix: " + case["case_id"])
    checkpoint, schema, fracture, rows, exact = selected
    cutoff = float(fracture.time)
    sources = [original / "config.json", original / "launch_manifest.json", original / "execution.json",
               original / "results/history.csv", certificates_path, index_path, checkpoint, schema]
    names = ["seed_state.npz", "seed_state_front.csv", "seed_checks.json", "coordinate_metadata.json", "geology_metadata.json"]
    for path in (original / "results").glob("state_*.npz"):
        state = load_state(path)
        if float(state["time_s"]) <= cutoff + 1.e-9:
            _, geometry = independent_front_geometry(state)
            assert geometry["passed"]
            names.extend([path.name, path.stem + "_front.csv"])
    sources.extend(original / "results" / name for name in names)
    protected = {str(path.resolve()): sha(path) for path in sources}
    (destination / "results").mkdir(parents=True)
    (destination / "capture").mkdir()
    (destination / "patch_evidence/accepted_supply_guard").mkdir(parents=True)
    shutil.copy2(original / "config.json", destination / "config.json")
    shutil.copy2(checkpoint, destination / "capture/checkpoint.npz")
    shutil.copy2(schema, destination / "capture/checkpoint_schema.json")
    for name in names:
        shutil.copy2(original / "results" / name, destination / "results" / name)
    with (destination / "results/history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (destination / "patch_evidence/accepted_supply_guard/accepted_supply.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in certificates if c["time_s"] <= cutoff + 1.e-9), encoding="utf-8")
    summary = {"seed_time_s": seed_time, "seed_volume_m3": seed_volume, "config": config,
               "reached_final_time": False, "derived_interrupted_prefix_only": True,
               "failure": {"type": "InterruptedSourcePrefix", "message": "Original process ended before its final summary. This derived record describes a certified prefix only."},
               "original_run": str(original.resolve()), "original_execution": read(original / "execution.json")}
    (destination / "results/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(sha(Path(path)) == value for path, value in protected.items())
    job = {"case_id": case["case_id"], "kind": "strict_recovered_prefix",
           "source": str(destination.resolve()), "checkpoint": "capture/checkpoint.npz",
           "checkpoint_elapsed_s": cutoff - seed_time,
           "output": str((ROOT / "runs_strict_v17" / (case["case_id"] + "_recovered_strict_dt010")).resolve())}
    audit = {"passed": True, "scope": "Certified prefix only; original completion and final validation are not asserted",
             "original_source_sha256": protected, "original_files_changed": False,
             "original_run": str(original.resolve()), "checkpoint_time_s": cutoff,
             "prefix_history_rows_checked": len(rows), "seed_time_s": seed_time, "seed_volume_m3": seed_volume,
             "raw_checkpoint_exact_supply_certificate": exact, "continuation_job": job,
             "derived_files_sha256": {str(p.relative_to(destination)): sha(p) for p in destination.rglob("*") if p.is_file()}}
    (destination / "prefix_recovery_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return job


def main() -> None:
    campaign = read(ROOT / "campaign.json")
    wanted = {"z2010", "z2016", "z2040", "z2061"}
    jobs = [recover(case) for case in campaign["cases"] if case["case_id"] in wanted]
    jobs.append({"case_id": "z2064", "kind": "fresh_v15_supply_model",
                 "config": str(ROOT / "configs_heterogeneous_q030_t120/z2064.json"),
                 "output": str(ROOT / "runs_strict_v17/z2064_fresh_supply_v15")})
    (ROOT / "verification/strict_v17_supplement_plan.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(jobs, ensure_ascii=False))


if __name__ == "__main__":
    main()
