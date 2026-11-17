"""Verify multi-attempt passive captures against their original log prefix.

Scientific validity requires a clean gate, a matching attempted trajectory and
matching supply rows through the first failure. Wall durations alone are ignored.
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_h2_manifest import LADDER, SUPPLY
from compare_batch_a import Run
from handoff_data import (
    CAMPAIGN,
    R,
    configure_logging,
    read_json,
    read_records,
    write_csv,
    write_json,
)

WALL_KEYS = frozenset({"wall_s", "copy_wall_s", "elapsed_s", "elapsed_wall_s"})


def clean(value: object) -> object:
    """Remove only declared wall durations; retain all numerical and ordering fields."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in WALL_KEYS}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def first_difference(left: object, right: object, path: str = "") -> dict | None:
    """Compare decoded JSON with type and hexadecimal float identity."""
    if type(left) is not type(right):
        return {"path": path, "original": left, "replay": right, "reason": "type"}
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return {"path": path, "original_keys": sorted(left), "replay_keys": sorted(right), "reason": "keys"}
        for key in left:
            difference = first_difference(left[key], right[key], f"{path}.{key}")
            if difference:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return {"path": path, "original_length": len(left), "replay_length": len(right), "reason": "length"}
        for i, (a, b) in enumerate(zip(left, right)):
            difference = first_difference(a, b, f"{path}[{i}]")
            if difference:
                return difference
        return None
    equal = left.hex() == right.hex() if isinstance(left, float) else left == right
    return None if equal else {"path": path, "original": left, "replay": right, "reason": "value"}


def is_failure(row: dict) -> bool:
    """Use the two fixed supply failure definitions."""
    return bool(row.get("infeasible_storage_ids") or row.get("new_negative_ids"))


def compare_prefix(original: list[dict], captured: list[dict]) -> dict:
    """Require complete ordered equality through the first original failure, inclusive."""
    failure_index = next((i for i, row in enumerate(original) if is_failure(row)), None)
    if failure_index is None:
        return {"passed": False, "reason": "no original failure in declared attempt range"}
    length = failure_index + 1
    difference = first_difference(clean(original[:length]), clean(captured[:length]))
    return {"passed": difference is None, "first_failure_row": length, "compared_rows": length,
            "difference": difference, "ignored_fields": sorted(WALL_KEYS)}


def attempted_prefix(ladder: list[dict], attempts: list[dict], expected_n: int) -> dict:
    """Check every attempt's input time, actual dt and return status, not only attempt 1."""
    mapping = {"previous_time_s": "old_time_s", "actual_dt_s": "forwarded_dt_s", "status": "status"}
    if len(attempts) != expected_n or len(ladder) < expected_n:
        return {"passed": False, "reason": "attempt count", "expected": expected_n, "actual": len(attempts)}
    for i, (old, new) in enumerate(zip(ladder[:expected_n], attempts)):
        if any(key not in old or target not in new for key, target in mapping.items()):
            return {"passed": False, "reason": "missing attempted-prefix field", "attempt": i + 1}
        difference = first_difference({k: old[k] for k in mapping}, {k: new[v] for k, v in mapping.items()})
        if difference:
            return {"passed": False, "attempt": i + 1, "difference": difference}
    return {"passed": True, "attempts_compared": expected_n}


def outer_attempts(run: Run) -> list[dict]:
    """Use the reviewed controller-level status, which can differ from inner balance status."""
    return [{"previous_time_s": row["previous_time_s"], "actual_dt_s": run.layer_dt(i),
             "status": run.outer[i]} for i, row in enumerate(run.ladder)]


def verify_one(item: dict, batch: Path) -> dict:
    """Read an already finished replay and classify validity without launching anything."""
    run_id = item["run_id"]
    gate_path = batch / "gate" / f"{run_id}.json"
    index_path = batch / "capture" / run_id / "index.jsonl"
    if not gate_path.is_file() or not index_path.is_file():
        return {"passed": False, "reason": "gate report or capture index missing", "source_type": "new_replay"}
    gate = read_json(gate_path)
    if gate.get("status") != "finished" or not gate.get("passed"):
        return {"passed": False, "reason": "gate did not pass", "gate_checks": gate.get("checks"),
                "source_type": "new_replay"}
    original = CAMPAIGN / item["original_run"]
    counts = collections.Counter()
    ladder = [row for _, row in read_records(original / LADDER, counts)]
    supply = [row for _, row in read_records(original / SUPPLY, counts)]
    entries = [row for _, row in read_records(index_path, counts)]
    original_run, replay_run = Run(original), Run(Path(gate["output"]))
    attempts = attempted_prefix(outer_attempts(original_run), gate["attempts"], item["max_attempts"])
    balanced_difference = first_difference(clean(ladder[:item["max_attempts"]]),
                                           clean(replay_run.ladder[:item["max_attempts"]]))
    keys = {(row["previous_time_s"], row["actual_dt_s"]) for row in ladder[:item["max_attempts"]]}
    # Supply logs are sparse: some successful attempts write no supply checks.
    # Preserve file order when selecting the declared attempt keys.
    matching_positions = [i for i, row in enumerate(supply) if (row.get("old_time_s"), row.get("dt_s")) in keys]
    source_rows = supply[:matching_positions[-1] + 1] if matching_positions else []
    records = [entry for entry in entries if "sequence" in entry]
    captured = [entry["row"] for entry in records]
    comparison = compare_prefix(source_rows, captured)
    whole_difference = first_difference(clean(source_rows), clean(captured))
    expected_rows = item.get("supply_rows", len(source_rows))
    checks = {
        "gate_passed": True,
        "no_malformed_lines": counts["bad_lines"] == 0,
        "attempt_trajectory_matches": attempts["passed"],
        "balanced_trajectory_matches": balanced_difference is None,
        "first_failure_prefix_matches": comparison["passed"],
        "expected_source_count": len(source_rows) == expected_rows,
        "capture_index_count": len(records) == gate["supply_capture"]["rows"],
        "capture_sequential": [entry["sequence"] for entry in records] == list(range(1, len(records) + 1)),
        "passive_unchanged": all(entry.get("unchanged") is True for entry in records),
        "capture_errors_zero": gate["supply_capture"]["errors"] == 0,
        "first_failure_saved": bool(comparison.get("first_failure_row") and
              len(records) >= comparison["first_failure_row"] and records[comparison["first_failure_row"] - 1].get("saved")),
    }
    # Beyond the required first-failure prefix, report equality independently.
    return {"passed": all(checks.values()), "checks": checks, "attempt_prefix": attempts,
            "balanced_difference": balanced_difference,
            "status_semantics": "controller status from reviewed compare_batch_a.Run.outer; inner balanced rows compared separately",
            "supply_prefix": comparison, "whole_attempt_supply_equal": whole_difference is None,
            "whole_attempt_difference": whole_difference, "original_rows": len(source_rows),
            "original_rows_are_upper_bound": True,
            "source_matching_rows": len(matching_positions),
            "capture_rows": len(captured), "saved_systems": sum(bool(row.get("saved")) for row in records),
            "parse_counts": dict(counts), "source_type": "new_replay"}


def main() -> None:
    """Write a versioned verification pass and update its current index for analysis."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    batch = args.batch_dir.resolve()
    if batch not in ((R / "batchH2").resolve(), (R / "batchH2w").resolve()):
        raise ValueError("Verification may write only to the two approved new batches")
    report = batch / f"verification_{args.label}.json"
    if report.exists():
        raise FileExistsError(report)
    manifest = args.manifest.resolve() if args.manifest else batch / "manifest.json"
    if not manifest.is_relative_to(batch):
        raise ValueError("Manifest must belong to the selected new batch")
    items = read_json(manifest)
    if args.only:
        if set(args.only) - {item["run_id"] for item in items}:
            raise ValueError("Unknown run id")
        items = [item for item in items if item["run_id"] in args.only]
    results = {item["run_id"]: verify_one(item, batch) for item in items}
    value = {"runs": results, "all_passed": all(row["passed"] for row in results.values()),
             "ignored_wall_fields": sorted(WALL_KEYS), "float_comparison": "type + hexadecimal binary64"}
    write_json(report, value)
    current = read_json(batch / "verification.json") if (batch / "verification.json").exists() else {"runs": {}}
    current["runs"].update(results)
    current["all_passed"] = all(row["passed"] for row in current["runs"].values())
    write_json(batch / "verification.json", current)
    write_csv(batch / f"verification_{args.label}.csv", [{"run_id": key, "passed": row["passed"],
              "reason": row.get("reason"), "original_rows": row.get("original_rows"),
              "capture_rows": row.get("capture_rows")} for key, row in results.items()])
    logging.getLogger(__name__).info("Verified %s/%s captures", sum(row["passed"] for row in results.values()), len(results))


if __name__ == "__main__":
    main()
