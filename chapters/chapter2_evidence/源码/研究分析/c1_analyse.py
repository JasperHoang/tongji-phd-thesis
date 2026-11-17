"""Evaluate the four prespecified synthetic stress interventions without refitting criteria."""
from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from build_event_table import mesh_from_config
from failure_cell_interface_test_v2 import merged_segments
from h1_first_failure import accepted_info, layer_relation, saved_extents
from h2_verify_capture import clean, first_difference, is_failure
from handoff_data import (
    CAMPAIGN,
    LAYERS,
    R,
    configure_logging,
    read_json,
    read_records,
    reserve,
    write_csv,
    write_json,
)


def records(path: Path, tokens: bool = False) -> tuple[list[dict], dict]:
    """Parse actual logs, retaining floating text for the baseline reproduction check."""
    counts = collections.Counter()
    if not path.is_file():
        return [], {"missing_file": str(path)}
    if not tokens:
        return [row for _, row in read_records(path, counts)], dict(counts)
    result = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = raw.strip("\x00 \r\n")
        if not text:
            counts["empty_lines"] += 1
            continue
        try:
            value = json.loads(text, parse_float=lambda value: {"$float_text": value})
        except json.JSONDecodeError:
            counts["bad_lines"] += 1
            continue
        if not isinstance(value, dict):
            counts["bad_lines"] += 1
            continue
        result.append(value)
    return result, dict(counts)


def failure_info(supply: list[dict], mesh: dict, limit: float = float("inf")) -> dict | None:
    """Take the minimum failure old time and union every failed cell at that time."""
    failures = [row for row in supply if is_failure(row) and row["old_time_s"] <= limit]
    if not failures:
        return None
    first = min(row["old_time_s"] for row in failures)
    ids = sorted({int(cell) for row in failures if row["old_time_s"] == first
                  for field in ("new_negative_ids", "infeasible_storage_ids") for cell in row.get(field, [])})
    if any(cell < 0 or cell >= mesh["nx"] * mesh["ny"] for cell in ids):
        raise ValueError("Failure cell outside the actual run mesh")
    depths = sorted({mesh["depth_reference_m"] - mesh["y0"] - (cell // mesh["nx"]) * mesh["hy"] for cell in ids})
    return {"time_s": first, "cell_ids": ids, "depths_m": depths}


def set_distance(left: list[float], right: list[float]) -> float:
    """Use the prescribed minimum distance between two failure-depth sets."""
    return float(np.min(np.abs(np.asarray(left)[:, None] - np.asarray(right)[None, :])))


def baseline_stable(original: dict | None, baseline: dict | None, exact: bool) -> bool:
    """Retain nonidentical baselines only within the fixed depth/time stability limits."""
    if original is None or baseline is None:
        return False
    return exact or (set_distance(original["depths_m"], baseline["depths_m"]) < 1.0 and
                     .9 * original["time_s"] <= baseline["time_s"] <= 1.1 * original["time_s"])


def classify(baseline: dict, treated: dict | None, t_eval: float, reached: float | None,
             invalid: list[str]) -> dict:
    """Apply O1--O5 in the fixed evaluation window; never count early loss as disappearance."""
    if invalid:
        return {"outcome": "O5", "support": False, "reasons": invalid}
    if treated is None or treated["time_s"] > t_eval:
        return {"outcome": "O1", "support": True} if reached is not None and reached >= t_eval else {
            "outcome": "O5", "support": False, "reasons": ["evaluation window not reached without a qualifying failure"]}
    distance = set_distance(baseline["depths_m"], treated["depths_m"])
    outcome = "O2" if distance >= 1.0 else "O3" if treated["time_s"] > 1.1 * baseline["time_s"] else "O4"
    return {"outcome": outcome, "support": outcome == "O2", "minimum_shift_m": distance}


def attempt_fields(rows: list[dict]) -> list[dict]:
    """Extract the three prescribed attempted-step comparison fields."""
    return [{key: row.get(key) for key in ("previous_time_s", "dt_s", "status")} for row in rows]


def reproduction(original: Path, baseline: Path, original_supply: list[dict], original_attempts: list[dict]) -> dict:
    """Compare original and B through the first failure, preserving float tokens."""
    first_index = next((i for i, row in enumerate(original_supply) if is_failure(row)), None)
    if first_index is None:
        return {"exact": False, "reason": "original supply failure missing"}
    failure = original_supply[first_index]
    stop = next((i+1 for i, row in enumerate(original_attempts)
                 if row.get("previous_time_s") == failure["old_time_s"] and row.get("dt_s") == failure["dt_s"]), None)
    old_supply, _ = records(original / "patch_evidence/pressure_supply/iterations.jsonl", True)
    new_supply, _ = records(baseline / "patch_evidence/pressure_supply/iterations.jsonl", True)
    old_attempts, _ = records(original / "capture/attempts.jsonl", True)
    new_attempts, _ = records(baseline / "capture/attempts.jsonl", True)
    supply_diff = first_difference(clean(old_supply[:first_index+1]), clean(new_supply[:first_index+1]))
    attempt_diff = first_difference(attempt_fields(old_attempts[:stop]), attempt_fields(new_attempts[:stop])) if stop else {"reason": "failure attempt not located"}
    return {"exact": supply_diff is None and attempt_diff is None, "supply_rows": first_index+1,
            "attempt_rows": stop, "supply_difference": supply_diff, "attempt_difference": attempt_diff,
            "float_comparison": "original JSON decimal tokens, wall durations ignored"}


def first_divergence(baseline: list[dict], treatment: list[dict]) -> dict:
    """Find the first differing attempted step, retaining the entire raw difference."""
    for i, (left, right) in enumerate(zip(attempt_fields(baseline), attempt_fields(treatment))):
        difference = first_difference(left, right)
        if difference:
            return {"attempt": i+1, "t_div": min(left["previous_time_s"], right["previous_time_s"]), "difference": difference}
    if len(baseline) != len(treatment):
        longer = baseline if len(baseline) > len(treatment) else treatment
        index = min(len(baseline), len(treatment))
        return {"attempt": index+1, "t_div": longer[index]["previous_time_s"], "difference": "one trajectory ended"}
    return {"attempt": None, "t_div": None, "difference": None}


def prefix_geometry(run: Path, divergence: dict, definition: dict, mesh: dict) -> dict:
    """Apply the predeclared accepted-log then post-divergence saved-state rule."""
    t_div = divergence["t_div"]
    if t_div is None:
        return {"status": "no divergence in recorded attempts", "abnormal": False}
    _, extents, note = accepted_info(run, t_div)
    eligible = [row for row in extents if row["time_s"] <= t_div]
    picked = max(eligible, key=lambda row: row["time_s"]) if eligible else None
    if picked is None:
        snapshots = [row for row in saved_extents(run) if row["time_s"] >= t_div]
        picked = min(snapshots, key=lambda row: row["time_s"]) if snapshots else None
    if picked is None:
        return {"status": "同步前缀未核验", "abnormal": False, "note": note}
    top = min(layer["top_depth_m"] for layer in definition["layers"])
    bottom = max(layer["bottom_depth_m"] for layer in definition["layers"])
    gap = max(0., top - picked["deepest_m"], picked["shallowest_m"] - bottom)
    return {"status": "前缀异常" if gap > mesh["hy"] else "符合一行距离界限", "abnormal": gap > mesh["hy"],
            "distance_to_changed_layer_m": gap, "row_height_m": mesh["hy"], "evidence": picked}


def final_state(run: Path) -> dict:
    """Read accepted time and genuine termination evidence; missing is not success."""
    accepted, counts = records(run / "capture/accepted_pressure_front.jsonl")
    times = [row["state"]["time_s"] for row in accepted if isinstance(row.get("state", {}).get("time_s"), (float, int))]
    execution = read_json(run / "execution.json") if (run / "execution.json").exists() else {}
    child = read_json(run / "child_execution.json") if (run / "child_execution.json").exists() else {}
    return {"accepted_time_s": max(times) if times else None, "return_code": execution.get("return_code"),
            "timed_out": execution.get("timed_out"), "exception": child.get("exception"),
            "parse_counts": counts, "finished_utc": execution.get("finished_utc")}


def certified_empty_supply(run: Path) -> dict:
    """Recognize v15's event-only log only with complete successful-run evidence.

    Original pressure_supply.py writes no iterations file when all native solves
    finish without a limited set or a failure. Absence alone is never evidence.
    """
    paths = {"supply": "patch_evidence/pressure_supply/report.json",
             "sync": "patch_evidence/ssd_spool.json", "execution": "execution.json",
             "child": "child_execution.json", "capture": "capture_report.json"}
    data = {key: read_json(run / name) if (run / name).is_file() else {} for key, name in paths.items()}
    supply, execution, child, capture = (data[key] for key in ("supply", "execution", "child", "capture"))
    checks = {
        "positive_supply_calls": supply.get("calls", 0) > 0,
        "zero_failed_calls": supply.get("failed_calls") == 0,
        "zero_limited_calls": supply.get("limited_calls") == 0,
        "bindings_restored": supply.get("all_native_bindings_restored") is True,
        "sync_finished": data["sync"].get("sync_finished") is True,
        "finished_successfully": bool(execution.get("finished_utc")) and execution.get("return_code") == 0
                                 and execution.get("timed_out") is False,
        "child_validation_passed": child.get("passed") is True and child.get("sources_and_inputs_unchanged") is True,
        "capture_complete": capture.get("counts", {}).get("attempts", 0) > 0
                            and capture.get("errors") == [] and capture.get("first_rejections") == 0,
    }
    return {"certified": all(checks.values()), "checks": checks,
            "supply_report": supply, "logging_semantics": "v15 writes iterations only for constrained or failed solves"}


def analyse_case(case: str, definition: dict, batch: Path) -> dict:
    """Evaluate one fixed pair and retain all failed or unverified checks."""
    original = CAMPAIGN / "runs_accelerated_v15" / definition["original_run"]
    baseline, treated = batch / "runs" / f"z{case}_B", batch / "runs" / f"z{case}_T"
    mesh = mesh_from_config(read_json(baseline / "config.json"))
    source = {}
    invalid = []
    for label, directory in (("original", original), ("B", baseline), ("T", treated)):
        supply, supply_counts = records(directory / "patch_evidence/pressure_supply/iterations.jsonl")
        attempts, attempt_counts = records(directory / "capture/attempts.jsonl")
        source[label] = {"supply": supply, "attempts": attempts, "failure": failure_info(supply, mesh),
                         "supply_counts": supply_counts, "attempt_counts": attempt_counts}
        empty_supply = certified_empty_supply(directory) if label == "T" and supply_counts.get("missing_file") else None
        source[label]["empty_supply_certificate"] = empty_supply
        required_supply_missing = supply_counts.get("missing_file") and not (empty_supply or {}).get("certified", False)
        if label != "original" and (required_supply_missing or attempt_counts.get("missing_file") or
                                     supply_counts.get("bad_lines") or attempt_counts.get("bad_lines")):
            invalid.append(f"{label}: missing/malformed required logs")
    rep = reproduction(original, baseline, source["original"]["supply"], source["original"]["attempts"])
    stable = baseline_stable(source["original"]["failure"], source["B"]["failure"], rep["exact"])
    if not stable:
        invalid.append("B首次失效不稳定或缺失")
    divergence = first_divergence(source["B"]["attempts"], source["T"]["attempts"])
    prefix = prefix_geometry(baseline, divergence, definition, mesh)
    if prefix["abnormal"]:
        invalid.append("同步前缀异常")
    endings = {label: final_state(directory) for label, directory in (("B", baseline), ("T", treated))}
    for label in ("B", "T"):
        report = batch / "reports" / f"z{case}_{label}.json"
        if not report.is_file() or not read_json(report).get("immutable_unchanged"):
            invalid.append(f"{label}: immutable-tree verification missing or failed")
    end_t = endings["T"]
    reached = end_t["accepted_time_s"]
    exception = end_t["exception"] or {}
    expected_supply_stop = exception.get("type") == "SystemExit" and exception.get("message") == "Simulation failed." and source["T"]["failure"] is not None
    if (reached is None or reached < definition["t_eval"]) and (end_t["timed_out"] or (exception and not expected_supply_stop)):
        invalid.append("T在评价窗口前因超时或其他例外终止")
    if not end_t["finished_utc"]:
        invalid.append("T未有已结束执行记录")
    outcome = classify(source["B"]["failure"] or {}, source["T"]["failure"], definition["t_eval"], reached, invalid)
    time_b = source["B"]["failure"]["time_s"] if source["B"]["failure"] else definition["t_B"]
    active_b, _, _ = accepted_info(baseline, time_b)
    active_t, _, _ = accepted_info(treated, time_b)
    relation = [layer_relation(d, float(case), mesh["hy"], merged_segments(LAYERS))
                for d in (source["T"]["failure"] or {}).get("depths_m", [])]
    return {"case": int(case), "definition": definition, **outcome, "reproduction": rep, "baseline_stable": stable,
            "B_failure": source["B"]["failure"], "T_failure": source["T"]["failure"], "T_interface_relation": relation,
            "T_empty_supply_certificate": source["T"]["empty_supply_certificate"],
            "divergence": divergence, "prefix_geometry": prefix, "endings": endings,
            "active_count_ratio_T_over_B": active_t / active_b if active_b and active_t is not None else None,
            "intervention_is_synthetic": True, "source_type": "new_variant"}


def main() -> None:
    """Write one final C1 evaluation after all named runs finish."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    reserve(args.out_dir)
    definitions = read_json(R / "handoff_H1H2/h1_3/c1_case_definition.json")["cases"]
    rows = [analyse_case(case, definition, R / "batchC1") for case, definition in definitions.items()]
    for row in rows:
        write_json(args.out_dir / f"z{row['case']}.json", row)
    supported = sum(row["support"] for row in rows)
    judged = sum(row["outcome"] != "O5" for row in rows)
    conclusion = "支持屏障参与" if supported >= 3 else "不支持屏障参与" if judged - supported >= 3 else "未确立"
    write_json(args.out_dir / "summary.json", {"cases": 4, "supported": supported, "judged": judged,
               "conclusion": conclusion, "G3_passed": supported >= 3,
               "scope": "C15三例为同一屏障的不同入射条件；不能区分物理屏障与离散化；只适用于本campaign"})
    write_csv(args.out_dir / "outcomes.csv", [{key: row.get(key) for key in ("case", "outcome", "support",
               "reasons", "baseline_stable", "B_failure", "T_failure", "active_count_ratio_T_over_B")} for row in rows])
    logging.getLogger(__name__).info("C1: %s; support=%s judged=%s", conclusion, supported, judged)


if __name__ == "__main__":
    main()
