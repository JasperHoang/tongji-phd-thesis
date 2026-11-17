"""H1-4 construction, conflict filtering and bounded sensitivity analyses.

Run --stage build only after H1-2's byte regression. Run --stage tests once after
build, and --stage summary after all four successful tests. No retry on timeout.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from h1_stage_builder import CATEGORIES, OUT, remove_conflicts, stage_events
from h1_subsets import MAIN, SECONDARY, exact_summary, require_regression, run_test
from handoff_data import (
    ABANDONED,
    R,
    configure_logging,
    holm,
    read_json,
    reserve,
    write_csv,
    write_json,
    write_table_manifest,
)

VARIANTS = {"T1": "combined", "T2": "combined_noab", "T3": "stage_only", "T4": "stage_only_noab"}


def eligible_keys(frame: pd.DataFrame) -> dict[int, set[float]]:
    """Get case/time groups that can enter the unchanged interface analysis."""
    selected = frame[(frame.parent_match == "exact") & frame.cell_in_mesh &
                     frame.event_type.isin(["infeasible", "new_negative"])]
    return {int(case): set(map(float, part.old_time_s))
            for case, part in selected.groupby("case_depth_m", observed=True)}


def save_variant(tag: str, frame: pd.DataFrame, files: pd.DataFrame) -> None:
    """Save one fixed variant, retaining all original evidence rows."""
    if files.file_id.duplicated().any():
        raise RuntimeError("file_id must be unique across indexed and archived logs")
    output = OUT / f"events_{tag}"
    reserve(output)
    frame = frame.copy()
    for column in CATEGORIES:
        frame[column] = frame[column].astype("category")
    frame.to_parquet(output / "events.parquet", index=False)
    files.to_csv(output / "log_files.csv", index=False, encoding="utf-8-sig")
    write_json(output / "provenance.json", {"event_rows": len(frame), "files": len(files),
                                           "events_source_type": "campaign_log"})


def build() -> None:
    """Verify/cross-check raw construction, then apply the declared exclusions."""
    require_regression()
    reserve(OUT)
    original = pd.read_parquet(R / "events/events.parquet")
    files = pd.read_csv(R / "events/log_files.csv", encoding="utf-8-sig")
    stage, stage_files = stage_events(original, files)
    clean = remove_conflicts(original, stage, stage_files)
    original = original.assign(log_origin="indexed", source_type="campaign_log")
    files = files.assign(log_origin="indexed", source_type="campaign_log")
    combined = pd.concat([original, clean], ignore_index=True)
    combined_files = pd.concat([files, stage_files], ignore_index=True)
    save_variant("combined", combined, combined_files)
    save_variant("combined_noab", combined[~combined.case_depth_m.isin(ABANDONED)],
                 combined_files[~combined_files.case_depth_m.isin(ABANDONED)])
    save_variant("stage_only", clean, stage_files)
    save_variant("stage_only_noab", clean[~clean.case_depth_m.isin(ABANDONED)],
                 stage_files[~stage_files.case_depth_m.isin(ABANDONED)])
    old_keys, stage_keys = eligible_keys(original), eligible_keys(clean)
    rows = []
    for case in sorted(old_keys.keys() | stage_keys.keys()):
        old, new = old_keys.get(case, set()), stage_keys.get(case, set())
        rows.append({"case_depth_m": case, "only_indexed": len(old - new),
                     "only_stage": len(new - old), "both": len(old & new),
                     "combined": len(old | new)})
    write_csv(OUT / "per_case_groups.csv", rows)
    write_json(OUT / "build_complete.json", {
        "passed": True, "conflict_policy": "drop archived rows only; retain every original row",
        "variants": VARIANTS, "case_count": len(rows),
        "overlapping_groups_after_conflicts": sum(row["both"] for row in rows)})
    logging.getLogger(__name__).info("H1-4 build and all prescribed reconciliation checks passed")


def quality_check(result: dict) -> dict:
    """Enforce the plan's parent-identity and skipped-state stopping rules."""
    counts = result["counts"]
    skipped = counts.get("skipped_ambiguous_depth_ref", 0) + counts.get("skipped_misaligned_arrays", 0)
    denominator = counts.get("parent_groups", 0) + skipped
    fraction = skipped / denominator if denominator else 0.
    passed = counts.get("copy_tip_set_mismatch", 0) == 0 and fraction <= .05
    return {"passed": passed, "skipped_fraction": fraction, "counts": counts}


def tests() -> None:
    """Run T1 through T4 in order; stop on the first declared invalid condition."""
    if not read_json(OUT / "build_complete.json")["passed"]:
        raise RuntimeError("H1-4 construction has not passed")
    log_dir = OUT / "logs"
    log_dir.mkdir(exist_ok=False)
    executions = []
    for name, tag in VARIANTS.items():
        started = time.monotonic()
        output = OUT / f"out_{name}"
        try:
            result = run_test(OUT / f"events_{tag}", output, timeout=7200)
        finally:
            if (output / "run.log").exists():
                shutil.copyfile(output / "run.log", log_dir / f"{name}.log")
        quality = quality_check(result)
        executions.append({"variant": name, "wall_s": time.monotonic() - started, **quality})
        write_json(OUT / "test_executions.json", {"runs": executions})
        if not quality["passed"]:
            raise RuntimeError(f"H1-4 quality guard failed for {name}: {quality}")
        logging.getLogger(__name__).info("%s passed parent-state quality checks", name)


def summarize() -> None:
    """Apply the fixed primary and seven-test Holm family, then describe shifts."""
    rows, results = [], {}
    for name in VARIANTS:
        result = read_json(OUT / f"out_{name}/results_v2.json")
        if not quality_check(result)["passed"]:
            raise RuntimeError(f"Invalid H1-4 result: {name}")
        results[name] = result
        for row in exact_summary(name, result):
            row["variant"] = name
            row["role"] = ("primary" if name == "T1" and row["test"] == MAIN
                           else "secondary" if row["test"] in (MAIN, SECONDARY) else "descriptive")
            row["holm_p"] = None
            rows.append(row)
    secondary_indices = [i for i, row in enumerate(rows) if row["role"] == "secondary"]
    if len(secondary_indices) != 7:
        raise RuntimeError("The prespecified secondary family must contain seven tests")
    adjusted = holm([rows[i]["sign_p_two_sided"] for i in secondary_indices])
    for i, p in zip(secondary_indices, adjusted, strict=True):
        rows[i]["holm_p"] = p
    write_csv(OUT / "subsets_summary.csv", rows)
    original = read_json(R / "outputs/interface_test_events/results_v2.json")
    old = original["results"][MAIN]["per_case"]
    new = results["T1"]["results"][MAIN]["per_case"]
    shifts = []
    for case in sorted(old.keys() | new.keys(), key=int):
        ov, nv = old.get(case), new.get(case)
        old_difference = ov[0] - ov[1] if ov else None
        new_difference = nv[0] - nv[1] if nv else None
        shifts.append({"case_depth_m": int(case), "indexed_obs_minus_null": old_difference,
                       "combined_obs_minus_null": new_difference,
                       "sign_flip": bool(old_difference * new_difference < 0)
                       if ov and nv else None, "input_precision": "stored per_case rounded to 4 decimals"})
    write_csv(OUT / "per_case_shift.csv", shifts)
    primary = next(row for row in rows if row["role"] == "primary")
    conclusion = ("纳入暂存区日志后 H1 仍成立" if primary["supported"]
                  else "H1 仅在正常结束的运行的日志上成立")
    write_json(OUT / "conclusion.json", {
        "conclusion": conclusion, "primary": primary, "changes_G1": False,
        "stage_only_is_independent_replication": False,
        "weighting": "unchanged equal-case means of each case's parent groups",
        "source_scope": "one frozen field, layer table and mesh; shared cases and parent states"})
    write_table_manifest(OUT)
    logging.getLogger(__name__).info("%s", conclusion)


def main() -> None:
    """Execute the selected stage without silently resuming or replacing results."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["build", "tests", "summary"])
    args = parser.parse_args()
    started = time.monotonic()
    try:
        {"build": build, "tests": tests, "summary": summarize}[args.stage]()
    except (RuntimeError, ValueError, OSError, AssertionError) as error:
        if OUT.exists():
            write_json(OUT / f"{args.stage}_error.json", {"error": str(error),
                                                        "type": type(error).__name__,
                                                        "wall_s": time.monotonic() - started})
        raise
    logging.getLogger(__name__).info("Stage %s finished in %.1f s", args.stage, time.monotonic() - started)


if __name__ == "__main__":
    main()

