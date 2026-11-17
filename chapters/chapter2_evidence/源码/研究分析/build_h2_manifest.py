"""Recompute the fixed H2-2 candidate survey and write new isolated manifests.

Only the approved 23 new depths and three v27 replays may appear in manifests.
The original seven batch A depths are reused even when another launch is faster.
This script reads logs and configurations; it cannot start a solver.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_batch_a_manifest import tag
from handoff_data import (
    ABANDONED,
    CAMPAIGN,
    R,
    configure_logging,
    read_json,
    read_records,
    write_csv,
    write_json,
)

EXISTING = {1965, 2010, 2028, 2037, 2043, 2049, 2067}
# Fixed case identities, expected attempt counts and supply rows from the plan.
EXPECTED = {
 1962: ("runs_continuation_v16/z1962_from60_dt025", 2, 2),
 1968: ("runs_strict_v17/z1968_from60_strict_dt010", 11, 240),
 1974: ("runs_strict_v17/z1974_from60_strict_dt010", 19, 240),
 1989: ("runs_continuation_v16/z1989_from60_dt025", 36, 2),
 1992: ("runs_coupled_v18/z1992_to120", 1, 12),
 1995: ("runs_coupled_v18/z1995_to120", 1, 12),
 1998: ("runs_coupled_v18/z1998_to120", 1, 10),
 2001: ("runs_continuation_v16/z2001_from30_dt025_managed", 32, 2),
 2004: ("runs_coupled_v18/z2004_to120", 1, 10),
 2007: ("runs_coupled_v18/z2007_to120", 1, 10),
 2016: ("runs_strict_v17/z2016_recovered_strict_dt010", 78, 240),
 2019: ("runs_continuation_v16/z2019_from30_dt025_managed", 42, 4),
 2022: ("runs_continuation_v16/z2022_from30_dt025_managed", 55, 2),
 2034: ("runs_strict_v17/z2034_from30_strict_dt010", 22, 230),
 2040: ("runs_strict_v17/z2040_recovered_strict_dt010", 1, 4),
 2052: ("runs_continuation_v16/z2052_from30_dt025", 68, 2),
 2055: ("runs_coupled_v18/z2055_to120", 1, 100),
 2058: ("runs_continuation_v16/z2058_from30_dt025_managed", 48, 158),
 2061: ("runs_coupled_v18/z2061_to120", 26, 6),
 2064: ("runs_coupled_v18/z2064_to120", 58, 106),
 2070: ("runs_coupled_v18/z2070_to120", 1, 10),
 2079: ("runs_continuation_v16/z2079_from3_dt025_managed", 79, 2),
 2082: ("runs_strict_v17/preflight_z2082_last_dt010", 1, 46),
}
SUPPLY = "patch_evidence/pressure_supply/iterations.jsonl"
LADDER = "patch_evidence/balanced_time_steps/balanced_time_steps.jsonl"


def usable(row: dict, wrapped: set[str]) -> bool:
    """Apply the frozen survey eligibility rules."""
    return (tag(row["mode"]) in {"v16", "v17", "v18"} and
            float(row["depth_m"]) not in ABANDONED and not row["args_problem"] and
            row["n_frozen_changed"] == "0" and row["evidence_synced"] == "True" and
            row["run_dir"] not in wrapped)


def first_failure_prefix(ladder: list[dict], supply: list[dict]) -> dict | None:
    """Find the first attempted key with failure and sum its actual prefix wall time."""
    failures = {(row.get("old_time_s"), row.get("dt_s")) for row in supply
                if row.get("infeasible_storage_ids") or row.get("new_negative_ids")}
    running_wall = 0.
    prefix_keys = set()
    for number, row in enumerate(ladder, 1):
        wall = row.get("wall_s")
        if not isinstance(wall, (float, int)) or wall < 0:
            return None
        running_wall += wall
        key = (row.get("previous_time_s"), row.get("actual_dt_s"))
        prefix_keys.add(key)
        if key not in failures:
            continue
        matched = [i for i, entry in enumerate(supply) if (entry.get("old_time_s"), entry.get("dt_s")) in prefix_keys]
        # A retry can revisit an identical key. The plan's capture count is the
        # last matching log position, a conservative upper bound, not cardinality.
        rows = supply[:matched[-1] + 1]
        return {"max_attempts": number, "supply_rows": len(rows), "matching_supply_rows": len(matched),
                "capture_count_is_upper_bound": True, "original_wall_s": running_wall,
                "t0_s": ladder[0]["previous_time_s"], "failure_old_time_s": key[0],
                "failure_dt_s": key[1], "first_failure_row_in_prefix":
                next(i + 1 for i, entry in enumerate(rows)
                     if entry.get("infeasible_storage_ids") or entry.get("new_negative_ids"))}
    return None


def survey_candidates(survey: list[dict], wrapped: set[str]) -> tuple[list[dict], list[dict]]:
    """Recompute candidates from original ladders and supply logs."""
    candidates, excluded = [], []
    for row in survey:
        if not usable(row, wrapped):
            continue
        run = CAMPAIGN / row["run_dir"]
        if not (run / LADDER).is_file() or not (run / SUPPLY).is_file():
            excluded.append({"run": row["run_dir"], "reason": "missing ladder or supply log"})
            continue
        counts = collections.Counter()
        ladder = [record for _, record in read_records(run / LADDER, counts)]
        supply = [record for _, record in read_records(run / SUPPLY, counts)]
        if counts["bad_lines"]:
            excluded.append({"run": row["run_dir"], "reason": "malformed log rows",
                             "bad_lines": counts["bad_lines"]})
            continue
        prefix = first_failure_prefix(ladder, supply)
        if prefix is not None:
            candidates.append({"depth_m": float(row["depth_m"]), "family": tag(row["mode"]),
                               "original_run": row["run_dir"], **prefix})
    return candidates, excluded


def select_fastest(candidates: list[dict]) -> dict[int, dict]:
    """Take one minimum cumulative-wall launch per depth; deterministic tie breaking."""
    selected = {}
    for row in sorted(candidates, key=lambda value: (value["original_wall_s"], value["original_run"])):
        selected.setdefault(int(row["depth_m"]), row)
    return selected


def save_manifest(path: Path, items: list[dict]) -> None:
    """Reserve a manifest; never replace a prior batch or budget ledger."""
    if path.parent == R / "batchA" or not path.resolve().is_relative_to(R.resolve()):
        raise ValueError("Only a new research batch manifest may be written")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(items, stream, ensure_ascii=False, indent=2)


def make_vendor(survey: list[dict], wrapped: set[str], resume_survey: bool = False) -> None:
    """Create the approved 23-run list after reconciling the plan's expected rows."""
    output = R / "batchH2"
    if resume_survey:
        if not (output / "plan_differences.csv").exists() or (output / "manifest.json").exists() or (output / "runner_ledger.json").exists():
            raise ValueError("Only the documented pre-launch survey may be resumed")
    else:
        output.mkdir(exist_ok=False)
    suffix = "_v2" if resume_survey else ""
    candidates, exclusions = survey_candidates(survey, wrapped)
    selected = select_fastest(candidates)
    write_csv(output / f"candidate_survey{suffix}.csv", candidates)
    write_csv(output / f"candidate_exclusions{suffix}.csv", exclusions)
    if set(selected) != EXISTING | set(EXPECTED):
        raise RuntimeError(f"Candidate depth set differs from the 30 fixed cases: {sorted(selected)}")
    differences, items = [], []
    for depth, expected in EXPECTED.items():
        row = selected[depth]
        actual = (row["original_run"], row["max_attempts"], row["supply_rows"])
        if actual != expected:
            differences.append({"depth_m": depth, "expected": str(expected), "recomputed": str(actual)})
        items.append({**row, "run_id": f"h_z{depth}{row['family']}", "first_dt_base": 1.,
                      "first_dt_power": 0, "capture_supply": row["supply_rows"] + 10,
                      "wall_cap_s": 300. + 3. * row["original_wall_s"],
                      "purpose": "H2-2 supply capture", "source_type": "new_replay"})
    write_csv(output / f"plan_differences{suffix}.csv", differences)
    # A discrepancy is reviewed rather than silently changing a prespecified launch.
    if differences:
        raise RuntimeError(f"Recomputed candidate table has {len(differences)} differences; review required")
    items.sort(key=lambda item: (item["original_wall_s"], item["depth_m"]))
    save_manifest(output / "manifest.json", items)
    write_json(output / "manifest_report.json", {
        "new_runs": len(items), "reused_batchA_depths": sorted(EXISTING),
        "candidate_depths": len(selected), "sum_caps_h": sum(x["wall_cap_s"] for x in items) / 3600,
        "budget_h": 6., "max_significant_result_not_promised": True,
        "z2070_note": "Batch A's original-success label describes the whole outer first attempt; supply failures may occur inside it."})
    logging.getLogger(__name__).info("H2-2 manifest: %s runs; sum caps %.3f h", len(items), sum(x["wall_cap_s"] for x in items) / 3600)


def make_wet(survey: list[dict], wrapped: set[str]) -> None:
    """Copy the three declared v27 parent identities from the frozen batch A manifest."""
    output = R / "batchH2w"
    output.mkdir(exist_ok=False)
    original = read_json(R / "batchA/manifest.json")
    by_run = {row["run_dir"]: row for row in survey}
    items = []
    for depth in (2055, 2061, 2067):
        run = f"equal_volume_20261030/runs/z{depth}"
        row = by_run[run]
        if row["args_problem"] or row["n_frozen_changed"] != "0" or row["evidence_synced"] != "True" or run in wrapped:
            raise RuntimeError(f"v27 parent eligibility changed: {run}")
        frozen = next(x for x in original if x["purpose"] == "1.2 supply capture" and x["original_run"] == run)
        items.append({**frozen, "run_id": f"w_z{depth}v27", "max_attempts": 1, "capture_supply": 200,
                      "wall_cap_s": 900, "capture_wet": True, "purpose": "H2-3 wet capture",
                      "source_type": "new_replay"})
    save_manifest(output / "manifest.json", items)
    write_json(output / "manifest_report.json", {"runs": 3, "sum_caps_h": .75, "budget_h": 1.,
                                                "vendor_pooling": False})


def main() -> None:
    """Build one explicitly selected batch, without invoking any entry or gate."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["vendor", "wet"], required=True)
    parser.add_argument("--resume-survey", action="store_true")
    args = parser.parse_args()
    with (R / "batchA/survey/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        survey = list(csv.DictReader(stream))
    wrapped = set(read_json(R / "batchA/survey/wrapper_launched.json"))
    if args.family == "vendor":
        make_vendor(survey, wrapped, args.resume_survey)
    else:
        make_wet(survey, wrapped)


if __name__ == "__main__":
    main()

