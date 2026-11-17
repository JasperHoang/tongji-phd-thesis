"""Prespecified H2 paired controls for batch A and new verified captures.

The main comparison is failed vs nonfailed imposed OLD tips in_after_rise.
Every parent/case contributes one median percentile. Vendor and wet families
are always separate. This analysis does not launch a solver.
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_batch_a as analysis
import numpy as np
from failure_cell_interface_test_v2 import merged_segments
from h2_capture_data import geometry, read_items, regression, role_groups, saved_systems
from handoff_data import (
    LAYERS,
    R,
    comparison_groups,
    configure_logging,
    finite_median,
    holm,
    read_json,
    read_records,
    reserve,
    sign_test,
    write_csv,
    write_json,
    write_table_manifest,
)
from wet_supply_capture import validate_wet_matrix, wet_decomposition

METRICS = ("K_over_halfwidth_bound", "min_edge_ratio", "w_m", "S", "S_over_w", "K", "dsigma",
           "old_FillF", "old_l", "old_v", "abs_old_sgndDist", "delta_sigma_tr")
WET_METRICS = ("Kwet_bound", "w_m", "S", "S_over_w", "K", "dsigma", "old_FillF", "old_l",
               "old_v", "abs_old_sgndDist", "delta_sigma_tr", "log_wet_face",
               "log_wet_width", "log_wet_neighbor")


def paired_split(cell: dict, controls: list[dict]) -> dict:
    """Use the original decomposition, with mean AND median references restricted to C."""
    result = analysis.log_split(cell, [*controls, cell], controls)
    usable = [t for t in controls if t["S"] > 0 and t["K"] > 0 and t["w_m"] > 0]
    if len(usable) < 3 or cell["S"] <= 0 or cell["K"] <= 0 or cell["w_m"] <= 0:
        return result

    def values(t: dict) -> np.ndarray:
        return np.log10([t["S"] / t["K"], t["S"] / t["w_m"], t["w_m"]**3 / t["K"], t["w_m"]])

    difference = values(cell) - np.median([values(t) for t in usable], axis=0)
    parts = (difference[0], difference[1], difference[2], -2 * difference[3])
    result.update({f"median_{key}": float(value) for key, value in zip(analysis.SPLIT_KEYS, parts, strict=True)})
    result["median_residual"] = float(parts[0] - sum(parts[1:]))
    result["reference"] = "nonfailed controls only, same comparison group"
    return result


def wet_validation(items: list[dict], directory: Path, output: Path) -> tuple[set[str], dict]:
    """Check every saved wet system; runs with more than half invalid are excluded."""
    rows, allowed = [], set()
    per_run = {}
    for item in items:
        mine = []
        for _, entry in read_records(directory / item["run_id"] / "index.jsonl"):
            if "sequence" not in entry or not entry.get("saved"):
                continue
            with np.load(directory / item["run_id"] / entry["file"], allow_pickle=False) as z:
                result = validate_wet_matrix(z)
            row = {"run_id": item["run_id"], "sequence": entry["sequence"], **result}
            rows.append(row)
            mine.append(row)
        invalid = sum(not row["valid"] for row in mine)
        usable = bool(mine) and invalid <= len(mine) / 2
        if usable:
            allowed.add(item["run_id"])
        per_run[item["run_id"]] = {"saved": len(mine), "invalid": invalid, "usable": usable}
    write_csv(output / "wet_matrix_validation.csv", rows)
    write_json(output / "wet_matrix_validation.json", {"runs": per_run, "tolerance": 1e-12})
    return allowed, per_run


def verify_new_input(items: list[dict], directory: Path) -> list[dict]:
    """Use only captures with a passed replay check; batch A is already frozen."""
    if directory.resolve() == (R / "batchA/capture").resolve():
        return items
    report_path = directory.parent / "verification.json"
    report = read_json(report_path)
    verified = report["runs"]
    result = [item for item in items if verified.get(item["run_id"], {}).get("passed") is True]
    if not result:
        raise RuntimeError(f"No verified captures in {directory}")
    return result


def analyse(items: list[dict], directory: Path, wet: bool, segs: list) -> tuple:
    """Create cell-level ranks without mixing cases, roles or geometry sources."""
    cells, split_rows, geometry_rows, skipped, descriptive, exploratory = [], [], [], [], [], []
    metrics = WET_METRICS if wet else METRICS
    source = "batchA_capture" if directory.resolve() == (R / "batchA/capture").resolve() else "new_replay"
    for item in items:
        for entry, first, z, terms, constants, _ in saved_systems(item, directory):
            identity = {"run_id": item["run_id"], "case": item["depth_m"], "family": item["family"],
                        "sequence": entry["sequence"], "source_type": source}
            if z is None:
                skipped.append({**identity, "reason": "first failure system not saved", "cells": str(sorted(first))})
                continue
            if wet:
                validity = validate_wet_matrix(z)
                if not validity["valid"]:
                    skipped.append({**identity, "reason": "wet matrix invalid", "cells": str(sorted(first))})
                    continue
                wet_decomposition(z, terms)
            elif constants is None:
                skipped.append({**identity, "reason": "not a verified width-cubic flux system",
                                "cells": str(sorted(first))})
                continue
            all_pool, roles, _, imposed, _active, old = role_groups(z, terms)
            geom, agreement = geometry(item, directory, z, segs)
            geometry_rows.append({**identity, **agreement})
            for cell, fields in geom.items():
                if cell in terms:
                    terms[cell].update({key: fields[key] for key in
                                       ("old_FillF", "old_l", "old_v", "abs_old_sgndDist",
                                        "layer_between", "delta_sigma_tr")})
            for cell in sorted(first & all_pool):
                descriptive.append({**identity, "cell_id": cell, "role": roles[cell],
                                    "old_tip": cell in old, "test_cell": terms[cell]["pbar"] > 0,
                                    **terms[cell]})
            pool = ((imposed & old) - set(z["limited_assembled"].astype(int))) & set(terms)
            all_failures = set(map(int, entry["row"].get("new_negative_ids", []) +
                                   entry["row"].get("infeasible_storage_ids", [])))
            rise = {cell for cell, data in geom.items() if data["side"] == "in_after_rise"}
            groups = comparison_groups(pool, first, all_failures, terms, rise)
            for comparison, (failed, controls) in groups.items():
                if not failed or len(controls) < 3:
                    skipped.append({**identity, "comparison": comparison,
                                    "reason": "no eligible failure" if not failed else "fewer than 3 controls",
                                    "n_failure": len(failed), "n_control": len(controls)})
                    continue
                control_terms = [terms[cell] for cell in sorted(controls)]
                arrays = {metric: np.array([t.get(metric, np.nan) for t in control_terms])
                          for metric in metrics}
                for cell in sorted(failed):
                    values = terms[cell]
                    ranks = {f"pct_{metric}": analysis.midrank(values.get(metric, np.nan), arrays[metric])
                             for metric in metrics}
                    cells.append({**identity, "comparison": comparison, "cell_id": cell,
                                  "n_control": len(controls), "old_time_s": float(z["old_time"]),
                                  **geom[cell], **values, **ranks})
                    if comparison == "rise" and not wet:
                        split_rows.append({**identity, "cell_id": cell,
                                           **paired_split(values, control_terms)})
                f_layer = [terms[c]["layer_between"] for c in failed
                           if np.isfinite(terms[c]["layer_between"])]
                c_layer = [terms[c]["layer_between"] for c in controls
                           if np.isfinite(terms[c]["layer_between"])]
                exploratory.append({**identity, "comparison": comparison,
                                    "layer_fraction_difference": float(np.mean(f_layer) - np.mean(c_layer))
                                    if f_layer and c_layer else None,
                                    "analysis": "exploratory"})
    return cells, split_rows, geometry_rows, skipped, descriptive, exploratory


def parent_summary(cells: list[dict], metrics: tuple) -> list[dict]:
    """A parent/case contributes the median of its first-failure cell ranks."""
    groups = collections.defaultdict(list)
    for row in cells:
        groups[(row["run_id"], row["comparison"])].append(row)
    return [{"run_id": run, "comparison": comparison, "case": rows[0]["case"],
             "family": rows[0]["family"], "n_cells": len(rows), "source_type": "derived",
             **{f"median_pct_{metric}": finite_median([r[f"pct_{metric}"] for r in rows])
                for metric in metrics}} for (run, comparison), rows in groups.items()]


def exploratory_summary(rows: list[dict]) -> dict:
    """Report median within-parent layer-fraction differences as exploratory only."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["run_id"], row["comparison"])].append(row["layer_fraction_difference"])
    parents = [{"run_id": run, "comparison": comparison,
                "median_layer_fraction_difference": finite_median(values)}
               for (run, comparison), values in groups.items()]
    return {"analysis": "exploratory", "parent_aggregation": "median of equation-group F minus C proportions",
            "parents": parents, "tests": {comparison: sign_test([row["median_layer_fraction_difference"]
                      for row in parents if row["comparison"] == comparison], reference=0.)
                      for comparison in sorted({row["comparison"] for row in parents})}}


def statistical_summary(parents: list[dict], metrics: tuple, wet: bool) -> dict:
    """Keep the single primary test separate from Holm-adjusted secondary metrics."""
    rows = []
    for comparison in ("rise", "all"):
        selected = [row for row in parents if row["comparison"] == comparison]
        tests = []
        for metric in metrics:
            tests.append({"comparison": comparison, "metric": metric,
                          **sign_test([r[f"median_pct_{metric}"] for r in selected])})
        corrected = holm([row["p"] for row in tests[1:]])
        tests[0]["holm_p"] = None
        for row, p in zip(tests[1:], corrected, strict=True):
            row["holm_p"] = p
        rows.extend(tests)
    primary = next(row for row in rows if row["comparison"] == "rise" and row["metric"] == metrics[0])
    storage = next(row for row in rows if row["comparison"] == "rise" and row["metric"] == "S_over_w")
    low = primary["direction"] == "lower" and primary["p"] is not None and primary["p"] < .05
    high_storage = storage["direction"] == "higher" and storage["holm_p"] is not None and storage["holm_p"] < .05
    supported = low and not high_storage
    conclusion = ("获配对支持" if supported else "方向一致，未确立" if primary["direction"] == "lower"
                  else "方向相反" if primary["direction"] == "higher" else "未获配对支持")
    return {"tests": rows, "primary": primary, "storage_secondary": storage,
            "paired_support": supported, "conclusion": conclusion, "wet_family_separate": wet,
            "not_significant_is_not_equivalence": True}


def main() -> None:
    """Analyse one or several verified inputs under the already fixed criteria."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--capture-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="h2_1")
    parser.add_argument("--wet", action="store_true")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    if len(args.manifest) != len(args.capture_dir):
        raise ValueError("Each manifest needs its matching capture directory")
    reserve(args.out_dir)
    if args.regression:
        regression(args.out_dir)
    elif not read_json(R / "handoff_H1H2/h2_1/regression_report.json")["passed"]:
        raise RuntimeError("H2-1 loader regression has not passed")
    segs = merged_segments(LAYERS)
    aggregate = [[] for _ in range(6)]
    cases = set()
    input_rows = []
    for manifest, directory in zip(args.manifest, args.capture_dir, strict=True):
        supplied = read_items(manifest)
        items = [item for item in supplied if (item["family"] == "v27") == args.wet]
        items = verify_new_input(items, directory)
        if args.wet:
            allowed, _ = wet_validation(items, directory, args.out_dir)
            items = [item for item in items if item["run_id"] in allowed]
        for item in items:
            if item["depth_m"] in cases:
                raise ValueError("A depth/case cannot contribute two independent parents")
            cases.add(item["depth_m"])
            input_rows.append({"manifest": str(manifest), "capture_dir": str(directory),
                               "run_id": item["run_id"], "case": item["depth_m"], "family": item["family"]})
        values = analyse(items, directory, args.wet, segs)
        for target, source in zip(aggregate, values, strict=True):
            target.extend(source)
    cells, splits, geometry_rows, skipped, descriptive, exploratory = aggregate
    metrics = WET_METRICS if args.wet else METRICS
    parents = parent_summary(cells, metrics)
    summary = statistical_summary(parents, metrics, args.wet)
    summary["input_cases"] = len(cases)
    summary["exploratory_layer_fraction"] = exploratory_summary(exploratory)
    if splits:
        stable = 0
        for row in splits:
            if all(np.isfinite(row.get(f"{ref}_dlog_w3_over_K", np.nan)) and
                   row[f"{ref}_dlog_w3_over_K"] > max(row[f"{ref}_dlog_S_over_w"],
                                                      row[f"{ref}_minus2_dlog_w"])
                   for ref in ("mean", "median")):
                stable += 1
        summary["split_both_references_mobility_largest"] = {"cells": stable, "total": len(splits)}
    for name, rows in (("cells", cells), ("parents", parents), ("split", splits),
                       ("geometry", geometry_rows), ("skipped", skipped),
                       ("descriptive_cells", descriptive), ("exploratory_layer", exploratory),
                       ("inputs", input_rows)):
        write_csv(args.out_dir / f"{args.prefix}_{name}.csv", rows)
    write_json(args.out_dir / f"{args.prefix}_tests.json", summary)
    write_table_manifest(args.out_dir)
    logging.getLogger(__name__).info("%s: %s; primary=%s", args.prefix, summary["conclusion"], summary["primary"])


if __name__ == "__main__":
    main()

