"""H1-4 event construction from verified archived copies; no SSD-stage access.

Original logical paths are used solely for resolving run metadata and accepted
parents. Bytes are read from the frozen archive under the research directory.
The expansion reproduces build_event_table's column values and raw line numbers.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from build_event_table import EVENT_FIELDS, match_parent
from handoff_data import CAMPAIGN, HANDOFF, R, read_json, sha256, write_csv, write_json
from resolve_run_compat import resolve_run

CATEGORIES = ("event_type", "kernel_fingerprint", "parent_npz", "parent_match")
COLUMNS = ("file_id", "line_no", "event_type", "cell_id", "case_depth_m", "kernel_fingerprint",
           "call", "iteration", "old_time_s", "dt_s", "accepted_EHL_return",
           "min_fluid_pressure_pa", "n_limited", "x_m", "depth_m", "cell_in_mesh",
           "parent_npz", "parent_match")
OUT = HANDOFF / "h1_4"
ARCHIVE = R / "events/unsynced_stage_logs_v2_20261107"


def expand_log(read_path: Path, resolve_path: Path, novel_from_line: int,
               file_id: int) -> tuple[pd.DataFrame, dict, dict]:
    """Expand four event types with original physical line numbering."""
    info = resolve_run(resolve_path, CAMPAIGN)
    mesh = info["mesh"]
    times = np.array(sorted(info["parents"]), dtype=float)
    paths = [info["parents"][t] for t in times]
    n_cells = mesh["nx"] * mesh["ny"] if mesh else 0
    case = mesh["case_depth_m"] if mesh else math.nan
    parent_cache = {}
    rows = []
    stats = collections.Counter()
    nonempty_index = -1
    with open(read_path, encoding="utf-8", errors="replace") as stream:
        for line_no, raw in enumerate(stream, 1):
            text = raw.strip("\x00 \r\n")
            if not text:
                continue
            nonempty_index += 1
            if nonempty_index < novel_from_line:
                continue
            stats["lines"] += 1
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                stats["bad_lines"] += 1
                continue
            if not isinstance(row, dict):
                stats["bad_lines"] += 1
                continue
            t = row.get("old_time_s")
            t = float(t) if isinstance(t, (int, float)) else math.nan
            if t not in parent_cache:
                parent_cache[t] = match_parent(t, times, paths) if not math.isnan(t) else ("", "no_time")
            pnpz, pmatch = parent_cache[t]
            emitted = []
            for field, event in EVENT_FIELDS:
                ids = row.get(field)
                if isinstance(ids, list) and ids:
                    stats["lines_" + event] += 1
                    emitted.extend((event, int(cell)) for cell in ids)
            if "failure" in row:
                stats["lines_cycle"] += 1
                emitted.extend(("cycle", int(cell)) for cell in (row.get("limited_ids") or []))
            if pmatch in ("exact", "within_1e-9"):
                stats["matched_lines"] += 1
            limited = row.get("limited_ids")
            for event, cell in emitted:
                inside = mesh is not None and 0 <= cell < n_cells
                if inside:
                    x = mesh["x0"] + (cell % mesh["nx"]) * mesh["hx"]
                    y = mesh["y0"] + (cell // mesh["nx"]) * mesh["hy"]
                    depth = mesh["depth_reference_m"] - y
                else:
                    x = depth = math.nan
                rows.append({
                    "file_id": file_id, "line_no": line_no, "event_type": event, "cell_id": cell,
                    "case_depth_m": case, "kernel_fingerprint": info["kernel_fingerprint"],
                    "call": row.get("call"), "iteration": row.get("iteration"),
                    "old_time_s": t, "dt_s": row.get("dt_s"),
                    "accepted_EHL_return": row.get("accepted_EHL_return"),
                    "min_fluid_pressure_pa": row.get("minimum_fluid_pressure_pa"),
                    "n_limited": len(limited) if isinstance(limited, list) else None,
                    "x_m": x, "depth_m": depth, "cell_in_mesh": inside,
                    "parent_npz": pnpz, "parent_match": pmatch})
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in CATEGORIES:
        frame[column] = frame[column].astype("category")
    frame["source_type"], frame["log_origin"] = "campaign_log", "ssd_stage"
    metadata = {
        "file_id": file_id, "path": "", "case_depth_m": case,
        "run_dir": str(info["run_dir"].relative_to(CAMPAIGN)) if info["run_dir"] else "",
        "config_via": info["config_via"] or "", "kernel_fingerprint": info["kernel_fingerprint"],
        "nx": mesh["nx"] if mesh else "", "ny": mesh["ny"] if mesh else "",
        "y0": mesh["y0"] if mesh else "", "y1": mesh["y1"] if mesh else "",
        "depth_reference_m": mesh["depth_reference_m"] if mesh else "",
        "n_parent_states_indexed": len(times), "lines": stats["lines"],
        "lines_with_matched_parent": stats["matched_lines"], "events": len(frame),
        "survey_rows_infeasible": None, "survey_rows_new_negative": None,
        "source_type": "campaign_log"}
    return frame, metadata, dict(stats)


def comparable(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply exactly the prespecified constructor-regression comparison rules."""
    result = frame.drop(columns=["kernel_fingerprint", "source_type", "log_origin"], errors="ignore").copy()
    for column in CATEGORIES:
        if column in result:
            result[column] = result[column].astype(str)
    result["_order"] = np.arange(len(result))
    return result.sort_values(["line_no", "_order"]).drop(columns="_order").reset_index(drop=True)


def constructor_regression(original: pd.DataFrame, files: pd.DataFrame) -> list[dict]:
    """Re-expand the three indexed branch-coverage logs before archived analysis."""
    reports = []
    for fid in (238, 8, 61):
        record = files.loc[files.file_id == fid].iloc[0]
        path = CAMPAIGN / record.path
        rebuilt, _, stats = expand_log(path, path, 0, fid)
        expected = original[original.file_id == fid]
        pd.testing.assert_frame_equal(comparable(rebuilt), comparable(expected), check_dtype=False)
        reports.append({"file_id": fid, "rows": len(rebuilt), "equal": True, "stats": stats})
    write_json(OUT / "constructor_regression.json", {"passed": True, "logs": reports})
    return reports


def reconcile(frame: pd.DataFrame) -> dict:
    """Count unique physical failure lines rather than expanded cell-event rows."""
    failures = frame[frame.event_type.isin(["infeasible", "new_negative"])]
    return {
        "infeasible": len(frame[frame.event_type == "infeasible"][["file_id", "line_no"]].drop_duplicates()),
        "new_negative": len(frame[frame.event_type == "new_negative"][["file_id", "line_no"]].drop_duplicates()),
        "failure_union": len(failures[["file_id", "line_no"]].drop_duplicates()),
        "failure_exact": len(failures[failures.parent_match == "exact"][["file_id", "line_no"]].drop_duplicates())}


def stage_events(original: pd.DataFrame, indexed_files: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify the 82 archived copies and reconcile all expanded failure counts."""
    manifest = pd.read_csv(ARCHIVE / "manifest.csv", encoding="utf-8-sig")
    survey = pd.read_csv(R / "events/unsynced_spools_v4_20261107.csv", encoding="utf-8-sig")
    if manifest.stage.duplicated().any() or survey.stage.duplicated().any():
        raise ValueError("Archive/survey stage identity is not unique")
    survey = survey.set_index("stage")
    verified = []
    for item in manifest.to_dict("records"):
        path = ARCHIVE / item["archive_file"]
        if sha256(path) != item["sha256"]:
            raise RuntimeError(f"Archive digest mismatch: {path}")
        expected = survey.loc[item["stage"]]
        if int(item["novel_lines"]) != int(expected.novel_lines):
            raise RuntimeError("Archive and inventory novel-line counts differ")
        verified.append(item)
    write_json(OUT / "copies_verified.json", {"copies_verified": len(verified), "passed": True})
    constructor_regression(original, indexed_files)
    frames, files, totals = [], [], collections.Counter()
    start = int(indexed_files.file_id.max()) + 1
    for offset, item in enumerate(verified):
        inv = survey.loc[item["stage"]]
        logical = CAMPAIGN / str(inv.spool).replace("\\", "/").rsplit("/", 1)[0] / "pressure_supply/iterations.jsonl"
        frame, record, stats = expand_log(ARCHIVE / item["archive_file"], logical,
                                          int(item["novel_from_line"]), start + offset)
        if record["nx"] == "":
            raise RuntimeError(f"Unresolved archive mesh: {item['archive_file']}")
        if stats["lines"] != int(item["novel_lines"]):
            raise RuntimeError(f"Novel-line count mismatch: {item['archive_file']}")
        record.update(path=str((ARCHIVE / item["archive_file"]).relative_to(R)),
                      resolve_path=str(logical.relative_to(CAMPAIGN)), archive_file=item["archive_file"],
                      novel_from_line=int(item["novel_from_line"]), log_origin="ssd_stage",
                      survey_rows_infeasible=int(inv.novel_infeasible_rows),
                      survey_rows_new_negative=int(inv.novel_new_negative_rows))
        frames.append(frame)
        files.append(record)
        totals.update(stats)
    stage = pd.concat(frames, ignore_index=True)
    for column in CATEGORIES:
        stage[column] = stage[column].astype("category")
    observed = reconcile(stage)
    expected = {"infeasible": 175920, "new_negative": 238161,
                "failure_union": 414070, "failure_exact": 412701}
    write_json(OUT / "reconciliation.json", {"expected": expected, "observed": observed,
                                           "passed": observed == expected})
    if observed != expected:
        raise RuntimeError(f"Archived failure-line reconciliation failed: {observed}")
    output = OUT / "events_stage"
    output.mkdir(parents=True, exist_ok=False)
    stage.to_parquet(output / "events.parquet", index=False)
    pd.DataFrame(files).to_csv(output / "log_files.csv", index=False, encoding="utf-8-sig")
    lines_recon = {}
    for event in ("infeasible", "new_negative", "release", "cycle"):
        unique = len(stage[stage.event_type == event][["file_id", "line_no"]].drop_duplicates())
        lines_recon[event] = {"survey": expected.get(event), "parsed": totals["lines_" + event],
                             "in_table": unique}
    report = {
        "unique_files": len(files), "copies_verified": len(verified), "lines_read": totals["lines"],
        "novel_lines_read": totals["lines"], "bad_lines": totals["bad_lines"], "events_total": len(stage),
        "events_by_type": stage.event_type.value_counts().to_dict(), "reconcile_lines_with_ids": lines_recon,
        "files_with_mesh": sum(x["nx"] != "" for x in files),
        "files_config_via": dict(collections.Counter(x["config_via"] for x in files)),
        "events_cell_outside_mesh": int((~stage.cell_in_mesh).sum()),
        "events_parent_match": stage.parent_match.value_counts().to_dict(),
        "distinct_parent_states_matched": stage.loc[stage.parent_npz != "", "parent_npz"].nunique(),
        "case_depths": sorted(stage.case_depth_m.dropna().unique()), "before_conflicts": observed}
    write_json(output / "build_report.json", report)
    write_json(OUT / "build_report.json", report)
    return stage, pd.DataFrame(files)


def expected_conflicts() -> set[tuple[int, float]]:
    """Return the exact prespecified conflicting case/time keys."""
    times = {1995: [116.00087429514865, 116.50087429514865],
             2001: [112.76667109171649, 113.26667109171649],
             2004: [113.44653275755695, 113.94653275755695],
             2037: [96.34448833020528], 2058: [101.86288674861206],
             2070: [51.73916358880593, 52.23916358880593, 52.73916358880593,
                    53.23916358880593, 53.73916358880593]}
    return {(case, t) for case, values in times.items() for t in values}


def remove_conflicts(original: pd.DataFrame, stage: pd.DataFrame,
                     files: pd.DataFrame) -> pd.DataFrame:
    """Remove only archived rows from all and only the 13 declared conflicts."""
    from interface_tests_v2 import load_full
    combined = pd.concat([original, stage], ignore_index=True)
    eligible = combined[(combined.parent_match == "exact") & combined.cell_in_mesh &
                        combined.event_type.isin(["infeasible", "new_negative"])]
    groups = eligible.groupby(["case_depth_m", "old_time_s"], observed=True).parent_npz.agg(
        lambda values: sorted(set(map(str, values))))
    conflicts, dropped = set(), []
    indexed = files.set_index("file_id")
    for key, paths in groups.items():
        if len(paths) < 2:
            continue
        values = [load_full(Path(path)) for path in paths]
        if any(value is None for value in values):
            raise RuntimeError(f"Cannot compare full state at {key}")
        fields = [field for field in ("cc", "tips", "alpha", "v", "sd", "chan")
                  if any(not np.array_equal(values[0][field], value[field], equal_nan=True)
                         for value in values[1:])]
        if "cc" in fields:
            raise RuntimeError(f"Unexpected mesh conflict at {key}")
        if not fields:
            continue
        conflicts.add(key)
        affected = stage[(stage.case_depth_m == key[0]) & (stage.old_time_s == key[1])]
        for fid, part in affected.groupby("file_id"):
            dropped.append({"case_depth_m": key[0], "old_time_s": key[1],
                            "differing_fields": "|".join(fields), "file_id": fid,
                            "run_dir": indexed.loc[fid, "run_dir"],
                            "parent_npz": "|".join(sorted(set(map(str, part.parent_npz)))),
                            "n_rows": len(part)})
    write_csv(OUT / "conflict_dropped.csv", dropped)
    if conflicts != expected_conflicts():
        raise RuntimeError(f"Conflicting groups differ from the fixed 13: {sorted(conflicts)}")
    mask = pd.MultiIndex.from_frame(stage[["case_depth_m", "old_time_s"]]).isin(conflicts)
    clean = stage.loc[~mask].copy()
    report = read_json(OUT / "build_report.json")
    report.update(conflict_groups=len(conflicts), conflict_event_rows=int(mask.sum()),
                  after_conflicts=reconcile(clean))
    write_json(OUT / "build_report.json", report)
    return clean

