# -*- coding: utf-8 -*-
"""Read-only: expand pressure-supply logs into a per-cell event table (phase 0.4).

Input: the inventory written by survey_event_logs.py (unique pressure_supply files only;
byte-identical copies are skipped).

For every log line, one row is written per cell id in
    infeasible_storage_ids  -> event_type "infeasible"
    new_negative_ids        -> event_type "new_negative"
    release_ids             -> event_type "release"
and one row per limited id on lines that report an active-set cycle -> "cycle".

Each row carries the case depth, the log's run directory and code fingerprint, the
call / iteration / parent time / dt, the cell centre (x, absolute depth) computed from
the run's mesh, and the parent accepted state when it can be matched exactly:
    * capture/accepted_full_index.jsonl (time_s -> full-state path), or
    * the start checkpoint named in continuation_manifest.json or launch.json.

Outputs (in --out-dir):
    events.parquet       one row per (log line, event type, cell)
    log_files.csv        per-file resolution: config source, mesh, parents found
    build_report.json    reconciliation against the survey counts
    SCHEMA.md            column definitions

No PDE is executed and no input file is modified.

Usage (sr311 env):
  python -I build_event_table.py --campaign <root> --inventory <inventory.csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kernel_lineage import fingerprint, iter_hashes, read_segment  # noqa: E402

EVENT_FIELDS = (("infeasible_storage_ids", "infeasible"),
                ("new_negative_ids", "new_negative"),
                ("release_ids", "release"))
TIME_TOL = 1e-9


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def mesh_from_config(cfg: dict) -> Optional[dict]:
    mesh = cfg.get("mesh", {})
    try:
        nx, ny = int(mesh["nx"]), int(mesh["ny"])
        if "x_bounds_m" in mesh:
            x0, x1 = (float(v) for v in mesh["x_bounds_m"])
        else:
            x0, x1 = -float(mesh["half_length_m"]), float(mesh["half_length_m"])
        if "y_bounds_m" in mesh:
            y0, y1 = (float(v) for v in mesh["y_bounds_m"])
        else:
            y0, y1 = -float(mesh["half_height_m"]), float(mesh["half_height_m"])
    except (KeyError, TypeError, ValueError):
        return None
    ref = float(mesh.get("depth_reference_m", cfg.get("injection_depth_m", math.nan)))
    return {"nx": nx, "ny": ny, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "hx": (x1 - x0) / (nx - 1), "hy": (y1 - y0) / (ny - 1),
            "depth_reference_m": ref, "case_depth_m": float(cfg.get("injection_depth_m", ref))}


def config_near(start: Path, stop: Path) -> Optional[Path]:
    for parent in [start] + list(start.parents)[:6]:
        if parent == stop.parent:
            break
        if (parent / "config.json").is_file():
            return parent / "config.json"
    return None


def resolve_run(log: Path, root: Path) -> dict:
    """Run directory, config, mesh, code fingerprint and known parent states for one log."""
    out: Dict[str, object] = {"config_path": None, "config_via": None, "run_dir": None}
    run_dir = None
    launch = None
    for parent in list(log.parents)[:6]:
        if parent == root.parent:
            break
        if (parent / "config.json").is_file():
            run_dir = parent
            out["config_path"], out["config_via"] = parent / "config.json", "own"
            break
        if (parent / "launch.json").is_file():
            run_dir = parent
            launch = read_json(parent / "launch.json") or {}
            src = launch.get("source")
            if isinstance(src, str):
                cfg = config_near(Path(src), root)
                if cfg is not None:
                    out["config_path"], out["config_via"] = cfg, "launch.source"
            break
    out["run_dir"] = run_dir
    if out["config_path"] is not None:
        cfg = read_json(Path(out["config_path"])) or {}
        out["mesh"] = mesh_from_config(cfg)
    else:
        out["mesh"] = None

    fp = "none"
    if run_dir is not None:
        seg = read_segment(run_dir)
        fp = seg["fingerprint"]
        if fp == "none" and launch:
            fp, _ = fingerprint(list(iter_hashes(launch)))
    out["kernel_fingerprint"] = fp

    parents: Dict[float, str] = {}
    if run_dir is not None:
        index = run_dir / "capture" / "accepted_full_index.jsonl"
        if index.is_file():
            for line in io.open(index, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                path = (rec.get("full_state") or {}).get("path")
                if isinstance(path, str):
                    p = path if path.lower().endswith(".npz") else path + ".npz"
                    parents[float(rec["time_s"])] = p
        for name, tkey in (("continuation_manifest.json", "checkpoint_time_s"), ("launch.json", "old_time_s")):
            data = read_json(run_dir / name)
            if data and isinstance(data.get("checkpoint"), str) and isinstance(data.get(tkey), (int, float)):
                parents.setdefault(float(data[tkey]), data["checkpoint"])
    out["parents"] = parents
    return out


def match_parent(t: float, times: np.ndarray, paths: List[str]) -> Tuple[str, str]:
    if not len(times):
        return "", "no_parent_index"
    k = int(np.argmin(np.abs(times - t)))
    if times[k] == t:
        return paths[k], "exact"
    if abs(times[k] - t) <= TIME_TOL:
        return paths[k], "within_1e-9"
    return "", "unmatched"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, type=Path)
    ap.add_argument("--inventory", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    root = a.campaign.resolve()

    inv = [r for r in csv.DictReader(io.open(a.inventory, encoding="utf-8-sig"))
           if r["kind"] == "pressure_supply" and not r["duplicate_of"]]
    print("unique pressure_supply logs:", len(inv), flush=True)

    cols: Dict[str, list] = {k: [] for k in (
        "file_id", "line_no", "event_type", "cell_id", "case_depth_m", "kernel_fingerprint",
        "call", "iteration", "old_time_s", "dt_s", "accepted_EHL_return", "min_fluid_pressure_pa",
        "n_limited", "x_m", "depth_m", "cell_in_mesh", "parent_npz", "parent_match")}
    files = []
    recon = {"lines": 0, "bad_lines": 0, "lines_infeasible": 0, "lines_new_negative": 0,
             "lines_release": 0, "lines_cycle": 0}

    for fid, r in enumerate(inv):
        log = root / r["path"]
        info = resolve_run(log, root)
        mesh = info["mesh"]
        ptimes = np.array(sorted(info["parents"]), dtype=float)
        ppaths = [info["parents"][t] for t in ptimes]
        n_cells = mesh["nx"] * mesh["ny"] if mesh else 0
        depth_case = mesh["case_depth_m"] if mesh else (float(r["case_depth_m"]) if r["case_depth_m"] else math.nan)
        parent_cache: Dict[float, Tuple[str, str]] = {}
        stats = {"lines": 0, "events": 0, "matched_lines": 0}
        with io.open(log, encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                recon["lines"] += 1
                stats["lines"] += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    recon["bad_lines"] += 1
                    continue
                if not isinstance(row, dict):
                    recon["bad_lines"] += 1
                    continue
                t = row.get("old_time_s")
                t = float(t) if isinstance(t, (int, float)) else math.nan
                if t not in parent_cache:
                    parent_cache[t] = match_parent(t, ptimes, ppaths) if not math.isnan(t) else ("", "no_time")
                pnpz, pmatch = parent_cache[t]
                emitted = []
                for field, etype in EVENT_FIELDS:
                    ids = row.get(field)
                    if isinstance(ids, list) and ids:
                        recon["lines_" + etype] += 1
                        emitted.extend((etype, int(c)) for c in ids)
                if "failure" in row:
                    recon["lines_cycle"] += 1
                    emitted.extend(("cycle", int(c)) for c in (row.get("limited_ids") or []))
                if pmatch in ("exact", "within_1e-9"):
                    stats["matched_lines"] += 1
                limited = row.get("limited_ids")
                for etype, cid in emitted:
                    inside = mesh is not None and 0 <= cid < n_cells
                    if inside:
                        x = mesh["x0"] + (cid % mesh["nx"]) * mesh["hx"]
                        y = mesh["y0"] + (cid // mesh["nx"]) * mesh["hy"]
                        depth = mesh["depth_reference_m"] - y
                    else:
                        x = depth = math.nan
                    cols["file_id"].append(fid)
                    cols["line_no"].append(line_no)
                    cols["event_type"].append(etype)
                    cols["cell_id"].append(cid)
                    cols["case_depth_m"].append(depth_case)
                    cols["kernel_fingerprint"].append(info["kernel_fingerprint"])
                    cols["call"].append(row.get("call"))
                    cols["iteration"].append(row.get("iteration"))
                    cols["old_time_s"].append(t)
                    cols["dt_s"].append(row.get("dt_s"))
                    cols["accepted_EHL_return"].append(row.get("accepted_EHL_return"))
                    cols["min_fluid_pressure_pa"].append(row.get("minimum_fluid_pressure_pa"))
                    cols["n_limited"].append(len(limited) if isinstance(limited, list) else None)
                    cols["x_m"].append(x)
                    cols["depth_m"].append(depth)
                    cols["cell_in_mesh"].append(inside)
                    cols["parent_npz"].append(pnpz)
                    cols["parent_match"].append(pmatch)
                    stats["events"] += 1
        files.append({
            "file_id": fid, "path": r["path"], "case_depth_m": depth_case,
            "run_dir": str(info["run_dir"].relative_to(root)) if info["run_dir"] else "",
            "config_via": info["config_via"] or "", "kernel_fingerprint": info["kernel_fingerprint"],
            "nx": mesh["nx"] if mesh else "", "ny": mesh["ny"] if mesh else "",
            "y0": mesh["y0"] if mesh else "", "y1": mesh["y1"] if mesh else "",
            "depth_reference_m": mesh["depth_reference_m"] if mesh else "",
            "n_parent_states_indexed": len(ptimes), "lines": stats["lines"],
            "lines_with_matched_parent": stats["matched_lines"], "events": stats["events"],
            "survey_rows_infeasible": int(r["rows_infeasible_storage_ids"]),
            "survey_rows_new_negative": int(r["rows_new_negative_ids"]),
        })
        if (fid + 1) % 50 == 0:
            print(f"  {fid + 1}/{len(inv)} files, {len(cols['file_id']):,} events", flush=True)

    df = pd.DataFrame(cols)
    for c in ("event_type", "kernel_fingerprint", "parent_npz", "parent_match"):
        df[c] = df[c].astype("category")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out_dir / "events.parquet", index=False)
    with io.open(a.out_dir / "log_files.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(files[0].keys()))
        w.writeheader()
        w.writerows(files)

    survey_inf = sum(int(r["rows_infeasible_storage_ids"]) for r in inv)
    survey_neg = sum(int(r["rows_new_negative_ids"]) for r in inv)
    survey_rel = sum(int(r["rows_release_ids"]) for r in inv)
    survey_cyc = sum(int(r["rows_cycle"]) for r in inv)
    distinct = lambda et: int(df.loc[df.event_type == et, ["file_id", "line_no"]].drop_duplicates().shape[0])
    report = {
        "unique_files": len(inv), "lines_read": recon["lines"], "bad_lines": recon["bad_lines"],
        "events_total": int(len(df)),
        "events_by_type": {k: int(v) for k, v in df.event_type.value_counts().items()},
        "reconcile_lines_with_ids": {
            "infeasible": {"survey": survey_inf, "parsed": recon["lines_infeasible"], "in_table": distinct("infeasible")},
            "new_negative": {"survey": survey_neg, "parsed": recon["lines_new_negative"], "in_table": distinct("new_negative")},
            "release": {"survey": survey_rel, "parsed": recon["lines_release"], "in_table": distinct("release")},
            "cycle": {"survey": survey_cyc, "parsed": recon["lines_cycle"], "in_table": distinct("cycle")},
        },
        "files_with_mesh": sum(1 for f in files if f["nx"] != ""),
        "files_config_via": {k: sum(1 for f in files if f["config_via"] == k) for k in ("own", "launch.source", "")},
        "events_cell_outside_mesh": int((~df.cell_in_mesh).sum()),
        "events_parent_match": {k: int(v) for k, v in df.parent_match.value_counts().items()},
        "distinct_parent_states_matched": int(df.loc[df.parent_npz != "", "parent_npz"].nunique()),
        "case_depths": sorted({int(d) for d in df.case_depth_m.dropna().unique()}),
    }
    (a.out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out_dir / "SCHEMA.md").write_text(SCHEMA, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


SCHEMA = """# events.parquet

One row per (log line, event type, cell). Built by `scripts/build_event_table.py`
from the unique `pressure_supply/iterations.jsonl` files listed in `survey/inventory.csv`.

| column | meaning |
|---|---|
| file_id | row index into `log_files.csv` |
| line_no | 1-based line in that log file |
| event_type | `infeasible` (infeasible_storage_ids), `new_negative` (new_negative_ids), `release` (release_ids), `cycle` (limited_ids on a line reporting an active-set cycle) |
| cell_id | PyFrac element id on the run's mesh |
| case_depth_m | perforation depth from the run config (`injection_depth_m`) |
| kernel_fingerprint | code fingerprint of the run directory (see `kernels/lineage.json`) |
| call, iteration | `PressureSupply.solve` call counter and active-set iteration |
| old_time_s | solver time of the accepted parent state |
| dt_s | attempted time step |
| accepted_EHL_return | logged value; null when the line did not record it |
| min_fluid_pressure_pa | minimum fluid pressure over the crack at that iteration |
| n_limited | size of the pressure-limited set at that iteration |
| x_m, depth_m | cell centre; depth = depth_reference_m - y |
| cell_in_mesh | false if the id exceeds nx*ny or the mesh could not be resolved |
| parent_npz | accepted full state at old_time_s, empty if not saved |
| parent_match | `exact`, `within_1e-9`, `unmatched`, `no_parent_index`, `no_time` |

The same failure is usually logged on several iterations of one call, so rows are not
independent events. Aggregate to (file_id, old_time_s) or to the case before testing.
"""


if __name__ == "__main__":
    raise SystemExit(main())
