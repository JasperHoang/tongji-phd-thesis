"""H1-3: first v15 failure locations and the fixed C-1 evaluation windows.

The four unsynchronized v15 rows are taken only from the already reviewed v4
inventory, as explicitly required by H1-3; archived log bytes are reserved for
H1-4. No later outcome or frequently failing depth is used to select a case.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from build_event_table import mesh_from_config
from failure_cell_interface_test_v2 import merged_segments, table_interfaces
from handoff_data import (
    ABANDONED,
    CAMPAIGN,
    HANDOFF,
    LAYERS,
    R,
    configure_logging,
    read_json,
    read_records,
    reserve,
    sha256,
    state_arrays,
    state_time,
    write_csv,
    write_json,
    write_table_manifest,
)

OUT = HANDOFF / "h1_3"
CORE = {2019: ("z2019_5ff6424b", ["D25", "D26"], 34.2e6, 3),
        2067: ("z2067_d31c901d", ["C15"], 40e6, 1),
        2070: ("z2070_ceea3cdb", ["C15"], 40e6, 1),
        2079: ("z2079_76582d11", ["C15"], 41e6, 2)}
UNSYNCED = {"z2010_18235092", "z2016_9959db6a", "z2040_0342c3a5", "z2061_9d8c4f53"}


def first_failure(frame: pd.DataFrame) -> tuple[float, list[int], list[float]]:
    """Use the minimum old time and unite all failing cells at that time."""
    selected = frame[frame.event_type.isin(["infeasible", "new_negative"])]
    if selected.empty:
        raise ValueError("No qualifying failure event")
    t = float(selected.old_time_s.min())
    first = selected[selected.old_time_s == t]
    return t, sorted(set(map(int, first.cell_id))), sorted(set(map(float, first.depth_m)))


def layer_relation(depth: float, injection: float, hy: float, segs: list) -> dict:
    """Depth-only relation for v15, whose failure-time full parent is absent."""
    boundaries = table_interfaces(segs)
    distances = np.abs(boundaries - depth)
    index = int(np.argmin(distances))
    boundary = float(boundaries[index])
    direction = 1 if depth > injection else -1 if depth < injection else 0
    upper, lower = float(segs[index][2]), float(segs[index + 1][2])
    delta = direction * (lower - upper)
    layer = int(np.searchsorted([row[0] for row in segs], depth, side="right") - 1)
    return {"depth_m": depth, "nearest_interface_m": boundary, "direction": direction,
            "signed_rows_after_interface": (depth - boundary) * direction / hy,
            "upper_stress_MPa": upper, "lower_stress_MPa": lower,
            "crossing_type": "rise" if delta > 0 else "drop" if delta < 0 else "none",
            "sampled_segment": layer + 1,
            "nearest_interface_tie": int(np.sum(np.abs(distances - distances[index]) <= 1e-9)) > 1}


def accepted_info(run: Path, t_failure: float) -> tuple[int | None, list[dict], str]:
    """Read the active count and identify whether per-step spatial ids exist."""
    path = run / "capture/accepted_pressure_front.jsonl"
    last, extents, saw_fields = None, [], False
    if path.is_file():
        mesh = mesh_from_config(read_json(run / "config.json"))
        for _, row in read_records(path):
            state = row.get("state") or {}
            t = state.get("time_s")
            if not isinstance(t, (float, int)):
                continue
            if t <= t_failure:
                last = state
            fields = state.get("fields_on_crack") or {}
            saw_fields |= bool(fields)
            ids = None
            for candidate in ("cell_ids", "ids", "EltCrack", "active_ids"):
                value = state.get(candidate, fields.get(candidate))
                if isinstance(value, list) and value:
                    ids = np.asarray(value, dtype=int)
                    break
            if ids is not None and mesh is not None:
                depths = mesh["depth_reference_m"] - (mesh["y0"] + (ids // mesh["nx"]) * mesh["hy"])
                extents.append({"time_s": t, "shallowest_m": float(depths.min()),
                                "deepest_m": float(depths.max()), "method": "accepted_log_ids"})
    note = "逐步前缘位置可得" if extents else "逐步前缘位置不可得：未记录单元编号"
    if not saw_fields:
        note += "；没有可用fields_on_crack记录"
    return (last.get("active_count") if last else None), extents, note


def saved_extents(run: Path) -> list[dict]:
    """Read only the existing early full-state snapshots for later prefix checks."""
    result = []
    mesh = mesh_from_config(read_json(run / "config.json"))
    if mesh is None:
        return result
    for path in sorted((run / "capture/accepted_states").glob("*.npz")):
        arrays, _ = state_arrays(path, ("mesh.CenterCoor", "EltCrack"))
        crack = arrays["EltCrack"].astype(int)
        if not len(crack):
            continue
        depth = mesh["depth_reference_m"] - arrays["mesh.CenterCoor"][crack, 1]
        result.append({"time_s": state_time(path), "shallowest_m": float(depth.min()),
                       "deepest_m": float(depth.max()), "npz": str(path), "method": "saved_full_state"})
    return result


def row_from_events(run_name: str, frame: pd.DataFrame, segs: list,
                    source_note: str) -> tuple[dict, list[dict]]:
    """Summarize a run using its own mesh, accepted history and execution record."""
    run = CAMPAIGN / "runs_accelerated_v15" / run_name
    config = read_json(run / "config.json")
    mesh = mesh_from_config(config)
    if mesh is None:
        raise RuntimeError(f"No mesh for {run}")
    t, cells, depths = first_failure(frame)
    frequency = frame.depth_m.value_counts()
    mode = float(frequency.index[0]) if len(frequency) else None
    execution = read_json(run / "execution.json") if (run / "execution.json").is_file() else {}
    active, front, note = accepted_info(run, t)
    write_csv(OUT / f"front_extent_{run_name}.csv", front)
    snapshots = saved_extents(run) if int(mesh["case_depth_m"]) in CORE else []
    if snapshots:
        write_csv(OUT / f"saved_front_extent_{run_name}.csv", snapshots)
    relation = [layer_relation(depth, mesh["case_depth_m"], mesh["hy"], segs) for depth in depths]
    return {"run": run_name, "injection_depth_m": mesh["case_depth_m"], "first_failure_time_s": t,
            "first_failure_cell_ids": json.dumps(cells), "first_failure_depths_m": json.dumps(depths),
            "most_frequent_depth_m": mode, "most_frequent_event_rows": int(frequency.iloc[0]) if len(frequency) else 0,
            "process_wall_s": execution.get("process_wall_s"), "active_count_before_failure": active,
            "nx": mesh["nx"], "ny": mesh["ny"], "hy_m": mesh["hy"],
            "relations": json.dumps(relation, ensure_ascii=False), "front_extent_status": note,
            "source_note": source_note, "source_type": "campaign_log"}, snapshots


def inventory_events(inventory: pd.DataFrame, name: str) -> pd.DataFrame:
    """Decode only the reviewed first-event inventory fields for an unsynced run."""
    selected = inventory[inventory.run_dir.fillna("").str.replace("\\", "/", regex=False) ==
                         "runs_accelerated_v15/" + name]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one unsynchronized inventory entry for {name}")
    row = selected.iloc[0]
    ids = [int(value) for value in str(row.first_event_ids).split()]
    kinds = str(row.first_event_kinds).split()
    mesh = mesh_from_config(read_json(CAMPAIGN / "runs_accelerated_v15" / name / "config.json"))
    return pd.DataFrame([{"event_type": kind, "cell_id": int(cell),
                          "depth_m": mesh["depth_reference_m"] - (mesh["y0"] + (int(cell) // mesh["nx"]) * mesh["hy"]),
                          "old_time_s": float(row.first_event_old_time_s)}
                         for kind in kinds for cell in ids])


def main() -> None:
    """Build the first-failure table, preserving fixed C-1 case identities."""
    configure_logging()
    reserve(OUT)
    segs = merged_segments(LAYERS)
    events = pd.read_parquet(R / "events/events.parquet")
    files = pd.read_csv(R / "events/log_files.csv", encoding="utf-8-sig")
    selected = files[files.run_dir.fillna("").str.replace("\\", "/", regex=False).str.startswith(
        "runs_accelerated_v15/")]
    rows, definitions = [], {}
    for meta in selected.to_dict("records"):
        if int(meta["case_depth_m"]) in ABANDONED:
            continue
        frame = events[(events.file_id == meta["file_id"]) &
                       events.event_type.isin(["infeasible", "new_negative"])]
        if frame.empty:
            continue
        name = Path(meta["run_dir"]).name
        row, _ = row_from_events(name, frame, segs, "indexed campaign log")
        rows.append(row)
    inventory = pd.read_csv(R / "events/unsynced_spools_v4_20261107.csv", encoding="utf-8-sig")
    for name in sorted(UNSYNCED):
        frame = inventory_events(inventory, name)
        row, _ = row_from_events(name, frame, segs, "仅在暂存区，运行未正常结束；取自v4首次事件清单")
        # The inventory contains first events only, so a modal failure depth is unavailable.
        row["most_frequent_depth_m"] = None
        row["most_frequent_event_rows"] = None
        rows.append(row)
    write_csv(OUT / "first_failure_v15.csv", sorted(rows, key=lambda row: row["injection_depth_m"]))
    for case, (name, codes, stress, snapshot_index) in CORE.items():
        row = next(row for row in rows if row["run"] == name)
        source = CAMPAIGN / "configs_heterogeneous_q030_t120" / f"z{case}.json"
        config = read_json(source)
        manifest = read_json(CAMPAIGN / "runs_accelerated_v15" / name / "launch_manifest.json")
        if sha256(source) != manifest["config_source"]["sha256"]:
            raise RuntimeError(f"Baseline source configuration identity changed for {case}")
        t = row["first_failure_time_s"]
        evaluation = max(1.5 * t, t + 5.)
        stop = next(value for value in config["snapshot_times_s"] if value >= evaluation)
        if stop != config["snapshot_times_s"][snapshot_index]:
            raise RuntimeError("The fixed T_stop snapshot index changed")
        selected_layers = [layer for layer in config["layers"] if layer["name"].split()[0] in codes]
        definitions[str(case)] = {"case": case, "original_run": name, "t_B": t, "t_eval": evaluation,
                                  "T_stop": stop, "snapshot_index": snapshot_index, "source_config": str(source),
                                  "source_sha256": sha256(source), "layers": selected_layers,
                                  "replacement_stress_pa": stress, "intervention_is_synthetic": True,
                                  "source_type": "derived"}
    write_json(OUT / "c1_case_definition.json", {"cases": definitions})
    write_table_manifest(OUT)
    logging.getLogger(__name__).info("H1-3: %s v15 first-failure rows, four fixed C-1 windows verified", len(rows))


if __name__ == "__main__":
    main()

