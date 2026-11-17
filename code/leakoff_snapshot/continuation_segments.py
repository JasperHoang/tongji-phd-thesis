"""Preserve declared numerical settings across every continuation segment."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path


def segment(config: dict, start: float, end: float) -> dict:
    return {"start_s": float(start), "end_s": float(end),
            "max_dt_s": float(config["actual_max_dt_s"]),
            "pressure_model": config.get("leakoff_pressure_model", "active_pore_floor"),
            "wet_face_mobility_candidate": bool(config.get("wet_face_mobility_candidate", False))}


def history_segments(summary: dict, end_s: float | None = None, _seen: tuple = ()) -> list[dict]:
    end = float(summary["config"]["final_time_s"] if end_s is None else end_s)
    continuation = summary.get("continuation")
    if continuation and "history_segments" in continuation:
        candidates = deepcopy(continuation["history_segments"])
    elif continuation:
        parent_path = (Path(continuation["source"]) / "summary.json").resolve()
        if parent_path in _seen:
            raise ValueError("Cyclic continuation provenance")
        parent = json.loads(parent_path.read_text("utf-8-sig"))
        checkpoint = float(continuation["checkpoint_time_s"])
        candidates = history_segments(parent, min(end, checkpoint), (*_seen, parent_path))
        if end > checkpoint:
            candidates.append(segment(summary["config"], checkpoint, end))
    else:
        candidates = [segment(summary["config"], summary["seed_time_s"], end)]
    clipped = []
    for item in candidates:
        if item["start_s"] >= end:
            continue
        item["end_s"] = min(float(item["end_s"]), end)
        if not item["start_s"] < item["end_s"] or item["max_dt_s"] <= 0:
            raise ValueError("Invalid continuation interval")
        if clipped and abs(clipped[-1]["end_s"] - item["start_s"]) > 1e-8:
            raise ValueError("Gap or overlap in continuation intervals")
        clipped.append(item)
    if not clipped or abs(clipped[0]["start_s"] - summary["seed_time_s"]) > 1e-8 or abs(clipped[-1]["end_s"] - end) > 1e-8:
        raise ValueError("Continuation intervals do not cover requested history")
    return clipped


def settings_at(segments: list[dict], old_time_s: float) -> dict:
    # A step beginning at a checkpoint belongs to the new continuation.
    for item in reversed(segments):
        if old_time_s >= item["start_s"] - 1e-8 and old_time_s < item["end_s"] - 1e-8:
            return item
    raise ValueError(f"No declared numerical interval covers old time {old_time_s}")
