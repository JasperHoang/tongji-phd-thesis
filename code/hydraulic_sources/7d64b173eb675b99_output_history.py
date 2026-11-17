"""Keep an accepted branch and an unfiltered journal of numerical rewinds.

Controller checkpoint rollback invalidates a later branch of solver outputs.
Its raw rows and snapshots are archived, never interpreted as physical retreat.
No fracture or material array is modified by this bookkeeping.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class AcceptedOutputHistory:
    def __init__(self, output_dir: Path | str):
        self.output_dir = Path(output_dir).resolve()
        self.rows: list[dict] = []
        self.rollback_events: list[dict] = []
        self.journal_count = 0
        self.last_update_was_rollback = False

    def _append_json(self, filename: str, record: dict) -> None:
        with (self.output_dir/filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")

    def _archive_future_snapshots(self, time_s: float, event_number: int) -> list[str]:
        archived = []
        target = self.output_dir/"rolled_back_states"/f"event_{event_number:03d}"
        for p in sorted(self.output_dir.glob("state_*.npz")):
            with np.load(p,allow_pickle=False) as state:
                future = float(state["time_s"]) >= time_s-1e-9
            if not future:
                continue
            target.mkdir(parents=True,exist_ok=True)
            for source in [p,p.with_name(p.stem+"_front.csv")]:
                if source.exists():
                    dest = target/source.name
                    # Every move stays inside this one explicitly selected run.
                    source.resolve().relative_to(self.output_dir)
                    dest.resolve().relative_to(self.output_dir)
                    if dest.exists():
                        raise FileExistsError(f"Refuse to replace rollback evidence: {dest}")
                    source.replace(dest)
                    archived.append(str(dest.relative_to(self.output_dir)))
        return archived

    def append(self, row: dict) -> bool:
        current = float(row["time_s"])
        if not np.isfinite(current):
            raise ValueError("Output time must be finite")
        self.last_update_was_rollback = False
        if self.rows and abs(current-float(self.rows[-1]["time_s"])) <= 1e-9:
            return False
        if self.rows and current < float(self.rows[-1]["time_s"]):
            discarded = [r for r in self.rows if float(r["time_s"]) >= current-1e-9]
            kept = [r for r in self.rows if float(r["time_s"]) < current-1e-9]
            event_number = len(self.rollback_events)+1
            event = {
                "event_number": event_number,
                "from_time_s": float(self.rows[-1]["time_s"]),
                "to_time_s": current,
                "discarded_history_rows": discarded,
                "archived_snapshot_paths": self._archive_future_snapshots(current,event_number),
                "semantics": "Stock numerical checkpoint rollback; discarded branch is retained as evidence, not physical fracture retreat.",
            }
            self.rollback_events.append(event)
            self._append_json("numerical_rollbacks.jsonl",event)
            self.rows[:] = kept
            self.last_update_was_rollback = True
        self.journal_count += 1
        self._append_json("accepted_output_journal.jsonl",{
            "output_index": self.journal_count,
            "branch_number": len(self.rollback_events),
            "row": row,
        })
        self.rows.append(dict(row))
        return True

    def report(self) -> dict:
        return {
            "journal_output_count": self.journal_count,
            "current_branch_row_count": len(self.rows),
            "numerical_rollback_count": len(self.rollback_events),
            "events": self.rollback_events,
            "scope": "history.csv contains the current accepted numerical branch. All output rows and invalidated branches/snapshots remain in separate journals/archives. No numerical fields were repaired.",
        }
