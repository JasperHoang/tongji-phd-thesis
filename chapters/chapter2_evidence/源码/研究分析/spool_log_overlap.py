"""Line-level reading and prefix-overlap accounting for pressure-supply logs (read-only).

A line is normalized by stripping NUL padding, spaces and line endings; empty lines
are dropped. Two logs share a prefix when their first k normalized lines are equal.
Overlap is counted in normalized lines, so a NUL-padded tail or a log that was cut
off mid-run does not hide an overlap that a whole-file hash comparison would miss.

Row rules, compared with `build_event_table.py`:
  * same: a row must parse to a dict; an id field counts only when it is a non-empty list;
  * stricter: `old_time_s` counts only when it is a finite int or float; bool and ±inf are
    treated as missing (`build_event_table` keeps them);
  * different: NUL padding is stripped before parsing (handoff plan §3.3), so a padded line
    parses here but is a bad line there; such lines are counted in `nul_lines`.
A failure row can carry both kinds, so infeasible + new_negative rows can exceed failure rows.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

EVENT_KEYS = (("infeasible", "infeasible_storage_ids"), ("new_negative", "new_negative_ids"))
INFEASIBLE, NEW_NEGATIVE = 1, 2


@dataclass
class LogScan:
    """Normalized content of one supply log."""

    line_hashes: list[bytes] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    kinds: list[int] = field(default_factory=list)
    failure_ids: dict[int, list] = field(default_factory=dict)
    nul_lines: int = 0
    bad_rows: int = 0

    def __len__(self) -> int:
        return len(self.line_hashes)


def row_time(row: dict) -> float:
    """`old_time_s` as a finite float, NaN otherwise."""
    value = row.get("old_time_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    value = float(value)
    return value if math.isfinite(value) else math.nan


def scan_log(path: Path, hashes_only: bool = False) -> LogScan:
    """Read a supply log into normalized line hashes, times and failure kinds."""
    scan = LogScan()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = raw.strip("\x00 \r\n")
        if not text:
            continue
        scan.nul_lines += "\x00" in raw
        scan.line_hashes.append(hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest())
        if hashes_only:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            row = None
        if not isinstance(row, dict):
            scan.bad_rows += 1
            scan.times.append(math.nan)
            scan.kinds.append(0)
            continue
        kind, ids = 0, []
        for bit, (_, key) in zip((INFEASIBLE, NEW_NEGATIVE), EVENT_KEYS, strict=True):
            values = row.get(key)
            if isinstance(values, list) and values:
                kind |= bit
                ids.extend(values)
        scan.times.append(row_time(row))
        scan.kinds.append(kind)
        if kind:
            scan.failure_ids[len(scan.line_hashes) - 1] = ids
    return scan


def cell_id(value: object) -> int | None:
    """An element id as int; None for bool, non-integral, NaN or infinite values."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def first_event(scan: LogScan, start: int = 0) -> dict[str, object]:
    """Earliest failure parent time from line `start` on, and the union of ids at that time (H1-3 rule).

    Pass the first novel line as `start` so that a prefix already in the event table is not
    reported again as a first event.
    """
    lines = [i for i in range(start, len(scan)) if scan.kinds[i] and not math.isnan(scan.times[i])]
    if not lines:
        return {"first_event_old_time_s": "", "first_event_kinds": "", "first_event_ids": ""}
    t = min(scan.times[i] for i in lines)
    at = [i for i in lines if scan.times[i] == t]
    kinds = sorted({name for i in at for bit, (name, _) in zip((INFEASIBLE, NEW_NEGATIVE), EVENT_KEYS, strict=True)
                    if scan.kinds[i] & bit})
    ids = sorted({c for i in at for c in map(cell_id, scan.failure_ids[i]) if c is not None})
    return {"first_event_old_time_s": t, "first_event_kinds": " ".join(kinds),
            "first_event_ids": " ".join(str(c) for c in ids)}


def counts_from(scan: LogScan, start: int) -> dict[str, int]:
    """Row and failure-row counts for lines `start` onward."""
    kinds = scan.kinds[start:]
    return {"rows": len(kinds), "infeasible_rows": sum(bool(k & INFEASIBLE) for k in kinds),
            "new_negative_rows": sum(bool(k & NEW_NEGATIVE) for k in kinds),
            "failure_rows": sum(bool(k) for k in kinds)}


def failure_times_from(scan: LogScan, start: int) -> list[float]:
    """Parent times of failure rows from line `start` onward (NaN kept)."""
    return [scan.times[i] for i in range(start, len(scan)) if scan.kinds[i]]


def common_prefix(a: list[bytes], b: list[bytes]) -> int:
    """Number of leading equal entries."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def relation(covered: int, length: int, other_length: int, other_kind: str) -> str:
    """Label how a log relates to the log that covers most of its prefix."""
    if length == 0:
        return "empty"
    if covered == 0:
        return "none"
    if covered == length == other_length:
        return f"identical_to_{other_kind}"
    if covered == length:
        return f"contained_in_{other_kind}"
    if covered == other_length:
        return f"extends_{other_kind}"
    return f"shares_prefix_with_{other_kind}"


def assign_overlap(candidates: dict[str, LogScan], references: dict[str, LogScan],
                   order: list[str]) -> dict[str, dict[str, object]]:
    """Longest shared prefix of each candidate with any reference or any earlier candidate.

    Candidates are taken in `order` (longest first), so a log that is a prefix of a
    longer candidate is covered by it and its shared lines are counted once.
    """
    by_first: dict[bytes, list[tuple[str, str, LogScan]]] = {}
    for key, scan in references.items():
        if len(scan):
            by_first.setdefault(scan.line_hashes[0], []).append(("indexed", key, scan))
    out: dict[str, dict[str, object]] = {}
    for key in order:
        scan = candidates[key]
        best, other_kind, other_key, other_len = 0, "", "", 0
        for kind, okey, other in by_first.get(scan.line_hashes[0], []) if len(scan) else []:
            shared = common_prefix(scan.line_hashes, other.line_hashes)
            if shared > best or (shared == best and shared and kind == "indexed" and other_kind != "indexed"):
                best, other_kind, other_key, other_len = shared, kind, okey, len(other)
        out[key] = {"covered_lines": best, "overlap_with": other_key,
                    "overlap_relation": relation(best, len(scan), other_len, other_kind or "none"),
                    "novel_from_line": best}
        if len(scan):
            by_first.setdefault(scan.line_hashes[0], []).append(("stage", key, scan))
    return out
