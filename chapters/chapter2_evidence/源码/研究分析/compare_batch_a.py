"""Compare a batch A gate replay with its original campaign run (research plan 0.3, 1.3(a)).

Attribution. Every row of an evidence log is assigned to the global attempt that wrote
it, using the run's own balanced_time_steps ladder (one row per actual PDE attempt):
- logs with an `attempt` field (balanced, implicit front, globalized-front trials,
  provisional supply, coupled acceptance) give it directly;
- logs keyed by (old time, dt) are aligned to the ladder in order;
- logs keyed by an end time (accepted-state index, output journal) are aligned to the
  accepted attempts, pressure rejections to (old time, end time);
- adaptive_steps rows are assigned by event order; rollback rows always come later;
- a log with rows that carry none of these keys (e.g. ehl_summary in some kernels) is
  'unattributed': only a prefix check is possible, and the log is listed as unverified.
In-order alignment can merge the rows of a later original attempt with the same key into
the compared window when no row of the log lies between the two attempts. Such a window
is 'unbounded' and its row count cannot be checked. Pressure rejections are counted
instead: exactly one row per attempt whose balanced status is 1 and outer status is 5.

Prefix mode (factor 1, max_attempts 1; plan 0.3): for every log, the replay's rows must
equal, in number and content, the original's rows written before its attempt 2 started.
The first attempt's step and outer status must match, the accepted states written in
that window (frozen schema: array sha256_bytes, float hex) and the history rows must
match, and at least one balanced row must have been compared.
Segment mode (factor != 1; plan 1.3(a)): the replay's attempt 1 is compared with the
original attempt at the checkpoint that received the same step, if one exists, on the
same logs, accepted states and history; run-local counters are ignored. Without a
counterpart only the replay's own outcome is reported.
In both modes the replay must not have written a rollback row (rollback rows are never
attributed, so they could not be compared).
Verdicts: `identical` needs every check to pass and no log left unverified;
`identical_on_criterion` (the 0.3 criterion) tolerates only logs without an attribution
key (prefix-checked; a truncated replay log passes that check, so they stay listed in
`unverified`; none of them carries a criterion item). An unbounded window with a shorter
or equal replay is never tolerated.
Read-only for both runs; writes batchA/compare/<run_id>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
VOLATILE_KEYS = {"wall_s", "copy_wall_s", "pid", "path", "snapshot_path"}
VOLATILE_SUFFIXES = ("_utc",)
COUNTERS = frozenset({"attempt", "call", "same_parent_same_dt_prior_attempts", "output_index", "event_number"})
NPZ_DIGESTS = {"capture/accepted_full_index.jsonl": ("full_state", "sha256")}  # zip bytes carry write times
BALANCED = "patch_evidence/balanced_time_steps/balanced_time_steps.jsonl"
ATTEMPT_LOGS = {BALANCED, "patch_evidence/implicit_front/iterations.jsonl", "patch_evidence/globalized_front/trials.jsonl",
                "provisional_supply.jsonl", "coupled_acceptance.jsonl"}
STEP_LOGS = {"patch_evidence/pressure_supply/iterations.jsonl", "patch_evidence/contact_traction/iterations.jsonl",
             "contact_cycle/cycles.jsonl", "patch_evidence/accepted_supply_guard/accepted_supply.jsonl",
             "patch_evidence/pressure_observer/ehl_summary.jsonl"}
END_LOGS = {"capture/accepted_full_index.jsonl": lambda r: r.get("time_s"),
            "results/accepted_output_journal.jsonl": lambda r: (r.get("row") or {}).get("time_s")}
REJECTIONS = "patch_evidence/numerical_guards/pressure_rejections.jsonl"
ADAPTIVE = "adaptive_steps.jsonl"
ROLLBACKS = "results/numerical_rollbacks.jsonl"
# Logs that carry 0.3 criterion items (statuses, failing-cell sets, residuals): they must
# always be compared row for row, never only prefix-checked.
CRITERION_LOGS = frozenset(ATTEMPT_LOGS | {"patch_evidence/pressure_supply/iterations.jsonl", REJECTIONS})
LATER = 10 ** 9  # attribution index for rows written after every attempt we compare
SETUP = -1  # rows written during setup, before attempt 1


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def read_rows(path: Path) -> list:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip("\x00 \r\n")
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    rows.append({"_bad_line": line[:200]})
    return rows


def evidence_logs(run: Path) -> dict[str, Path]:
    return {p.relative_to(run).as_posix(): p for p in sorted(run.rglob("*.jsonl"))
            if "source_snapshot" not in p.parts and "rolled_back_states" not in p.parts}


class Run:
    """One run directory with its attempt ladder."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.logs = evidence_logs(self.path)
        self.ladder = read_rows(self.path / BALANCED)
        limit = read_json(self.path / "actual_step_limit.json") or {}
        self.limit_events = limit.get("events") or []
        self.limit_aligned = len(self.limit_events) == len(self.ladder)
        self.rejections = read_rows(self.path / REJECTIONS)
        spool = read_json(self.path / "patch_evidence/ssd_spool.json") or {}
        self.stage = spool.get("SSD_stage")
        self.outer = [self._outer(j) for j in range(len(self.ladder))]

    def key(self, j: int) -> tuple:
        row = self.ladder[j]
        return row.get("previous_time_s"), row.get("actual_dt_s")

    def end(self, j: int):
        row = self.ladder[j]
        return row.get("returned_time_s", row.get("actual_end_time_s"))

    def layer_dt(self, j: int):
        """Step as it entered the entry's outermost attempt hook (the gate's inner)."""
        if self.limit_aligned and j < len(self.limit_events):
            return self.limit_events[j].get("native_proposed_dt_s")
        return self.ladder[j].get("proposed_dt_s")

    def _outer(self, j: int):
        """Status the controller saw for global attempt j."""
        if self.limit_aligned:
            return self.limit_events[j].get("returned_status")
        status = self.ladder[j].get("status")
        if status == 1 and any(r.get("old_time_s") == self.key(j)[0] and r.get("candidate_time_s") == self.end(j)
                               for r in self.rejections):
            return 5
        return status

    def at(self, t0: float) -> list[int]:
        """Global indices of the consecutive attempts that start the run at t0."""
        out = []
        for j in range(len(self.ladder)):
            if self.key(j)[0] != t0:
                break
            out.append(j)
        return out

    def normalize(self, value):
        """Drop volatile fields; replace this run's own paths by placeholders."""
        variants = [(str(self.path), "<RUN>"), (self.path.as_posix(), "<RUN>")]
        if self.stage:
            variants += [(str(self.stage), "<STAGE>"), (Path(self.stage).as_posix(), "<STAGE>")]

        def walk(item):
            if isinstance(item, dict):
                return {k: walk(v) for k, v in item.items()
                        if k not in VOLATILE_KEYS and not k.endswith(VOLATILE_SUFFIXES)}
            if isinstance(item, list):
                return [walk(v) for v in item]
            if isinstance(item, str):
                for old, new in variants:
                    item = item.replace(old, new)
            return item
        return walk(value)


def log_kind(rel: str) -> str | None:
    if rel in ATTEMPT_LOGS:
        return "attempt"
    if rel in STEP_LOGS:
        return "step"
    if rel in END_LOGS:
        return "end"
    if rel == REJECTIONS:
        return "step_end"
    return None


def row_key(rel: str, row) -> tuple | None:
    """Attribution key of one log row, or None if the row carries no usable key."""
    if not isinstance(row, dict):
        return None
    kind = log_kind(rel)
    if kind == "attempt":
        return ("attempt", row["attempt"]) if isinstance(row.get("attempt"), int) else None
    if kind == "step":
        t, d = row.get("old_time_s"), row.get("dt_s")
        return ("step", t, d) if isinstance(t, float) and isinstance(d, float) else None
    if kind == "end":
        end = END_LOGS[rel](row)
        return ("end", end) if isinstance(end, float) else None
    if kind == "step_end":
        t, c = row.get("old_time_s"), row.get("candidate_time_s")
        return ("step_end", t, c) if isinstance(t, float) and isinstance(c, float) else None
    return None


def ladder_key(run: Run, kind: str, j: int) -> tuple | None:
    row = run.ladder[j]
    end = run.end(j)
    if kind == "attempt":
        return ("attempt", j + 1)
    if kind == "step":
        return ("step", row.get("previous_time_s"), row.get("actual_dt_s"))
    if kind == "end":
        return ("end", end) if run.outer[j] == 1 else None  # only accepted attempts write these rows
    if kind == "step_end":
        return ("step_end", row.get("previous_time_s"), end)
    return None


def adaptive_marks(rows: list, accepted_first: bool) -> list:
    """AdaptiveStart writes 'start' before an advance; attempt 2 is preceded by the second
    'start' if attempt 1 was accepted, otherwise it is a retry inside the first advance."""
    needed, starts, out = (2 if accepted_first else 1), 0, []
    for row in rows:
        if starts >= needed:
            out.append(LATER)
            continue
        out.append(0)
        if isinstance(row, dict) and row.get("event") == "start":
            starts += 1
    return out


def attribute(run: Run, rel: str, rows: list) -> list:
    """Global attempt index per row: int, SETUP, LATER, 'unmatched', or None (no attribution key).

    Rows are aligned in order: each row goes to the first attempt, at or after the previous
    row's attempt, with an equal key. With repeated keys this can merge a later same-key
    attempt into an earlier one; `unbounded` flags that case. Pressure rejections are
    assigned one per rejected attempt (balanced status 1, outer status 5), in order; if the
    number of rows differs from the number of rejected attempts, every row is 'unmatched'.
    """
    if rel == ADAPTIVE:
        return adaptive_marks(rows, bool(run.outer) and run.outer[0] == 1)
    if rel == ROLLBACKS:
        return [LATER] * len(rows)
    kind = log_kind(rel)
    if kind is None:
        return [None] * len(rows)
    keys = [ladder_key(run, kind, j) for j in range(len(run.ladder))]
    rejected = [j for j in range(len(run.ladder)) if run.ladder[j].get("status") == 1 and run.outer[j] == 5]
    t0 = run.ladder[0].get("previous_time_s") if run.ladder else None
    out, pointer = [], 0
    for row in rows:
        key = row_key(rel, row)
        if key is None:
            out.append(None)
            continue
        # Rows about the checkpoint itself (e.g. its copied supply certificate) are written
        # during setup, before attempt 1.
        if isinstance(t0, float) and kind != "attempt" and (key[1] < t0 or (kind == "end" and key[1] == t0)):
            out.append(SETUP)
            continue
        if kind == "step_end":
            j = rejected[pointer] if pointer < len(rejected) else None
            out.append(j if j is not None and keys[j] == key else "unmatched")
            pointer += 1
            continue
        found = next((j for j in range(pointer, len(keys)) if keys[j] == key), None)
        if found is None:
            out.append("unmatched")
            continue
        pointer = found
        out.append(found)
    if kind == "step_end" and sum(isinstance(m, int) and m != SETUP for m in out) != len(rejected):
        out = ["unmatched" if isinstance(m, int) and m != SETUP else m for m in out]
    return out


def unbounded(run: Run, rel: str, marks: list, index: int) -> bool:
    """True if rows of a later attempt with the same key may have been merged into the
    window of attempt `index`: no row of this log is attributed to an attempt between them."""
    kind = log_kind(rel)
    if kind not in ("step", "end"):
        return False
    key = ladder_key(run, kind, index)
    later = next((j for j in range(index + 1, len(run.ladder)) if ladder_key(run, kind, j) == key), None)
    # In-order alignment gives a later same-key row to `index` first, so an empty window
    # has nothing merged into it.
    if key is None or later is None or index not in marks:
        return False
    return not any(isinstance(m, int) and index < m < later for m in marks)


def first_difference(a, b, where: str = "") -> tuple[str, object, object] | None:
    """Exact, type-strict comparison; JSON floats are equal only if bit-identical."""
    if type(a) is not type(b):
        return where or "<root>", a, b
    if isinstance(a, dict):
        for key in sorted(a.keys() | b.keys(), key=str):
            if key not in a or key not in b:
                return f"{where}.{key}", a.get(key, "<absent>"), b.get(key, "<absent>")
            found = first_difference(a[key], b[key], f"{where}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{where}[len]", len(a), len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{where}[{i}]")
            if found:
                return found
        return None
    return None if a == b else (where or "<root>", a, b)


def short(value) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 160 else text[:157] + "..."


def prepare(run: Run, rel: str, row, drop: frozenset):
    row = run.normalize(row)
    if isinstance(row, dict):
        row = {k: v for k, v in row.items() if k not in drop}
        if rel in NPZ_DIGESTS and isinstance(row.get(NPZ_DIGESTS[rel][0]), dict):
            outer, inner = NPZ_DIGESTS[rel]
            row[outer] = {k: v for k, v in row[outer].items() if k != inner}
    return row


def window(run: Run, rel: str, index: int, with_setup: bool) -> tuple[list | None, str | None, bool]:
    """Rows of `rel` attributed to attempt `index` (plus setup rows if asked), a problem or
    None, and whether the window is unbounded (see `unbounded`).

    A row without a key inherits the previous row's attempt; this can only widen the
    window of the attempt before it, which shows up as a difference, never hides one.
    A log with no keyed row at all is 'unattributed'.
    """
    rows = read_rows(run.logs[rel]) if rel in run.logs else []
    marks = attribute(run, rel, rows)
    if rows and all(m is None for m in marks):
        return None, "unattributed", False
    filled, last = [], SETUP
    for mark in marks:
        last = last if mark is None else mark
        filled.append(last)
    if any(m == "unmatched" for m in filled):
        return None, "unmatched_rows", False
    wanted = {index, SETUP} if with_setup else {index}
    chosen = [i for i, m in enumerate(filled) if m in wanted]
    if with_setup and chosen and chosen != list(range(len(chosen))):
        return None, "window_not_prefix", False
    return [rows[i] for i in chosen], None, unbounded(run, rel, marks, index)


def first_row_difference(rel: str, mine: Run, theirs: Run, a: list, b: list, drop: frozenset) -> dict | None:
    for i, (x, y) in enumerate(zip(a, b)):
        found = first_difference(prepare(mine, rel, x, drop), prepare(theirs, rel, y, drop))
        if found:
            return {"row": i, "where": found[0], "replay": short(found[1]), "original": short(found[2])}
    return None


def compare_log(rel: str, mine: Run, theirs: Run, my_index: int, their_index: int, drop: frozenset) -> dict:
    prefix = my_index == their_index == 0  # prefix mode: setup rows are part of the window
    a, problem_a, _ = window(mine, rel, my_index, prefix)
    b, problem_b, open_end = window(theirs, rel, their_index, prefix)
    if "unattributed" in (problem_a, problem_b):
        if not prefix:
            return {"log": rel, "status": "unattributed_skipped"}
        # Only a prefix check is possible: the replay's rows must open the original's log.
        # A truncated replay log passes this check too, so the log stays unverified.
        a = read_rows(mine.logs[rel]) if rel in mine.logs else []
        b = read_rows(theirs.logs[rel]) if rel in theirs.logs else []
        found = first_row_difference(rel, mine, theirs, a, b, drop)
        if found or len(a) > len(b) or (b and not a):
            return {"log": rel, "status": "differs", "replay_rows": len(a), "original_rows": len(b), **(found or {})}
        return {"log": rel, "status": "length_unverified", "replay_rows": len(a), "original_rows": len(b)}
    if problem_a or problem_b:
        return {"log": rel, "status": problem_a or problem_b}
    found = first_row_difference(rel, mine, theirs, a, b, drop)
    if open_end:
        # Rows of a later original attempt with the same key may sit in b: the replay's
        # rows must open b, but the number of rows that belong to this attempt is unknown.
        if found or len(a) > len(b):
            return {"log": rel, "status": "differs", "replay_rows": len(a), "original_rows": len(b), **(found or {})}
        return {"log": rel, "status": "unbounded_window", "replay_rows": len(a), "original_rows": len(b),
                "why": "same key again later in the original ladder, no row of this log in between"}
    if len(a) != len(b):
        return {"log": rel, "status": "row_count_differs", "replay_rows": len(a), "original_rows": len(b)}
    if found:
        return {"log": rel, "status": "differs", **found}
    return {"log": rel, "status": "match", "rows": len(a)}


def history(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_history(mine: Run, theirs: Run, t0: float, my_end, their_end) -> dict:
    """Prefix rows up to t0, plus the accepted row of the compared attempt, if any."""
    rows_a, rows_b = history(mine.path / "results/history.csv"), history(theirs.path / "results/history.csv")
    prefix = [r for r in rows_b if float(r["time_s"]) <= t0]
    expected = prefix + [r for r in rows_b if their_end is not None and float(r["time_s"]) == their_end]
    rollbacks = [r for r in read_rows(theirs.path / ROLLBACKS)
                 if isinstance(r.get("to_time_s"), float) and r["to_time_s"] < (their_end or t0)]
    if rollbacks:
        return {"log": "results/history.csv", "status": "unverifiable_rollback", "rollbacks": len(rollbacks)}
    if their_end is None and my_end is not None:
        expected = prefix + rows_a[len(prefix):len(prefix) + 1]  # no counterpart: check the prefix only
    if not prefix:
        return {"log": "results/history.csv", "status": "no_prefix_rows"}
    return {"log": "results/history.csv", "status": "match" if rows_a == expected else "differs",
            "replay_rows": len(rows_a), "expected_rows": len(expected)}


def state_files(run: Run, index: int) -> list[Path]:
    """Schema files of the accepted states that attempt `index` wrote, named by the index log."""
    rel = "capture/accepted_full_index.jsonl"
    rows = read_rows(run.logs[rel]) if rel in run.logs else []
    marks = attribute(run, rel, rows)
    files = []
    for row, mark in zip(rows, marks):
        if mark == index:
            name = Path(str((row.get("full_state") or {}).get("path", "missing.npz")).replace("\\", "/")).name
            files.append(run.path / "capture/accepted_states" / (Path(name).stem + "_schema.json"))
    return files


def compare_states(mine: Run, theirs: Run, my_index: int, their_index: int) -> list[dict]:
    a, b = state_files(mine, my_index), state_files(theirs, their_index)
    written = sorted((mine.path / "capture/accepted_states").glob("output_*_schema.json"))
    results = []
    if len(a) != len(b) or len(written) != len(a):
        results.append({"state": "count", "status": "differs", "replay": len(a), "replay_files": len(written),
                        "original": len(b)})
    for x, y in zip(a, b):
        found = first_difference(read_json(x), read_json(y))
        results.append({"state": f"{x.name} vs {y.name}", "status": "match"} if not found and x.is_file() else
                       {"state": f"{x.name} vs {y.name}", "status": "differs",
                        "where": found[0] if found else "missing", "replay": short(found[1]) if found else None,
                        "original": short(found[2]) if found else None})
    return results


def compare(report_path: Path) -> dict:
    report = read_json(report_path) or {}
    base = {"run_id": report.get("run_id", report_path.stem), "report": str(report_path)}
    failure = report.get("failure") or {}
    reasons = []
    if report.get("status") != "finished":
        return {**base, "identical": False, "reasons": [f"gate report status {report.get('status')!r}"]}
    if failure.get("type") == "KeyboardInterrupt":
        return {**base, "identical": False, "reasons": ["invalid replay: interrupted"]}
    if report.get("max_attempts") != 1:
        return {**base, "identical": False, "reasons": ["only max_attempts == 1 is supported"]}
    if report.get("passed") is not True:
        reasons.append("gate checks failed: " + ", ".join(k for k, v in (report.get("checks") or {}).items() if not v))
    mine, theirs = Run(Path(report["output"])), Run(Path(report["original_run"]))
    t0 = float((read_json(theirs.path / "continuation_manifest.json") or {})["checkpoint_time_s"])
    factor = report.get("first_dt_factor")
    attempts = report.get("attempts") or []
    their_t0 = theirs.at(t0)
    if not attempts or not mine.ladder or not their_t0:
        return {**base, "identical": False, "reasons": reasons + ["no attempt to compare"]}
    replay_dt = attempts[0].get("forwarded_dt_s")
    if factor == 1.0:
        their_index, drop, mode = their_t0[0], frozenset(), "prefix"
        if attempts[0].get("proposed_dt_s") != theirs.layer_dt(their_index):
            reasons.append("first step differs from the original")
    else:
        mode, drop = "segment", COUNTERS
        if attempts[0].get("proposed_dt_s") != theirs.layer_dt(their_t0[0]):
            reasons.append("unscaled step differs from the original attempt 1")
        matches = [j for j in their_t0 if theirs.layer_dt(j) == replay_dt]
        their_index = matches[0] if matches else None
    result = {**base, "mode": mode, "checkpoint_time_s": t0, "first_dt_factor": factor,
              "replay_status": attempts[0].get("status"), "replay_forwarded_dt_s": replay_dt,
              "replay_balanced_rows": len(mine.ladder)}
    if their_index is None:
        result.update(original_counterpart=None, identical=None,
                      reasons=reasons + ["no original attempt received this step"])
        return result
    expected = theirs.outer[their_index]
    if attempts[0].get("status") != expected or mine.outer[:1] != [expected]:
        reasons.append(f"status: replay {attempts[0].get('status')} / {mine.outer[:1]}, original {expected}")
    logs = [compare_log(rel, mine, theirs, 0, their_index, drop) for rel in sorted(mine.logs.keys() | theirs.logs.keys())
            if not (mode == "segment" and rel in (ADAPTIVE, ROLLBACKS))]
    balanced = next((item for item in logs if item["log"] == BALANCED), {})
    if balanced.get("status") != "match" or not balanced.get("rows"):
        reasons.append("balanced attempt row not matched")
    # Statuses that leave a log unverified; tolerated by the criterion verdict only for
    # logs that carry no criterion item.
    unverified_status = ("length_unverified", "unattributed_skipped", "unbounded_window")
    reasons += [f"log {item['log']}: {item['status']}" for item in logs
                if item["status"] != "match"
                and not (item["status"] in unverified_status and item["log"] not in CRITERION_LOGS)]
    compared_rows = sum(item.get("rows", 0) for item in logs if item["status"] == "match")
    if not compared_rows:
        reasons.append("no evidence row was compared")
    if read_rows(mine.path / ROLLBACKS):
        reasons.append("replay wrote a rollback row")
    states = compare_states(mine, theirs, 0, their_index)
    reasons += [f"state {item['state']}: {item['status']}" for item in states if item["status"] != "match"]
    my_end = mine.end(0) if mine.outer[:1] == [1] else None
    their_end = theirs.end(their_index) if expected == 1 else None
    hist = compare_history(mine, theirs, t0, my_end, their_end)
    if hist["status"] not in ("match", "unverifiable_rollback"):
        reasons.append(f"history: {hist['status']}")
    unverified = [item["log"] for item in logs if item["status"] in unverified_status]
    if hist["status"] == "unverifiable_rollback":
        unverified.append(hist["log"])
    # `identical`: every check passed and no log was left unverified.
    # `identical_on_criterion`: the 0.3 criterion of 2026-11-05 (statuses, accepted-state
    # arrays and scalars, failing-cell sets and residuals) holds; logs in CRITERION_LOGS
    # were compared row for row, the others listed in `unverified` were only prefix-checked.
    result.update(original_counterpart=their_index + 1, original_status=expected, logs=logs,
                  accepted_states=states, history=hist, compared_rows=compared_rows, unverified=unverified,
                  identical=not reasons and not unverified, identical_on_criterion=not reasons,
                  reasons=reasons, original_run=str(theirs.path), replay=str(mine.path))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, nargs="+", help="batchA/gate/<run_id>.json files")
    parser.add_argument("--output", type=Path, default=RESEARCH / "batchA/compare")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.reports:
        try:
            result = compare(path)
        except Exception as error:  # noqa: BLE001 - one broken report must not stop the batch
            result = {"run_id": path.stem, "identical": False, "reasons": [f"comparer error: {type(error).__name__}: {error}"]}
        (args.output / f"{result['run_id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                              encoding="utf-8")
        print(json.dumps({"run_id": result["run_id"], "mode": result.get("mode"), "identical": result["identical"],
                          "reasons": result["reasons"][:3]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
