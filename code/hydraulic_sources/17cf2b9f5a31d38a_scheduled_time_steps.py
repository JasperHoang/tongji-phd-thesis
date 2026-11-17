"""Cap each actual stock PDE attempt at the next requested output time.

Stock initial dt selection honors solution times, but its later retry factors
can increase dt across a snapshot. This module wraps the controller's imported
one-step function, so every invocation uses the current fracture time (including
after checkpoint rollback). Only the argument dt is capped; returned states,
times, arrays, statuses and tuple identities are never repaired or interpolated.

Install after the front-state guard and uninstall in reverse order. The stock
1.01*finalTime early-return check occurs before this hook and is retained. Caps
can remove a larger retry that would cross a target; a run can therefore still
fail. The stock printed proposed time can differ from the actual capped time.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import importlib
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


class ScheduledTimeSteps:
    """Argument-only scheduling wrapper with actual cap-call evidence."""

    def __init__(self, snapshot_times_s: Iterable[float], final_time_s: float):
        final = float(final_time_s)
        snapshots = np.asarray(list(snapshot_times_s), dtype=float)
        if not np.isfinite(final) or final <= 0:
            raise ValueError("Scheduled final time must be positive and finite")
        if snapshots.ndim != 1 or not np.all(np.isfinite(snapshots)) or np.any(snapshots < 0) or np.any(snapshots > final):
            raise ValueError("Snapshot times must be finite and within [0, final_time]")
        self.targets = np.unique(np.r_[snapshots, final])
        self.targets.setflags(write=False)
        self.final_time_s = final
        self.counts: Counter = Counter()
        self.return_status_counts: Counter = Counter()
        self.cap_events: list[dict] = []
        self._module = self._original = self._installed_wrapper = None

    def wrap_attempt(self, original: Callable) -> Callable:
        @wraps(original)
        def attempt(*args, **kwargs):
            self.counts["attempt_calls"] += 1
            previous = args[0] if args else kwargs["Frac"]
            old_time = float(previous.time)
            proposed = args[7] if len(args) > 7 else kwargs["timeStep"]
            proposed_float = float(proposed)
            if not np.isfinite(old_time) or not np.isfinite(proposed_float) or proposed_float <= 0:
                raise ValueError("Scheduled attempts require finite current time and a positive finite dt")
            future = self.targets[self.targets > old_time]
            if future.size == 0:
                raise ValueError("No scheduled target remains after the current fracture time")
            target = float(future[0])
            remaining = target-old_time
            event = None
            if proposed_float > remaining:
                self.counts["capped_attempt_calls"] += 1
                event = {"attempt_number": self.counts["attempt_calls"], "previous_time_s": old_time,
                         "target_time_s": target, "proposed_time_step_s": proposed_float,
                         "actual_time_step_s": remaining, "proposed_end_time_s": old_time+proposed_float,
                         "actual_end_time_s": old_time+remaining}
                self.cap_events.append(event)
                if len(args) > 7:
                    forwarded = list(args)
                    forwarded[7] = remaining
                    args = tuple(forwarded)
                else:
                    kwargs = dict(kwargs)
                    kwargs["timeStep"] = remaining
            else:
                self.counts["uncapped_attempt_calls"] += 1
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                self.counts["wrapped_call_exceptions"] += 1
                if event is not None:
                    event["exception"] = {"type": type(error).__name__, "message": str(error)}
                raise
            status = str(result[0])
            self.return_status_counts[status] += 1
            if event is not None:
                event["wrapped_return_status"] = status
            return result

        attempt.scheduled_time_steps = self
        return attempt

    def report(self) -> dict:
        return {
            "schema_version": 1, "hook": "pyfrac.controller.attempt_time_step",
            "targets_s": self.targets.tolist(), "final_time_s": self.final_time_s,
            "counts": {key: self.counts[key] for key in ("attempt_calls", "capped_attempt_calls",
                                                         "uncapped_attempt_calls", "wrapped_call_exceptions")},
            "wrapped_return_status_counts": dict(self.return_status_counts), "cap_events": self.cap_events,
            "scope": "Only the actual one-step dt argument is capped. Smaller adaptive dt, original return identity/status, state.time and arrays are unchanged. Targets are recomputed from old.time after rollback. No completion or target success is fabricated.",
            "limits": "Stock final-time early return and retry/failure policy are unchanged. A larger retry crossing a scheduled target is unavailable and the run can fail. Controller logs/attmptedTimeStep may show the proposed rather than actual dt; this attribute is never read by the pinned solver.",
        }

    def export(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def uninstall(self) -> None:
        if self._module is None:
            return
        if self._module.attempt_time_step is not self._installed_wrapper:
            raise RuntimeError("Another hook replaced scheduled attempts; uninstall outer hooks first")
        self._module.attempt_time_step = self._original
        self._module = self._original = self._installed_wrapper = None


def install_scheduled_time_steps(snapshot_times_s: Iterable[float], final_time_s: float) -> ScheduledTimeSteps:
    """Install last (outside the guard); export and uninstall first in finally."""
    from bootstrap import load_solver

    load_solver()
    module = importlib.import_module("pyfrac.controller")
    if hasattr(module.attempt_time_step, "scheduled_time_steps"):
        raise RuntimeError("Scheduled time steps are already installed")
    scheduler = ScheduledTimeSteps(snapshot_times_s, final_time_s)
    scheduler._module, scheduler._original = module, module.attempt_time_step
    scheduler._installed_wrapper = scheduler.wrap_attempt(module.attempt_time_step)
    module.attempt_time_step = scheduler._installed_wrapper
    return scheduler
