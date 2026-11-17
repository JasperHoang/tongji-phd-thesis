"""Argument-only balancing before an unchanged guarded scheduled PDE attempt.

If p < remaining < 2*p, use remaining/2; otherwise use min(p, remaining).
p is the actual argument received from Controller, after its own scheduling.
No candidate state, returned time, mask, pressure or width is modified here.
This is an experimental schedule, not a remedy for reconstruction inconsistency.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import hashlib
import importlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

SCHEDULER_SHA256 = "17cf2b9f5a31d38ab9c2e12722b2c4fa4aeb7aa38082080a075ff581a97f41f8"


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json(value: Any) -> Any:
    """Preserve nonfinite evidence as an explicit object; never emit NaN JSON."""
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"value": None, "finite": False, "representation": repr(value)}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Evidence dictionary keys must be strings")
        return {k: strict_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [strict_json(v) for v in value]
    raise TypeError(f"Unsupported evidence value: {type(value).__name__}")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(strict_json(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def append_json(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(strict_json(value), ensure_ascii=False, allow_nan=False)+"\n")


class BalancedTimeSteps:
    def __init__(self, output: str | Path):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.module = self.original = self.installed_wrapper = self.scheduler = None
        self.counts: Counter[str] = Counter()
        self.status_counts: Counter[str] = Counter()
        self.errors: list[dict[str, str]] = []
        self.busy = False
        self.last_parent: tuple[float, str] | None = None
        self.parent_step_counts: Counter[float] = Counter()
        self.evidence = {"source_sha256": digest(__file__), "scheduler_sha256": SCHEDULER_SHA256,
                         "installed": False, "original_scheduler_restored": False,
                         "rule": "if p < remaining and p > remaining/2: dt=remaining/2; else dt=min(p,remaining)",
                         "proposed_definition": "p is this Controller attempt argument, including native scheduling/retry transformations",
                         "scope": "Argument-only target balancing; unchanged original scheduler, guard, geometry and EHL; no claim of universal repair or convergence"}

    def install(self) -> "BalancedTimeSteps":
        controller = importlib.import_module("pyfrac.controller")
        scheduler_module = importlib.import_module("scheduled_time_steps")
        if digest(scheduler_module.__file__) != SCHEDULER_SHA256:
            raise RuntimeError("Unrecognized original scheduler source")
        original = controller.attempt_time_step
        if hasattr(original, "balanced_time_steps"):
            raise RuntimeError("Balanced scheduling already installed")
        scheduler = getattr(original, "scheduled_time_steps", None)
        if scheduler is None or scheduler._installed_wrapper is not original or scheduler._module is not controller:
            raise RuntimeError("Balanced scheduling requires the original scheduler as current outer hook")
        if scheduler.targets.flags.writeable:
            raise RuntimeError("Original scheduler targets must be read-only")
        guard = getattr(scheduler._original, "front_state_guard", None)
        if guard is None or guard._installed_wrapper is not scheduler._original or guard._module is not controller:
            raise RuntimeError("Original scheduler must retain the installed original guard")
        targets = scheduler.targets

        @wraps(original)
        def balanced(*args: Any, **kwargs: Any) -> Any:
            if self.busy:
                raise RuntimeError("Reentrant balanced time-step attempt")
            self.busy = True
            self.counts["attempt_calls"] += 1
            row: dict[str, Any] = {"attempt": self.counts["attempt_calls"], "forwarded": False}
            started = time.perf_counter()
            primary_failure: BaseException | None = None
            try:
                if scheduler.targets is not targets or targets.flags.writeable:
                    raise RuntimeError("Original scheduler target identity or read-only contract changed")
                previous = args[0] if args else kwargs["Frac"]
                old_time = float(previous.time)
                proposed = float(args[7] if len(args)>7 else kwargs["timeStep"])
                row.update(previous_time_s=old_time, proposed_dt_s=proposed,
                           previous_time_finite=math.isfinite(old_time), proposed_dt_finite=math.isfinite(proposed))
                if not math.isfinite(old_time) or not math.isfinite(proposed) or proposed <= 0:
                    raise ValueError("Balanced attempts require finite time and positive finite proposed dt")
                future = targets[targets>old_time]
                if future.size == 0:
                    raise ValueError("No scheduled target remains after accepted time")
                target = float(future[0])
                remaining = target-old_time
                if not math.isfinite(remaining) or remaining <= 0:
                    raise ValueError("Scheduled remaining time must be positive and finite")
                # No division by p and no product 2*p; exact strict boundaries.
                is_balanced = proposed < remaining and proposed > remaining/2
                actual = remaining/2 if is_balanced else min(proposed, remaining)
                end = old_time+actual
                row.update(target_time_s=target, remaining_s=remaining, actual_dt_s=actual,
                           balanced=is_balanced, actual_end_time_s=end, actual_dt_finite=math.isfinite(actual),
                           actual_end_time_finite=math.isfinite(end))
                if not math.isfinite(actual) or actual <= 0 or not math.isfinite(end) or end <= old_time:
                    raise ValueError("Balanced actual time step cannot advance floating-point time")
                if actual > proposed or actual > remaining or end > target:
                    raise RuntimeError("Balanced time step exceeds the proposed step or scheduled target")
                front_hash = hashlib.sha256(np.asarray(previous.Ffront).tobytes()).hexdigest()
                row["previous_front_sha256"] = front_hash
                parent = (old_time, front_hash)
                if parent != self.last_parent:
                    self.last_parent, self.parent_step_counts = parent, Counter()
                row["same_parent_same_dt_prior_attempts"] = self.parent_step_counts[actual]
                self.parent_step_counts[actual] += 1
                self.counts["balanced_calls" if is_balanced else "unbalanced_calls"] += 1
                if actual < proposed: self.counts["reduced_argument_calls"] += 1
                if len(args)>7:
                    forwarded = list(args)
                    forwarded[7] = actual
                    args = tuple(forwarded)
                else:
                    kwargs = dict(kwargs)
                    kwargs["timeStep"] = actual
                row["forwarded"] = True
                self.counts["forwarded_calls"] += 1
                result = original(*args, **kwargs)
                status = int(result[0])
                row["status"] = status
                self.status_counts[str(status)] += 1
                if result[1] is not None:
                    returned_time = float(result[1].time)
                    row.update(returned_time_s=returned_time, returned_time_finite=math.isfinite(returned_time))
                if status == 1 and (result[1] is None or float(result[1].time) != end):
                    raise RuntimeError("Successful result time differs from forwarded actual endpoint")
                return result  # Preserve original tuple and state identities.
            except BaseException as error:
                primary_failure = error
                self.counts["exceptions"] += 1
                row["exception"] = {"type": type(error).__name__, "message": str(error)}
                raise
            finally:
                row["wall_s"] = time.perf_counter()-started
                self.busy = False
                try:
                    append_json(self.output/"balanced_time_steps.jsonl", row)
                except BaseException as error:
                    self.errors.append({"stage": "attempt_evidence", "type": type(error).__name__, "message": str(error)})
                    if primary_failure is None:
                        raise
                    primary_failure.add_note(f"Balanced schedule evidence write also failed: {type(error).__name__}: {error}")

        balanced.balanced_time_steps = self
        self.module, self.original, self.installed_wrapper, self.scheduler = controller, original, balanced, scheduler
        controller.attempt_time_step = balanced
        self.evidence.update(installed=True, targets_s=targets.tolist(), original_guard_retained=True)
        write_json(self.output/"balanced_time_steps_installation.json", self.evidence)
        return self

    def uninstall(self) -> None:
        if self.module is None:
            return
        if self.busy:
            raise RuntimeError("Cannot uninstall an active balanced attempt")
        if self.module.attempt_time_step is not self.installed_wrapper:
            raise RuntimeError("Foreign hook replaced balanced scheduling; refusing to overwrite it")
        self.module.attempt_time_step = self.original
        self.module = None
        self.evidence.update(installed=False, original_scheduler_restored=True)
        write_json(self.output/"balanced_time_steps_report.json",
                   {**self.evidence, "counts": dict(self.counts), "return_status_counts": dict(self.status_counts), "errors": self.errors})


def install_balanced_time_steps(output: str | Path) -> BalancedTimeSteps:
    adapter = BalancedTimeSteps(output)
    try:
        return adapter.install()
    except BaseException as error:
        try:
            adapter.uninstall()
        except BaseException as cleanup:
            error.add_note(f"Balanced schedule install cleanup also failed: {type(cleanup).__name__}: {cleanup}")
        raise
