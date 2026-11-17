"""Isolated candidate: limit every actual PDE attempt, including larger retries.

Frozen for the explicitly declared strict v17 continuation. This changes only the
time-step argument before the existing scheduler and guards; it never modifies
a returned field, time, status or candidate object. A strict cap can remove a
native larger-step recovery and therefore cannot itself guarantee convergence.
"""
from __future__ import annotations

from functools import wraps
import importlib
import math
from pathlib import Path
import json
import time


class ActualAttemptLimit:
    def __init__(self, maximum_s: float):
        if not math.isfinite(maximum_s) or maximum_s <= 0:
            raise ValueError("Actual attempt limit must be positive and finite")
        self.maximum_s = float(maximum_s)
        self.events: list[dict] = []
        self.module = self.original = self.installed = None

    def wrap(self, original):
        @wraps(original)
        def limited(*args, **kwargs):
            if (Path(__file__).resolve().parents[1] / 'STOP_PILOTS.flag').exists():
                raise RuntimeError('Campaign stop flag detected before a new PDE attempt')
            old = args[0] if args else kwargs["Frac"]
            proposed = args[7] if len(args) > 7 else kwargs["timeStep"]
            if not math.isfinite(float(old.time)) or not math.isfinite(float(proposed)) or proposed <= 0:
                raise ValueError("An actual PDE attempt needs a finite time and a positive finite step")
            actual = min(float(proposed), self.maximum_s)
            if actual != proposed:
                if len(args) > 7:
                    changed = list(args)
                    changed[7] = actual
                    args = tuple(changed)
                else:
                    kwargs = dict(kwargs)
                    kwargs["timeStep"] = actual
            event = {"old_time_s": float(old.time), "native_proposed_dt_s": float(proposed),
                     "forwarded_dt_s": actual}
            self.events.append(event)
            journal = getattr(self, 'journal_path', None)
            if journal is not None:
                with Path(journal).open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(event,stage='attempt_start',wall_epoch=time.time()))+'\n')
            result = original(*args, **kwargs)
            event["returned_status"] = int(result[0])
            if result[0] == 1:
                candidate = result[1]
                if candidate is None:
                    raise RuntimeError("A successful capped attempt returned no state")
                duration = float(candidate.time) - float(old.time)
                event["actual_returned_duration_s"] = duration
                # An inner scheduled-time wrapper may reduce the step further.
                if not 0 < duration <= self.maximum_s + 1.e-9:
                    raise RuntimeError("A native result violates the actual attempted-step limit")
            if journal is not None:
                with Path(journal).open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(event,stage='attempt_return',wall_epoch=time.time()))+'\n')
            return result

        return limited

    def install(self, module=None):
        if self.module is not None:
            raise RuntimeError("Actual attempt limit already installed")
        self.module = module or importlib.import_module("pyfrac.controller")
        self.original = self.module.attempt_time_step
        self.installed = self.wrap(self.original)
        self.module.attempt_time_step = self.installed
        return self

    def uninstall(self):
        if self.module is None:
            return
        if self.module.attempt_time_step is not self.installed:
            raise RuntimeError("Foreign attempt wrapper; refusing to overwrite it")
        self.module.attempt_time_step = self.original
        self.module = self.original = self.installed = None
