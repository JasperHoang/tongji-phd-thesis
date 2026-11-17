"""Read-only solver evidence; numerical objects are never modified or re-started.

Full fracture/mesh attributes are schema + numeric NPZ copies, not restart files:
the elasticity operator, function identities and transient EHL matrices are absent.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SERIALIZER = ROOT / "research/b106_scan_20261008/u013_guard_repro/observer.py"
sys.path.insert(0, str(SERIALIZER.parent))
from observer import GUARD_SHA, digest, freeze_object, save_state, write_json


def finite_range(value) -> dict:
    values = np.asarray(value)
    finite = values[np.isfinite(values)]
    return {"count": int(values.size), "nonfinite_count": int(values.size-finite.size),
            "min": float(np.min(finite)) if finite.size else None,
            "max": float(np.max(finite)) if finite.size else None}


def state_summary(fr) -> dict:
    ids = np.asarray(fr.EltCrack, dtype=int)
    tip = np.asarray(fr.EltTip, dtype=int)
    closed = np.asarray(fr.closed, dtype=int)
    fields = {}
    for name in ("w", "wHist", "pNet", "pFluid"):
        value = getattr(fr, name, None)
        if value is not None:
            fields[name] = finite_range(np.asarray(value)[ids])
    return {"time_s": float(fr.time), "active_count": len(ids), "tip_count": len(tip),
            "closed_cell_ids": closed.tolist(), "channel_count": len(fr.EltChannel),
            "front_segment_count": len(fr.Ffront), "fields_on_crack": fields,
            "front_sha256": hashlib.sha256(np.asarray(fr.Ffront).tobytes()).hexdigest(),
            "tip_pressure": {name: finite_range(np.asarray(getattr(fr, name))[tip]) for name in ("pNet", "pFluid")},
            "fill_fraction": finite_range(fr.FillF),
            "whole_cell_volume_m3": float(np.sum(fr.w)*fr.mesh.EltArea)}


class RecoveryCapture:
    """Observe original guard calls once, preserving original result identities."""

    def __init__(self, module, output: Path, max_first: int = 3):
        if digest(Path(module.__file__)) != GUARD_SHA:
            raise RuntimeError("Unrecognized original guard; refuse observation")
        self.module, self.output, self.max_first = module, output, max_first
        output.mkdir(parents=True, exist_ok=False)
        self.old_factory = module.FrontStateGuard.wrap_attempt
        self.old_audit = module.audit_front_transition
        if self.old_factory.__module__ != module.__name__ or self.old_audit.__module__ != module.__name__:
            raise RuntimeError("Foreign observation already installed")
        self.counts = Counter()
        self.errors: list[dict] = []
        self.context = None
        self.events: list[dict] = []
        self.last_event = None
        self.installed = True

        @wraps(self.old_factory)
        def factory(guard, original):
            guarded = self.old_factory(guard, original)

            @wraps(guarded)
            def observed(*args, **kwargs):
                if self.context is not None:
                    raise RuntimeError("Unexpected nested attempt observation")
                previous = args[0] if args else kwargs["Frac"]
                dt = args[7] if len(args) > 7 else kwargs.get("timeStep")
                self.counts["attempts"] += 1
                # The original guard deep-copies the fracture before invoking PDE.
                # Retain the accepted reference and freeze only rejected endpoints.
                self.context = {"previous": previous, "dt": float(dt), "guard": guard,
                                "attempt": self.counts["attempts"], "events": [], "audit": None}
                row = {"attempt": self.counts["attempts"], "previous_time_s": float(previous.time), "dt_s": float(dt)}
                try:
                    result = guarded(*args, **kwargs)
                    row.update(status=int(result[0]), candidate_is_none=result[1] is None,
                               original_guard_audit=self.context["audit"])
                    if result[1] is not None:
                        self.safely("candidate_summary", lambda: row.update(candidate=state_summary(result[1])))
                    for event in self.context["events"]:
                        event.update(actual_guard_return_status=int(result[0]), actual_guard_candidate_is_none=result[1] is None)
                        self.safely("event_status", lambda e=event: write_json(Path(e["directory"])/"event.json", e))
                    return result
                except BaseException as error:
                    row["exception"] = {"type": type(error).__name__, "message": str(error)}
                    self.safely("exception_previous", lambda: self.save_fracture("exception_previous", previous))
                    raise
                finally:
                    self.safely("attempt_journal", lambda: self.append("attempts.jsonl", row))
                    self.context = None
            return observed

        @wraps(self.old_audit)
        def audit(previous, candidate, **kwargs):
            result = self.old_audit(previous, candidate, **kwargs)
            if self.context is not None:
                self.context["audit"] = result
            if not result["passed"]:
                self.counts["guard_rejections"] += 1
                self.safely("rejected_capture", lambda: self.capture_rejection(previous, candidate, result, kwargs))
            return result

        self.factory, self.audit = factory, audit
        module.FrontStateGuard.wrap_attempt = factory
        module.audit_front_transition = audit

    def safely(self, stage, action):
        try:
            return action()
        except Exception as error:
            self.errors.append({"stage": stage, "type": type(error).__name__, "message": str(error)})
            return None

    def append(self, filename, row):
        with (self.output/filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")

    def save_fracture(self, name, fr, directory=None):
        target = directory or self.output
        target.mkdir(parents=True, exist_ok=True)
        record = save_state(target, name, freeze_object(fr))
        record["scope"] = "All fracture/mesh attributes; readable evidence, not a complete executable restart checkpoint"
        return record

    def capture_rejection(self, previous, candidate, audit, audit_kwargs):
        ctx = self.context
        if ctx is None:
            raise RuntimeError("Rejection outside attempt context")
        prior = ctx["previous"]
        checks = {"width": bool(np.array_equal(prior.w, previous.width, equal_nan=True)),
                  "closed": bool(np.array_equal(np.unique(prior.closed), previous.closed)),
                  "crack": bool(np.array_equal(np.unique(prior.EltCrack), previous.crack)),
                  "time": float(prior.time) == previous.time_s}
        if not all(checks.values()):
            raise RuntimeError("Accepted input changed during attempted solve")
        directories = [self.output/"last_rejection"]
        if len(self.events) < self.max_first:
            directories.insert(0, self.output/f"rejection_{len(self.events)+1:03d}")
        for directory in directories:
            directory.mkdir(exist_ok=True)
            event = {"directory": str(directory), "attempt": ctx["attempt"], "dt_s": ctx["dt"],
                     "audit": audit, "audit_kwargs": audit_kwargs, "old_snapshot_checks": checks,
                     "previous": self.save_fracture("previous", prior, directory),
                     "candidate": self.save_fracture("candidate", candidate, directory),
                     "previous_summary": state_summary(prior), "candidate_summary": state_summary(candidate)}
            write_json(directory/"event.json", event)
            ctx["events"].append(event)
            if directory.name == "last_rejection": self.last_event = event
            else: self.events.append(event)

    def accepted_output(self, controller, fr, before_count):
        history = controller.output_history
        if history.journal_count == before_count:
            return
        row = {"output_index": history.journal_count, "branch_number": len(history.rollback_events),
               "rollback": history.last_update_was_rollback, "state": state_summary(fr)}
        self.append("accepted_pressure_front.jsonl", row)
        times = np.asarray(controller.config["snapshot_times_s"])
        if before_count == 0 or np.any(np.isclose(fr.time, times, rtol=0, atol=1e-7)):
            name = f"accepted_output_{history.journal_count:06d}"
            row["full_state"] = self.save_fracture(name, fr, self.output/"accepted_states")
            self.append("full_state_index.jsonl", row)

    def final_controller(self, controller):
        self.save_fracture("last_accepted_full", controller.fracture)
        write_json(self.output/"accepted_branch.json", {
            "history": controller.history, "journal": controller.output_history.report(),
            "final_state": state_summary(controller.fracture)})

    def report(self):
        return {"counts": dict(self.counts), "errors": self.errors, "first_rejections": len(self.events),
                "last_rejection_attempt": None if self.last_event is None else self.last_event["attempt"],
                "guard_sha256": GUARD_SHA, "installed": self.installed,
                "restartable": False, "numerical_changes": "None in observer; original guard and thresholds retained"}

    def uninstall(self):
        if not self.installed: return
        if self.module.FrontStateGuard.wrap_attempt is not self.factory or self.module.audit_front_transition is not self.audit:
            raise RuntimeError("Foreign hook replacement; refuse overwrite")
        self.module.FrontStateGuard.wrap_attempt = self.old_factory
        self.module.audit_front_transition = self.old_audit
        self.installed = False
