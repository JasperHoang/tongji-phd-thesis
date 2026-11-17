"""Transparent evidence of the actual implicit dispatcher calls; no PDE changes."""
from __future__ import annotations

from functools import wraps
import hashlib
import importlib
import json
import marshal
import math
from pathlib import Path
import time


PHASES = {"injection_same_footprint": (0, 3, 8), "injection_extended_footprint": (1, 4, 9)}


def function_evidence(function):
    code = getattr(function, "__code__", None)
    source = Path(code.co_filename).resolve() if code is not None else None
    return {"module": getattr(function, "__module__", None),
            "qualname": getattr(function, "__qualname__", None),
            "code_filename": str(source) if source else None,
            "code_sha256": hashlib.sha256(marshal.dumps(code)).hexdigest() if code is not None else None,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source and source.is_file() else None,
            "has_wrapped_attribute": hasattr(function, "__wrapped__")}


def snapshot_aliases():
    dispatch = importlib.import_module("pyfrac.time_step.ts_solution")
    result = {name: function_evidence(getattr(dispatch, name)) for name in ("attempt_time_step", *PHASES)}
    for name, module_name in (("injection_same_footprint", "pyfrac.time_step.ts_implicit_front.inj_same_footprint"),
                              ("injection_extended_footprint", "pyfrac.time_step.ts_implicit_front.inj_extended_footprint")):
        defining = importlib.import_module(module_name)
        result[name]["dispatcher_matches_defining_alias"] = getattr(dispatch, name) is getattr(defining, name)
        result[name]["defining_alias"] = function_evidence(getattr(defining, name))
    return result


def _finite(value):
    value = float(value)
    if math.isfinite(value):
        return value
    return {"__nonfinite_float__": "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"}


class ImplicitPhaseObserver:
    def __init__(self, output_dir, dispatch=None):
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=False)
        self.dispatch = dispatch if dispatch is not None else importlib.import_module("pyfrac.time_step.ts_solution")
        self.bindings = []
        self.counts = {name: 0 for name in PHASES}
        self.records = 0
        self.installed = False
        self.restored = False
        self.before = {name: function_evidence(getattr(self.dispatch, name)) for name in PHASES}

    def _record(self, value):
        with (self.output / "calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        self.records += 1

    def _wrap(self, name, original):
        old_pos, dt_pos, sim_pos = PHASES[name]

        @wraps(original)
        def observed(*args, **kwargs):
            old = args[old_pos] if len(args) > old_pos else kwargs["Fr_lstTmStp"]
            dt = args[dt_pos] if len(args) > dt_pos else kwargs["timeStep"]
            sim = args[sim_pos] if len(args) > sim_pos else kwargs["sim_properties"]
            if sim.frontAdvancing != "implicit":
                raise ValueError("Implicit phase observer received another advancing scheme")
            self.counts[name] += 1
            row = {"phase": name, "phase_call": self.counts[name], "old_time_s": _finite(old.time),
                   "dt_s": _finite(dt), "scheme": sim.frontAdvancing, "arguments_unchanged": True}
            start = time.perf_counter()
            primary = None
            try:
                result = original(*args, **kwargs)
                row.update(status=int(result[0]), candidate_is_none=result[1] is None)
                if result[1] is not None:
                    row["returned_time_s"] = _finite(result[1].time)
                return result
            except BaseException as error:
                primary = error
                row["exception"] = {"type": type(error).__name__, "message": str(error)}
                raise
            finally:
                row["wall_s"] = time.perf_counter() - start
                try:
                    self._record(row)
                except BaseException as diagnostic:
                    if primary is None:
                        raise
                    primary.add_note(f"Implicit phase evidence write also failed: {type(diagnostic).__name__}: {diagnostic}")
        return observed

    def install(self):
        if self.installed or self.bindings:
            raise RuntimeError("Phase observer already installed")
        try:
            for name in PHASES:
                original = getattr(self.dispatch, name)
                replacement = self._wrap(name, original)
                setattr(self.dispatch, name, replacement)
                self.bindings.append((name, original, replacement))
            self.installed = True
            self._write_report()
        except BaseException as error:
            try:
                self.uninstall()
            except BaseException as cleanup:
                error.add_note(f"Phase observer cleanup also failed: {cleanup}")
            raise
        return self

    def _write_report(self):
        (self.output / "report.json").write_text(json.dumps(self.report(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def report(self):
        return {"observational_only": True, "installed": self.installed, "original_aliases_restored": self.restored,
                "counts": dict(self.counts), "records_written": self.records,
                "wrapped_actual_aliases": self.before,
                "scope": "Dispatcher phase calls after candidate installation. Arguments, return tuple and state identity are unchanged; no physical update or acceptance decision."}

    def uninstall(self):
        if any(getattr(self.dispatch, name) is not replacement for name, _, replacement in self.bindings):
            raise RuntimeError("Foreign phase alias; refusing to overwrite")
        for name, original, _ in reversed(self.bindings):
            setattr(self.dispatch, name, original)
        self.bindings = []
        self.installed = False
        self.restored = True
        self._write_report()
