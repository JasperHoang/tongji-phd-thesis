"""Set public retry controls in the real child; retain the native method."""
from __future__ import annotations

from functools import wraps
import hashlib
import inspect
import json
from pathlib import Path


class RetrySettings:
    def __init__(self, output: Path, controller_class=None):
        if controller_class is None:
            from pyfrac.controller import Controller
            controller_class = Controller
        self.controller_class = controller_class
        self.output = Path(output)
        self.original = controller_class.advance_time_step
        self.installed = None
        self.calls = 0
        self.first_values = None
        self.last_values = None
        self.report_path = self.output.parent / "actual_retry_settings.json"
        source = Path(inspect.getsourcefile(self.original)).resolve()
        self.source_identity = {
            "path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "method": self.original.__qualname__,
        }

    def write_report(self, *, installed: bool) -> None:
        report = {
            "numerical_variant": "native_implicit_v11_deep_retry24_factor08",
            "installed": installed, "observed_advance_calls": self.calls,
            "actual_child_controls_observed": self.calls > 0,
            "first_call": self.first_values, "last_call": self.last_values,
            "original_advance_time_step": self.source_identity,
            "original_method_called_unchanged": True,
            "PDE_function_changed": False, "guard_changed": False,
            "scheduler_changed": False, "pressure_or_width_tolerance_changed": False,
            "stock_rollback_counters_changed": False,
            "note": "Only public maxReattempts=24 and reAttemptFactor=0.8 are set immediately before native Controller.advance_time_step. A candidate numerical retry policy, not validated physics.",
        }
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.report_path)

    def install(self):
        hook = self
        original = self.original

        @wraps(original)
        def advance(controller, *args, **kwargs):
            previous = {
                "maxReattempts": int(controller.sim_prop.maxReattempts),
                "reAttemptFactor": float(controller.sim_prop.reAttemptFactor),
            }
            controller.sim_prop.maxReattempts = 24
            controller.sim_prop.reAttemptFactor = .8
            hook.calls += 1
            fracture = args[0] if args else kwargs.get("Frac")
            step = args[2] if len(args) >= 3 else kwargs.get("timeStep")
            values = {
                "before": previous,
                "actual_maxReattempts": int(controller.sim_prop.maxReattempts),
                "actual_reAttemptFactor": float(controller.sim_prop.reAttemptFactor),
                "old_time_s": float(fracture.time), "proposed_dt_s": float(step),
            }
            if hook.first_values is None:
                hook.first_values = values
            hook.last_values = values
            hook.write_report(installed=True)
            return original(controller, *args, **kwargs)

        self.installed = advance
        self.controller_class.advance_time_step = advance
        self.write_report(installed=True)
        return self

    def uninstall(self):
        if self.installed is None:
            return
        if self.controller_class.advance_time_step is not self.installed:
            raise RuntimeError("Retry method was changed by another adapter; refusing overwrite")
        self.controller_class.advance_time_step = self.original
        self.installed = None
        self.write_report(installed=False)


def install_retry_settings(output: Path):
    return RetrySettings(output).install()
