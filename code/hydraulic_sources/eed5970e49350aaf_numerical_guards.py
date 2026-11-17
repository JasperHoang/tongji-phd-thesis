"""Interpolation support and additional physical-admissibility rejection.

No accepted geometry, pressure, or width is edited. One neighboring center ring
is included in the existing FMM domain so bilinear edge interpolation is defined.
"""
from __future__ import annotations

from functools import wraps
import importlib
import json
from pathlib import Path
import numpy as np


class NumericalGuards:
    def __init__(self, output: Path):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.bindings = []
        self.rejections = 0
        self.minimum_pressure_pa = 0.0

    def install(self) -> "NumericalGuards":
        utils = importlib.import_module("pyfrac.level_set.level_set_utils")
        original_region = utils.get_front_region

        @wraps(original_region)
        def supported_region(mesh, ribbon, seeds):
            region = original_region(mesh, ribbon, seeds)
            return np.union1d(region, mesh.NeiElements[region].ravel())

        for module_name in ("pyfrac.level_set.level_set_utils", "pyfrac.time_step.ts_toughess_direction_loop",
                            "pyfrac.time_step.ts_solution"):
            mod = importlib.import_module(module_name)
            if mod.get_front_region is not original_region:
                raise RuntimeError("Unexpected FMM region alias")
            self.bindings.append((mod, "get_front_region", original_region, supported_region))
            mod.get_front_region = supported_region
        controller = importlib.import_module("pyfrac.controller")
        attempt = controller.attempt_time_step
        guard = self

        @wraps(attempt)
        def admissible_attempt(*args, **kwargs):
            status, candidate = attempt(*args, **kwargs)
            if status == 1 and candidate is not None:
                values = np.asarray(candidate.pFluid)[candidate.EltCrack]
                minimum = guard.minimum_pressure_pa-.01 if guard.minimum_pressure_pa else 0.
                if not np.all(np.isfinite(values)) or np.any(values < minimum):
                    guard.rejections += 1
                    row = {"old_time_s":float(args[0].time),"candidate_time_s":float(candidate.time),
                        "min_fluid_pressure_pa":float(np.nanmin(values)),
                        "negative_count":int(np.count_nonzero(values < 0.)),
                        "minimum_accepted_pressure_pa":guard.minimum_pressure_pa,
                        "candidate_rejected":True,"pressure_clipped":False}
                    with (guard.output / "pressure_rejections.jsonl").open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps(row,allow_nan=False)+"\n")
                    return 5, None
            return status, candidate

        self.bindings.append((controller,"attempt_time_step",attempt,admissible_attempt))
        controller.attempt_time_step = admissible_attempt
        return self

    def uninstall(self) -> None:
        for module,name,original,installed in reversed(self.bindings):
            if getattr(module,name) is not installed:
                raise RuntimeError("Foreign numerical guard binding")
            setattr(module,name,original)
        self.bindings.clear()
