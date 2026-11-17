"""Reject inconsistent stock time-step candidates without repairing their arrays.

Each attempt receives a deep copy of the previously accepted fracture. Stock
same-footprint/extended-front routines can mutate that input before returning
a failure or a subsequently rejected candidate; those changes stay local to
the attempt. Candidate fields and the original result tuple are not repaired.
Only fixed meshes are supported. Status 3 is the stock front-tracking failure:
Controller.advance_time_step rejects it and invokes its existing retry policy.
That policy initially reduces dt and may later also try larger dt. No geometry,
opening, constraint, numerical tolerance, or upstream source is changed here.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from functools import wraps
import importlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

RETRY_STATUS = 3
DEFAULT_APERTURE_TOLERANCE_M = 1e-10


def _json_float(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


@dataclass(frozen=True)
class FrontSnapshot:
    width: np.ndarray
    crack: np.ndarray
    closed: np.ndarray
    coordinates: np.ndarray | None
    mesh_signature: tuple
    cell_area: float
    time_s: float


def capture_front_state(fracture) -> FrontSnapshot:
    """Copy prior-state evidence before the attempted solver can mutate aliases."""
    mesh = fracture.mesh
    count = int(mesh.NumberOfElts)
    width = np.array(fracture.w, dtype=float, copy=True)
    if width.shape != (count,):
        raise ValueError("Opening vector does not match the mesh")

    def ids(values, label: str) -> np.ndarray:
        raw = np.asarray(values)
        if raw.ndim != 1 or not np.all(np.isfinite(raw)) or not np.all(raw == raw.astype(int)):
            raise ValueError(f"Invalid {label} cell IDs")
        result = np.unique(raw.astype(int))
        if np.any((result < 0) | (result >= count)):
            raise ValueError(f"Out-of-mesh {label} cell IDs")
        result.setflags(write=False)
        return result

    coordinates = getattr(mesh, "CenterCoor", None)
    if coordinates is not None:
        coordinates = np.array(coordinates, dtype=float, copy=True)
        if coordinates.shape != (count, 2):
            raise ValueError("Mesh coordinates do not match opening")
        coordinates.setflags(write=False)
    signature = (count, getattr(mesh, "nx", None), getattr(mesh, "ny", None),
                 getattr(mesh, "hx", None), getattr(mesh, "hy", None))
    area = float(getattr(mesh, "EltArea", 1.0))
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Cell area must be positive and finite")
    width.setflags(write=False)
    return FrontSnapshot(width, ids(fracture.EltCrack, "fracture"), ids(fracture.closed, "closed"),
                         coordinates, signature, area, float(fracture.time))


def audit_front_transition(previous, candidate, *, aperture_tolerance_m: float = DEFAULT_APERTURE_TOLERANCE_M) -> dict:
    """Audit storage loss and current-footprint consistency; never modify states.

    Losing an old closed cell from the *footprint* is a failure. Reopening a
    closed cell that remains in the footprint is allowed. Any nonzero old
    stored opening is protected; the tolerance applies only to the candidate's
    outside-footprint numerical residue and equals the existing validator's.
    """
    if not np.isfinite(aperture_tolerance_m) or aperture_tolerance_m < 0:
        raise ValueError("Aperture tolerance must be finite and nonnegative")
    old = previous if isinstance(previous, FrontSnapshot) else capture_front_state(previous)
    new = candidate if isinstance(candidate, FrontSnapshot) else capture_front_state(candidate)
    same_coordinates = ((old.coordinates is None and new.coordinates is None)
                        or (old.coordinates is not None and new.coordinates is not None
                            and np.array_equal(old.coordinates, new.coordinates)))
    missing = np.setdiff1d(old.crack, new.crack)
    lost_storage = missing[old.width[missing] != 0]
    lost_closed = np.setdiff1d(old.closed, new.crack)
    outside = np.ones(new.width.size, dtype=bool)
    outside[new.crack] = False
    outside_width = np.flatnonzero(outside & (np.abs(new.width) > aperture_tolerance_m))
    outside_closed = np.setdiff1d(new.closed, new.crack)
    checks = {
        "fixed_mesh": old.mesh_signature == new.mesh_signature and old.cell_area == new.cell_area and same_coordinates,
        "finite_previous_opening": bool(np.all(np.isfinite(old.width))),
        "finite_candidate_opening": bool(np.all(np.isfinite(new.width))),
        "previous_closed_inside_crack": bool(np.all(np.isin(old.closed, old.crack))),
        "no_lost_nonzero_storage_cells": lost_storage.size == 0,
        "no_lost_closed_footprint_cells": lost_closed.size == 0,
        "candidate_closed_inside_crack": outside_closed.size == 0,
        "candidate_no_opening_outside_crack": outside_width.size == 0,
    }

    def cells(state: FrontSnapshot, indices: np.ndarray) -> list[dict]:
        result = []
        for cell in indices:
            item = {"cell_id": int(cell), "opening_m": _json_float(state.width[cell]),
                    "closed": bool(cell in state.closed)}
            if state.coordinates is not None:
                item.update(x_m=_json_float(state.coordinates[cell, 0]), y_m=_json_float(state.coordinates[cell, 1]))
            result.append(item)
        return result

    return {"passed": bool(all(checks.values())), "checks": {key: bool(value) for key, value in checks.items()},
            "previous_time_s": _json_float(old.time_s), "candidate_time_s": _json_float(new.time_s),
            "lost_nonzero_storage_cell_count": int(lost_storage.size),
            "lost_closed_footprint_cell_count": int(lost_closed.size),
            "candidate_nonactive_opening_cell_count": int(outside_width.size),
            "candidate_nonactive_closed_cell_count": int(outside_closed.size),
            "lost_width_volume_m3": _json_float(np.sum(old.width[lost_storage])*old.cell_area),
            "candidate_nonactive_width_volume_m3": _json_float(np.sum(new.width[outside])*new.cell_area),
            "lost_storage_cells": cells(old, lost_storage), "lost_closed_cells": cells(old, lost_closed),
            "candidate_nonactive_cells": cells(new, np.union1d(outside_width, outside_closed))}


class FrontStateGuard:
    """Per-run counters and rejection evidence for a stock one-step wrapper."""

    def __init__(self, *, aperture_tolerance_m: float = DEFAULT_APERTURE_TOLERANCE_M):
        if not np.isfinite(aperture_tolerance_m) or aperture_tolerance_m < 0:
            raise ValueError("Aperture tolerance must be finite and nonnegative")
        self.aperture_tolerance_m = float(aperture_tolerance_m)
        self.counts: Counter = Counter()
        self.failed_checks: Counter = Counter()
        self.rejections: list[dict] = []
        self._module = self._original = self._installed_wrapper = None

    def wrap_attempt(self, original: Callable) -> Callable:
        """Isolate attempted input; preserve original non-success/success tuples.

        Only the fracture argument is copied. The elasticity operator, material,
        fluid, injection, simulation and performance objects retain their stock
        identities. A failed/rejected attempt cannot alter the controller's
        accepted fracture, including its mesh and nested arrays.
        """
        @wraps(original)
        def guarded(*args, **kwargs):
            self.counts["attempt_calls"] += 1
            previous = args[0] if args else kwargs["Frac"]
            dt = args[7] if len(args) > 7 else kwargs.get("timeStep")
            try:
                snapshot = capture_front_state(previous)
            except (AttributeError, TypeError, ValueError) as error:
                self._reject({"passed": False, "checks": {"valid_previous_state": False}, "audit_error": str(error)}, dt)
                return RETRY_STATUS, None
            attempt_previous = copy.deepcopy(previous)
            self.counts["isolated_attempt_inputs"] += 1
            if args:
                attempt_args = (attempt_previous, *args[1:])
                result = original(*attempt_args, **kwargs)
            else:
                attempt_kwargs = dict(kwargs)
                attempt_kwargs["Frac"] = attempt_previous
                result = original(**attempt_kwargs)
            if result[0] != 1:
                self.counts["upstream_non_success_returns"] += 1
                return result
            self.counts["successful_candidates"] += 1
            try:
                audit = audit_front_transition(snapshot, result[1], aperture_tolerance_m=self.aperture_tolerance_m)
            except (AttributeError, TypeError, ValueError) as error:
                audit = {"passed": False, "checks": {"valid_candidate_state": False}, "audit_error": str(error)}
            if not audit["passed"]:
                self._reject(audit, dt)
                return RETRY_STATUS, None
            self.counts["accepted_candidates"] += 1
            return result

        guarded.front_state_guard = self
        return guarded

    def _reject(self, audit: dict, dt) -> None:
        self.counts["rejected_candidates"] += 1
        self.failed_checks.update(key for key, passed in audit["checks"].items() if not passed)
        self.rejections.append({"attempt_number": self.counts["attempt_calls"],
                                "time_step_s": None if dt is None else _json_float(dt),
                                "returned_stock_status": RETRY_STATUS, "audit": audit})

    def report(self) -> dict:
        return {"schema_version": 2, "hook": "pyfrac.controller.attempt_time_step",
                "retry_status": RETRY_STATUS, "aperture_tolerance_m": self.aperture_tolerance_m,
                "counts": {key: self.counts[key] for key in ("attempt_calls", "upstream_non_success_returns",
                    "successful_candidates", "accepted_candidates", "rejected_candidates",
                    "isolated_attempt_inputs")},
                "failed_check_counts": dict(self.failed_checks), "rejections": self.rejections,
                "attempt_input_isolation": {
                    "method": "copy.deepcopy(previous_fracture) before each stock attempt",
                    "accepted_fracture_mutation_isolated": True,
                    "other_solver_arguments_copied": False,
                    "successful_result_tuple_and_candidate_identity_preserved": True,
                    "scope": "Protects the accepted fracture object and its nested data. Shared elasticity/material/simulation/performance arguments retain stock mutation semantics; no PDE convergence or footprint monotonicity is guaranteed.",
                },
                "scope": "Fixed-grid candidate audit/rejection with an isolated fracture input per attempt. No candidate arrays or geometry repaired. Original stock retry policy retained; initial retries reduce dt, later retries may increase dt. Completion is not guaranteed."}

    def export(self, path: Path | str) -> None:
        """Call from runner finally/accepted output to persist real rejection evidence."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def uninstall(self) -> None:
        if self._module is None:
            return
        if self._module.attempt_time_step is not self._installed_wrapper:
            raise RuntimeError("Another hook replaced the guarded function; refusing to overwrite it")
        self._module.attempt_time_step = self._original
        self._module = self._original = self._installed_wrapper = None


def install_front_state_guard(*, aperture_tolerance_m: float = DEFAULT_APERTURE_TOLERANCE_M) -> FrontStateGuard:
    """Install before Controller.run; export and uninstall in runner finally."""
    from bootstrap import load_solver

    load_solver()
    module = importlib.import_module("pyfrac.controller")
    if hasattr(module.attempt_time_step, "front_state_guard"):
        raise RuntimeError("A front-state guard is already installed; uninstall before starting another case")
    guard = FrontStateGuard(aperture_tolerance_m=aperture_tolerance_m)
    guard._module, guard._original = module, module.attempt_time_step
    guard._installed_wrapper = guard.wrap_attempt(module.attempt_time_step)
    module.attempt_time_step = guard._installed_wrapper
    return guard
