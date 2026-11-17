"""Stable *area-only* rectangular half-plane integral for the implicit extended front.

The returned A integral is geometric area in m^2. K/M/U and every other
function are delegated to the captured original callable without alteration.
Installation is local to ts_implicit_front.inj_extended_footprint, after initialization.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

VOLUME_SHA256 = "a1fc630064158367ec700ffec7a45fa526a8b9df84089b15cf2636dd861c32c6"
ALIAS = "pyfrac.time_step.ts_implicit_front.inj_extended_footprint.Integral_over_cell"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode("ascii"))
    h.update(str(value.shape).encode("ascii"))
    h.update(value.tobytes())
    return h.hexdigest()


def rectangle_area(l, alpha, hx, hy):
    """Area of {0<=x<=hx, 0<=y<=hy, x*cos(alpha)+y*sin(alpha)<=l}.

    The CDF of two uniforms has triangular tails and a linear middle. This
    avoids subtraction of four large triangle integrals near the axes. Only
    a *true zero* projected side uses the one-dimensional branch. No geometric
    fill fractions, angle cutoffs, alpha mutation or output clipping are used.
    """
    distances = np.asarray(l, dtype=np.float64)
    angles = np.asarray(alpha, dtype=np.float64)
    hx, hy = float(hx), float(hy)
    if distances.ndim != 1 or angles.shape != distances.shape:
        raise ValueError("A requires matching one-dimensional l and alpha arrays")
    if not np.all(np.isfinite(distances)) or not np.all(np.isfinite(angles)):
        raise ValueError("A requires finite l and alpha")
    if np.any(angles < 0) or np.any(angles > np.pi / 2):
        raise ValueError("A requires first-quadrant alpha in [0, pi/2]")
    if not np.isfinite(hx) or not np.isfinite(hy) or hx <= 0 or hy <= 0:
        raise ValueError("A requires finite positive mesh dimensions")
    area = hx * hy
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Cell area must be representable as positive float64")
    x, y = hx * np.cos(angles), hy * np.sin(angles)
    a, b = np.minimum(x, y), np.maximum(x, y)
    extent = a + b
    if not np.all(np.isfinite(extent)):
        raise ValueError("Projected rectangle extent is not representable")
    result = np.zeros_like(distances)
    full = distances >= extent
    result[full] = 1.0
    interior = (distances > 0) & ~full
    axis = interior & (a == 0)
    result[axis] = distances[axis] / b[axis]
    lower = interior & (a > 0) & (distances <= a)
    # Ratios avoid forming the potentially small product a*b.
    result[lower] = .5 * (distances[lower] / a[lower]) * (distances[lower] / b[lower])
    middle = interior & (a > 0) & (distances > a) & (distances <= b)
    result[middle] = (distances[middle] - .5 * a[middle]) / b[middle]
    upper = interior & (a > 0) & (distances > b)
    tail = extent[upper] - distances[upper]
    result[upper] = 1 - .5 * (tail / a[upper]) * (tail / b[upper])
    return area * result


class StableAreaAdapter:
    """Install on one module; direct construction is also the offline test seam."""

    def __init__(self, module, original, output_dir, metadata):
        if module.Integral_over_cell is not original:
            raise RuntimeError("Area alias changed before installation")
        self.module, self.original = module, original
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata)
        self.signature = inspect.signature(original)
        self.counts = Counter()
        self.regimes = Counter()
        self.chain = hashlib.sha256()
        self.first = []
        self.latest = None
        self.errors = []
        self.installed = False
        self.restored_exact_identity = False

        @wraps(original)
        def wrapped(*args, **kwargs):
            function = args[4] if len(args) > 4 else kwargs.get("function")
            is_area = isinstance(function, str) and function == "A"
            self.counts["all_calls"] += 1
            self.regimes[function if isinstance(function, str) else "<non-string>"] += 1
            if not is_area:
                self.counts["delegated_calls"] += 1
                try:
                    result = original(*args, **kwargs)
                except BaseException:
                    self.counts["delegated_exceptions"] += 1
                    self._safe_record({"kind": "delegated_exception", "function": str(function)})
                    raise
                self._safe_record({"kind": "delegated_return", "function": str(function)})
                return result
            self.counts["A_calls"] += 1
            try:
                bound = self.signature.bind(*args, **kwargs)
                p = bound.arguments
                ids = np.asarray(p["EltTip"])
                lengths = np.asarray(p["l"])
                if ids.ndim != 1 or ids.shape != lengths.shape:
                    raise ValueError("A requires one EltTip ID per l/alpha entry")
                result = rectangle_area(p["l"], p["alpha"], p["mesh"].hx, p["mesh"].hy)
            except BaseException:
                self.counts["A_exceptions"] += 1
                self._safe_record({"kind": "A_exception"})
                raise
            self.counts["A_cells"] += int(result.size)
            # Only geometry arrays are hashed. No C matrix or whole fracture copy.
            try:
                event = {"kind": "A_return", "cells": int(result.size),
                         "ids_sha256": array_digest(ids), "l_sha256": array_digest(p["l"]),
                         "alpha_sha256": array_digest(p["alpha"]), "area_sha256": array_digest(result),
                         "hx": float(p["mesh"].hx), "hy": float(p["mesh"].hy),
                         "min_area_m2": float(result.min()) if result.size else None,
                         "max_area_m2": float(result.max()) if result.size else None}
                self._safe_record(event)
            except Exception as exc:
                self.errors.append(f"A evidence: {type(exc).__name__}: {exc}")
            return result

        self.wrapper = wrapped
        module.Integral_over_cell = wrapped
        self.installed = True
        try:
            self._write_report()
        except BaseException:
            module.Integral_over_cell = original
            self.installed = False
            raise

    def _safe_record(self, event):
        """Evidence failure must not replace a solver return or exception."""
        try:
            event = dict(event, call=self.counts["all_calls"])
            self.chain.update(json.dumps(event, sort_keys=True, allow_nan=False).encode("utf8") + b"\n")
            if event["kind"].startswith("A_"):
                if len(self.first) < 3:
                    self.first.append(event)
                self.latest = event
            # At most three initial records and one latest record are retained.
            if event["kind"].startswith("A_") or self.counts["all_calls"] % 32 == 0:
                self._write_report()
        except Exception as exc:
            self.errors.append(f"evidence: {type(exc).__name__}: {exc}")

    def _write_report(self):
        report = {"alias": ALIAS, "source": self.metadata,
                  "adapter_sha256": digest(__file__), "installed": self.installed,
                  "restored_exact_identity": self.restored_exact_identity,
                  "counts": dict(self.counts), "regimes": dict(self.regimes),
                  "call_chain_sha256": self.chain.hexdigest(),
                  "first_A_events": self.first, "latest_A_event": self.latest,
                  "errors": self.errors,
                  "changed_function": "A only", "angle_threshold": None,
                  "uses_polygon_fill": False, "changes_alpha_or_l": False,
                  "independent_fill_audit_tolerance": 1e-9}
        (self.output_dir / "stable_area_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")

    def uninstall(self):
        if not self.installed:
            return
        if self.module.Integral_over_cell is not self.wrapper:
            raise RuntimeError("Area alias replaced after install; refusing to overwrite another adapter")
        self.module.Integral_over_cell = self.original
        self.installed = False
        self.restored_exact_identity = self.module.Integral_over_cell is self.original
        self._write_report()


def install_stable_area(output_dir):
    """Call within Controller.run; affects implicit extended runtime, not initialization."""
    vendor = importlib.import_module("pyfrac.tip.volume_integral")
    extended = importlib.import_module("pyfrac.time_step.ts_implicit_front.inj_extended_footprint")
    path = Path(vendor.__file__).resolve()
    actual_sha = digest(path)
    if actual_sha != VOLUME_SHA256:
        raise RuntimeError(f"Unrecognized volume_integral source SHA256: {actual_sha}")
    if extended.Integral_over_cell is not vendor.Integral_over_cell:
        raise RuntimeError("Implicit extended Integral_over_cell is not the pinned original; refusing ambiguous hook")
    return StableAreaAdapter(extended, extended.Integral_over_cell, output_dir,
                             {"path": str(path), "expected_sha256": VOLUME_SHA256,
                              "actual_sha256": actual_sha, "pinned_verified": True})
