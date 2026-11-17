"""Keep frozen cellwise material arrays through stock material refreshes.

The pinned Controller calls MaterialProperties.remesh during checkpoint rollback
even if ordinary mesh changes are disabled. With no material callbacks, stock
remesh fills SigmaO, Kprime and Cprime from their first elements. This instance
wrapper calls that public method, then rebuilds all three fields from the same
geology provider at the requested mesh centers. K remains a local ribbon array;
no toughness callback, nonlocal toughness search, or vendor edit is introduced.

Sampling is checked before stock refresh, so out-of-coverage queries fail before
that method can homogenize the current arrays. New-mesh tests concern material
sampling only; this adapter does not validate fracture/fluid remapping itself.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import json
from pathlib import Path

import numpy as np

KPRIME_FACTOR = float(np.sqrt(32.0/np.pi))


def _require_array_toughness_path(material) -> None:
    if any(getattr(material, key) is not None for key in ("K1cFunc", "SigmaOFunc", "ClFunc")):
        raise ValueError("Cellwise refresh requires material callbacks to remain None")
    if material.inv_with_heter_K1c or material.anisotropic_K1c:
        raise ValueError("Cellwise refresh requires the stock local ribbon toughness-array flags")
    if any(getattr(material, key, [False])[0] for key in ("sizeDependentToughness", "velocityDependentToughness")):
        raise ValueError("Frozen-geology refresh does not support time-dependent toughness")


def _sample_fields(geology, mesh) -> dict[str, np.ndarray]:
    count = int(mesh.NumberOfElts)
    coordinates = np.asarray(mesh.CenterCoor, dtype=float)
    if count <= 0 or coordinates.shape != (count, 2) or not np.all(np.isfinite(coordinates)):
        raise ValueError("Material refresh requires finite mesh centers matching NumberOfElts")
    supplied = geology.vector_fields(coordinates[:, 0], coordinates[:, 1])
    fields = {}
    for key in ("stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"):
        values = np.array(supplied[key], dtype=float, copy=True)
        if values.shape != (count,) or not np.all(np.isfinite(values)):
            raise ValueError(f"Frozen-provider {key} must be a finite mesh-length vector")
        if key != "stress_pa" and np.any(values < 0):
            raise ValueError(f"Frozen-provider {key} cannot be negative")
        fields[key] = values
    return fields


class CellwiseMaterialAdapter:
    """Per-material public-refresh wrapper and actual refresh-call evidence."""

    def __init__(self, material, geology):
        _require_array_toughness_path(material)
        self.material = material
        self.geology = geology
        self.counts: Counter = Counter()
        self.events: list[dict] = []
        self._original = material.remesh
        self._had_instance_override = "remesh" in vars(material)
        self._original_instance_override = vars(material).get("remesh")
        self._installed = False

        @wraps(self._original)
        def remesh(mesh):
            self.counts["refresh_attempts"] += 1
            event = {"refresh_call": self.counts["refresh_attempts"], "completed": False,
                     "phase": "validate_array_path"}
            self.events.append(event)
            try:
                _require_array_toughness_path(self.material)
                event["phase"] = "sample_frozen_provider"
                fields = _sample_fields(self.geology, mesh)
                stress = fields["stress_pa"]
                toughness = fields["toughness_pa_sqrt_m"]
                carter = fields["carter_m_sqrt_s"]
                rebuilt = {"SigmaO": stress, "K1c": toughness, "Kprime": KPRIME_FACTOR*toughness,
                           "Cl": carter, "Cprime": 2.0*carter}
                event["mesh_cell_count"] = int(mesh.NumberOfElts)
                event["sampled_ranges"] = {key: [float(np.min(value)), float(np.max(value))]
                                           for key, value in rebuilt.items()}
                event["phase"] = "stock_refresh"
                self.counts["stock_refresh_calls"] += 1
                original_return = self._original(mesh)
                event["post_stock_field_audit"] = {}
                for key, expected in rebuilt.items():
                    stock_values = np.asarray(getattr(self.material, key))
                    same_shape = stock_values.shape == expected.shape
                    event["post_stock_field_audit"][key] = {
                        "shape_matches_requested_mesh": same_shape,
                        "mismatched_cell_count": int(np.count_nonzero(stock_values != expected)) if same_shape else None,
                    }
                event["phase"] = "restore_frozen_cellwise_fields"
                for key, values in rebuilt.items():
                    setattr(self.material, key, values)
                _require_array_toughness_path(self.material)
            except Exception as error:
                self.counts["failed_refreshes"] += 1
                event["error"] = {"type": type(error).__name__, "message": str(error)}
                raise
            self.counts["completed_refreshes"] += 1
            event.update(completed=True, phase="complete", local_ribbon_toughness_array_path=True)
            return original_return

        remesh.cellwise_material_adapter = self
        self._wrapper = remesh

    def install(self) -> None:
        if self._installed or hasattr(self.material.remesh, "cellwise_material_adapter"):
            raise RuntimeError("A cellwise material adapter is already installed")
        if self.material.remesh != self._original:
            raise RuntimeError("Material refresh changed before adapter installation")
        self.material.remesh = self._wrapper
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        if self.material.remesh is not self._wrapper:
            raise RuntimeError("Another material refresh hook replaced this adapter; refusing to overwrite it")
        if self._had_instance_override:
            self.material.remesh = self._original_instance_override
        else:
            del self.material.remesh
        self._installed = False

    def report(self) -> dict:
        return {
            "schema_version": 1,
            "hook": "MaterialProperties instance remesh(mesh)",
            "counts": {key: self.counts[key] for key in ("refresh_attempts", "stock_refresh_calls",
                                                         "completed_refreshes", "failed_refreshes")},
            "events": self.events,
            "sampling": "Same frozen provider object; requested Cartesian mesh centers; only explicitly declared provider coverage, no implicit extrapolation or random-field redraw.",
            "toughness_path": "K1cFunc=None; inv_with_heter_K1c=False; anisotropic_K1c=False; Kprime=sqrt(32/pi)*cellwise K1c.",
            "scope": "Rebuild SigmaO/K1c/Kprime/Cl/Cprime immediately after public stock material refresh, before subsequent PDE attempts. Other stock refresh behavior and original return value retained. No output, pressure, opening or fracture geometry repair.",
        }

    def export(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def install_cellwise_material_adapter(material, geology) -> CellwiseMaterialAdapter:
    """Install after all-array MaterialProperties construction, before Controller.run.

    Callers continue using ``material.remesh(mesh)``. Export evidence and uninstall
    in a runner finally block; do not attach this to the callback material path.
    """
    adapter = CellwiseMaterialAdapter(material, geology)
    adapter.install()
    return adapter
