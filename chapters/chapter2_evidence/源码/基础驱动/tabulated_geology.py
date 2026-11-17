"""Pinned tabulated background plus exact layer offsets on a fixed depth grid.

The table contains a continuous background, not a blurred total layered stress.
Layer jumps are added after interpolation. Values are never extrapolated.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from geology import FrozenGeology
from mesh_config import depth_reference


class TabulatedLayerGeology:
    def __init__(self, config: dict, config_path: Path | str | None = None):
        self.config = deepcopy(config)
        self.settings = deepcopy(config["geology"])
        base_config = deepcopy(config)
        base_config["geology"] = {"mode": "layered"}
        self.baseline = FrozenGeology(base_config)
        self.depth_reference_m = depth_reference(config)
        path = Path(self.settings["field_file"])
        base = Path(config_path).resolve().parent if config_path else Path.cwd()
        self.path = (path if path.is_absolute() else base / path).resolve()
        payload = self.path.read_bytes()
        self.digest = hashlib.sha256(payload).hexdigest()
        if self.digest != self.settings["field_sha256"]:
            raise ValueError("Tabulated geology SHA256 differs from the declared frozen field")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            self.x = np.array(archive["x_m"], dtype=float)
            self.z = np.array(archive["depth_m"], dtype=float)
            background = np.array(archive["stress_background_pa"], dtype=float)
        for axis in (self.x, self.z):
            if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0):
                raise ValueError("Tabulated axes must be finite, one dimensional and increasing")
        if background.shape != (len(self.z), len(self.x)) or not np.all(np.isfinite(background)):
            raise ValueError("Tabulated stress must be finite with shape [depth, x]")
        self.reference = np.asarray([row["stress_background_reference_pa"] for row in config["layers"]], dtype=float)
        if not np.all(np.isfinite(self.reference)):
            raise ValueError("Layer background reference stresses must be finite")
        for value in (self.x, self.z, background, self.reference):
            value.setflags(write=False)
        self.interpolator = RegularGridInterpolator((self.z, self.x), background, bounds_error=True)

    def vector_fields(self, x, y) -> dict:
        fields = self.baseline.vector_fields(x, y)
        depth = fields["depth_m"]
        query_x = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))[0]
        background = self.interpolator(np.column_stack((depth.ravel(), query_x.ravel()))).reshape(depth.shape)
        index = self.baseline._layer_index(depth)
        correction = background - self.reference[index]
        fields["stress_pa"] = fields["stress_pa"] + correction
        fields["stress_residual_pa"] = correction
        return fields

    def stress(self, x: float, y: float) -> float:
        return float(self.vector_fields(x, y)["stress_pa"])

    def toughness(self, x: float, y: float, alpha: float = 0.0) -> float:
        return float(self.vector_fields(x, y)["toughness_pa_sqrt_m"])

    def leakoff(self, x: float, y: float) -> float:
        return float(self.vector_fields(x, y)["carter_m_sqrt_s"])

    def assert_coverage(self, xmin: float, xmax: float, zmin: float, zmax: float) -> None:
        if not np.all(np.isfinite([xmin, xmax, zmin, zmax])) or xmin > xmax or zmin > zmax:
            raise ValueError("Invalid coverage rectangle")
        self.vector_fields([xmin, xmax], self.depth_reference_m - np.array([zmin, zmax]))

    def metadata(self) -> dict:
        return {
            "provider": "tabulated_layered", "mode": "logging_constrained_conditional_scenario",
            "source_files": [{"path": str(self.path), "sha256": self.digest}],
            "coordinates": {"x_m": [float(self.x[0]), float(self.x[-1])],
                            "relative_depth_m": [float(self.z[0]), float(self.z[-1])],
                            "depth_reference_m": self.depth_reference_m,
                            "rule": "relative_depth_m = fixed mesh.depth_reference_m - PyFrac_y_m"},
            "stress_rule": "layer.stress_pa + bilinear(background) - layer.stress_background_reference_pa",
            "interpolation": "Background only; sharp layer offsets applied after interpolation; no extrapolation.",
            "units": {"coordinates": "m", "stress": "Pa", "toughness": "Pa sqrt(m)", "carter": "m/sqrt(s)"},
            "uniform_elasticity": {"young_modulus_pa": self.config["young_modulus_pa"],
                                   "poisson_ratio": self.config["poisson_ratio"]},
            "scenario_assumptions": deepcopy(self.settings.get("scenario_assumptions", {})),
            "source_proxy_approved_for_solver": False,
            "scope": "Conditional exploratory simulation authorized by user; not field calibration or source-data approval.",
        }
