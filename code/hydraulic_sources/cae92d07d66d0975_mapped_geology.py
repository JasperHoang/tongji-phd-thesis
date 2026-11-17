"""An explicitly new layer stack with affine-mapped archived correlated fields.

The Notebook31 sources stay pinned. Mapping residuals/multipliers onto different
layers is a synthetic mechanism experiment, not the original geological case.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from geology import FrozenGeology, STRESS_RESIDUAL_SD_PA
from mesh_config import depth_reference


class MappedLayerGeology:
    def __init__(self, config: dict, config_path: Path | str | None = None):
        self.config = deepcopy(config)
        self.settings = deepcopy(config["geology"])
        self.layers = deepcopy(config["layers"])
        self.injection_depth_m = float(config["injection_depth_m"])
        self.depth_reference_m = depth_reference(config)
        # Reuse the strict layer validation; no archive is attached to this new baseline.
        baseline_config = deepcopy(config)
        baseline_config["geology"] = {"mode": "layered"}
        self.baseline = FrozenGeology(baseline_config)
        base = Path(config_path).resolve().parent if config_path is not None else Path.cwd()
        source_path = Path(self.settings["source_config"])
        self.source_path = source_path.resolve() if source_path.is_absolute() else (base/source_path).resolve()
        payload = self.source_path.read_bytes()
        self.source_config_sha256 = hashlib.sha256(payload).hexdigest()
        source_config = json.loads(payload.decode("utf-8-sig"))
        if source_config["geology"].get("mode") != "stress_toughness_2d":
            raise ValueError("Mapped source must contain both pinned stress and toughness fields")
        self.source = FrozenGeology(source_config, self.source_path)
        self.x_scale = float(self.settings.get("x_scale", 1.0))
        self.depth_scale = float(self.settings["depth_scale"])
        self.depth_reference = float(self.settings["depth_reference_m"])
        self.source_depth_reference = float(self.settings["source_depth_reference_m"])
        self.stress_scale = float(self.settings.get("stress_residual_scale", 1.0))
        self.k_exponent = float(self.settings.get("toughness_multiplier_exponent", 1.0))
        values = [self.x_scale, self.depth_scale, self.depth_reference,
                  self.source_depth_reference, self.stress_scale, self.k_exponent]
        if not np.all(np.isfinite(values)) or min(self.x_scale, self.depth_scale) <= 0 or min(self.stress_scale, self.k_exponent) < 0:
            raise ValueError("Affine scales must be positive and field contrast controls nonnegative")
        self.mirror_x = self.settings.get("mirror_x", False)
        if not isinstance(self.mirror_x, bool):
            raise ValueError("mirror_x must be boolean")

    def vector_fields(self, x: ArrayLike, y: ArrayLike) -> dict:
        bx = self.baseline.vector_fields(x, y)
        depth = bx["depth_m"]
        x_array = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))[0]
        source_x = self.x_scale * (-x_array if self.mirror_x else x_array)
        source_depth = self.source_depth_reference + self.depth_scale*(depth-self.depth_reference)
        source_y = self.source.depth_reference_m-source_depth
        archived = self.source.vector_fields(source_x, source_y)
        residual = self.stress_scale * archived["stress_residual_pa"]
        multiplier = archived["toughness_multiplier"] ** self.k_exponent
        return {
            "depth_m": depth, "archive_query_x_m": source_x,
            "archive_query_depth_m": source_depth,
            "stress_pa": bx["stress_pa"]+residual,
            "stress_residual_pa": residual,
            "toughness_pa_sqrt_m": bx["toughness_pa_sqrt_m"]*multiplier,
            "toughness_multiplier": multiplier,
            "carter_m_sqrt_s": bx["carter_m_sqrt_s"],
        }

    def stress(self, x: float, y: float) -> float:
        return float(self.vector_fields(x,y)["stress_pa"])

    def toughness(self, x: float, y: float, alpha: float = 0.0) -> float:
        return float(self.vector_fields(x,y)["toughness_pa_sqrt_m"])

    def leakoff(self, x: float, y: float) -> float:
        return float(self.baseline.vector_fields(x,y)["carter_m_sqrt_s"])

    def assert_coverage(self, xmin: float, xmax: float, zmin: float, zmax: float) -> None:
        if not np.all(np.isfinite([xmin,xmax,zmin,zmax])) or xmin > xmax or zmin > zmax:
            raise ValueError("Invalid coverage rectangle")
        self.vector_fields(np.array([xmin,xmax]), self.depth_reference_m-np.array([zmin,zmax]))

    def metadata(self) -> dict:
        original = self.source.metadata()
        return {
            "provider": "mapped_notebook31", "mode": "new_layer_stack_with_mapped_2d_fields",
            "depth_reference_m": self.depth_reference_m,
            "coordinate_rule": "depth_m = depth_reference_m - PyFrac_y_m",
            "source_files": original["source_files"],
            "source_config_path": str(self.source_path),
            "source_config_sha256": self.source_config_sha256,
            "source_archive_coordinates": original["archive_coordinates"],
            "mapping": {
                "x_rule": "source_x = x_scale * x (negated for mirror_x)",
                "depth_rule": "source_depth = source_depth_reference + depth_scale*(depth-depth_reference)",
                "x_scale": self.x_scale, "depth_scale": self.depth_scale,
                "depth_reference_m": self.depth_reference,
                "source_depth_reference_m": self.source_depth_reference,
                "mirror_x": self.mirror_x,
            },
            "contrast": {"stress_residual_scale": self.stress_scale,
                         "stress_sd_parameter_pa": STRESS_RESIDUAL_SD_PA*self.stress_scale,
                         "toughness_multiplier_exponent": self.k_exponent},
            "latent_correlation_scales_m": {"horizontal": 8/self.x_scale, "vertical": 1.5/self.depth_scale},
            "layer_interface_rule": original["layer_interface_rule"],
            "interpolation": "Pinned source bilinear residual/positive multiplier; exact new layer baselines; no extrapolation.",
            "uniform_elasticity": {"young_modulus_pa": self.config["young_modulus_pa"],
                                   "poisson_ratio": self.config["poisson_ratio"], "archived_E_nu_used_in_solver": False},
            "scope": "New synthetic three-reservoir/two-interlayer mechanism case; mapped archived correlated fields, not original Notebook31 stratigraphy or field calibration. No geometrical shape is prescribed.",
        }
