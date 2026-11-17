"""Sample the pinned Notebook31 geology without regenerating its random fields.

PyFrac's y coordinate increases upward; depth = depth_reference_m - y.
Exact layer constants are combined with bilinear interpolation of the archived
stress residual and positive toughness multiplier. Layer interfaces stay sharp.
The archived E/nu fields are audited but never used by the homogeneous kernel.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from mesh_config import depth_reference

EXPECTED_ARCHIVE_HASHES = {
    "mother.npz": "6891fde92ae0b8366e3fcbd9400e209d0add34cb464147b448f1b8a6cec071d9",
    "fields_aligned.npz": "64d55a7fe80e26cb3704a7227480d9e9d139d461ce5ad7bd9e7645e4da467b8b",
    "field_metadata.json": "17b46ab3a2a01d09600b6863ad64340f9d69c82436568f71bb43703451964ff8",
    "mother_identity.json": "9d74b2d5e2643f89a8259b112d65f583f17fb83292ea67d003704f46447e2a6b",
}
VALID_MODES = {"layered", "stress_2d", "stress_toughness_2d"}
STRESS_RESIDUAL_SD_PA = 0.8e6


def _pinned_bytes(path: Path) -> tuple[bytes, str]:
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    expected = EXPECTED_ARCHIVE_HASHES[path.name]
    if actual != expected:
        raise ValueError(f"Frozen geology SHA256 mismatch for {path.name}: {actual}; expected {expected}")
    return payload, actual


def _pinned_npz(path: Path) -> tuple[dict[str, NDArray], str]:
    # Read once, then load the exact bytes that were hashed.
    payload, digest = _pinned_bytes(path)
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
    for key, value in arrays.items():
        if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
            raise ValueError(f"{path.name}:{key} must be a finite numeric array")
        value.setflags(write=False)
    return arrays, digest


class FrozenGeology:
    """Uniform layer baseline or the same frozen two-dimensional archive.

    ``config['geology']`` accepts mode, data_dir and mirror_x. A layered case
    may omit data_dir for compatibility with the existing synthetic examples.
    If data_dir is supplied, even layered cases audit the same pinned archive.
    Relative data_dir paths resolve beside config_path, or against cwd when
    config_path is omitted. No query outside the physical/source range is used.
    """

    def __init__(self, config: dict, config_path: Path | str | None = None):
        self.config = deepcopy(config)
        self.layers = deepcopy(config["layers"])
        self.injection_depth_m = float(config["injection_depth_m"])
        self.depth_reference_m = depth_reference(config)
        if not np.isfinite(self.injection_depth_m):
            raise ValueError("injection_depth_m must be finite")
        settings = config.get("geology", {})
        if not isinstance(settings, dict):
            raise ValueError("geology must be a mapping")
        self.mode = settings.get("mode", "layered")
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown geology mode: {self.mode!r}")
        self.mirror_x = settings.get("mirror_x", False)
        if not isinstance(self.mirror_x, bool):
            raise ValueError("mirror_x must be a boolean")
        self._validate_layers()
        self._tops = np.array([layer["top_depth_m"] for layer in self.layers], dtype=float)
        self._bottom = float(self.layers[-1]["bottom_depth_m"])
        self._stress = np.array([layer["stress_pa"] for layer in self.layers], dtype=float)
        self._toughness = np.array([layer["toughness_pa_sqrt_m"] for layer in self.layers], dtype=float)
        self._leakoff = np.array([layer["carter_m_sqrt_s"] for layer in self.layers], dtype=float)
        self.data_dir: Path | None = None
        self._x: NDArray | None = None
        self._z: NDArray | None = None
        self._residual: RegularGridInterpolator | None = None
        self._multiplier: RegularGridInterpolator | None = None
        self._source_files: list[dict] = []
        self._audit: dict[str, Any] = {}
        if settings.get("data_dir") is not None:
            raw = Path(settings["data_dir"]).expanduser()
            base = Path(config_path).resolve().parent if config_path is not None else Path.cwd()
            self.data_dir = raw.resolve() if raw.is_absolute() else (base/raw).resolve()
            self._load_archive()
        elif self.mode != "layered":
            raise ValueError("data_dir is required for two-dimensional frozen geology")
        # The injection point must belong to the physical layer stack.
        self._layer_index(np.asarray(self.injection_depth_m))

    def _validate_layers(self) -> None:
        if not self.layers:
            raise ValueError("At least one layer is required")
        keys = ("top_depth_m", "bottom_depth_m", "stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s")
        for index, layer in enumerate(self.layers):
            if any(key not in layer for key in keys) or not all(np.isfinite(layer[key]) for key in keys):
                raise ValueError("Layer coordinates and material constants must be finite")
            if layer["bottom_depth_m"] <= layer["top_depth_m"]:
                raise ValueError("Layer depths must increase downward")
            if index and layer["top_depth_m"] != self.layers[index-1]["bottom_depth_m"]:
                raise ValueError("Layers must be contiguous and non-overlapping")
            if layer["toughness_pa_sqrt_m"] < 0 or layer["carter_m_sqrt_s"] < 0:
                raise ValueError("Toughness and leakoff cannot be negative")

    def _layer_index(self, depth: NDArray) -> NDArray:
        if not np.all(np.isfinite(depth)):
            raise ValueError("Depth queries must be finite")
        if np.any((depth < self._tops[0]) | (depth > self._bottom)):
            raise ValueError("Query outside physical layer depth range; extrapolation is prohibited")
        # Interfaces belong to the deeper layer; the final bottom belongs to
        # the final physical layer, without extending that layer past its edge.
        return np.searchsorted(self._tops, depth, side="right")-1

    def _load_archive(self) -> None:
        assert self.data_dir is not None
        mother, mother_hash = _pinned_npz(self.data_dir/"mother.npz")
        aligned, aligned_hash = _pinned_npz(self.data_dir/"fields_aligned.npz")
        self._source_files = [
            {"name": name, "path": str(self.data_dir/name), "sha256": digest}
            for name, digest in (("mother.npz", mother_hash), ("fields_aligned.npz", aligned_hash))]
        for name in ("field_metadata.json", "mother_identity.json"):
            path = self.data_dir/name
            if path.exists():
                payload, digest = _pinned_bytes(path)
                record = json.loads(payload.decode("utf-8"))
                self._source_files.append({"name": name, "path": str(path), "sha256": digest})
                self._audit[name.removesuffix(".json")] = record
        x, z = mother["x_m"], mother["z_m"]
        if x.shape != (560,) or z.shape != (540,) or not np.all(np.diff(x) > 0) or not np.all(np.diff(z) > 0):
            raise ValueError("Frozen archive axes must have the original ordered 560 x 540 nodes")
        if (float(x[0]), float(x[-1]), float(z[0]), float(z[-1])) != (-250.0, 250.0, 1998.0, 2078.0):
            raise ValueError("Frozen archive physical coordinate ranges changed")
        expected_shape = (len(z), len(x))
        mother_fields = ("sigma_h_pa", "eta_stress")
        aligned_fields = ("latent_k", "latent_e", "latent_nu", "k_multiplier", "e_multiplier", "nu_offset", "k_pa_sqrt_m", "e_pa", "nu")
        if any(mother[key].shape != expected_shape for key in mother_fields) or any(aligned[key].shape != expected_shape for key in aligned_fields):
            raise ValueError("Frozen arrays must be indexed as [depth, x]")
        if any(mother[key].shape != z.shape for key in ("k0_pa_sqrt_m", "e0_pa", "nu0")):
            raise ValueError("Layer baseline arrays must align with the depth axis")
        if aligned["r"].shape != () or float(aligned["r"]) != 0.6 or aligned["target_correlation"].shape != (4, 4):
            raise ValueError("The frozen toughness field must be the archived aligned r=0.6 scenario")
        if any(np.min(values) <= 0 for values in (mother["k0_pa_sqrt_m"], mother["e0_pa"], aligned["k_multiplier"], aligned["e_multiplier"], aligned["k_pa_sqrt_m"], aligned["e_pa"])):
            raise ValueError("Frozen KIC, E and their multipliers must be positive")
        if np.min(aligned["nu"]) <= 0.05 or np.max(aligned["nu"]) >= 0.45:
            raise ValueError("Archived Poisson ratio is outside the registered study range")
        indices = self._layer_index(z)
        stress_reference = self._stress[indices, None]+STRESS_RESIDUAL_SD_PA*mother["eta_stress"]
        baseline_k = self._toughness[indices]
        checks = {
            "shape_depth_x": True, "source_axes_ordered": True, "source_hashes_pinned": True,
            "source_stress_decomposition_pa": bool(np.allclose(mother["sigma_h_pa"], stress_reference, rtol=0, atol=1e-7)),
            "source_toughness_layer_baseline_pa_sqrt_m": bool(np.allclose(mother["k0_pa_sqrt_m"], baseline_k, rtol=0, atol=1e-7)),
            "source_toughness_decomposition_pa_sqrt_m": bool(np.allclose(aligned["k_pa_sqrt_m"], aligned["k_multiplier"]*mother["k0_pa_sqrt_m"][:, None], rtol=1e-14, atol=0)),
        }
        if not all(checks.values()):
            raise ValueError(f"Configured layer identity or SI unit decomposition disagrees with frozen archive: {checks}")
        self._audit["checks"] = checks
        self._audit["latent_r"] = 0.6
        self._audit["target_correlation"] = aligned["target_correlation"].tolist()
        self._x, self._z = x, z
        self._residual = RegularGridInterpolator((z, x), STRESS_RESIDUAL_SD_PA*mother["eta_stress"], method="linear", bounds_error=True)
        self._multiplier = RegularGridInterpolator((z, x), aligned["k_multiplier"], method="linear", bounds_error=True)

    def _query(self, x: ArrayLike, y: ArrayLike) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        x_array, y_array = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
            raise ValueError("Geology coordinates must be finite")
        depth = self.depth_reference_m-y_array
        index = self._layer_index(depth)
        source_x = -x_array if self.mirror_x else x_array
        if self._x is not None and self._z is not None:
            if np.any((source_x < self._x[0]) | (source_x > self._x[-1]) | (depth < self._z[0]) | (depth > self._z[-1])):
                raise ValueError("Query outside frozen geology coordinates; extrapolation is prohibited")
        points = np.column_stack((depth.ravel(), source_x.ravel()))
        return depth, index, source_x, points

    def _stress_values(self, depth: NDArray, index: NDArray, points: NDArray) -> tuple[NDArray, NDArray]:
        residual = np.zeros(depth.shape, dtype=float)
        if self.mode in {"stress_2d", "stress_toughness_2d"}:
            assert self._residual is not None
            residual = self._residual(points).reshape(depth.shape)
        return self._stress[index]+residual, residual

    def _toughness_values(self, depth: NDArray, index: NDArray, points: NDArray) -> tuple[NDArray, NDArray]:
        multiplier = np.ones(depth.shape, dtype=float)
        if self.mode == "stress_toughness_2d":
            assert self._multiplier is not None
            multiplier = self._multiplier(points).reshape(depth.shape)
        return self._toughness[index]*multiplier, multiplier

    def stress(self, x: float, y: float) -> float:
        depth, index, _, points = self._query(x, y)
        return float(self._stress_values(depth, index, points)[0])

    def toughness(self, x: float, y: float, alpha: float = 0.0) -> float:
        # This archive has spatial heterogeneity and no directional KIC law.
        depth, index, _, points = self._query(x, y)
        return float(self._toughness_values(depth, index, points)[0])

    def leakoff(self, x: float, y: float) -> float:
        _, index, _, _ = self._query(x, y)
        return float(self._leakoff[index])

    def vector_fields(self, x_array: ArrayLike, y_array: ArrayLike) -> dict[str, NDArray]:
        depth, index, source_x, points = self._query(x_array, y_array)
        stress, residual = self._stress_values(depth, index, points)
        toughness, multiplier = self._toughness_values(depth, index, points)
        return {"depth_m": depth, "archive_query_x_m": source_x,
                "stress_pa": stress, "stress_residual_pa": residual,
                "toughness_pa_sqrt_m": toughness, "toughness_multiplier": multiplier,
                "carter_m_sqrt_s": self._leakoff[index]}

    def assert_coverage(self, xmin: float, xmax: float, zmin: float, zmax: float) -> None:
        bounds = np.asarray([xmin, xmax, zmin, zmax], dtype=float)
        if not np.all(np.isfinite(bounds)) or xmin > xmax or zmin > zmax:
            raise ValueError("Coverage bounds must be finite and ordered")
        self._query(np.array([xmin, xmax]), self.depth_reference_m-np.array([zmin, zmax]))

    def metadata(self) -> dict[str, Any]:
        archive_ranges = None
        if self._x is not None and self._z is not None:
            archive_ranges = {"x_m": [float(self._x[0]), float(self._x[-1])],
                              "depth_m": [float(self._z[0]), float(self._z[-1])],
                              "shape_depth_x": [len(self._z), len(self._x)],
                              "spacing_x_depth_m": [float(np.diff(self._x)[0]), float(np.diff(self._z)[0])]}
        return deepcopy({
            "mode": self.mode, "mirror_x": self.mirror_x, "archive_directory": str(self.data_dir) if self.data_dir else None,
            "source_files": self._source_files, "archive_coordinates": archive_ranges,
            "coordinate_rule": "depth_m = depth_reference_m - PyFrac_y_m; query x is mirrored only when mirror_x=true",
            "depth_reference_m": self.depth_reference_m,
            "injection_depth_m": self.injection_depth_m,
            "layer_interface_rule": "Piecewise constant baseline; exact interfaces belong to the deeper layer; final bottom belongs to final layer without extrapolation.",
            "stress_residual_sd_parameter_pa": STRESS_RESIDUAL_SD_PA,
            "stress_residual_active": self.mode in {"stress_2d", "stress_toughness_2d"},
            "toughness_multiplier_active": self.mode == "stress_toughness_2d",
            "interpolation": "Bilinear frozen residual / positive multiplier, never total layered stress / toughness; bounds_error=true.",
            "frozen_audit": self._audit,
            "units": {"stress": "Pa", "toughness": "Pa sqrt(m)", "carter": "m/sqrt(s)", "coordinates": "m"},
            "uniform_elasticity": {"young_modulus_pa": self.config.get("young_modulus_pa"), "poisson_ratio": self.config.get("poisson_ratio"),
                                   "archived_E_nu_used_in_solver": False},
            "scope": ("Frozen synthetic Notebook31 statistical fields; not a seismic inversion or field-calibrated covariance. Flat layer interfaces. No random-field regeneration, transverse average or coordinate extrapolation."
                      if self.data_dir is not None else
                      "Layer constants only; no Notebook31 archive supplied. Flat layer interfaces, no two-dimensional residual or multiplier."),
        })
