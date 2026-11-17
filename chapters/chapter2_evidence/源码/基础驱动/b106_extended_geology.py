"""Explicit vertical B106 extension with a pinned continuous random parent.

Observed cells always take precedence. Beyond their upper/lower surface, only
the same horizontal column's K1/K135 stress baseline is held constant; the
residual is sampled at the actual physical depth. Added material is synthetic.
No horizontal material extension or automatic computational remeshing occurs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from b106_geology import B106Geology, _horizontal_uv


PROVIDER = "b106_vertical_hold_extended_parent"


class ExtendedB106Geology(B106Geology):
    """Opt-in upper/lower baseline hold with native values preserved exactly.

    ``geology.extension`` requires ``parent_file``, ``parent_sha256``,
    ``depth_min_m`` and ``depth_max_m``. Depths are physical model relative
    depths, increasing downward, not MD. The finite declared interval applies
    to every query, including native material. The extended parent must contain
    the original axes and preserve every residual row that native interpolation
    can use; unused outer padding may change when a parent is extended.
    """

    def __init__(self, config: dict, config_path: Path | str | None = None):
        super().__init__(config, config_path)
        extension = config["geology"].get("extension")
        required = ("parent_file", "parent_sha256", "depth_min_m", "depth_max_m")
        if not isinstance(extension, dict) or any(k not in extension for k in required):
            raise ValueError("B106 vertical extension requires parent file/SHA256 and both depth bounds")
        self.extension = deepcopy(extension)
        self.depth_min_m = float(extension["depth_min_m"])
        self.depth_max_m = float(extension["depth_max_m"])
        if (not np.all(np.isfinite([self.depth_min_m, self.depth_max_m]))
                or self.depth_min_m >= self.depth_max_m):
            raise ValueError("Declared extension depths must be finite and strictly increasing")

        base = Path(config_path).resolve().parent if config_path else Path.cwd()
        path = Path(extension["parent_file"])
        path = (path if path.is_absolute() else base/path).resolve()
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != extension["parent_sha256"]:
            raise ValueError("Extended random parent SHA256 differs from declared frozen source")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            px, pz, parent = (np.array(data[k]) for k in ("x_m", "relative_depth_m", "eta_stress"))
        if not np.array_equal(px, self.px):
            raise ValueError("Extended parent must preserve the original horizontal sampling axis")
        if (pz.ndim != 1 or len(pz) < len(self.pz)
                or not np.all(np.isfinite(pz)) or not np.all(np.diff(pz) > 0)
                or not np.allclose(np.diff(pz), self.pz[1]-self.pz[0], rtol=0, atol=1e-11)):
            raise ValueError("Extended parent must retain uniform original vertical spacing")
        offset = int(np.searchsorted(pz, self.pz[0], side="left"))
        if not np.array_equal(pz[offset:offset+len(self.pz)], self.pz):
            raise ValueError("Extended parent must contain the exact original vertical axis contiguously")
        if (parent.shape != (len(pz), len(px)) or parent.dtype != self._parent.dtype
                or not np.all(np.isfinite(parent))):
            raise ValueError("Malformed extended parent dimensions, values or residual dtype")
        if self.depth_min_m < pz[0] or self.depth_max_m > pz[-1]:
            raise ValueError("Declared extension exceeds frozen random-parent coverage")

        corners = self._g["corners_xyz_m"][:, :, 2]-self.z_reference
        native_min, native_max = float(np.min(corners)), float(np.max(corners))
        start = max(0, int(np.searchsorted(self.pz, native_min, side="left"))-1)
        stop = min(len(self.pz), int(np.searchsorted(self.pz, native_max, side="right"))+1)
        if self.pz[0] > native_min or self.pz[-1] < native_max:
            raise ValueError("Original random parent does not protect all native geometry corners")
        if not np.array_equal(parent[offset+start:offset+stop], self._parent[start:stop]):
            raise ValueError("Extended parent changes residual rows needed by native geology")

        self.extended_pz, self._extended_parent = pz, parent
        self._parent_offset = offset
        self._protected_slice = (start, stop)
        self._protected_depth_bounds = (float(self.pz[start]), float(self.pz[stop-1]))
        self._native_corner_depth_bounds = (native_min, native_max)
        self.extended_pz.setflags(write=False)
        self._extended_parent.setflags(write=False)
        self._sources.append({"role": "extended_parent", "path": str(path), "sha256": digest})

    def _column_surfaces_and_donors(self, x: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return absolute top/bottom surfaces and terminal cell indices.

        Compare absolute depths, as the native owner does, to avoid classifying
        a surface differently through cancellation in a relative-depth shift.
        """
        flat = x.ravel()
        if np.any(flat < self._intervals[0, 0]) or np.any(flat > self._intervals[-1, 1]):
            raise ValueError("Horizontal extension is not supported by the B106 vertical provider")
        unique_x, inverse = np.unique(flat, return_inverse=True)
        cols = np.minimum(np.searchsorted(self._intervals[:, 1], unique_x, side="right"),
                          len(self._columns)-1)
        tops, bottoms = np.empty(unique_x.size), np.empty(unique_x.size)
        top_donor_depth, bottom_donor_depth = np.empty(unique_x.size), np.empty(unique_x.size)
        for col in np.unique(cols):
            ii = np.flatnonzero(cols == col)
            native = self._columns[int(col)]
            cells = self._g["corners_xyz_m"][native]
            first = cells[0]
            u, v = _horizontal_uv(first, self.origin+unique_x[ii, None]*self.direction).T
            weights = np.column_stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v))
            # Use the same matrix multiplication layout as _native_owner.
            all_tops = weights@cells[:, :4, 2].T
            all_bottoms = weights@cells[:, 4:, 2].T
            tops[ii], bottoms[ii] = all_tops[:, 0], all_bottoms[:, -1]
            top_donor_depth[ii] = (all_tops[:, 0]+all_bottoms[:, 0])/2-self.z_reference
            bottom_donor_depth[ii] = (all_tops[:, -1]+all_bottoms[:, -1])/2-self.z_reference
        return tuple(a[inverse].reshape(x.shape) for a in (tops, bottoms, top_donor_depth, bottom_donor_depth))

    def _sample_extended_parent(self, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Keep original arithmetic in protected rows, including off-grid tips."""
        if (np.any(x < self.px[0]) or np.any(x > self.px[-1])
                or np.any(depth < self.extended_pz[0]) or np.any(depth > self.extended_pz[-1])):
            raise ValueError("Query exceeds extended frozen random parent; no implicit fill")
        protected = ((depth >= self._protected_depth_bounds[0])
                     & (depth <= self._protected_depth_bounds[1]))
        result = np.empty(x.shape, dtype=float)
        result[protected] = super()._sample_parent(x[protected], depth[protected])
        outside = ~protected
        if np.any(outside):
            ix = (x[outside]-self.px[0])/(self.px[1]-self.px[0])
            # Original-coordinate arithmetic plus an integer offset avoids a
            # different floating-point grid spacing from the prepended rows.
            iz = ((depth[outside]-self.pz[0])/(self.pz[1]-self.pz[0])
                  + self._parent_offset)
            result[outside] = np.asarray(map_coordinates(
                self._extended_parent, np.array([iz, ix]), order=1,
                mode="nearest", prefilter=False), dtype=float)
        return result

    def vector_fields(self, x, y) -> dict:
        xx, yy = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        depth = self.depth_reference_m-yy
        if not np.all(np.isfinite(xx)) or not np.all(np.isfinite(depth)):
            raise ValueError("B106 sample coordinates must be finite")
        if np.any(depth < self.depth_min_m) or np.any(depth > self.depth_max_m):
            raise ValueError("Query exceeds declared vertical extension envelope")
        tops, bottoms, top_donor_depth, bottom_donor_depth = self._column_surfaces_and_donors(xx)
        absolute_depth = depth+self.z_reference
        upper, lower = absolute_depth < tops, absolute_depth >= bottoms
        synthetic = upper | lower
        side = np.where(upper, -1, np.where(lower, 1, 0)).astype(np.int8)
        donor_depth = np.where(upper, top_donor_depth, np.where(lower, bottom_donor_depth, depth))
        # Keep the full unique-x batch used above: dropping synthetic entries
        # can change last-bit geometry arithmetic at an exact native surface.
        owner = self._native_owner(xx, donor_depth) if xx.size else np.empty(xx.shape, dtype=int)
        baseline = self._baseline_mpa[owner]
        eta = self._sample_extended_parent(xx, depth)
        total = (baseline+.8*eta)*1e6
        if not np.all(np.isfinite(total)) or np.any(total <= 0):
            raise ValueError("Extended B106 stress must be finite and positive")
        donor_id, donor_k = self._g["global_id"][owner], self._g["ijk"][owner, 2]
        return {"depth_m": depth, "stress_pa": total, "stress_baseline_pa": baseline*1e6,
                "stress_residual_pa": self.residual_sd_pa*eta,
                "toughness_pa_sqrt_m": np.full(xx.shape, self.toughness_value),
                "carter_m_sqrt_s": np.full(xx.shape, self.carter_value),
                "native_global_id": np.where(synthetic, -1, donor_id),
                "native_grid_k": np.where(synthetic, -1, donor_k),
                "synthetic_extension": synthetic, "synthetic_extension_side": side,
                "baseline_donor_global_id": donor_id}

    def assert_coverage(self, xmin: float, xmax: float, zmin: float, zmax: float) -> None:
        if not np.all(np.isfinite([xmin, xmax, zmin, zmax])) or xmin > xmax or zmin > zmax:
            raise ValueError("Invalid coverage rectangle")
        if xmin < self._intervals[0, 0] or xmax > self._intervals[-1, 1]:
            raise ValueError("Coverage rectangle exceeds native horizontal extent")
        if zmin < self.depth_min_m or zmax > self.depth_max_m:
            raise ValueError("Coverage rectangle exceeds declared vertical extension envelope")
        self._sample_extended_parent(np.array([xmin, xmax]), np.array([zmin, zmax]))

    def metadata(self) -> dict:
        result = super().metadata()
        result.update(
            provider=PROVIDER,
            mode="native_geology_plus_explicit_synthetic_vertical_extension",
            extension=deepcopy(self.extension),
            interpolation=("Native cell-constant baseline; same-column K1 baseline above native top "
                           "and K135 baseline below native bottom; frozen float32 bilinear residual "
                           "at actual physical coordinates; original residual arithmetic in protected rows"),
            stress_rule="(0.1 * native_or_terminal_donor_SHMIN_PHS + 0.8 * actual_depth_frozen_parent_eta) * 1e6 Pa",
            scope=("Exploratory B106 simulation. Upper/lower additions are synthetic baseline-hold "
                   "material, not measured or inferred stratigraphy. Native values remain unchanged. "
                   "Uniform KIC/Carter/E assumptions remain; not field calibration."))
        result["vertical_extension_policy"] = {
            "depth_coordinates": "Physical model relative depth u, increasing downward; not MD",
            "declared_depth_bounds_m": [self.depth_min_m, self.depth_max_m],
            "bounds_apply_to_native_and_synthetic": True,
            "native_corner_depth_bounds_m": list(self._native_corner_depth_bounds),
            "native_material_precedence": True,
            "upper_baseline": "Same horizontal column K1 SHMIN_PHS",
            "lower_baseline": "Same horizontal column K135 SHMIN_PHS",
            "random_parent_depth_bounds_m": [float(self.extended_pz[0]), float(self.extended_pz[-1])],
            "original_parent_offset_rows": self._parent_offset,
            "protected_original_rows_start_stop": list(self._protected_slice),
            "protected_parent_depth_bounds_m": list(self._protected_depth_bounds),
            "protected_native_residual_rows_equal": True,
            "synthetic_native_global_id_and_grid_k": -1,
            "synthetic_extension_side": {"-1": "upper", "0": "native", "1": "lower"},
            "baseline_donor_global_id": "Native donor ID kept separately for all cells",
            "horizontal_extrapolation": False,
            "automatic_computational_remeshing": False,
        }
        return result
