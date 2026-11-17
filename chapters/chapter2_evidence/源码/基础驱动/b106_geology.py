"""Frozen B106 Petrel cells plus continuous stress residual, in physical metres.

The native baseline is cell constant, never interpolated across a layer. Only
the archived random residual is bilinearly sampled. Geometry inversion follows
research/petrel_chang7_2d_20261007/extract_b106_section.py; continuous coverage
extrema follow research/b106_batch_acceleration_20261008/coverage_sizing.py.
Neither research module is imported: this file is sufficient in a run snapshot.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from scipy.ndimage import map_coordinates

from mesh_config import depth_reference


def _horizontal_uv(corners: np.ndarray, xy: np.ndarray) -> np.ndarray:
    q = corners[:4, :2] - corners[0, :2]
    target = np.atleast_2d(xy) - corners[0, :2]
    b, c, d = q[1], q[2], q[3] - q[1] - q[2]
    uv = np.linalg.solve(np.column_stack((b, c)), target.T).T
    for _ in range(12):
        u, v = uv.T
        residual = u[:, None]*b + v[:, None]*c + (u*v)[:, None]*d - target
        if np.max(np.abs(residual), initial=0) < 1e-9:
            if np.any((uv < -1e-6) | (uv > 1+1e-6)):
                raise ValueError("Query outside native horizontal cell")
            return uv
        jac = np.stack((b+v[:, None]*d, c+u[:, None]*d), axis=-1)
        uv -= np.linalg.solve(jac, residual[..., None])[..., 0]
    raise ValueError("Native bilinear geometry inversion failed")


def _surface_extrema(cell, origin, direction, z_reference, lo, hi, bottom):
    """Exact endpoint and stationary-point extrema along a native column."""
    q = cell[:4, :2]
    b, c = q[1]-q[0], q[2]-q[0]
    d = q[3]-q[1]-q[2]+q[0]
    normal = np.array([-direction[1], direction[0]])
    a, bn, cn, dn = [float(normal@v) for v in (q[0]-origin, b, c, d)]
    if cn*(cn+dn) <= 0 or min(abs(cn), abs(cn+dn)) < 1e-8:
        raise ValueError("Unsupported singular native surface parameterization")
    zz = cell[4:, 2] if bottom else cell[:4, 2]
    z0, zu, zv, zuv = zz[0], zz[1]-zz[0], zz[2]-zz[0], zz[3]-zz[1]-zz[2]+zz[0]
    den = Polynomial([cn, dn])
    num = Polynomial([zv, zuv])*Polynomial([a, bn])
    derivative = zu*den*den-num.deriv()*den+num*dn
    uv = _horizontal_uv(cell, origin+np.array([lo, hi])[:, None]*direction)
    us, vs = uv.T
    values = list(z0+zu*us+zv*vs+zuv*us*vs-z_reference)
    umin, umax = np.sort(us)
    for root in derivative.roots():
        if abs(root.imag) > 1e-10:
            continue
        u = float(root.real)
        v = -(a+bn*u)/(cn+dn*u)
        x = float((q[0]-origin+b*u+c*v+d*u*v)@direction)
        if umin-1e-6 <= u <= umax+1e-6 and -1e-6 <= v <= 1+1e-6 and lo-1e-6 <= x <= hi+1e-6:
            values.append(z0+zu*u+zv*v+zuv*u*v-z_reference)
    return float(min(values)), float(max(values))


class B106Geology:
    """Pinned native geometry/materials and one fixed physical residual field.

    Required geology settings are four ``*_file``/``*_sha256`` pairs for
    ``geometry``, ``properties``, ``parent``, ``field``, plus explicit uniform
    ``toughness_pa_sqrt_m``, ``carter_m_sqrt_s``, ``stress_residual_sd_pa``.
    The field archive is audited against the native geometry and frozen parent;
    all queries share the vectorized exact-column path, including off-grid tips.
    """

    def __init__(self, config: dict, config_path: Path | str | None = None):
        self.config, self.settings = deepcopy(config), deepcopy(config["geology"])
        self.depth_reference_m = float(depth_reference(config))
        self.toughness_value = float(self.settings["toughness_pa_sqrt_m"])
        self.carter_value = float(self.settings["carter_m_sqrt_s"])
        self.residual_sd_pa = float(self.settings["stress_residual_sd_pa"])
        if (not np.all(np.isfinite([self.depth_reference_m, self.toughness_value,
                                   self.carter_value, self.residual_sd_pa]))
                or self.toughness_value <= 0 or self.carter_value < 0 or self.residual_sd_pa != 800000.):
            raise ValueError("B106 requires positive KIC, nonnegative Carter and archived residual SD 800000 Pa")
        base = Path(config_path).resolve().parent if config_path else Path.cwd()
        self._sources, payloads = [], {}
        for name in ("geometry", "properties", "parent", "field"):
            path = Path(self.settings[name+"_file"])
            path = (path if path.is_absolute() else base/path).resolve()
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != self.settings[name+"_sha256"]:
                raise ValueError(f"B106 {name} SHA256 differs from declared frozen source")
            self._sources.append({"role": name, "path": str(path), "sha256": digest})
            if name == "properties":
                payloads[name] = json.loads(payload)
            else:
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    payloads[name] = {k: np.array(data[k]) for k in data.files}
        g, p, mother, field = (payloads[k] for k in ("geometry", "properties", "parent", "field"))
        self._g, self._field = g, field
        self.origin, self.direction = g["origin_xy_m"], g["direction_xy"]
        self.z_reference = float(g["z_reference_m"])
        self._prepare_geometry(g)
        positions = {int(v): i for i, v in enumerate(p["global_indices"])}
        block = p["properties"]["SHMIN_PHS"]
        if block["expanded_count"] != 643*896*135 or block["layout"] != "full_grid_i_fast_count_verified":
            raise ValueError("Unverified native stress layout")
        self._baseline_mpa = .1*np.asarray(block["selected_values"], dtype=float)[
            [positions[int(v)] for v in g["global_id"]]]
        if not np.all(np.isfinite(self._baseline_mpa)) or np.any(self._baseline_mpa <= 0):
            raise ValueError("Invalid native SHMIN baseline")
        self.px, self.pz, self._parent = (mother[k] for k in ("x_m", "relative_depth_m", "eta_stress"))
        self.fx, self.fz = field["x_m"], field["relative_depth_m"]
        for axis in (self.px, self.pz, self.fx, self.fz):
            if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0):
                raise ValueError("B106 source axes must be finite and strictly increasing")
            if not np.allclose(np.diff(axis), axis[1]-axis[0], rtol=0, atol=1e-11):
                raise ValueError("B106 source sampling axes must be uniform")
        if self._parent.shape != (len(self.pz), len(self.px)) or not np.all(np.isfinite(self._parent)):
            raise ValueError("Invalid frozen parent dimensions or values")
        self._verify_fast_field()
        for collection in (g, mother, field):
            for array in collection.values():
                array.setflags(write=False)
        self._baseline_mpa.setflags(write=False)

    def _prepare_geometry(self, g: dict) -> None:
        cells, ijk, intervals = g["corners_xyz_m"], g["ijk"], g["interval_x_m"]
        if cells.shape != (1890, 8, 3) or ijk.shape != (1890, 3) or intervals.shape != (1890, 2):
            raise ValueError("Unexpected B106 native geometry dimensions")
        if (not np.all(np.isfinite(cells)) or not np.all(g["active"])
                or not np.array_equal(cells[:, :4, :2], cells[:, 4:, :2])
                or not np.all(cells[:, 4:, 2] > cells[:, :4, 2])):
            raise ValueError("Unsupported inactive, inclined-pillar or nonpositive-thickness geometry")
        columns = []
        for col in np.unique(ijk[:, :2], axis=0):
            indices = np.flatnonzero(np.all(ijk[:, :2] == col, axis=1))
            indices = indices[np.argsort(ijk[indices, 2])]
            if (not np.array_equal(ijk[indices, 2], np.arange(1, 136))
                    or not np.array_equal(cells[indices[:-1], 4:], cells[indices[1:], :4])
                    or not np.array_equal(intervals[indices], np.tile(intervals[indices[0]], (135, 1)))
                    or not np.all(cells[indices, :4, :2] == cells[indices[0], :4, :2])):
                raise ValueError("B106 native vertical stack has gaps or changing XY geometry")
            columns.append(indices)
        self._columns = sorted(columns, key=lambda ii: intervals[ii[0], 0])
        self._intervals = np.array([intervals[ii[0]] for ii in self._columns])
        if not np.allclose(self._intervals[:-1, 1], self._intervals[1:, 0], rtol=0, atol=1e-12):
            raise ValueError("Native section has lateral gaps or overlaps")
        for left, right in zip(self._columns[:-1], self._columns[1:]):
            if not np.array_equal(cells[left][:, [1, 3, 5, 7]], cells[right][:, [0, 2, 4, 6]]):
                raise ValueError("B106 lateral faces are not continuous")

    def _native_owner(self, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Resolve columns once per unique x, then vectorize all 135 layer bounds."""
        flat_x, flat_z = np.asarray(x).ravel(), np.asarray(depth).ravel()
        unique_x, inverse = np.unique(flat_x, return_inverse=True)
        if np.any(unique_x < self._intervals[0, 0]) or np.any(unique_x > self._intervals[-1, 1]):
            raise ValueError("Query exceeds extracted native x coverage; no extrapolation")
        col_ids = np.searchsorted(self._intervals[:, 1], unique_x, side="right")
        col_ids = np.minimum(col_ids, len(self._columns)-1)
        owner = np.full(flat_x.size, -1, dtype=int)
        for col in np.unique(col_ids):
            xu_indices = np.flatnonzero(col_ids == col)
            native = self._columns[int(col)]
            cells = self._g["corners_xyz_m"][native]
            uv = _horizontal_uv(cells[0], self.origin+unique_x[xu_indices, None]*self.direction)
            u, v = uv.T
            weights = np.column_stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v))
            # Identical operation order to the extraction's weights @ corners.
            tops = (weights@cells[:, :4, 2].T).T
            bottoms = (weights@cells[:, 4:, 2].T).T
            for local, xi in enumerate(xu_indices):
                query = np.flatnonzero(inverse == xi)
                zz = flat_z[query]+self.z_reference
                layer = np.searchsorted(tops[:, local], zz, side="right")-1
                good = (layer >= 0) & (layer < 135)
                safe = np.clip(layer, 0, 134)
                good &= zz < bottoms[safe, local]
                owner[query[good]] = native[layer[good]]
        if np.any(owner < 0):
            bad = int(np.flatnonzero(owner < 0)[0])
            raise ValueError(f"No native material at x={flat_x[bad]:.12g}, u={flat_z[bad]:.12g}; no extrapolation")
        return owner.reshape(x.shape)

    def _sample_parent(self, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
        if (np.any(x < self.px[0]) or np.any(x > self.px[-1])
                or np.any(depth < self.pz[0]) or np.any(depth > self.pz[-1])):
            raise ValueError("Query exceeds frozen random parent; no extrapolation")
        ix = (x.ravel()-self.px[0])/(self.px[1]-self.px[0])
        iz = (depth.ravel()-self.pz[0])/(self.pz[1]-self.pz[0])
        # Preserve archive generator semantics: interpolate float32 into float32,
        # then cast to float64. The explicit preceding bounds check forbids fill.
        return np.asarray(map_coordinates(self._parent, np.array([iz, ix]), order=1,
                                          mode="nearest", prefilter=False), dtype=float).reshape(x.shape)

    def _verify_fast_field(self) -> None:
        f = self._field
        shape = (len(self.fz), len(self.fx))
        for key in ("inside_model", "global_id", "grid_k", "stress_total_Pa", "stress_baseline_MPa", "eta_stress"):
            if f[key].shape != shape:
                raise ValueError(f"B106 archived {key} shape mismatch")
        inside = f["inside_model"].astype(bool)
        if not np.array_equal(np.isfinite(f["stress_total_Pa"]), inside):
            raise ValueError("Archived total stress mask differs from native coverage")
        xx, zz = np.meshgrid(self.fx, self.fz)
        owner = self._native_owner(xx[inside], zz[inside])
        if not np.array_equal(self._g["global_id"][owner], f["global_id"][inside]):
            raise ValueError("Archived sample owners differ from native geometry")
        if not np.array_equal(self._g["ijk"][owner, 2], f["grid_k"][inside]):
            raise ValueError("Archived layer indices differ from native geometry")
        baseline = self._baseline_mpa[owner]
        eta = self._sample_parent(xx[inside], zz[inside])
        total = (baseline+.8*eta)*1e6
        if (not np.array_equal(baseline, f["stress_baseline_MPa"][inside])
                or not np.allclose(eta, f["eta_stress"][inside], rtol=0, atol=1e-13)
                or not np.allclose(total, f["stress_total_Pa"][inside], rtol=0, atol=1e-7)):
            raise ValueError("Archived stress does not match native properties and frozen parent")

    def vector_fields(self, x, y) -> dict:
        xx, yy = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        depth = self.depth_reference_m-yy
        if not np.all(np.isfinite(xx)) or not np.all(np.isfinite(depth)):
            raise ValueError("B106 sample coordinates must be finite")
        if xx.size == 0:
            owner = np.empty(xx.shape, dtype=int)
        else:
            owner = self._native_owner(xx, depth)
        eta = self._sample_parent(xx, depth)
        baseline = self._baseline_mpa[owner]
        total = (baseline+.8*eta)*1e6
        return {"depth_m": depth, "stress_pa": total, "stress_baseline_pa": baseline*1e6,
                "stress_residual_pa": self.residual_sd_pa*eta,
                "toughness_pa_sqrt_m": np.full(xx.shape, self.toughness_value),
                "carter_m_sqrt_s": np.full(xx.shape, self.carter_value),
                "native_global_id": self._g["global_id"][owner],
                "native_grid_k": self._g["ijk"][owner, 2]}

    def stress(self, x: float, y: float) -> float:
        return float(self.vector_fields(x, y)["stress_pa"])

    def toughness(self, x: float, y: float, alpha: float = 0.) -> float:
        return float(self.vector_fields(x, y)["toughness_pa_sqrt_m"])

    def leakoff(self, x: float, y: float) -> float:
        return float(self.vector_fields(x, y)["carter_m_sqrt_s"])

    def assert_coverage(self, xmin: float, xmax: float, zmin: float, zmax: float) -> None:
        if not np.all(np.isfinite([xmin, xmax, zmin, zmax])) or xmin > xmax or zmin > zmax:
            raise ValueError("Invalid coverage rectangle")
        if xmin < self._intervals[0, 0] or xmax > self._intervals[-1, 1]:
            raise ValueError("Coverage rectangle exceeds native horizontal extent")
        top, bottom = -np.inf, np.inf
        for indices, interval in zip(self._columns, self._intervals):
            lo, hi = max(xmin, interval[0]), min(xmax, interval[1])
            if lo > hi:
                continue
            top = max(top, _surface_extrema(self._g["corners_xyz_m"][indices[0]], self.origin,
                                           self.direction, self.z_reference, lo, hi, False)[1])
            bottom = min(bottom, _surface_extrema(self._g["corners_xyz_m"][indices[-1]], self.origin,
                                                 self.direction, self.z_reference, lo, hi, True)[0])
        if zmin < top or zmax >= bottom:
            raise ValueError(f"Coverage rectangle u=[{zmin}, {zmax}] exceeds complete native strip [{top}, {bottom}); no extrapolation")
        self._sample_parent(np.array([xmin, xmax]), np.array([zmin, zmax]))

    def metadata(self) -> dict:
        return {"provider": "b106_native_frozen", "mode": "petrel_plus_frozen_continuous_stress",
                "source_files": deepcopy(self._sources),
                "coordinates": {"depth_reference_m": self.depth_reference_m,
                                "rule": "u = mesh.depth_reference_m - PyFrac_y; u is physical model relative depth, not MD",
                                "source_z_reference_m": self.z_reference,
                                "x_m": [float(self._intervals[0, 0]), float(self._intervals[-1, 1])]},
                "stress_rule": "(0.1 * native SHMIN_PHS + 0.8 * frozen-parent eta) * 1e6 Pa",
                "interpolation": "Native cell-constant baseline; float32 bilinear residual; no extrapolation",
                "correlation_1e_m": {"horizontal": 8., "vertical": 1.5},
                "residual_nominal_sd_pa": self.residual_sd_pa,
                "uniform_toughness_pa_sqrt_m": self.toughness_value,
                "uniform_carter_m_sqrt_s": self.carter_value,
                "units": {"coordinates": "m", "stress": "Pa", "toughness": "Pa sqrt(m)", "carter": "m/sqrt(s)"},
                "uniform_elasticity": {"young_modulus_pa": self.config["young_modulus_pa"],
                                       "poisson_ratio": self.config["poisson_ratio"]},
                "scenario_assumptions": deepcopy(self.settings.get("scenario_assumptions", {})),
                "source_proxy_approved_for_solver": False,
                "scope": "Exploratory B106 native-stress simulation with synthetic residual and explicit uniform KIC/Carter/E assumptions; not field calibration."}
