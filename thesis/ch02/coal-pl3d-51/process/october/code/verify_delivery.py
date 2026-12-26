"""Independently audit the saved 51-position PL3D delivery without running PDE.

This program imports neither the renderer, the website builder nor solver code.
Its checks establish numerical/data/package consistency, not physical validation.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import tempfile
import time
import io
import zipfile
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
import shapely
from shapely.geometry import GeometryCollection, Polygon, box


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DEPTHS = [float(value) for value in range(1950, 2101, 3)]
EXPECTED_SOURCE_SHA256 = "59257b4288afce81c43d6a6dbed4e546e7bdc0df88afc85a44ed945fcb79ca84"
FIXED_COMMIT = "1d405d09cf41c59bb652df7f35ec2f5d276bc9c5"
EXPECTED_RATE_M3_S = 0.03


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return stable_read(path, lambda value: json.loads(value.decode("utf-8-sig")))


def stable_read(path: Path, decoder: Any) -> Any:
    last_error = None
    for attempt in range(5):
        try:
            before = path.stat()
            payload = path.read_bytes()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError("File changed during read")
            return decoder(payload)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
            last_error = error
            if attempt < 4:
                time.sleep(.2)
    raise RuntimeError(f"Unreadable after stable-read retries: {path}: {last_error}") from last_error


def requested_duration(metadata: dict[str, Any], entry: dict[str, Any] | None = None) -> float:
    value = (entry or {}).get("target_time_s", metadata.get("target_time_s"))
    if not finite_float(value) or float(value) <= 0:
        raise ValueError("A positive declared injection duration is required")
    return float(value)


def finite_float(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Audit:
    def __init__(self) -> None:
        self.check_count = 0
        self.errors: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []

    def check(self, condition: Any, scope: str, code: str, detail: str = "") -> bool:
        self.check_count += 1
        okay = bool(condition)
        if not okay:
            self.errors.append({"scope": scope, "code": code, "detail": detail})
        return okay

    def close(self, actual: Any, expected: Any, scope: str, code: str,
              *, atol: float = 1e-9, rtol: float = 1e-11) -> bool:
        okay = finite_float(actual) and finite_float(expected) and bool(np.isclose(actual, expected, atol=atol, rtol=rtol))
        return self.check(okay, scope, code, f"actual={actual!r}, expected={expected!r}")

    def warn(self, scope: str, code: str, detail: str) -> None:
        self.warnings.append({"scope": scope, "code": code, "detail": detail})


def within(root: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def asset_path(root: Path, value: Any, audit: Audit, scope: str, code: str,
               *, required: bool = True) -> Path | None:
    if value in (None, ""):
        if required:
            audit.check(False, scope, code, "Missing path")
        return None
    path = Path(str(value))
    path = path if path.is_absolute() else root / path
    if not audit.check(within(root, path), scope, code + ":inside_delivery", str(value)):
        return None
    if not audit.check(path.is_file(), scope, code + ":exists", str(value)):
        return None
    return path.resolve()


def read_layers(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("z_top_m", "z_bottom_m", "E_static_GPa", "nu_static", "shmin_MPa", "C_L_m_sqrts"):
            row[key] = float(row[key])
        row["is_target_coal"] = str(row["is_target_coal"]).strip().lower() in {"1", "true"}
    return rows


def coal_overlap(depth: np.ndarray, hy: float, layers: list[dict[str, Any]]) -> np.ndarray:
    fraction = np.zeros(depth.shape, dtype=float)
    upper, lower = depth - hy / 2, depth + hy / 2
    for layer in layers:
        if layer["is_target_coal"]:
            occupied = np.minimum(lower, layer["z_bottom_m"]) - np.maximum(upper, layer["z_top_m"])
            fraction += np.maximum(occupied, 0.0) / hy
    return np.minimum(fraction, 1.0)


class FrozenStressAudit:
    """Independent table interpolation and cross-window actual-solver checks."""
    def __init__(self, root: Path, metadata: dict[str, Any], audit: Audit) -> None:
        self.root = root
        self.metadata = metadata
        self.digest = ""
        self.interpolator: RegularGridInterpolator | None = None
        self.values: dict[tuple[float, float], tuple[float, str]] = {}
        self.cross_window_cells = 0
        self.cross_window_max_difference_pa = 0.0
        self.case_records: list[dict[str, Any]] = []
        path = asset_path(root, metadata.get("stress_field"), audit, "stress_field", "frozen_table")
        if path is None:
            return
        self.digest = sha256(path)
        audit.check(self.digest == metadata.get("stress_field_sha256"), "stress_field", "declared_sha256")
        with np.load(path, allow_pickle=False) as archive:
            self.x = np.asarray(archive["x_m"], dtype=float)
            self.depth = np.asarray(archive["depth_m"], dtype=float)
            background = np.asarray(archive["stress_background_pa"], dtype=float)
            displayed_baseline = np.asarray(archive["baseline_stress_pa"], dtype=float) if "baseline_stress_pa" in archive else None
            displayed_total = np.asarray(archive["stress_total_pa"], dtype=float) if "stress_total_pa" in archive else None
        audit.check(self.x.ndim == self.depth.ndim == 1 and np.all(np.diff(self.x) > 0) and np.all(np.diff(self.depth) > 0),
                    "stress_field", "ordered_physical_axes")
        audit.check(background.shape == (len(self.depth), len(self.x)) and np.all(np.isfinite(background)),
                    "stress_field", "finite_depth_x_residual_table")
        audit.check(float(np.max(np.ptp(background, axis=1))) > 1.0, "stress_field", "nonconstant_across_x")
        layer_path = asset_path(root, metadata.get("source_model"), audit, "stress_field", "sharp_baseline_source")
        if layer_path is not None:
            layers = read_layers(layer_path)
            indices = np.searchsorted([layer["z_top_m"] for layer in layers], self.depth, side="right") - 1
            # This is the declared constant upper/lower baseline extension,
            # applied only to indexing the original table, not to source data.
            indices = np.minimum(np.maximum(indices, 0), len(layers) - 1)
            sharp = np.asarray([layer["shmin_MPa"] * 1e6 for layer in layers])[indices]
            audit.check(displayed_baseline is not None and np.allclose(displayed_baseline, sharp, rtol=0, atol=1e-7),
                        "stress_field", "display_baseline_has_sharp_original_layer_jumps")
            audit.check(displayed_total is not None and np.allclose(displayed_total, sharp[:, None] + background, rtol=0, atol=1e-7),
                        "stress_field", "display_total_includes_baseline_exactly_once")
        self.interpolator = RegularGridInterpolator((self.depth, self.x), background, method="linear", bounds_error=True)
        info_path = asset_path(root, metadata.get("stress_field_metadata"), audit, "stress_field", "field_metadata")
        if info_path is not None:
            info = load_json(info_path)
            audit.check(info.get("field_sha256") == self.digest, "stress_field", "metadata_binds_actual_table")
            audit.check(info.get("table_semantics", "").startswith("stress_background_pa stores only the residual"),
                        "stress_field", "residual_not_total_semantics")
        audit.check(metadata.get("field_is_shared_across_cases") is True, "stress_field", "one_shared_declared_field")

    def validate(self, config: dict[str, Any], config_path: Path, entry: dict[str, Any], data: dict[str, np.ndarray],
                 audit: Audit, scope: str) -> dict[str, Any]:
        settings = config.get("geology", {})
        audit.check(settings.get("provider") == "tabulated_layered", scope, "stress:tabulated_provider_used")
        audit.check(settings.get("field_sha256") == self.digest == entry.get("stress_field_sha256", self.digest),
                    scope, "stress:shared_field_sha256")
        field_path = Path(settings.get("field_file", ""))
        field_path = field_path if field_path.is_absolute() else config_path.parent / field_path
        audit.check(field_path.is_file() and sha256(field_path) == self.digest, scope, "stress:actual_config_field_bytes")
        x, depth = np.asarray(data["x_m"], dtype=float), np.asarray(data["depth_m"], dtype=float)
        tops = np.asarray([layer["top_depth_m"] for layer in config["layers"]], dtype=float)
        indices = np.searchsorted(tops, depth, side="right") - 1
        baseline = np.asarray([layer["stress_pa"] for layer in config["layers"]], dtype=float)[indices]
        reference = np.asarray([layer.get("stress_background_reference_pa", 0.0) for layer in config["layers"]], dtype=float)[indices]
        audit.check(np.all(reference == 0), scope, "stress:declared_zero_background_references")
        if self.interpolator is None:
            raise ValueError("Frozen stress interpolator is unavailable")
        residual = self.interpolator(np.column_stack((depth, x)))
        expected = baseline + residual - reference
        actual = np.asarray(data["stress_pa"], dtype=float)
        maximum_error = float(np.max(np.abs(actual - expected)))
        audit.check(np.allclose(actual, expected, rtol=0, atol=1e-7), scope, "stress:actual_solver_SigmaO_matches_frozen_RGI", str(maximum_error))
        if "stress_residual_pa" in data:
            audit.check(np.allclose(data["stress_residual_pa"], residual - reference, rtol=0, atol=1e-7),
                        scope, "stress:saved_residual_provenance_matches")
        nx, ny = int(data["nx"]), int(data["ny"])
        row_spread = np.ptp(actual.reshape(ny, nx), axis=1)
        audit.check(float(np.max(row_spread)) > 1.0, scope, "stress:PDE_array_has_horizontal_heterogeneity")
        overlap_count, maximum_overlap_error = 0, 0.0
        case_id = str(entry["case_id"])
        for px, pz, value in zip(x, depth, actual):
            key = (round(float(px), 9), round(float(pz), 9))
            previous = self.values.get(key)
            if previous is None:
                self.values[key] = (float(value), case_id)
            elif previous[1] != case_id:
                overlap_count += 1
                maximum_overlap_error = max(maximum_overlap_error, abs(float(value) - previous[0]))
        audit.check(maximum_overlap_error <= 1e-7, scope, "stress:same_physical_coordinates_across_windows", str(maximum_overlap_error))
        self.cross_window_cells += overlap_count
        self.cross_window_max_difference_pa = max(self.cross_window_max_difference_pa, maximum_overlap_error)
        record = {"case_id": case_id, "stress_field_sha256": self.digest,
                  "actual_solver_array_max_error_pa": maximum_error,
                  "maximum_horizontal_range_pa": float(np.max(row_spread)),
                  "overlapping_other_window_cells": overlap_count, "max_overlap_error_pa": maximum_overlap_error}
        self.case_records.append(record)
        return record

    def report(self) -> dict[str, Any]:
        return {"field_sha256": self.digest, "independent_rule": "RGI((depth_m,x_m), residual) + sharp layer.stress_pa - layer.reference",
                "unique_physical_grid_coordinates": len(self.values), "cross_window_cells_checked": self.cross_window_cells,
                "cross_window_max_difference_pa": self.cross_window_max_difference_pa,
                "case_checks": self.case_records, "production_geology_imported": False}


def independent_front_geometry(data: dict[str, np.ndarray]) -> tuple[Any, dict[str, Any]]:
    """Use an endpoint graph and GEOS intersections, independently of plotting."""
    front = np.asarray(data["front_segments_m"], dtype=float)
    if front.ndim != 2 or front.shape[1] != 4 or not np.all(np.isfinite(front)):
        raise ValueError("Invalid saved front")
    tolerance = max(float(np.ptp(front[:, (0, 2)])), float(np.ptp(front[:, (1, 3)])), 1.0) * 1e-9
    nodes: list[np.ndarray] = []
    buckets: dict[tuple[int, int], list[int]] = {}
    adjacent: dict[int, list[int]] = {}

    def node_id(point: np.ndarray) -> int:
        key = tuple(np.floor(point / tolerance).astype(np.int64))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for index in buckets.get((key[0] + dx, key[1] + dz), []):
                    if np.linalg.norm(nodes[index] - point) <= tolerance:
                        return index
        index = len(nodes)
        nodes.append(point.copy())
        buckets.setdefault(key, []).append(index)
        adjacent[index] = []
        return index

    for first, last in front.reshape(-1, 2, 2):
        a, b = node_id(first), node_id(last)
        if a == b:
            raise ValueError("Degenerate front edge")
        adjacent[a].append(b)
        adjacent[b].append(a)
    if any(len(edges) != 2 for edges in adjacent.values()):
        raise ValueError("Saved front does not consist of degree-two closed rings")
    remaining = set(adjacent)
    rings = []
    geometry: Any = GeometryCollection()
    while remaining:
        start = min(remaining)
        ids, previous, current = [start], -1, start
        while True:
            choices = adjacent[current]
            nxt = choices[0] if choices[0] != previous else choices[1]
            previous, current = current, nxt
            if current == start:
                break
            if current in ids:
                raise ValueError("A front ring revisits a non-start vertex")
            ids.append(current)
        remaining.difference_update(ids)
        polygon = Polygon(np.asarray([nodes[index] for index in ids]))
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError("Saved front ring is not a valid polygon")
        rings.append(polygon)
        geometry = geometry.symmetric_difference(polygon)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Saved compound front is invalid")
    hx, hy = float(data["hx_m"]), float(data["hy_m"])
    x, z, fill = data["x_m"], data["depth_m"], data["fill_fraction"]
    xmin, zmin, xmax, zmax = geometry.bounds
    candidates = np.flatnonzero((x + hx/2 >= xmin) & (x - hx/2 <= xmax) & (z + hy/2 >= zmin) & (z - hy/2 <= zmax))
    boxes = shapely.box(x[candidates]-hx/2, z[candidates]-hy/2, x[candidates]+hx/2, z[candidates]+hy/2)
    fractions = shapely.area(shapely.intersection(geometry, boxes)) / (hx * hy)
    differences = np.abs(fractions - fill[candidates])
    outside = np.ones(len(fill), dtype=bool)
    outside[candidates] = False
    maximum = max(float(np.max(differences)) if len(differences) else 0., float(np.max(np.abs(fill[outside]))) if np.any(outside) else 0.)
    partial = (fill[candidates] > 0) & (fill[candidates] < 1)
    partial_error = float(np.max(differences[partial])) if np.any(partial) else 0.
    fill_area = float(np.sum(fill) * hx * hy)
    area_error = abs(float(geometry.area) - fill_area)
    return geometry, {"method": "Independent endpoint graph + Shapely/GEOS even-odd polygon and rectangular intersections",
                      "component_count": len(rings), "candidate_cells_checked": len(candidates),
                      "max_all_cell_fraction_error": maximum, "max_partial_fraction_error": partial_error,
                      "polygon_area_m2": float(geometry.area), "fill_area_m2": fill_area,
                      "area_error_m2": area_error, "passed": maximum <= 1e-7 and area_error <= 1e-7,
                      "production_geometry_imported": False}


def fill_weighted_metrics(data: dict[str, np.ndarray], geometry: Any) -> dict[str, float]:
    nx, ny = int(data["nx"]), int(data["ny"])
    hx, hy = float(data["hx_m"]), float(data["hy_m"])
    fill = data["fill_fraction"].reshape(ny, nx)
    x = data["x_m"].reshape(ny, nx)[0]
    depth = data["depth_m"].reshape(ny, nx)[:, 0]
    row_lengths, column_heights = fill.sum(axis=1) * hx, fill.sum(axis=0) * hy
    tied = np.flatnonzero(np.isclose(row_lengths, row_lengths.max(), rtol=0, atol=1e-10))
    source_x, source_z = float(data["source_actual_x_m"]), float(data["source_actual_depth_m"])
    reference_row = int(min(tied, key=lambda j: (abs(depth[j] - source_z), depth[j])))
    left = 0.
    for index, center in enumerate(x):
        if center + hx/2 <= source_x:
            fraction = 1.
        elif center - hx/2 >= source_x:
            fraction = 0.
        else:
            z0, z1 = depth[reference_row] - hy/2, depth[reference_row] + hy/2
            a = geometry.intersection(box(center-hx/2, z0, source_x, z1)).area
            b = geometry.intersection(box(source_x, z0, center+hx/2, z1)).area
            fraction = a / (a + b) if a + b > 1e-15 else .5
        left += float(fill[reference_row, index] * fraction * hx)
    return {"L_max_fill_mean_m": float(row_lengths.max()), "H_max_fill_mean_m": float(column_heights.max()),
            "L_max_ref_row_depth_m": float(depth[reference_row]), "L_left_fill_mean_m": left,
            "L_right_fill_mean_m": float(row_lengths.max()) - left,
            "L_max_active_count_m": float(data["active"].reshape(ny, nx).sum(axis=1).max() * hx),
            "H_max_active_count_m": float(data["active"].reshape(ny, nx).sum(axis=0).max() * hy)}


def numeric_array_equal(actual: np.ndarray, expected: np.ndarray) -> bool:
    if actual.shape != expected.shape:
        return False
    converted = np.asarray(actual, dtype=expected.dtype)
    if expected.dtype.kind in "fciub":
        return bool(np.array_equal(np.ascontiguousarray(converted).view(np.uint8),
                                   np.ascontiguousarray(expected).view(np.uint8)))
    return bool(np.array_equal(converted, expected))


def audit_cells_csv(path: Path, data: dict[str, np.ndarray], seed_time: float,
                    layers: list[dict[str, Any]], audit: Audit, scope: str) -> dict[str, int]:
    # The exporter uses repr(float); round_trip avoids a lossy default parser.
    table = pd.read_csv(path, float_precision="round_trip")
    count = len(data["x_m"])
    audit.check(len(table) == count, scope, "csv:grid_row_count", f"{len(table)} vs {count}")
    expected_names = [name for name, value in data.items() if value.ndim == 1 and len(value) == count]
    required = {"cell_id", "time_s", "solver_time_s", "seed_time_s", "injection_duration_s",
                "target_coal_vertical_overlap_fraction", *expected_names}
    audit.check(required.issubset(table.columns), scope, "csv:all_original_cell_arrays_present",
                str(sorted(required - set(table.columns))))
    if len(table) != count:
        return {"rows": len(table), "original_array_columns": 0}
    audit.check(np.array_equal(table["cell_id"].to_numpy(), np.arange(count)), scope, "csv:cell_order")
    for name in expected_names:
        if name not in table:
            continue
        expected = data[name]
        values = table[name].to_numpy()
        if expected.dtype.kind == "b" and values.dtype.kind not in "b":
            tokens = [str(item).lower() for item in values]
            audit.check(all(token in {"true", "false"} for token in tokens), scope, "csv:valid_boolean_tokens:" + name)
            values = np.array([token == "true" for token in tokens], dtype=bool)
        audit.check(numeric_array_equal(values, expected), scope, "csv:exact:" + name)
    for name, value in (("time_s", float(data["time_s"])), ("solver_time_s", float(data["time_s"])),
                        ("seed_time_s", seed_time), ("injection_duration_s", float(data["time_s"]) - seed_time)):
        if name in table:
            audit.check(bool(np.all(table[name].to_numpy() == value)), scope, "csv:clock:" + name)
    if "target_coal_vertical_overlap_fraction" in table:
        expected_overlap = coal_overlap(data["depth_m"].astype(float), float(data["hy_m"]), layers)
        audit.check(np.allclose(table["target_coal_vertical_overlap_fraction"].to_numpy(), expected_overlap,
                                rtol=0, atol=1e-13), scope, "csv:original_target_layer_overlap")
    return {"rows": count, "original_array_columns": len(expected_names)}


def load_state(path: Path) -> dict[str, np.ndarray]:
    def decode(payload: bytes) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(payload), allow_pickle=False) as state:
            return {name: np.array(state[name], copy=True) for name in state.files}
    return stable_read(path, decode)


def state_stats(data: dict[str, np.ndarray]) -> dict[str, Any]:
    active = data["active"].astype(bool)
    closed = data["closed"].astype(bool)
    width, fill = data["aperture_m"], data["fill_fraction"]
    pnet, fluid = data["net_pressure_pa"][active], data["fluid_pressure_pa"][active]
    front = data["front_segments_m"]
    cell_area = float(data["hx_m"]) * float(data["hy_m"])
    return {
        "grid_cells": len(width), "active_cells": int(active.sum()), "closed_cells": int(closed.sum()),
        "time_s": float(data["time_s"]), "area_m2": float(np.sum(fill) * cell_area),
        "volume_m3": float(np.sum(width) * cell_area), "max_aperture_mm": float(np.max(width) * 1000),
        "length_m": float(np.ptp(front[:, [0, 2]])), "height_m": float(np.ptp(front[:, [1, 3]])),
        "top_depth_m": float(np.min(front[:, [1, 3]])), "bottom_depth_m": float(np.max(front[:, [1, 3]])),
        "pnet_min_mpa": float(np.min(pnet)) / 1e6, "pnet_max_mpa": float(np.max(pnet)) / 1e6,
        "absolute_fluid_pressure_min_mpa": float(np.min(fluid)) / 1e6,
        "absolute_fluid_pressure_max_mpa": float(np.max(fluid)) / 1e6,
        "negative_fluid_cells": int(np.sum(fluid < 0)),
        "abs_pnet_gt100mpa_cells": int(np.sum(np.abs(pnet) > 1e8)),
        "abs_pnet_gt1000mpa_cells": int(np.sum(np.abs(pnet) > 1e9)),
        "nonfinite_active_pressure_cells": int(np.sum(~np.isfinite(pnet)) + np.sum(~np.isfinite(fluid))),
        "nonfinite_all_pressure_cells": int(np.sum(~np.isfinite(data["net_pressure_pa"])) + np.sum(~np.isfinite(data["fluid_pressure_pa"]))),
        "negative_aperture_cells": int(np.sum(width < 0)),
        "aperture_below_tolerance_cells": int(np.sum(width < -1e-10)),
        "positive_aperture_outside_active_cells": int(np.sum((width > 1e-12) & ~active)),
        "closed_outside_active_cells": int(np.sum(closed & ~active)),
    }


def check_image(path: Path, audit: Audit, scope: str) -> None:
    try:
        with Image.open(path) as image:
            audit.check(image.format == "PNG", scope, "figure:PNG_format", str(path))
            audit.check(image.width >= 100 and image.height >= 100, scope, "figure:nonempty_dimensions", str(path))
            image.verify()
    except (OSError, ValueError) as error:
        audit.check(False, scope, "figure:readable", repr(error))


def confirm_solver_stress_export(results: Path, audit: Audit, scope: str) -> dict[str, Any]:
    source = results / "source_snapshot/run.py"
    if not audit.check(source.is_file(), scope, "stress:frozen_export_source_present"):
        return {}
    tree = ast.parse(source.read_text(encoding="utf-8"))
    values = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ExportController":
            for function in node.body:
                if isinstance(function, ast.FunctionDef) and function.name == "export_state":
                    for expression in ast.walk(function):
                        if isinstance(expression, ast.Dict):
                            for key, value in zip(expression.keys, expression.values):
                                if isinstance(key, ast.Constant) and key.value == "stress_pa":
                                    values.append(ast.unparse(value))
    digest = sha256(source)
    audit.check(values == ["self.solid_prop.SigmaO"], scope, "stress:raw_array_is_actual_solver_material", str(values))
    provenance_path = results / "run_provenance.json"
    if provenance_path.is_file():
        provenance = load_json(provenance_path)
        rows = [item for item in provenance.get("code_files", []) if Path(item.get("path", "")).name == "run.py"]
        audit.check(bool(rows) and any(item.get("sha256") == digest for item in rows), scope, "stress:frozen_export_source_identity")
    else:
        audit.check(False, scope, "stress:run_provenance_present")
    return {"source_sha256": digest, "stress_array_export_expression": values,
            "source_imported_or_executed": False}


def check_figure_version(root: Path, figure: Path, raw_path: Path, metadata: dict[str, Any],
                         audit: Audit, scope: str, seed_time_s: float | None = None) -> None:
    expected_renderer = sha256(root / "code/render_results.py")
    expected_geometry = sha256(root / "code/fracture_geometry.py")
    audit.check(metadata.get("renderer_sha256") == expected_renderer, scope, "clip:current_renderer_sha256")
    audit.check(metadata.get("front_geometry_sha256") == expected_geometry, scope, "clip:current_geometry_sha256")
    audit.check("clipped to the exact saved" in metadata.get("partial_cell_rendering", ""), scope, "clip:declared_exact_front_method")
    records = [figure.with_suffix(".render.json"), Path(str(figure) + ".render.json")]
    provenance = next((path for path in records if path.is_file()), None)
    if provenance is not None:
        record = load_json(provenance)
        image_hash = record.get("image_sha256", record.get("png_sha256", record.get("figure_sha256")))
        raw_hash = record.get("source_npz_sha256", record.get("raw_npz_sha256", record.get("raw_sha256")))
        geometry_hash = record.get("geometry_sha256", record.get("front_geometry_sha256"))
        audit.check(image_hash == sha256(figure), scope, "clip:per_image_pixel_file_hash")
        audit.check(raw_hash == sha256(raw_path), scope, "clip:per_image_raw_state_hash")
        audit.check(record.get("renderer_sha256") == expected_renderer and geometry_hash == expected_geometry,
                    scope, "clip:per_image_code_versions")
        audit.check(record.get("exact_front_clip") is True, scope, "clip:per_image_exact_front_flag")
        with np.load(raw_path, allow_pickle=False) as source:
            raw_time = float(source["time_s"])
        audit.close(record.get("solver_time_s"), raw_time, scope, "clip:per_image_original_clock", atol=1e-8, rtol=0)
        if seed_time_s is not None:
            audit.close(record.get("injection_duration_s"), raw_time - seed_time_s,
                        scope, "clip:per_image_actual_injection_duration", atol=1e-8, rtol=0)
    else:
        newest_source = max((root / "code/render_results.py").stat().st_mtime,
                            (root / "code/fracture_geometry.py").stat().st_mtime)
        audit.check(figure.stat().st_mtime + 2 >= newest_source, scope, "clip:image_fresh_after_current_code")
        audit.warn(scope, "clip:no_individual_render_manifest", "Global code hashes and PNG freshness checked; no per-PNG raw/code/hash binding was available")


def audit_solver_identity(run_dir: Path, entry: dict[str, Any], identity: dict[str, Any],
                          audit: Audit, scope: str) -> dict[str, Any]:
    """Require explicit numerical variants and independent frozen-source checks."""
    mode = identity.get("mode")
    recovery = mode == "implicit_incremental_contact_consistent_carter_v12"
    deep = mode == "implicit_incremental_contact_deep_retry24" or recovery
    audit.check(mode in {"implicit_incremental_contact", "implicit_incremental_contact_deep_retry24",
                        "implicit_incremental_contact_consistent_carter_v12"}
                and identity.get("front_scheme") == "implicit", scope, "solver:existing_v11_mode", str(mode))
    if not deep:
        audit.check(identity.get("numerical_changes_beyond_declared_v11") is False,
                    scope, "solver:no_undeclared_adapter_changes")
        return {"mode": mode, "retry_variant": "original_retry8"}
    settings = entry.get("declared_retry_settings", {})
    expected_variant = "consistent_carter_v12" if recovery else "deep_retry24"
    audit.check(expected_variant in str(entry.get("numerical_variant", ""))
                and settings.get("maxReattempts") == 24 and settings.get("reAttemptFactor") == .8,
                scope, "solver:deep24_explicit_campaign_declaration")
    audit.check(identity.get("numerical_changes_beyond_declared_v11") is True
                and identity.get("physical_parameters_changed") is False
                and identity.get("source_project_mutated") is False,
                scope, "solver:deep24_only_declared_numerical_change")
    controls = identity.get("declared_retry_controls", {})
    audit.check(controls.get("maxReattempts") == 24 and controls.get("reAttemptFactor") == .8,
                scope, "solver:deep24_adapter_declaration")
    path = run_dir / "actual_retry_settings.json"
    actual = load_json(path) if path.is_file() else {}
    audit.check(actual.get("actual_child_controls_observed") is True
                and actual.get("observed_advance_calls", 0) > 0,
                scope, "solver:deep24_real_child_observed")
    for moment in ("first_call", "last_call"):
        record = actual.get(moment, {})
        audit.check(record.get("actual_maxReattempts") == 24 and record.get("actual_reAttemptFactor") == .8,
                    scope, "solver:deep24_actual:" + moment)
    audit.check(actual.get("original_method_called_unchanged") is True and
                all(actual.get(key) is False for key in ("PDE_function_changed", "guard_changed", "scheduler_changed",
                                                        "pressure_or_width_tolerance_changed", "stock_rollback_counters_changed")),
                scope, "solver:deep24_native_PDE_safeguards_unchanged")
    evidence = {}
    if recovery:
        from recovery_audit import identity as audit_recovery_identity, accepted_pressure
        evidence = audit_recovery_identity(run_dir, audit, scope)
        evidence.update(accepted_pressure(run_dir, audit, scope))
    return {"mode": mode, "retry_variant": "consistent_carter_v12" if recovery else "deep_retry24_factor08",
            "recovery_evidence": evidence, "actual_controls": actual,
            "actual_controls_sha256": sha256(path) if path.is_file() else None}


def audit_terminal_qualification(root: Path, entry: dict[str, Any], target_config: Path,
                                 audit: Audit, scope: str) -> dict[str, Any]:
    """Recheck an isolated prefix audit without importing its validator/solver."""
    start = len(audit.errors)
    audit_path = asset_path(root, entry.get("terminal_snapshot_audit"), audit, scope, "prefix:audit")
    if audit_path is None:
        return {"qualified": False}
    report = load_json(audit_path)
    run = (root / entry["run_directory"]).resolve()
    folder = audit_path.parent
    target = requested_duration(entry)
    audit.check(report.get("passed") is True and report.get("schema_version") == 1 and
                report.get("adoption_kind") == "actual_saved_terminal_snapshot_prefix_numeric_audit",
                scope, "prefix:explicit_qualification_kind")
    audit.check(Path(report.get("source_run", "")).resolve() == run, scope, "prefix:actual_source_run")
    audit.close(report.get("target_duration_s"), target, scope, "prefix:target_duration", rtol=0, atol=1e-8)
    audit.close(report.get("target_model_time_s"), float(entry["solver_target_time_s"]), scope, "prefix:target_clock", rtol=0, atol=1e-8)
    audit.close(report.get("injection_rate_m3_s"), .03, scope, "prefix:rate", rtol=0, atol=0)
    audit.close(report.get("nominal_added_volume_m3"), .03 * target, scope, "prefix:added_volume", rtol=0, atol=1e-9)
    audit.check(report.get("physical_validation_claimed") is False and report.get("PDE_launched") is False
                and report.get("source_run_child_success_claimed") is False
                and report.get("source_run_terminal_time_relabelled") is False and report.get("no_interpolated_states") is True,
                scope, "prefix:no_relabelled_success_or_physics_claim")
    gates = report.get("checks", {})
    required = {"physical_config_equal_except_schedule", "Q_is_003", "frozen_field_hash_matches",
                "frozen_sources_inputs_match_manifest", "source_config_matches_results", "actual_seed_and_terminal_saved",
                "all_new_requested_snapshots_exist", "current_accepted_capture_identity", "current_branch_reached_target",
                "current_history_prefix_still_identical", "copied_immutable_source_bytes_still_identical", "all_prefix_numerical_checks_pass"}
    audit.check(required <= set(gates) and all(value is True for value in gates.values()), scope, "prefix:all_mandatory_gates")
    audit.check(report.get("new_config_sha256") == sha256(target_config), scope, "prefix:target_config_hash")
    audit.check(report.get("source_config_sha256") == sha256(run / "config.json"), scope, "prefix:source_config_hash")
    audit.check(report.get("source_exported_config_sha256") == sha256(run / "results/config.json"), scope, "prefix:exported_config_hash")
    source_cfg, new_cfg = load_json(run / "config.json"), load_json(target_config)
    omit = {"final_time_s", "snapshot_times_s"}
    audit.check({k:v for k,v in source_cfg.items() if k not in omit} == {k:v for k,v in new_cfg.items() if k not in omit},
                scope, "prefix:physical_and_numerical_config_equal_except_schedule")
    raw = (run / report.get("raw_npz_rel", "")).resolve()
    audit.check(within(run, raw) and raw.is_file(), scope, "prefix:raw_inside_actual_run")
    audit.check(raw.is_file() and sha256(raw) == report.get("raw_npz_sha256"), scope, "prefix:original_raw_hash")
    if raw.is_file():
        actual = load_state(raw)
        audit.close(float(actual["time_s"]), report.get("target_model_time_s"), scope, "prefix:real_raw_target_clock", atol=1e-8, rtol=0)
    original = report.get("original_validator", {})
    excluded = {"solver_reported_no_failure", "final_time_reached", "all_requested_snapshots_exported", "final_snapshot_matches_final_time"}
    audit.check(set(original.get("excluded_long_run_checks", [])) == excluded and original.get("failed_prefix_numerical_checks") == [],
                scope, "prefix:only_four_documented_endpoint_exemptions")
    validation_path = (folder / original.get("report_rel", "")).resolve()
    audit.check(within(folder, validation_path) and validation_path.is_file() and sha256(validation_path) == original.get("report_sha256"),
                scope, "prefix:original_validator_report_hash")
    validation = load_json(validation_path)
    failures = [k for k,v in validation.get("checks", {}).items() if v is not True]
    audit.check(bool(validation.get("checks")) and set(failures) <= excluded and
                set(failures) == set(original.get("all_failed_checks", [])) and
                validation.get("passed") == original.get("original_passed"), scope, "prefix:retained_original_checks")
    state_entries = report.get("per_state_reports", [])
    audit.check(bool(state_entries) and any(item.get("raw_npz_sha256") == report.get("raw_npz_sha256") for item in state_entries),
                scope, "prefix:terminal_per_state_report_present")
    for item in state_entries:
        state_file = (run / item["raw_npz_rel"]).resolve()
        per_file = (folder / item["report_rel"]).resolve()
        audit.check(within(run, state_file) and sha256(state_file) == item.get("raw_npz_sha256") and
                    within(folder, per_file) and sha256(per_file) == item.get("report_sha256"), scope, "prefix:per_state_hashes")
        per = load_json(per_file)
        audit.check(item.get("passed") is True and bool(per.get("checks")) and all(v is True for v in per["checks"].values()),
                    scope, "prefix:per_state_original_numerical_checks")
    mapping_path = (folder / report["source_hash_mapping_rel"]).resolve()
    mappings = load_json(mapping_path)
    for item in mappings:
        if item.get("copy"):
            copied = (folder / item["copy"]).resolve()
            audit.check(within(folder, copied) and sha256(copied) == item["sha256"], scope, "prefix:audited_copy_hash")
        elif item.get("role", "").startswith("read_only_capture"):
            audit.check(sha256(Path(item["source"])) == item["sha256"], scope, "prefix:immutable_safe_capture_hash")
    # Reconstruct the current accepted branch after any native time rollback.
    source_lines = stable_read(run / "results/history.csv", lambda b: b.splitlines(keepends=True))
    header = source_lines[0]
    names = next(csv.reader([header.decode("utf-8-sig")]))
    tcol = names.index("time_s")
    branch = []
    for line in source_lines[1:]:
        values = next(csv.reader([line.decode("utf-8-sig")]))
        if len(values) != len(names):
            raise ValueError("Incomplete current accepted history row")
        moment = float(values[tcol])
        while branch and branch[-1][0] >= moment - 1e-10:
            branch.pop()
        branch.append((moment, line))
    end = report["target_model_time_s"]
    prefix = header + b"".join(line for moment, line in branch if moment <= end + 1e-7)
    audit.check(bool(branch) and branch[-1][0] >= end - 1e-7 and
                any(abs(moment-end) < 1e-7 for moment,_ in branch) and prefix == (folder / "view/history.csv").read_bytes(),
                scope, "prefix:current_branch_and_terminal_still_accepted")
    manifest = load_json(run / "launch_manifest.json")
    for item in manifest.get("sources", []) + manifest.get("inputs", []):
        audit.check(sha256(Path(item["path"])) == item["sha256"], scope, "prefix:original_frozen_source_and_input_hash")
    validator_source = Path(original.get("path", ""))
    audit.check(sha256(validator_source) == original.get("sha256") and any(Path(s["path"]).resolve() == validator_source.resolve()
                and s["sha256"] == original.get("sha256") for s in manifest.get("sources", [])), scope, "prefix:original_validator_identified")
    capture = load_json(folder / report["capture_identity_rel"])
    audit.check(capture.get("passed") is True and all(all(v is True for v in item.get("checks", {}).values()) for item in capture.get("states", [])),
                scope, "prefix:current_accepted_safe_capture_identity")
    risk = load_json(folder / report["pressure_risk_rel"])
    audit.check(risk.get("pressure_or_arrays_clipped") is False and risk.get("physical_validation_claimed") is False,
                scope, "prefix:pressure_risk_without_clipping_or_physical_claim")
    if risk.get("physical_pressure_risk_observed_in_prefix"):
        audit.warn(scope, "pressure:accepted_prefix_negative_absolute_fluid_pressure", "Negative absolute fluid pressure occurs in the accepted prefix; numerical agreement is not physical validation. Original values and timing retained in the linked pressure-risk audit.")
    return {"qualified": len(audit.errors) == start, "audit_path": audit_path.relative_to(root).as_posix(),
            "audit_sha256": sha256(audit_path), "report": report, "validation": validation,
            "pressure_risk": risk, "raw_path": raw, "view_root": folder / "view"}


def audit_case(root: Path, entry: dict[str, Any], row: dict[str, Any], metadata: dict[str, Any],
               layers: list[dict[str, Any]], audit: Audit, field: FrozenStressAudit | None = None) -> dict[str, Any]:
    scope = str(entry["case_id"])
    start_errors = len(audit.errors)
    result_record: dict[str, Any] = {"case_id": scope, "status": row.get("status"), "injection_depth_m": entry["injection_depth_m"]}
    config_path = asset_path(root, entry.get("config"), audit, scope, "config")
    if config_path is None:
        return {**result_record, "data_consistent": False}
    config = load_json(config_path)
    target_duration = requested_duration(metadata, entry)
    result_record["numerical_settings"] = {key: config.get(key) for key in ("time_step_prefactor", "max_time_steps", "compute_backend", "mesh")}
    result_record["declared_numerical_variant"] = entry.get("numerical_variant", config.get("scan_metadata", {}).get("numerical_variant"))
    run_dir = (root / entry.get("run_directory", f"runs/{scope}")).resolve()
    if not audit.check(within(root, run_dir), scope, "run:inside_delivery", str(run_dir)):
        return {**result_record, "data_consistent": False}
    results = run_dir / "results"
    prefix = audit_terminal_qualification(root, entry, config_path, audit, scope) if entry.get("terminal_snapshot_audit") else {}
    prefix_qualified = prefix.get("qualified") is True
    result_record["completion_qualification"] = "independent_saved_snapshot_prefix_audit" if prefix_qualified else "original_child_execution_and_validation"
    if prefix:
        result_record["terminal_snapshot_audit"] = {key: value for key,value in prefix.items() if key not in ("raw_path", "view_root", "validation")}
    for name in (("history.csv", "seed_state.npz") if prefix else ("summary.json", "validation.json", "history.csv", "seed_state.npz")):
        audit.check((results / name).is_file(), scope, "run:required:" + name)
    for name in (("execution.json", "launch_manifest.json", "coal_adapter_identity.json") if prefix
                 else ("execution.json", "child_execution.json", "launch_manifest.json", "coal_adapter_identity.json")):
        audit.check((run_dir / name).is_file(), scope, "run:required:" + name)
    summary = load_json(results / "summary.json") if (results / "summary.json").exists() else (load_json(prefix["view_root"] / "summary.json") if prefix else {})
    validation = load_json(results / "validation.json") if (results / "validation.json").exists() else {}
    execution = load_json(run_dir / "execution.json") if (run_dir / "execution.json").exists() else {}
    child = load_json(run_dir / "child_execution.json") if (run_dir / "child_execution.json").exists() else {}
    manifest = load_json(run_dir / "launch_manifest.json") if (run_dir / "launch_manifest.json").exists() else {}
    identity = load_json(run_dir / "coal_adapter_identity.json") if (run_dir / "coal_adapter_identity.json").exists() else {}
    if field is not None:
        result_record["actual_stress_export_provenance"] = confirm_solver_stress_export(results, audit, scope)
        geology_path = results / "geology_metadata.json"
        if audit.check(geology_path.is_file(), scope, "stress:actual_geology_metadata_present"):
            actual_geology = load_json(geology_path)
            audit.check(actual_geology.get("provider") == "tabulated_layered", scope, "stress:actual_geology_provider")
            audit.check(any(source.get("sha256") == field.digest for source in actual_geology.get("source_files", [])),
                        scope, "stress:actual_geology_binds_shared_field")
    result_record["solver_identity"] = audit_solver_identity(run_dir, entry, identity, audit, scope)
    audit.check(summary.get("solver_commit") == FIXED_COMMIT, scope, "solver:pinned_commit")
    if prefix:
        audit.check(sha256(run_dir / "config.json") == manifest.get("config_effective", {}).get("sha256"), scope, "config:audited_source_frozen_effective_sha256")
    elif manifest.get("config_source", {}).get("sha256"):
        audit.check(sha256(config_path) == manifest["config_source"]["sha256"], scope, "config:frozen_source_sha256")
    else:
        audit.check(False, scope, "config:frozen_source_sha256", "No source hash in launch manifest")
    audit.close(config.get("injection_depth_m"), entry["injection_depth_m"], scope, "config:depth", atol=1e-9, rtol=0)
    audit.close(config.get("injection_rate_m3_s"), metadata.get("injection_rate_m3_s"), scope, "config:common_rate", atol=0, rtol=0)
    for physical_key in ("young_modulus_pa", "poisson_ratio", "viscosity_pa_s", "initial_radius_m"):
        audit.close(config.get(physical_key), metadata.get(physical_key), scope, "config:global_" + physical_key)
    audit.check(not any("young_modulus_pa" in layer or "poisson_ratio" in layer for layer in config["layers"]),
                scope, "config:no_false_layered_elasticity")
    interior = [layer for layer in config["layers"] if layer["top_depth_m"] >= 1950 and layer["bottom_depth_m"] <= 2100]
    audit.check(len(interior) == len(layers), scope, "config:57_original_layers")
    for original, configured in zip(layers, interior):
        for source_key, solver_key, scale in (("z_top_m", "top_depth_m", 1), ("z_bottom_m", "bottom_depth_m", 1),
                                               ("shmin_MPa", "stress_pa", 1e6), ("C_L_m_sqrts", "carter_m_sqrt_s", 1)):
            audit.close(configured.get(solver_key), original[source_key] * scale, scope,
                        "config:layer:" + str(original["display_id"]) + ":" + solver_key, atol=1e-13 if scale == 1 else 1e-7, rtol=0)
    raw_path = asset_path(root, row.get("raw_npz"), audit, scope, "raw_npz")
    if raw_path is None:
        audit.check(False, scope, "completion:actual_state_missing", str(row.get("status")))
        return {**result_record, "data_consistent": False, "completed": False}
    before_hash = sha256(raw_path)
    result_record["raw_npz"] = raw_path.relative_to(root).as_posix()
    audit.check(before_hash == row.get("source_npz_sha256"), scope, "raw:summary_hash")
    data = load_state(raw_path)
    count = len(data["x_m"])
    audit.check(count == int(data["nx"]) * int(data["ny"]), scope, "grid:nx_times_ny")
    for key in ("x_m", "depth_m", "aperture_m", "net_pressure_pa", "fluid_pressure_pa", "active", "channel", "closed",
                "fully_traversed", "fill_fraction", "stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"):
        audit.check(data[key].shape == (count,), scope, "grid:cell_array_shape:" + key)
    audit.check(np.all(np.isfinite(data["x_m"])) and np.all(np.isfinite(data["depth_m"])), scope, "grid:finite_coordinates")
    stats = state_stats(data)
    result_record.update(stats)
    actual_time = stats["time_s"]
    seed = load_state(results / "seed_state.npz")
    seed_time = float(seed["time_s"])
    seed_volume = float(np.sum(seed["aperture_m"]) * float(seed["hx_m"]) * float(seed["hy_m"]))
    duration = actual_time - seed_time
    rate = float(config["injection_rate_m3_s"])
    audit.close(summary.get("seed_time_s"), seed_time, scope, "time:seed_source", atol=1e-9, rtol=0)
    audit.close(summary.get("seed_volume_m3"), seed_volume, scope, "mass:seed_source", atol=1e-12)
    audit.close(config.get("final_time_s"), seed_time + target_duration, scope, "time:full_declared_duration_config", atol=1e-8, rtol=0)
    audit.close(row.get("solver_time_s"), actual_time, scope, "time:raw_clock_retained", atol=1e-8, rtol=0)
    audit.close(row.get("seed_time_s"), seed_time, scope, "time:display_seed", atol=1e-8, rtol=0)
    audit.close(row.get("last_time_s"), duration, scope, "time:display_elapsed", atol=1e-8, rtol=0)
    audit.close(row.get("injection_duration_s"), duration, scope, "time:actual_injection_duration", atol=1e-8, rtol=0)
    audit.check(row.get("time_display_mode") == "elapsed_from_seed", scope, "time:elapsed_mode")
    for key in ("area_m2", "volume_m3", "max_aperture_mm", "length_m", "height_m", "top_depth_m", "bottom_depth_m", "pnet_min_mpa", "pnet_max_mpa"):
        audit.close(row.get(key), stats[key], scope, "summary:raw:" + key, atol=1e-8)
    for key in ("active_cells", "closed_cells", "negative_fluid_cells", "abs_pnet_gt100mpa_cells", "abs_pnet_gt1000mpa_cells",
                "nonfinite_active_pressure_cells", "negative_aperture_cells"):
        audit.check(row.get(key) == stats[key], scope, "summary:raw:" + key, f"{row.get(key)} vs {stats[key]}")
    audit.check(stats["nonfinite_active_pressure_cells"] == 0, scope, "field:finite_active_pressure")
    audit.check(np.all(np.isfinite(data["aperture_m"])), scope, "field:finite_aperture")
    audit.check(stats["aperture_below_tolerance_cells"] == 0, scope, "field:nonnegative_aperture_tolerance")
    audit.check(stats["positive_aperture_outside_active_cells"] == 0, scope, "field:no_positive_aperture_outside_active")
    audit.check(stats["closed_outside_active_cells"] == 0, scope, "field:closed_subset_active")
    audit.check(np.all(np.isfinite(data["front_segments_m"])), scope, "field:finite_front")
    audit.check(np.all(np.isfinite(data["fill_fraction"])) and np.all((data["fill_fraction"] >= -1e-12) & (data["fill_fraction"] <= 1 + 1e-12)),
                scope, "field:fill_fraction_range")
    source_id = int(data["source_element"])
    expected_depth = float(entry["injection_depth_m"])
    for name in ("source_requested_depth_m", "source_actual_depth_m"):
        audit.close(float(data[name]), expected_depth, scope, "source:" + name, atol=1e-8, rtol=0)
    audit.check(bool(data["source_at_requested_coordinates"]), scope, "source:no_snapping")
    audit.close(float(data["depth_m"][source_id]), expected_depth, scope, "source:depth_grid_cell", atol=1e-8, rtol=0)
    audit.close(float(data["x_m"][source_id]), float(config.get("injection_x_m", 0)), scope, "source:x_grid_cell", atol=1e-8, rtol=0)
    active = data["active"].astype(bool)
    audit.check(np.allclose(data["fluid_pressure_pa"][active], (data["net_pressure_pa"] + data["stress_pa"])[active],
                            atol=1e-7, rtol=1e-13), scope, "pressure:saved_definition_identity")
    tops = np.asarray([layer["top_depth_m"] for layer in config["layers"]])
    layer_ids = np.searchsorted(tops, data["depth_m"], side="right") - 1
    covered = np.all((layer_ids >= 0) & (layer_ids < len(tops))) and np.all(data["depth_m"] <= config["layers"][-1]["bottom_depth_m"])
    if audit.check(covered, scope, "field:explicit_layer_domain_coverage"):
        checks = [("toughness_pa_sqrt_m", "toughness_pa_sqrt_m", 1e-7), ("carter_m_sqrt_s", "carter_m_sqrt_s", 1e-14)]
        if field is None:
            checks.append(("stress_pa", "stress_pa", 1e-7))
        for config_key, state_key, tolerance in checks:
            baseline = np.asarray([layer[config_key] for layer in config["layers"]])[layer_ids]
            audit.check(np.allclose(data[state_key], baseline, rtol=0, atol=tolerance), scope, "field:frozen_layer_" + state_key)
        if field is not None:
            result_record["frozen_stress_check"] = field.validate(config, config_path, entry, data, audit, scope)
    geometry, geometry_result = independent_front_geometry(data)
    audit.check(geometry_result["passed"], scope, "geometry:independent_polygon_matches_FillF", str(geometry_result))
    result_record["front_geometry"] = geometry_result
    result_record["fill_weighted_metrics"] = fill_weighted_metrics(data, geometry)
    with (results / "history.csv").open(encoding="utf-8-sig", newline="") as handle:
        history = list(csv.DictReader(handle))
    if prefix:
        with (prefix["view_root"] / "history.csv").open(encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
    times = np.asarray([float(record["time_s"]) for record in history])
    audit.check(len(history) >= 2 and np.all(np.diff(times) > 0), scope, "history:accepted_branch_strict_time")
    audit.close(float(history[-1]["time_s"]) if history else None, actual_time, scope, "history:terminal_state_time", atol=1e-8, rtol=0)
    matched = [record for record in history if abs(float(record["time_s"]) - actual_time) < 1e-7]
    last = matched[-1] if matched else {}
    audit.check(bool(last), scope, "history:state_has_mass_record")
    if last:
        leak = float(last["leakoff_m3"])
        pumped = rate * duration
        expected_volume = seed_volume + pumped - leak
        mass_error = abs(stats["volume_m3"] - expected_volume) / (seed_volume + pumped)
        result_record.update(seed_time_s=seed_time, injection_duration_s=duration, post_seed_injected_volume_m3=pumped,
                             leakoff_m3=leak, independently_recomputed_mass_relative_error=mass_error)
        for value, expected, key in ((row.get("leakoff_m3"), leak, "leakoff"),
                                      (row.get("post_seed_injected_volume_m3"), pumped, "actual_injected_volume"),
                                      (float(last["pumped_since_seed_m3"]), pumped, "history_actual_injected_volume"),
                                      (row.get("expected_volume_m3"), expected_volume, "expected_volume"),
                                      (row.get("mass_relative_error"), mass_error, "relative_error")):
            audit.close(value, expected, scope, "mass:" + key, atol=2e-11, rtol=1e-9)
        audit.check(mass_error <= 1e-3, scope, "mass:original_tolerance", str(mass_error))
    overlap = coal_overlap(data["depth_m"].astype(float), float(data["hy_m"]), layers)
    area_cell = float(data["hx_m"]) * float(data["hy_m"])
    audit.close(row.get("target_coal_area_m2"), float(np.sum(data["fill_fraction"] * overlap) * area_cell),
                scope, "target:original_mask_area", atol=1e-8)
    audit.close(row.get("target_coal_volume_m3"), float(np.sum(data["aperture_m"] * overlap) * area_cell),
                scope, "target:original_mask_volume", atol=1e-11)
    csv_path = asset_path(root, row.get("all_cells_csv"), audit, scope, "all_cells_csv")
    if csv_path is not None:
        result_record["csv"] = audit_cells_csv(csv_path, data, seed_time, layers, audit, scope)
    figure = asset_path(root, row.get("figure"), audit, scope, "terminal_figure")
    if figure is not None:
        check_image(figure, audit, scope)
        check_figure_version(root, figure, raw_path, metadata, audit, scope, seed_time)
    snapshots = row.get("snapshots", [])
    saved_times = []
    maximum_width_mm = stats["max_aperture_mm"]
    for index, frame in enumerate(snapshots):
        frame_scope = scope + f":frame{index}"
        frame_file = asset_path(root, frame.get("raw_npz"), audit, frame_scope, "raw_npz")
        if frame_file is None:
            continue
        frame_data = load_state(frame_file)
        frame_time = float(frame_data["time_s"])
        saved_times.append(frame_time)
        audit.close(frame.get("solver_time_s"), frame_time, frame_scope, "time:raw_clock", atol=1e-8, rtol=0)
        audit.close(frame.get("time_s"), frame_time - seed_time, frame_scope, "time:elapsed_clock", atol=1e-8, rtol=0)
        maximum_width_mm = max(maximum_width_mm, float(np.nanmax(frame_data["aperture_m"])) * 1000)
        if frame.get("figure"):
            frame_image = asset_path(root, frame["figure"], audit, frame_scope, "figure")
            if frame_image is not None:
                check_image(frame_image, audit, frame_scope)
                check_figure_version(root, frame_image, frame_file, metadata, audit, frame_scope, seed_time)
    for wanted in [seed_time, *config["snapshot_times_s"]]:
        audit.check(any(abs(wanted - actual) < 1e-7 for actual in saved_times), scope, "snapshots:requested_frame_present", str(wanted))
    result_record.update(saved_snapshots=len(snapshots), maximum_saved_aperture_mm=maximum_width_mm)
    native_complete = (validation.get("passed") is True and execution.get("return_code") == 0
                       and execution.get("timed_out") is False and bool(execution.get("finished_utc"))
                       and child.get("passed") is True and not summary.get("failure"))
    complete = (abs(duration - target_duration) < 1e-6 and abs(actual_time - float(config["final_time_s"])) < 1e-6
                and (native_complete or prefix_qualified))
    if prefix_qualified:
        audit.check(raw_path == prefix["raw_path"], scope, "prefix:rendered_raw_is_qualified_terminal")
        audit.check(row.get("completion_qualification") == "independent_saved_snapshot_prefix_audit"
                    and row.get("target_state_numeric_validation_passed") is True
                    and row.get("terminal_snapshot_audit_passed") is True,
                    scope, "prefix:explicit_rendered_qualification")
        audit.check(row.get("original_validation_passed") == validation.get("passed"), scope, "prefix:original_validation_fact_preserved")
    audit.check(row.get("status") != "completed" or complete, scope, "completion:no_false_complete_label")
    audit.check(complete and row.get("status") == "completed", scope, "completion:full_declared_duration_required", str(row.get("status")))
    if not prefix_qualified:
        audit.check(execution.get("sources_and_inputs_unchanged") is True, scope, "source:unchanged_identity")
        audit.check(child.get("sources_and_inputs_unchanged") is True, scope, "source:child_unchanged_identity")
    audit.check(sha256(raw_path) == before_hash, scope, "raw:unchanged_during_audit")
    result_record.update(raw_sha256=before_hash, completed=complete, data_consistent=len(audit.errors) == start_errors)
    if stats["negative_fluid_cells"] or stats["abs_pnet_gt100mpa_cells"]:
        audit.warn(scope, "pressure:physical_risk_retained", f"negative absolute fluid pressure cells={stats['negative_fluid_cells']}; absolute fluid min={stats['absolute_fluid_pressure_min_mpa']} MPa; abs(pnet)>100MPa cells={stats['abs_pnet_gt100mpa_cells']}. Numerical validator success does not establish physical validity or resolve negative absolute pressure; original fields retained without clipping.")
    return result_record


class SiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str, str, str]] = []
        self.ids: set[str] = set()
        self._in_data = False
        self.data_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.add(str(attributes["id"]))
        if tag == "script" and attributes.get("id") == "scan-data":
            self._in_data = True
        for name in ("href", "src"):
            if attributes.get(name):
                self.links.append((tag, name, str(attributes[name]), str(attributes.get("rel", ""))))

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_data = False

    def handle_data(self, data: str) -> None:
        if self._in_data:
            self.data_chunks.append(data)


def audit_site(root: Path, summary: dict[str, Any], audit: Audit) -> dict[str, Any]:
    page = root / "index.html"
    if not audit.check(page.is_file(), "site", "index:exists"):
        return {"local_links": 0, "embedded_summary_matches": False}
    source = page.read_text(encoding="utf-8-sig")
    parser = SiteParser()
    parser.feed(source)
    embedded = json.loads("".join(parser.data_chunks)) if parser.data_chunks else {}
    audit.check(embedded == summary, "site", "index:embedded_latest_summary")
    local_links = 0
    remote_navigations = []
    for tag, attribute, value, rel in parser.links:
        parsed = urlsplit(value)
        if value.startswith("#"):
            audit.check(unquote(value[1:]) in parser.ids, "site", "index:anchor_exists", value)
            continue
        if parsed.scheme in {"http", "https"} or value.startswith("//"):
            dependency = attribute == "src" or tag == "link" and "stylesheet" in rel
            audit.check(not dependency, "site", "index:no_remote_dependency", value)
            remote_navigations.append(value)
            continue
        if parsed.scheme in {"data", "mailto", "tel", "javascript"}:
            if parsed.scheme == "javascript":
                audit.warn("site", "index:javascript_navigation", value)
            continue
        if parsed.scheme:
            audit.check(False, "site", "index:unsupported_external_scheme", value)
            continue
        if not parsed.path:
            continue
        local = (page.parent / unquote(parsed.path)).resolve()
        if audit.check(within(root, local), "site", "index:local_target_inside_delivery", value):
            audit.check(local.is_file(), "site", "index:local_target_exists", value)
        local_links += 1
    audit.check(not re.search(r"@import\s+(?:url\()?\s*['\"]?(?:https?:)?//", source, re.I), "site", "index:no_remote_CSS_import")
    audit.check(not re.search(r"url\(\s*['\"]?(?:https?:)?//", source, re.I), "site", "index:no_remote_CSS_resource")
    for stem in ("overview", "geology", "pressure_diagnostics"):
        for suffix in ("png", "pdf", "svg"):
            path = root / "figures" / f"{stem}.{suffix}"
            if not audit.check(path.is_file(), "site", "overview:" + stem + "." + suffix):
                continue
            if suffix == "png":
                check_image(path, audit, "site:" + stem)
            elif suffix == "pdf":
                audit.check(path.read_bytes()[:5] == b"%PDF-", "site", "overview:PDF_header", str(path))
            else:
                audit.check("<svg" in path.read_text(encoding="utf-8"), "site", "overview:SVG_header", str(path))
    return {"local_links": local_links, "remote_navigations": remote_navigations,
            "embedded_summary_matches": embedded == summary, "index_sha256": sha256(page)}


def audit_summary_csv(root: Path, rows: list[dict[str, Any]], audit: Audit) -> None:
    path = root / "summary.csv"
    if not audit.check(path.is_file(), "summary", "summary_csv:exists"):
        return
    table = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
    audit.check(len(table) == len(rows), "summary", "summary_csv:row_count")
    if "case_id" not in table:
        audit.check(False, "summary", "summary_csv:case_id")
        return
    audit.check(list(table["case_id"].astype(str)) == [str(row["case_id"]) for row in rows], "summary", "summary_csv:case_order")
    for index, row in enumerate(rows[:len(table)]):
        for key, expected in row.items():
            if isinstance(expected, (dict, list)):
                continue
            if not audit.check(key in table.columns, str(row["case_id"]), "summary_csv:column:" + key):
                continue
            actual = table.iloc[index][key]
            if expected is None:
                audit.check(actual == "" or pd.isna(actual), str(row["case_id"]), "summary_csv:null:" + key)
            elif isinstance(expected, bool):
                audit.check(str(actual).lower() == str(expected).lower(), str(row["case_id"]), "summary_csv:bool:" + key)
            elif isinstance(expected, (int, float)):
                try:
                    parsed = float(actual)
                except (TypeError, ValueError):
                    parsed = None
                audit.close(parsed, expected, str(row["case_id"]), "summary_csv:numeric:" + key, atol=1e-12, rtol=1e-12)
            else:
                audit.check(str(actual) == str(expected), str(row["case_id"]), "summary_csv:text:" + key)
        if "quality_flags" in table:
            audit.check(table.iloc[index]["quality_flags"] == ";".join(row.get("quality_flags", [])), str(row["case_id"]), "summary_csv:quality_flags")


def audit_depth_gif(root: Path, rows: list[dict[str, Any]], metadata: dict[str, Any], audit: Audit) -> dict[str, Any]:
    folder = root / "depth_sweep"
    target_duration = requested_duration(metadata)
    gif_path = root / metadata.get("depth_sweep_gif", f"depth_sweep/Coal_150m_3m_{target_duration:g}s_Layered_Depth.gif")
    report_path = folder / "verification.json"
    for path in (gif_path, report_path, folder / "index.html"):
        audit.check(path.is_file(), "GIF", "required_file", str(path.relative_to(root)))
    if not gif_path.is_file() or not report_path.is_file():
        return {"available": False}
    report = load_json(report_path)
    lookup = {str(row["case_id"]): row for row in rows}
    audit.check(report.get("passed") is True and report.get("is_preview") is False, "GIF", "final_not_preview")
    audit.check(report.get("frame_count") == 51 and report.get("interpolated_frames") == 0, "GIF", "51_real_frames_no_interpolation")
    audit.check(report.get("source_depths_m") == EXPECTED_DEPTHS, "GIF", "exact_depth_order")
    audit.check(report.get("stress_field_sha256") == metadata.get("stress_field_sha256"), "GIF", "same_frozen_stress_background")
    audit.check(report.get("geometry_module_sha256") == sha256(root / "code/fracture_geometry.py"), "GIF", "current_clip_geometry")
    audit.check(report.get("animation_builder_sha256") == sha256(root / "code/build_depth_animation.py"), "GIF", "current_builder")
    audit.check(report.get("raw_sources_unchanged") is True, "GIF", "reported_raw_identity")
    records = report.get("source_frames", [])
    audit.check(len(records) == 51, "GIF", "51_frame_source_records")
    pixel_checks = 0
    with Image.open(gif_path) as animation:
        audit.check(animation.n_frames == 51, "GIF", "decoded_frame_count", str(animation.n_frames))
        for index, frame in enumerate(records):
            case_id = str(frame.get("case_id"))
            scope = "GIF:" + case_id
            if not audit.check(case_id in lookup, scope, "case_is_in_current_campaign"):
                continue
            row = lookup[case_id]
            audit.check(row.get("status") == "completed", scope, "source_completed")
            audit.close(frame.get("injection_depth_m"), EXPECTED_DEPTHS[index], scope, "depth_order", atol=0, rtol=0)
            raw = asset_path(root, frame.get("raw_npz"), audit, scope, "raw_source")
            if raw is not None:
                digest = sha256(raw)
                audit.check(digest == frame.get("raw_sha256") == row.get("source_npz_sha256"), scope, "source_matches_selected_true_state")
                with np.load(raw, allow_pickle=False) as source:
                    duration = float(source["time_s"]) - float(row["seed_time_s"])
                audit.close(duration, target_duration, scope, "real_declared_injection_duration", atol=1e-6, rtol=0)
            png = asset_path(root, str(Path("depth_sweep") / frame.get("figure", "")), audit, scope, "source_rendered_frame")
            if png is not None and index < animation.n_frames:
                animation.seek(index)
                with Image.open(png) as original:
                    same = np.array_equal(np.asarray(animation.convert("RGB")), np.asarray(original.convert("RGB")))
                audit.check(same, scope, "decoded_frame_equals_saved_indexed_PNG")
                audit.check(getattr(animation, "disposal_method", 2) == 2, scope, "replace_previous_frame_disposal")
                pixel_checks += 1
    return {"available": True, "decoded_source_frames_checked": pixel_checks, "gif_sha256": sha256(gif_path),
            "verification_sha256": sha256(report_path), "is_physical_time_movie": False}


def audit_composite(root: Path, campaign: dict[str, Any], case_results: list[dict[str, Any]], audit: Audit,
                    field: FrozenStressAudit | None = None) -> dict[str, Any]:
    target_duration = requested_duration(campaign["metadata"])
    options = [root / "composite_figure/outputs", root / "composite_figure"]
    folder = next((path for path in options if (path / "render_metadata.json").is_file()), options[0])
    report_path = folder / "render_metadata.json"
    if not audit.check(report_path.is_file(), "composite", "render_metadata_present", str(report_path.relative_to(root))):
        return {"available": False}
    report = load_json(report_path)
    audit.check(report.get("passed") is True and report.get("smoke_test") is False, "composite", "final_not_smoke")
    audit.check(report.get("all_required_positions_completed") is True and report.get("completed_case_count") == 51,
                "composite", "all_51_true_declared_duration_cases")
    audit.check(report.get("expected_case_count") == 51 and not report.get("partial_results_omitted"), "composite", "no_omitted_positions")
    audit.check(report.get("campaign_sha256") == sha256(root / "campaign.json"), "composite", "current_campaign_identity")
    audit.check(report.get("geometry_module_sha256") == sha256(root / "code/fracture_geometry.py"), "composite", "current_clip_geometry")
    audit.check(report.get("script_sha256") == sha256(root / "code/build_composite_figure.py"), "composite", "current_builder")
    audit.check("FillF" in report.get("main_length_definition", "") and "FillF" in report.get("main_height_definition", ""),
                "composite", "primary_curves_are_FillF_weighted")
    audit.check(report.get("true_geometric_metrics_exported_separately") is True, "composite", "envelope_and_strip_metrics_distinguished")
    field_report = report.get("stress_field", {})
    audit.check(field_report.get("actual_heterogeneous_field_sampled") is True
                and field_report.get("field_sha256") == campaign["metadata"].get("stress_field_sha256"),
                "composite", "well_profile_uses_same_frozen_2D_field")
    for filename, digest in report.get("figure_files", {}).items():
        path = folder / filename
        if audit.check(path.is_file(), "composite", "figure_exists", filename):
            audit.check(sha256(path) == digest, "composite", "figure_hash", filename)
            if path.suffix == ".png":
                check_image(path, audit, "composite")
    suffixes = {Path(name).suffix for name in report.get("figure_files", {})}
    audit.check({".png", ".pdf", ".svg"}.issubset(suffixes), "composite", "PNG_PDF_SVG_outputs")
    for inset in report.get("insets", []):
        audit.close(inset.get("display_in_per_m_x"), inset.get("display_in_per_m_y"), "composite", "physical_1_to_1_inset_aspect", atol=1e-10, rtol=0)
    expected = {str(case["case_id"]): case for case in case_results if case.get("fill_weighted_metrics")}
    metrics_path = folder / "data/case_metrics.csv"
    if not audit.check(metrics_path.is_file(), "composite", "case_metrics_csv"):
        return {"available": True, "metrics_checked": 0}
    table = pd.read_csv(metrics_path, float_precision="round_trip")
    audit.check(len(table) == 51 and set(table["case_id"].astype(str)) == set(expected), "composite", "51_raw_derived_metrics")
    for _, values in table.iterrows():
        case_id = str(values["case_id"])
        if case_id not in expected:
            continue
        record = expected[case_id]
        for key, value in record["fill_weighted_metrics"].items():
            audit.close(values.get(key), value, "composite:" + case_id, "independent_FillF:" + key, atol=1e-8)
        audit.check(values.get("source_npz_sha256") == record.get("raw_sha256"), "composite:" + case_id, "raw_source_identity")
        audit.close(values.get("injection_rate_m3_s"), campaign["metadata"]["injection_rate_m3_s"], "composite:" + case_id, "common_rate", atol=1e-12, rtol=0)
        audit.close(values.get("injection_duration_s"), target_duration, "composite:" + case_id, "real_injection_duration", atol=1e-6, rtol=0)
    profile_path = folder / "data/well_geomechanics.csv"
    if audit.check(profile_path.is_file(), "composite", "well_geomechanics_csv") and field is not None and field.interpolator is not None:
        profile = pd.read_csv(profile_path, float_precision="round_trip")
        first_config = load_json(root / campaign["cases"][0]["config"])
        configured = first_config["layers"]
        depth = profile["depth_m"].to_numpy(dtype=float)
        xx = profile["x_m"].to_numpy(dtype=float)
        indices = np.searchsorted([item["top_depth_m"] for item in configured], depth, side="right") - 1
        baseline = np.asarray([item["stress_pa"] for item in configured])[indices]
        reference = np.asarray([item.get("stress_background_reference_pa", 0.) for item in configured])[indices]
        residual = field.interpolator(np.column_stack((depth, xx))) - reference
        for name, expected in (("stress_total_MPa", (baseline + residual)/1e6),
                                ("stress_layer_baseline_MPa", baseline/1e6), ("stress_residual_MPa", residual/1e6)):
            audit.check(np.allclose(profile[name].to_numpy(), expected, rtol=0, atol=1e-10), "composite", "well_profile:independent_RGI:" + name)
        audit.check(np.allclose(profile["E_applied_uniform_GPa"], campaign["metadata"]["young_modulus_pa"]/1e9, rtol=0, atol=1e-10),
                    "composite", "well_profile:applied_uniform_E_identified")
    strips_checked = 0
    entries = {str(case["case_id"]): case for case in campaign["cases"]}
    for filename, coordinate, metric, count_metric, axis, spacing in (
            ("row_lengths.csv", "row_depth_m", "length_fill_mean_m", "length_active_count_m", 1, "hx_m"),
            ("column_heights.csv", "column_x_m", "height_fill_mean_m", "height_active_count_m", 0, "hy_m")):
        path = folder / "data" / filename
        if not audit.check(path.is_file(), "composite", "strip_data:" + filename):
            continue
        strips = pd.read_csv(path, float_precision="round_trip")
        for case_id, rows in strips.groupby("case_id"):
            case_id = str(case_id)
            if case_id not in entries or case_id not in expected:
                audit.check(False, "composite", "strip_unknown_case", case_id)
                continue
            state = load_state(root / expected[case_id]["raw_npz"])
            shape = (int(state["ny"]), int(state["nx"]))
            primary = state["fill_fraction"].reshape(shape).sum(axis=axis) * float(state[spacing])
            counted = state["active"].reshape(shape).sum(axis=axis) * float(state[spacing])
            locations = state["depth_m"].reshape(shape)[:, 0] if axis == 1 else state["x_m"].reshape(shape)[0]
            lookup = {round(float(location), 9): index for index, location in enumerate(locations)}
            audit.check(len(rows) == int(np.sum(primary > 1e-12)), "composite:" + case_id, "strip_count:" + filename)
            for _, strip in rows.iterrows():
                key = round(float(strip[coordinate]), 9)
                if not audit.check(key in lookup, "composite:" + case_id, "strip_coordinate:" + filename, str(key)):
                    continue
                index = lookup[key]
                audit.close(strip[metric], float(primary[index]), "composite:" + case_id, "strip_FillF:" + filename, atol=1e-8)
                audit.close(strip[count_metric], float(counted[index]), "composite:" + case_id, "strip_active_count:" + filename, atol=1e-8)
                strips_checked += 1
    return {"available": True, "metrics_checked": len(table), "strip_records_checked": strips_checked,
            "metadata_sha256": sha256(report_path), "primary_curves_recomputed_from_raw_FillF": True}


def verify(root: Path, *, stage: str = "full") -> dict[str, Any]:
    audit = Audit()
    campaign = load_json(root / "campaign.json")
    summary = load_json(root / "summary.json")
    metadata = campaign["metadata"]
    entries = campaign["cases"]
    rows = summary["cases"]
    entry_ids = [str(entry["case_id"]) for entry in entries]
    summary_ids = [str(row["case_id"]) for row in rows]
    audit.check(len(entries) == 51 and len(set(entry_ids)) == 51, "campaign", "51_unique_requested_cases")
    audit.check(sorted(float(entry["injection_depth_m"]) for entry in entries) == EXPECTED_DEPTHS,
                "campaign", "1950_to_2100_every_3m_inclusive")
    audit.check(len(rows) == 51 and len(set(summary_ids)) == 51, "summary", "51_unique_rows")
    audit.check(set(entry_ids) == set(summary_ids), "summary", "matches_campaign_ids")
    for key in ("injection_rate_m3_s", "target_time_s", "time_display_mode", "young_modulus_pa", "poisson_ratio", "initial_radius_m", "numerical_method", "stress_field", "stress_field_sha256"):
        audit.check(summary["metadata"].get(key) == metadata.get(key), "summary", "metadata:current_" + key)
    audit.check(metadata.get("time_display_mode") == "elapsed_from_seed", "campaign", "formal_elapsed_clock")
    target_duration = requested_duration(metadata)
    audit.close(metadata.get("target_injection_duration_s", target_duration), target_duration,
                "campaign", "declared_injection_target", atol=0, rtol=0)
    audit.check("v11" in str(metadata.get("numerical_method", "")), "campaign", "common_existing_v11_method")
    audit.close(metadata.get("injection_rate_m3_s"), EXPECTED_RATE_M3_S, "campaign", "requested_Q003_m3s", atol=1e-12, rtol=0)
    audit.close(metadata.get("nominal_injected_volume_m3"), EXPECTED_RATE_M3_S * target_duration,
                "campaign", "requested_new_injection_volume", atol=1e-10, rtol=0)
    source_path = asset_path(root, metadata.get("source_model"), audit, "input", "source_model")
    layers = read_layers(source_path) if source_path is not None else []
    if source_path is not None:
        audit.check(sha256(source_path) == metadata.get("source_sha256") == EXPECTED_SOURCE_SHA256,
                    "input", "original_57_layer_source_hash")
        audit.check(len(layers) == 57, "input", "57_layers")
        audit.check(sum(layer["is_target_coal"] for layer in layers) == 11, "input", "original_11_target_segments")
        thickness = [layer["z_bottom_m"] - layer["z_top_m"] for layer in layers]
        audit.close(sum(thickness), 150.0, "input", "150m_thickness", atol=1e-8, rtol=0)
        for physical_key, original, scale in (("young_modulus_pa", "E_static_GPa", 1e9), ("poisson_ratio", "nu_static", 1)):
            value = sum(width * layer[original] for width, layer in zip(thickness, layers)) / sum(thickness) * scale
            audit.close(metadata.get(physical_key), value, "input", "thickness_weighted_" + physical_key)
    frozen_field = FrozenStressAudit(root, metadata, audit)
    row_lookup = {str(row["case_id"]): row for row in rows}
    audit_summary_csv(root, rows, audit)
    case_results = []
    for entry in entries:
        case_id = str(entry["case_id"])
        if case_id not in row_lookup:
            continue
        try:
            case_results.append(audit_case(root, entry, row_lookup[case_id], metadata, layers, audit, frozen_field))
        except Exception as error:
            audit.check(False, case_id, "audit:read_or_schema_failure", f"{type(error).__name__}: {error}")
            case_results.append({"case_id": case_id, "data_consistent": False, "completed": False, "audit_error": repr(error)})
    for row in rows:
        for key in ("figure", "raw_npz", "all_cells_csv", "config", "history_csv", "validation_json"):
            if row.get(key):
                asset_path(root, row[key], audit, str(row["case_id"]), "dynamic_link:" + key)
    counts = Counter(str(row.get("status")) for row in rows)
    expected_counts = summary["metadata"].get("counts", {})
    for status in ("completed", "partial", "failed", "pending"):
        audit.check(int(expected_counts.get(status, 0)) == counts.get(status, 0), "summary", "status_count:" + status)
    site, animation, composite = {}, {}, {}
    if stage == "full":
        for scope, operation in (("site", lambda: audit_site(root, summary, audit)),
                                 ("animation", lambda: audit_depth_gif(root, rows, metadata, audit)),
                                 ("composite", lambda: audit_composite(root, campaign, case_results, audit, frozen_field))):
            try:
                result = operation()
                if scope == "site":
                    site = result
                elif scope == "animation":
                    animation = result
                else:
                    composite = result
            except Exception as error:
                audit.check(False, scope, "audit:read_or_schema_failure", f"{type(error).__name__}: {error}")
    actual_max_width = max((case.get("maximum_saved_aperture_mm", 0) for case in case_results), default=0)
    scale = summary["metadata"].get("color_scale_max_mm")
    audit.check(finite_float(scale) and float(scale) + 1e-10 >= actual_max_width, "figures", "common_scale_covers_all_saved_widths")
    completed = sum(bool(case.get("completed")) for case in case_results)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(), "delivery_root": str(root.resolve()),
        "scope": "Independent saved-data, actual 2D solver stress, front geometry, completion, mass, CSV and selected media-stage consistency audit; no new PDE or physical validation.",
        "stage": stage,
        "passed": not audit.errors, "all_requested_cases_completed": completed == 51,
        "physical_validation_established": False, "pde_runs_started_by_this_program": 0,
        "check_count": audit.check_count, "requested_positions": 51, "completed_positions": completed,
        "status_counts": dict(counts), "raw_grid_rows_checked": sum(case.get("grid_cells", 0) for case in case_results),
        "csv_rows_checked": sum(case.get("csv", {}).get("rows", 0) for case in case_results),
        "csv_original_array_columns_checked": sum(case.get("csv", {}).get("original_array_columns", 0) for case in case_results),
        "snapshots_checked": sum(case.get("saved_snapshots", 0) for case in case_results),
        "pressure_flag_positions": sum(bool(case.get("negative_fluid_cells") or case.get("abs_pnet_gt100mpa_cells")) for case in case_results),
        "negative_absolute_fluid_pressure_positions": [{"case_id": case["case_id"],
            "negative_cell_count": case["negative_fluid_cells"],
            "absolute_fluid_pressure_min_mpa": case.get("absolute_fluid_pressure_min_mpa"),
            "pnet_min_mpa": case.get("pnet_min_mpa"), "raw_npz": case.get("raw_npz")}
            for case in case_results if case.get("negative_fluid_cells", 0) > 0],
        "pressure_interpretation": "Finite fields and original numerical-validator pass establish neither physical calibration nor physically admissible negative absolute fluid pressure. All original pressures are retained, with explicit risks; no clipping or pressure repair.",
        "accepted_prefix_pressure_risk_positions": [case["case_id"] for case in case_results
            if case.get("terminal_snapshot_audit", {}).get("pressure_risk", {}).get("physical_pressure_risk_observed_in_prefix")],
        "summary_sha256": sha256(root / "summary.json"), "campaign_sha256": sha256(root / "campaign.json"),
        "verifier_sha256": sha256(Path(__file__)), "site": site, "animation": animation, "composite": composite,
        "frozen_stress": frozen_field.report(),
        "numerical_setting_unique": {key: [json.loads(value) for value in sorted({json.dumps(case.get("numerical_settings", {}).get(key), sort_keys=True) for case in case_results})]
                                     for key in ("time_step_prefactor", "max_time_steps", "compute_backend", "mesh")},
        "declared_numerical_variants": [{"case_id": case["case_id"], "variant": case.get("declared_numerical_variant")}
                                         for case in case_results if case.get("declared_numerical_variant")],
        "cases": case_results,
        "errors": audit.errors, "warnings": audit.warnings,
    }


def self_test(root: Path) -> dict[str, Any]:
    """Test exact CSV replay and deliberate corruption detection on saved data."""
    preview = root / "rate_trials_r2/rendered/summary.json"
    document = load_json(preview)
    row = next(case for case in document["cases"] if case["case_id"] == "z1974_q010")
    preview_root = preview.parent
    data = load_state((preview_root / row["raw_npz"]).resolve())
    csv_path = (preview_root / row["all_cells_csv"]).resolve()
    layers = read_layers(root / "inputs/regional_context_layers_150m.csv")
    seed_time = float(row["seed_time_s"])
    good = Audit()
    replay = audit_cells_csv(csv_path, data, seed_time, layers, good, "real_saved_CSV")
    qa_root = root / "verification"
    qa_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verifier_selftest_", dir=qa_root) as temporary:
        temp_root = Path(temporary).resolve()
        if not within(qa_root, temp_root):
            raise RuntimeError("Unexpected self-test temporary directory")
        modified = temp_root / "changed.csv.gz"
        with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            with gzip.open(modified, "wt", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(header)
                first = next(reader)
                first[header.index("aperture_m")] = "0.123456789"
                writer.writerow(first)
                writer.writerows(reader)
        bad = Audit()
        audit_cells_csv(modified, data, seed_time, layers, bad, "deliberate_one_cell_change")
        detects = any(error["code"] == "csv:exact:aperture_m" for error in bad.errors)
    controls_audit, missing_declaration_audit = Audit(), Audit()
    actual_control_samples = []
    for run_relative, entry in (
        ("runs_heterogeneous_q030/z2022", {"case_id": "z2022", "numerical_variant": "native_v11_default_retry8"}),
        ("diagnostics/deep_retry_z2022/run180", {"case_id": "z2022", "numerical_variant": "native_implicit_v11_deep_retry24_factor08",
                                               "declared_retry_settings": {"maxReattempts": 24, "reAttemptFactor": .8}})):
        run = root / run_relative
        identity = load_json(run / "coal_adapter_identity.json")
        evidence = audit_solver_identity(run, entry, identity, controls_audit, run_relative)
        actual_control_samples.append({"run_directory": run_relative, "evidence": evidence})
        if "deep_retry24" in str(identity.get("mode")):
            audit_solver_identity(run, {**entry, "numerical_variant": "undeclared"}, identity,
                                  missing_declaration_audit, "deliberately_missing_declaration")
    detects_undeclared = any(error["code"] == "solver:deep24_explicit_campaign_declaration"
                             for error in missing_declaration_audit.errors)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": "Verifier program self-test only, not final delivery acceptance",
              "real_saved_CSV_bit_exact": not good.errors, "deliberate_one_cell_change_detected": detects,
              "real_grid_rows": replay["rows"], "original_array_columns": replay["original_array_columns"],
              "check_count": good.check_count + bad.check_count + controls_audit.check_count + missing_declaration_audit.check_count,
              "passed": not good.errors and detects and not controls_audit.errors and detects_undeclared,
              "good_case_errors": good.errors, "corruption_detection_errors": bad.errors,
              "actual_retry_control_samples": actual_control_samples,
              "actual_retry_control_errors": controls_audit.errors,
              "undeclared_deep24_rejected": detects_undeclared,
              "deliberate_undeclared_variant_expected_errors": missing_declaration_audit.errors,
              "source_NPZ_unchanged": True, "new_PDE_runs": 0}
    (qa_root / "verify_program_self_test.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def sample_field_check(root: Path, *, limit: int = 8) -> dict[str, Any]:
    """Audit available real early PDE states without asserting 180s completion."""
    campaign = load_json(root / "campaign.json")
    audit = Audit()
    field = FrozenStressAudit(root, campaign["metadata"], audit)
    records = []
    first_sample: tuple[dict[str, Any], Path, dict[str, Any], dict[str, np.ndarray]] | None = None
    for entry in campaign["cases"]:
        results = root / entry["run_directory"] / "results"
        snapshots = sorted(results.glob("state_*.npz"))
        if not snapshots:
            continue
        path = snapshots[0]
        try:
            data = load_state(path)
        except (OSError, ValueError, EOFError) as error:
            audit.warn(entry["case_id"], "sample:unreadable_while_running", str(error))
            continue
        config_path = root / entry["config"]
        config = load_json(config_path)
        before = sha256(path)
        stress = field.validate(config, config_path, entry, data, audit, str(entry["case_id"]))
        export = confirm_solver_stress_export(results, audit, str(entry["case_id"]))
        geometry, geometry_record = independent_front_geometry(data)
        audit.check(geometry_record["passed"], entry["case_id"], "sample:independent_front_FillF_geometry")
        seed = load_state(results / "seed_state.npz")
        duration = float(data["time_s"]) - float(seed["time_s"])
        audit.check(duration > 0, entry["case_id"], "sample:actual_post_seed_PDE_state")
        audit.check(sha256(path) == before, entry["case_id"], "sample:raw_unchanged")
        records.append({"case_id": entry["case_id"], "raw_npz": path.relative_to(root).as_posix(),
                        "raw_sha256": before, "raw_time_s": float(data["time_s"]),
                        "actual_injection_duration_s": duration, "actual_stress_check": stress,
                        "actual_export_provenance": export, "independent_geometry": geometry_record,
                        "fill_weighted_metrics": fill_weighted_metrics(data, geometry)})
        if first_sample is None:
            first_sample = (config, config_path, entry, data)
        if len(records) >= limit:
            break
    audit.check(len(records) >= 2, "sample", "multiple_real_PDE_windows_available", str(len(records)))
    audit.check(field.cross_window_cells > 0, "sample", "actual_shared_coordinate_checks_available")
    tamper_detected = False
    tamper_errors: list[dict[str, str]] = []
    if first_sample is not None:
        config, config_path, entry, data = first_sample
        faulty = {**data}
        indices = np.searchsorted([layer["top_depth_m"] for layer in config["layers"]], data["depth_m"], side="right") - 1
        faulty["stress_pa"] = np.asarray([layer["stress_pa"] for layer in config["layers"]])[indices]
        failure_audit = Audit()
        independent_field = FrozenStressAudit(root, campaign["metadata"], failure_audit)
        independent_field.validate(config, config_path, entry, faulty, failure_audit, "deliberately_layered_PDE_array")
        tamper_errors = failure_audit.errors
        tamper_detected = any(error["code"] == "stress:actual_solver_SigmaO_matches_frozen_RGI" for error in tamper_errors)
        audit.check(tamper_detected, "sample", "detects_heterogeneous_picture_but_layered_PDE_array")
    record = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Independent available short-time heterogeneous PDE-array and geometry sample checks only; NOT formal 180s or 51-case acceptance",
              "passed": not audit.errors, "formal_delivery_accepted": False,
              "new_PDE_runs": 0, "sample_count": len(records), "check_count": audit.check_count,
              "frozen_field": field.report(), "samples": records,
              "deliberately_layered_solver_array_rejected": tamper_detected,
              "deliberate_tampering_expected_errors": tamper_errors,
              "errors": audit.errors, "warnings": audit.warnings}
    output = root / "verification/heterogeneous_field_sample_qa.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(clean_json(record), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--sample-field-check", action="store_true")
    parser.add_argument("--stage", choices=("data", "full"), default="full")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.self_test and args.sample_field_check:
        parser.error("Choose either the program self-test or the real short-state field sample check")
    if args.self_test:
        record = self_test(root)
    elif args.sample_field_check:
        record = sample_field_check(root)
    else:
        record = verify(root, stage=args.stage)
        output = args.output or root / ("verification/final_data_verification.json" if args.stage == "full" else "verification/data_stage_verification.json")
        if not within(root, output):
            parser.error("The verification report must be written inside this delivery")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(clean_json(record), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    concise = {key: record.get(key) for key in ("passed", "scope", "check_count", "completed_positions", "csv_rows_checked")}
    concise.update(error_count=len(record.get("errors", [])), warning_count=len(record.get("warnings", [])),
                   first_errors=record.get("errors", [])[:15])
    print(json.dumps(clean_json(concise), ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
