"""Offline controlled comparisons of actual exported heterogeneous fractures.

No PDE is run. Mirror comparisons reflect the other front's x coordinate;
physical depth is never shifted. Shared-depth edge curves and full-union
occupied-width curves are both checked, so unmatched valid regions are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .analyze_morphology import read_state, segment_strip_area, slice_front
    from .geology import EXPECTED_ARCHIVE_HASHES
else:
    from analyze_morphology import read_state, segment_strip_area, slice_front
    from geology import EXPECTED_ARCHIVE_HASHES

KINDS = {"mirror", "grid", "time", "seed"}
ALLOWED_CONTROLS = {
    "mirror": {"geology.mirror_x"},
    "grid": {"mesh.nx", "mesh.ny"},
    "time": {"time_step_prefactor"},
    "seed": {"initial_radius_m"},
}


def reflect_front(front: np.ndarray) -> np.ndarray:
    result = np.asarray(front, dtype=float).copy()
    result[:, [0, 2]] *= -1
    return result


def _relative_difference(base: float, reference: float) -> float | None:
    if reference == 0:
        return 0.0 if base == 0 else None
    return float(abs(base-reference)/abs(reference))


def _curve_difference(base: list[float], reference: list[float], limit: float) -> dict:
    a, b = np.asarray(base, dtype=float), np.asarray(reference, dtype=float)
    if not len(a):
        return {"relative_l2": None, "max_absolute_difference_m": None,
                "max_absolute_difference_relative_to_reference_peak": None, "within_limit": False}
    diff = a-b
    norm = float(np.linalg.norm(b))
    peak = float(np.max(np.abs(b)))
    l2 = float(np.linalg.norm(diff)/norm) if norm else (0.0 if np.all(diff == 0) else None)
    maximum = float(np.max(np.abs(diff)))
    peak_relative = maximum/peak if peak else (0.0 if maximum == 0 else None)
    return {"relative_l2": l2, "max_absolute_difference_m": maximum,
            "max_absolute_difference_relative_to_reference_peak": peak_relative,
            "sample_count": len(a),
            "within_limit": bool(l2 is not None and peak_relative is not None and l2 <= limit and peak_relative <= limit)}


def _depth_samples(front0: np.ndarray, front1: np.ndarray, lo: float, hi: float,
                   count: int, hy: float, layer_depths: list[float]) -> np.ndarray:
    # At least count regularly spaced interior levels, plus all vertex events,
    # their neighbouring limits and strip midpoints. Thin valid regions cannot
    # disappear merely because they fall between the regular samples.
    regular = np.linspace(lo, hi, count+2)[1:-1]
    events = np.unique(np.r_[front0[:, [1, 3]].ravel(), front1[:, [1, 3]].ravel(), layer_depths])
    events = events[(events >= lo) & (events <= hi)]
    epsilon = max(hy*1e-7, 1e-9)
    extra = np.r_[events-epsilon, events+epsilon, (events[:-1]+events[1:])/2]
    return np.unique(np.r_[regular, extra[(extra > lo) & (extra < hi)], lo, hi])


def _scan(front0: np.ndarray, front1: np.ndarray, hy0: float, hy1: float,
          depths: np.ndarray) -> list[dict]:
    rows = []
    for depth in depths:
        a, b = slice_front(front0, float(depth), hy0), slice_front(front1, float(depth), hy1)
        rows.append({"depth_m": float(depth), "base": a, "other": b})
    return rows


def _intersection_width(a: list[list[float]], b: list[list[float]]) -> float:
    i = j = 0
    result = 0.0
    while i < len(a) and j < len(b):
        result += max(0.0, min(a[i][1], b[j][1])-max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return float(result)


def compare_fronts(front0: np.ndarray, front1: np.ndarray, hy0: float, hy1: float,
                   limit: float, sample_count: int = 1201, mirror: bool = False,
                   layer_depths: list[float] | None = None) -> dict:
    """Compare front geometry on common and union absolute-depth ranges."""
    if sample_count < 1000:
        raise ValueError("At least 1000 regular depth samples are required")
    f0 = np.asarray(front0, dtype=float)
    f1 = reflect_front(front1) if mirror else np.asarray(front1, dtype=float)
    for front in (f0, f1):
        if front.ndim != 2 or front.shape[1] != 4 or not len(front) or not np.all(np.isfinite(front)):
            raise ValueError("Front must be finite nonempty Nx4 segments")
    top0, bottom0 = float(f0[:, [1, 3]].min()), float(f0[:, [1, 3]].max())
    top1, bottom1 = float(f1[:, [1, 3]].min()), float(f1[:, [1, 3]].max())
    lo, hi = max(top0, top1), min(bottom0, bottom1)
    ulo, uhi = min(top0, top1), max(bottom0, bottom1)
    if hi <= lo:
        raise ValueError("The fronts have no common absolute-depth range")
    layer_depths = layer_depths or []
    common_depths = _depth_samples(f0, f1, lo, hi, sample_count, min(hy0, hy1), layer_depths)
    union_depths = _depth_samples(f0, f1, ulo, uhi, sample_count, min(hy0, hy1), layer_depths)
    common = _scan(f0, f1, hy0, hy1, common_depths)
    union = _scan(f0, f1, hy0, hy1, union_depths)
    invalid = [row["depth_m"] for row in union if not row["base"]["valid"] or not row["other"]["valid"]]
    shared = [row for row in common if row["base"]["valid"] and row["other"]["valid"] and
              row["base"]["interval_count"] > 0 and row["other"]["interval_count"] > 0]
    curves = {}
    for label, key in (("left_outer_edge", "left_x_m"), ("right_outer_edge", "right_x_m"),
                       ("outer_span", "span_m"), ("occupied_width", "occupied_width_m")):
        curves[label] = _curve_difference([row["base"][key] for row in shared],
                                          [row["other"][key] for row in shared], limit)
    # Invalid samples are not imputed or dropped from an acceptance decision.
    # Outside a valid footprint, occupied width is truly zero by geometry.
    valid_union = [row for row in union if row["base"]["valid"] and row["other"]["valid"]]
    widths0 = [row["base"]["occupied_width_m"] for row in valid_union]
    widths1 = [row["other"]["occupied_width_m"] for row in valid_union]
    union_curve = _curve_difference(widths0, widths1, limit)
    symmetric_difference = [row["base"]["occupied_width_m"]+row["other"]["occupied_width_m"]-
                            2*_intersection_width(row["base"]["intervals_m"], row["other"]["intervals_m"])
                            for row in valid_union]
    missing0 = [row["base"]["occupied_width_m"] if row["other"]["interval_count"] == 0 else 0.0 for row in valid_union]
    missing1 = [row["other"]["occupied_width_m"] if row["base"]["interval_count"] == 0 else 0.0 for row in valid_union]
    integral_depths = [row["depth_m"] for row in valid_union]
    integrals = None
    if not invalid and len(valid_union) > 1:
        area0 = float(np.trapezoid(widths0, integral_depths))
        area1 = float(np.trapezoid(widths1, integral_depths))
        denominator = max(area0, area1, 1e-15)
        symmetric_area = max(0.0, float(np.trapezoid(symmetric_difference, integral_depths)))
        missing_area0 = float(np.trapezoid(missing0, integral_depths))
        missing_area1 = float(np.trapezoid(missing1, integral_depths))
        integrals = {"base_sampled_area_m2": area0, "other_sampled_area_m2": area1,
                     "symmetric_difference_area_m2": symmetric_area,
                     "symmetric_difference_relative_to_larger_area": symmetric_area/denominator,
                     "base_area_at_other_empty_depths_m2": missing_area0,
                     "other_area_at_base_empty_depths_m2": missing_area1,
                     "empty_depth_area_relative_to_larger_area": (missing_area0+missing_area1)/denominator,
                     "method": "Trapezoidal integration of dense union-depth scans including front vertices and neighbouring limits; diagnostic numerical area, not an exact polygon overlay."}
    checks = {
        "all_union_scans_valid": not invalid,
        "at_least_1000_regular_common_depth_samples": sample_count >= 1000,
        "shared_occupied_depths_exist": bool(shared),
        "shared_edge_and_width_curves_within_limit": all(item["within_limit"] for item in curves.values()),
        "full_union_occupied_width_curve_within_limit": union_curve["within_limit"],
        "full_union_area_disagreement_within_limit": bool(integrals is not None and
            integrals["symmetric_difference_relative_to_larger_area"] <= limit and
            integrals["empty_depth_area_relative_to_larger_area"] <= limit),
    }
    return {"passed": all(checks.values()), "checks": checks, "relative_limit": limit,
        "mirror_other_x_applied": mirror, "depth_registration": "Absolute physical depth, unchanged",
        "base_depth_range_m": [top0, bottom0], "other_depth_range_m": [top1, bottom1],
        "common_depth_range_m": [lo, hi], "union_depth_range_m": [ulo, uhi],
        "common_depth_coverage_fraction_base": (hi-lo)/(bottom0-top0),
        "common_depth_coverage_fraction_other": (hi-lo)/(bottom1-top1),
        "regular_samples_per_range": sample_count, "common_sample_count": len(common), "union_sample_count": len(union),
        "shared_occupied_sample_count": len(shared), "invalid_union_sample_depths_m": invalid,
        "base_only_occupied_union_sample_count": sum(row["base"]["valid"] and row["other"]["valid"] and
            row["base"]["interval_count"] > 0 and row["other"]["interval_count"] == 0 for row in union),
        "other_only_occupied_union_sample_count": sum(row["base"]["valid"] and row["other"]["valid"] and
            row["other"]["interval_count"] > 0 and row["base"]["interval_count"] == 0 for row in union),
        "base_multi_interval_union_sample_count": sum((row["base"]["interval_count"] or 0) > 1 for row in union),
        "other_multi_interval_union_sample_count": sum((row["other"]["interval_count"] or 0) > 1 for row in union),
        "interval_count_mismatch_union_sample_count": sum(row["base"]["interval_count"] != row["other"]["interval_count"] for row in union),
        "maximum_interval_count_base": max(row["base"]["interval_count"] or 0 for row in union),
        "maximum_interval_count_other": max(row["other"]["interval_count"] or 0 for row in union),
        "common_curves": curves, "union_occupied_width_curve": union_curve,
        "union_footprint_diagnostics": integrals,
        "shared_curve_samples": {"depth_m": [row["depth_m"] for row in shared],
            "base_left_x_m": [row["base"]["left_x_m"] for row in shared], "other_left_x_m": [row["other"]["left_x_m"] for row in shared],
            "base_right_x_m": [row["base"]["right_x_m"] for row in shared], "other_right_x_m": [row["other"]["right_x_m"] for row in shared],
            "base_occupied_width_m": [row["base"]["occupied_width_m"] for row in shared], "other_occupied_width_m": [row["other"]["occupied_width_m"] for row in shared]},
        "union_curve_samples": {"depth_m": integral_depths, "base_occupied_width_m": widths0,
            "other_occupied_width_m": widths1, "base_interval_count": [row["base"]["interval_count"] for row in valid_union],
            "other_interval_count": [row["other"]["interval_count"] for row in valid_union]},
        "missing_region_rule": "Common edge curves use both occupied fronts only; all other valid regions remain in the full-union occupied curve and area diagnostics. Invalid scans force failure. No layer-depth shift or smoothing.",
    }


def state_metrics(state: dict, front: np.ndarray | None = None) -> dict:
    f = np.asarray(state["front_segments_m"] if front is None else front, dtype=float)
    if f.ndim != 2 or f.shape[1] != 4 or not len(f) or not np.all(np.isfinite(f)):
        raise ValueError("Front must be finite nonempty Nx4 segments")
    hx, hy = float(state["hx_m"]), float(state["hy_m"])
    if not np.isfinite(hx) or not np.isfinite(hy) or min(hx, hy) <= 0:
        raise ValueError("Cell spacings must be finite and positive")
    x, z = f[:, [0, 2]], f[:, [1, 3]]
    area, invalid = segment_strip_area(f, hy)
    cell_area = hx*hy
    aperture, fill = np.asarray(state["aperture_m"]), np.asarray(state["fill_fraction"])
    if aperture.ndim != 1 or not len(aperture) or fill.shape != aperture.shape:
        raise ValueError("Aperture and fill fields must have matching nonempty cell vectors")
    if (not np.all(np.isfinite(aperture)) or not np.all(np.isfinite(fill)) or
            np.any(aperture < -1e-10) or np.any(fill < -1e-12) or np.any(fill > 1+1e-12)):
        raise ValueError("Nonfinite or out-of-range aperture/fill field")
    for key in ("x_m", "depth_m"):
        values = np.asarray(state[key])
        if values.shape != aperture.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{key} must be a finite vector matching cell fields")
    return {"length_m": float(x.max()-x.min()), "height_m": float(z.max()-z.min()),
            "front_scan_area_m2": area, "front_scan_invalid_strip_count": invalid,
            "fill_area_m2": float(np.sum(fill)*cell_area), "volume_m3": float(np.sum(aperture)*cell_area),
            "maximum_aperture_mm": float(np.max(aperture)*1000),
            "left_half_length_m": max(0.0, float(-x.min())), "right_half_length_m": max(0.0, float(x.max())),
            "top_depth_m": float(z.min()), "bottom_depth_m": float(z.max())}


def _flatten(value: Any, prefix: str = "") -> dict:
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            if key in {"name", "description"}:
                continue
            result.update(_flatten(value[key], f"{prefix}.{key}" if prefix else key))
        return result
    return {prefix: value}


def _source_audit(directory: Path, metadata: dict) -> dict:
    records = {item["name"]: item for item in metadata.get("source_files", [])}
    checks = {}
    observed = {}
    for name in ("mother.npz", "fields_aligned.npz"):
        record = records.get(name, {})
        checks[f"{name}:recorded_hash_matches_pin"] = record.get("sha256") == EXPECTED_ARCHIVE_HASHES[name]
        path = Path(record.get("path", ""))
        if not path.is_absolute():
            path = directory/path
        if path.is_file():
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            observed[name] = actual
            checks[f"{name}:actual_bytes_match_record"] = actual == record.get("sha256")
        else:
            observed[name] = None
            checks[f"{name}:actual_bytes_match_record"] = False
    return {"passed": all(checks.values()), "checks": checks, "recorded_hashes": {name: records.get(name, {}).get("sha256") for name in ("mother.npz", "fields_aligned.npz")},
            "recomputed_hashes": observed}


def _load_case(directory: Path) -> dict:
    directory = directory.resolve()
    config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    geology = json.loads((directory/"geology_metadata.json").read_text(encoding="utf-8"))
    states = []
    for path in sorted(directory.glob("state_*.npz")):
        state = read_state(path)
        if not np.isfinite(float(state["time_s"])):
            raise ValueError(f"{path.name} has a nonfinite state time")
        states.append({"path": path, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "time_s": float(state["time_s"]), "data": state})
    if not states:
        raise ValueError(f"No state_*.npz files in {directory}")
    times = [item["time_s"] for item in states]
    if len(times) != len(set(times)):
        raise ValueError("Duplicate exported state times")
    return {"directory": directory, "config": config, "summary": summary,
            "geology": geology, "states": states, "source_audit": _source_audit(directory, geology)}


def _fairness(base: dict, other: dict, kind: str) -> dict:
    a, b = _flatten(base["config"]), _flatten(other["config"])
    differences = [{"key": key, "base": a.get(key), "other": b.get(key)}
                   for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)]
    forbidden = [item for item in differences if item["key"] not in ALLOWED_CONTROLS[kind]]
    checks = {
        "only_declared_control_parameters_differ": not forbidden,
        "declared_control_changed": any(item["key"] in ALLOWED_CONTROLS[kind] for item in differences),
        "same_solver_commit": base["summary"].get("solver_commit") is not None and base["summary"].get("solver_commit") == other["summary"].get("solver_commit"),
        "base_summary_config_matches_saved_config": base["summary"].get("config") == base["config"],
        "other_summary_config_matches_saved_config": other["summary"].get("config") == other["config"],
        "base_frozen_source_audit": base["source_audit"]["passed"],
        "other_frozen_source_audit": other["source_audit"]["passed"],
        "same_recorded_source_hashes": base["source_audit"]["recorded_hashes"] == other["source_audit"]["recorded_hashes"],
        "same_geology_mode": base["geology"].get("mode") == other["geology"].get("mode") == base["config"].get("geology", {}).get("mode") == other["config"].get("geology", {}).get("mode"),
        "base_reached_final_time": bool(base["summary"].get("reached_final_time")),
        "other_reached_final_time": bool(other["summary"].get("reached_final_time")),
    }
    if kind == "mirror":
        checks["mirror_flags_are_opposite"] = bool(base["config"].get("geology", {}).get("mirror_x", False)) != bool(other["config"].get("geology", {}).get("mirror_x", False))
    return {"passed": all(checks.values()), "checks": checks, "changed_parameters": differences,
            "forbidden_parameter_changes": forbidden, "allowed_control_parameters": sorted(ALLOWED_CONTROLS[kind]),
            "base_source_audit": base["source_audit"], "other_source_audit": other["source_audit"]}


def _mirror_materials(base: dict, other: dict) -> dict:
    order0 = np.lexsort((base["x_m"], base["depth_m"]))
    order1 = np.lexsort((-np.asarray(other["x_m"]), other["depth_m"]))
    same_shape = len(order0) == len(order1)
    checks = {"same_mesh_size": same_shape}
    if same_shape:
        checks["registered_coordinates_match"] = bool(np.allclose(base["x_m"][order0], -other["x_m"][order1], rtol=0, atol=1e-8) and
            np.allclose(base["depth_m"][order0], other["depth_m"][order1], rtol=0, atol=1e-8))
        for key in ("stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"):
            checks[f"{key}:mirror_input_matches"] = key in base and key in other and bool(np.allclose(base[key][order0], other[key][order1], rtol=1e-13, atol=1e-6))
    return {"passed": all(checks.values()), "checks": checks,
            "note": "This verifies the exported material input fields under reflection, not hydraulic solution symmetry."}


def _perform_comparison(base_dir: Path, other_dir: Path, kind: str, sample_count: int) -> dict:
    if kind not in KINDS:
        raise ValueError(f"Unsupported comparison kind {kind!r}")
    limit = 0.01 if kind == "mirror" else 0.05
    base, other = _load_case(base_dir), _load_case(other_dir)
    fairness = _fairness(base, other, kind)
    pairs = []
    missing_base, missing_other = [], []
    for item in base["states"]:
        matches = [record for record in other["states"] if np.isclose(record["time_s"], item["time_s"], atol=1e-7, rtol=0)]
        if matches:
            pairs.append((item, matches[0]))
        else:
            missing_other.append(item["time_s"])
    for item in other["states"]:
        if not any(np.isclose(item["time_s"], record["time_s"], atol=1e-7, rtol=0) for record in base["states"]):
            missing_base.append(item["time_s"])
    expected = np.unique(np.r_[base["config"]["snapshot_times_s"], other["config"]["snapshot_times_s"]])
    missing_requested = [float(t) for t in expected if not any(np.isclose(t, a["time_s"], atol=1e-7, rtol=0) for a, _ in pairs)]
    layers = [float(depth) for layer in base["config"]["layers"] for depth in (layer["top_depth_m"], layer["bottom_depth_m"])]
    reports = []
    for a, b in pairs:
        registered_front = reflect_front(b["data"]["front_segments_m"]) if kind == "mirror" else b["data"]["front_segments_m"]
        metrics0, metrics1 = state_metrics(a["data"]), state_metrics(b["data"], registered_front)
        scalar = {}
        for key in ("length_m", "height_m", "front_scan_area_m2", "fill_area_m2", "volume_m3", "maximum_aperture_mm", "left_half_length_m", "right_half_length_m"):
            v0, v1 = metrics0[key], metrics1[key]
            difference = _relative_difference(v0, v1) if v0 is not None and v1 is not None else None
            scalar[key] = {"base": v0, "other_registered": v1,
                           "absolute_difference": abs(v0-v1) if v0 is not None and v1 is not None else None,
                           "relative_difference_to_other": difference,
                           "within_limit": bool(difference is not None and difference <= limit)}
        front_comparison = compare_fronts(a["data"]["front_segments_m"], b["data"]["front_segments_m"],
            float(a["data"]["hy_m"]), float(b["data"]["hy_m"]), limit, sample_count, kind == "mirror", layers)
        input_check = _mirror_materials(a["data"], b["data"]) if kind == "mirror" else None
        passed = all(item["within_limit"] for item in scalar.values()) and front_comparison["passed"] and (input_check is None or input_check["passed"])
        reports.append({"time_s": a["time_s"], "passed": passed,
            "base_state": {"path": str(a["path"]), "sha256": a["sha256"]},
            "other_state": {"path": str(b["path"]), "sha256": b["sha256"]},
            "base_metrics": metrics0, "other_registered_metrics": metrics1,
            "other_original_metrics": state_metrics(b["data"]),
            "scalar_differences": scalar, "front_comparison": front_comparison,
            "mirror_material_input_check": input_check,
            "seed_context": {"base_seed_time_s": base["summary"].get("seed_time_s"), "other_seed_time_s": other["summary"].get("seed_time_s"),
                             "base_seed_volume_m3": base["summary"].get("seed_volume_m3"), "other_seed_volume_m3": other["summary"].get("seed_volume_m3")}})
    time_checks = {"common_times_exist": bool(pairs), "no_unmatched_exported_times": not missing_base and not missing_other,
                   "all_requested_times_compared": not missing_requested}
    result = {"comparison_completed": True, "kind": kind, "base_directory": str(base["directory"]),
        "other_directory": str(other["directory"]), "relative_limit": limit,
        "fairness": fairness, "time_checks": time_checks,
        "common_times_s": [a["time_s"] for a, _ in pairs], "missing_in_base_times_s": missing_base,
        "missing_in_other_times_s": missing_other, "missing_requested_times_s": missing_requested,
        "states": reports, "passed": bool(fairness["passed"] and all(time_checks.values()) and reports and all(item["passed"] for item in reports)),
        "acceptance_scope": "This pass/fail is for the explicitly controlled output comparison only, not solver validation, accuracy, mesh independence or a convergence order.",
        "criteria": "All requested times; all scalar relative differences; shared-depth left/right/outer/occupied curves in relative L2 and peak-normalized maximum error; full-union occupied curve and footprint mismatch; valid scans. Mirror also audits reflected material inputs.",
        "limitations": ["Dense trapezoidal overlap diagnostics are numerical geometric comparisons, not exact polygon Boolean operations.",
            "Maximum-error normalization uses the peak of the other curve; L2 is discrete over reported depth samples.",
            "Seed comparisons change the prescribed initial radius. Their seed time and seed volume differ and are reported; they do not recreate a prior injection history.",
            "A matching total length alone cannot establish local shape stability. Missing valid depth regions remain in union diagnostics.",
            "Failures and unmatched times are retained; no threshold adjustment or favourable subset selection is performed."]}
    return result


def compare_cases(base: Path, other: Path, kind: str, output: Path,
                  sample_count: int = 1201) -> dict:
    try:
        result = _perform_comparison(Path(base), Path(other), kind, sample_count)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = {"passed": False, "comparison_completed": False, "kind": kind,
                  "base_directory": str(Path(base).resolve()), "other_directory": str(Path(other).resolve()),
                  "error": f"{type(error).__name__}: {error}",
                  "acceptance_scope": "Comparison could not finish; unperformed checks cannot be considered passed."}
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def self_test() -> dict:
    def box(x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return np.array([[x0, z0, x1, z0], [x1, z0, x1, z1], [x1, z1, x0, z1], [x0, z1, x0, z0]], dtype=float)
    base = box(-10, 15, 10, 30)
    mirror = compare_fronts(base, box(-15, 10, 10, 30), 1, 1, 0.01, mirror=True)
    assert mirror["passed"]
    assert all(item["relative_l2"] == 0 for item in mirror["common_curves"].values())
    assert mirror["regular_samples_per_range"] >= 1000
    area, invalid = segment_strip_area(base, 1)
    assert not invalid and area == 500.0
    # Equal total length/height and identical common-depth width must not hide
    # the valid shallow/deep regions displaced outside the shared range.
    moved = compare_fronts(base, box(-10, 15, 12, 32), 1, 1, 0.01)
    assert not moved["passed"] and moved["base_only_occupied_union_sample_count"] > 0 and moved["other_only_occupied_union_sample_count"] > 0
    assert moved["common_curves"]["occupied_width"]["relative_l2"] == 0
    assert not moved["union_occupied_width_curve"]["within_limit"]
    split = np.vstack((box(-10, -2, 10, 30), box(2, 15, 10, 30)))
    gap = compare_fronts(base, split, 1, 1, 0.05)
    assert not gap["passed"] and gap["maximum_interval_count_other"] == 2
    assert gap["common_curves"]["outer_span"]["relative_l2"] == 0
    assert not gap["common_curves"]["occupied_width"]["within_limit"]
    return {"passed": True, "checks": ["known asymmetric rectangle mirrors exactly", "rectangle scan area",
            "at least 1000 depth levels", "unmatched valid regions cannot pass by common-only comparison",
            "multiple intervals and internal gaps cannot pass by outer span alone"], "PDE_runs": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--kind", choices=sorted(KINDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=1201)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return 0
    if any(value is None for value in (args.base, args.other, args.kind, args.output)):
        parser.error("--base, --other, --kind and --output are required")
    if args.samples < 1000:
        parser.error("--samples must be >=1000")
    report = compare_cases(args.base, args.other, args.kind, args.output, args.samples)
    print(json.dumps({"passed": report["passed"], "comparison_completed": report["comparison_completed"],
        "output": str(args.output.resolve()), "common_times_s": report.get("common_times_s"),
        "fairness_passed": report.get("fairness", {}).get("passed"), "error": report.get("error")}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else (1 if report["comparison_completed"] else 2)


if __name__ == "__main__":
    raise SystemExit(main())
