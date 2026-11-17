"""Measure the real exported fracture front, without smoothing or refitting it.

Horizontal slices use even/odd intersections with the upstream line segments.
Endpoint queries are shifted by a reported, negligible distance to avoid an
ambiguous horizontal edge. Area remains the solver's tip-filled geometric area;
aperture colours do not determine the fracture outline.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_state(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    required = {"time_s", "hx_m", "hy_m", "x_m", "depth_m", "aperture_m",
                "active", "fill_fraction", "front_segments_m"}
    if required.difference(state):
        raise ValueError(f"{path.name} lacks {sorted(required.difference(state))}")
    front = np.asarray(state["front_segments_m"], dtype=float)
    if front.ndim != 2 or front.shape[1] != 4 or not len(front) or not np.all(np.isfinite(front)):
        raise ValueError(f"{path.name} has invalid front segments")
    return state


def layer_at(depth: float, layers: list[dict]) -> str:
    for item in layers:
        if item["top_depth_m"] <= depth < item["bottom_depth_m"]:
            return str(item["name"])
    return "domain_edge"


def intersections(front: np.ndarray, depth: float) -> np.ndarray:
    """Half-open crossing rule preserves tangencies as zero-width pairs."""
    x1, z1, x2, z2 = front.T
    crossing = (np.minimum(z1, z2) <= depth) & (depth < np.maximum(z1, z2))
    # Horizontal segments do not cross this scan line. Their limiting adjacent
    # segments give the appropriate outline on either side of the edge.
    return np.sort(x1[crossing] + (depth-z1[crossing]) *
                   (x2[crossing]-x1[crossing]) / (z2[crossing]-z1[crossing]))


def slice_front(front: np.ndarray, depth: float, hy: float) -> dict:
    z = front[:, [1, 3]].ravel()
    zmin, zmax = float(np.min(z)), float(np.max(z))
    epsilon = max(float(hy)*1e-7, 1e-9)
    evaluated = float(depth)
    shift = 0.0
    if np.any(np.abs(z-evaluated) <= epsilon*0.1):
        shift = epsilon if depth <= (zmin+zmax)/2 else -epsilon
        evaluated += shift
    values = intersections(front, evaluated)
    if values.size % 2:
        # Disconnected line segments must not be silently joined to manufacture
        # a silhouette. Record this sample as invalid instead.
        return {"depth_m": float(depth), "evaluated_depth_m": evaluated,
                "depth_shift_m": shift, "valid": False,
                "reason": "odd_intersection_count", "intersection_count": int(values.size),
                "interval_count": None, "left_x_m": None, "right_x_m": None,
                "span_m": None, "occupied_width_m": None, "intervals_m": []}
    intervals = values.reshape(-1, 2)
    if len(intervals):
        intervals = intervals[(intervals[:, 1]-intervals[:, 0]) > 1e-9]
    count = len(intervals)
    return {"depth_m": float(depth), "evaluated_depth_m": evaluated,
            "depth_shift_m": shift, "valid": True, "reason": "ok" if count else "outside_or_tangent",
            "intersection_count": int(values.size), "interval_count": count,
            "left_x_m": float(intervals[0, 0]) if count else None,
            "right_x_m": float(intervals[-1, 1]) if count else None,
            "span_m": float(intervals[-1, 1]-intervals[0, 0]) if count else 0.0,
            "occupied_width_m": float(np.sum(intervals[:, 1]-intervals[:, 0])) if count else 0.0,
            "intervals_m": intervals.tolist()}


def sample_depths(front: np.ndarray, layers: list[dict], hy: float,
                  sample_step: float) -> np.ndarray:
    vertices = np.unique(front[:, [1, 3]].ravel())
    lo, hi = vertices[0], vertices[-1]
    epsilon = max(hy*1e-7, 1e-9)
    regular = np.linspace(lo, hi, max(2, int(np.ceil((hi-lo)/sample_step))+1))
    critical_limits = np.concatenate((vertices-epsilon, vertices+epsilon))
    middles = np.asarray([(item["top_depth_m"]+item["bottom_depth_m"])/2 for item in layers])
    edges = np.asarray([depth for item in layers for depth in
                        (item["top_depth_m"]+epsilon, item["bottom_depth_m"]-epsilon)])
    points = np.concatenate((regular, critical_limits, middles, edges))
    return np.unique(points[(points >= lo) & (points <= hi)])


def segment_strip_area(front: np.ndarray, hy: float) -> tuple[float | None, int]:
    """Integrate piecewise linear occupied width between all vertex levels."""
    depths = np.unique(front[:, [1, 3]].ravel())
    total = 0.0
    invalid = 0
    for lo, hi in zip(depths[:-1], depths[1:]):
        sample = slice_front(front, float((lo+hi)/2), hy)
        if not sample["valid"]:
            invalid += 1
        else:
            total += sample["occupied_width_m"]*(hi-lo)
    return (None if invalid else float(total)), invalid


def closed_loop_shoelace(front: np.ndarray) -> dict:
    """Independently order exact connected segments and use polygon area.

    No coordinate tolerance, endpoint snapping or fabricated closing segment is
    used. Multiple loops are reported without assuming their hole relationship.
    This check therefore stays independent of the horizontal intersection code.
    """
    adjacency: dict[tuple[float, float], list[int]] = defaultdict(list)
    for index, segment in enumerate(front):
        adjacency[tuple(segment[:2])].append(index)
        adjacency[tuple(segment[2:])].append(index)
    bad_vertices = [vertex for vertex, edges in adjacency.items() if len(edges) != 2]
    if bad_vertices:
        return {"available": False, "area_m2": None, "loop_count": None,
                "bad_vertex_count": len(bad_vertices),
                "note": "端点图并非全部度数2，未补造连接边；无法独立闭环核查。"}
    unused = set(range(len(front)))
    areas, vertex_counts = [], []
    while unused:
        edge = min(unused)
        start = tuple(front[edge, :2])
        current = start
        vertices = []
        while True:
            vertices.append(current)
            choices = [index for index in adjacency[current] if index in unused]
            if not choices:
                return {"available": False, "area_m2": None, "loop_count": None,
                        "bad_vertex_count": 0, "note": "前缘无法闭合，未补造连接边。"}
            index = choices[0]
            unused.remove(index)
            a, b = tuple(front[index, :2]), tuple(front[index, 2:])
            current = b if current == a else a
            if current == start:
                break
        if len(vertices) < 3:
            return {"available": False, "area_m2": None, "loop_count": None,
                    "bad_vertex_count": 0, "note": "前缘存在退化闭环，未解释为有效面积。"}
        xy = np.asarray(vertices, dtype=np.float64)
        # Translating coordinates reduces cancellation from the large depth
        # offset; this leaves polygon area exactly invariant mathematically.
        xy = xy-np.mean(xy, axis=0)
        signed = 0.5*np.sum(xy[:, 0]*np.roll(xy[:, 1], -1)-
                            xy[:, 1]*np.roll(xy[:, 0], -1))
        areas.append(float(abs(signed)))
        vertex_counts.append(len(vertices))
    single = len(areas) == 1
    return {"available": single, "area_m2": areas[0] if single else None,
            "loop_count": len(areas), "loop_absolute_areas_m2": areas,
            "loop_vertex_counts": vertex_counts, "bad_vertex_count": 0,
            "note": "精确端点构成单闭环，独立鞋带面积；没有补造或移动端点。" if single else
                    "精确端点构成多个闭环，未假定其孔洞包含关系，未给出总多边形面积。"}


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator/denominator)


def analyze_state(path: Path, layers: list[dict], threshold: float,
                  sample_step: float | None) -> tuple[dict, list[dict]]:
    state = read_state(path)
    front = np.asarray(state["front_segments_m"], dtype=float)
    hy, hx = float(state["hy_m"]), float(state["hx_m"])
    step = sample_step or hy/4
    rows = [slice_front(front, float(depth), hy) for depth in sample_depths(front, layers, hy, step)]
    for row in rows:
        row.update({"time_s": float(state["time_s"]), "state_file": path.name,
                    "layer_name": layer_at(row["depth_m"], layers)})
    top, bottom = float(front[:, [1, 3]].min()), float(front[:, [1, 3]].max())
    layer_metrics = []
    depths = np.asarray(state["depth_m"])
    width = np.asarray(state["aperture_m"])
    active = np.asarray(state["active"], dtype=bool)
    for index, item in enumerate(layers):
        lo, hi = float(item["top_depth_m"]), float(item["bottom_depth_m"])
        center = (lo+hi)/2
        center_slice = slice_front(front, center, hy)
        samples = [row for row in rows if lo <= row["depth_m"] < hi and
                   row["valid"] and row["interval_count"] > 0]
        maximum = max(samples, key=lambda row: row["span_m"]) if samples else None
        minimum = min(samples, key=lambda row: row["span_m"]) if samples else None
        mask = active & (depths >= lo) & (depths < hi)
        layer_metrics.append({"index": index, "name": item["name"], "top_depth_m": lo,
            "bottom_depth_m": hi, "stress_pa": float(item["stress_pa"]),
            "thickness_m": hi-lo, "cells_per_layer_height": (hi-lo)/hy,
            "front_overlap_depth_range_m": [max(lo, top), min(hi, bottom)] if max(lo, top) < min(hi, bottom) else None,
            "positive_span_sample_count": len(samples), "center_depth_m": center,
            "center_slice": center_slice,
            "maximum_span_m": maximum["span_m"] if maximum else None,
            "depth_of_maximum_span_m": maximum["depth_m"] if maximum else None,
            "minimum_positive_span_m": minimum["span_m"] if minimum else None,
            "depth_of_minimum_positive_span_m": minimum["depth_m"] if minimum else None,
            "aperture_active_cell_count": int(np.count_nonzero(mask)),
            "mean_active_cell_aperture_mm": float(np.mean(width[mask])*1000) if np.any(mask) else None,
            "maximum_active_cell_aperture_mm": float(np.max(width[mask])*1000) if np.any(mask) else None})
    necks = []
    for index in range(1, len(layer_metrics)-1):
        above, current, below = layer_metrics[index-1:index+2]
        if not (current["stress_pa"] > above["stress_pa"] and current["stress_pa"] > below["stress_pa"]):
            continue
        adjacent_center = [band["center_slice"]["span_m"] if band["center_slice"]["valid"] else None
                           for band in (above, below)]
        adjacent_max = [band["maximum_span_m"] for band in (above, below)]
        denominator_center = sum(adjacent_center)/2 if all(v is not None and v > 0 for v in adjacent_center) else None
        denominator_max = sum(adjacent_max)/2 if all(v is not None and v > 0 for v in adjacent_max) else None
        center_ratio = ratio(current["center_slice"]["span_m"] if current["center_slice"]["valid"] else None, denominator_center)
        max_ratio = ratio(current["maximum_span_m"], denominator_max)
        # A waist is checked against both neighbours, not just their mean; this
        # avoids calling the normal taper towards a tip a local neck.
        both_smaller = bool(all(v is not None and v > 0 for v in adjacent_max) and
                            current["center_slice"]["valid"] and
                            current["center_slice"]["span_m"] > 0 and
                            all(current["center_slice"]["span_m"] <= threshold*v for v in adjacent_max))
        smaller_peak = min(adjacent_max) if all(v is not None and v > 0 for v in adjacent_max) else None
        strict_center_ratio = ratio(current["center_slice"]["span_m"], smaller_peak)
        strict_minimum_ratio = ratio(current["minimum_positive_span_m"], smaller_peak)
        minimum_is_bracketed = bool(current["depth_of_minimum_positive_span_m"] is not None and
            above["depth_of_maximum_span_m"] is not None and below["depth_of_maximum_span_m"] is not None and
            above["depth_of_maximum_span_m"] < current["depth_of_minimum_positive_span_m"] < below["depth_of_maximum_span_m"])
        minimum_both_smaller = bool(strict_minimum_ratio is not None and strict_minimum_ratio <= threshold and minimum_is_bracketed)
        necks.append({"layer_index": index, "layer_name": current["name"],
            "above_layer_name": above["name"], "below_layer_name": below["name"],
            "center_span_m": current["center_slice"]["span_m"] if current["center_slice"]["valid"] else None,
            "above_center_span_m": adjacent_center[0], "below_center_span_m": adjacent_center[1],
            "above_maximum_span_m": adjacent_max[0], "below_maximum_span_m": adjacent_max[1],
            "center_neck_ratio_to_adjacent_centers": center_ratio,
            "maximum_neck_ratio_to_adjacent_maxima": max_ratio,
            "center_ratio_to_above_maximum": ratio(current["center_slice"]["span_m"], adjacent_max[0]),
            "center_ratio_to_below_maximum": ratio(current["center_slice"]["span_m"], adjacent_max[1]),
            "minimum_positive_span_m": current["minimum_positive_span_m"],
            "depth_of_minimum_positive_span_m": current["depth_of_minimum_positive_span_m"],
            "strict_center_ratio_to_smaller_adjacent_peak": strict_center_ratio,
            "strict_minimum_ratio_to_smaller_adjacent_peak": strict_minimum_ratio,
            "minimum_bracketed_by_adjacent_layer_peaks": minimum_is_bracketed,
            "geometric_waist_at_layer_center": both_smaller,
            "strict_local_neck_detected_inside_layer": minimum_both_smaller,
            "classification": "geometric_waist" if minimum_both_smaller else "no_waist_at_defined_threshold",
            "note": "按真实前缘跨度判读；开度颜色、夹层平均开度不参与几何收腰判定。"})
    front_area, area_invalid = segment_strip_area(front, hy)
    filled_area = float(np.sum(state["fill_fraction"])*hx*hy)
    polygon_check = closed_loop_shoelace(front)
    polygon_area = polygon_check["area_m2"]
    polygon_check["absolute_difference_to_strip_m2"] = abs(polygon_area-front_area) if polygon_area is not None and front_area is not None else None
    polygon_check["relative_difference_to_strip"] = (abs(polygon_area-front_area)/polygon_area
        if polygon_area is not None and polygon_area > 0 and front_area is not None else None)
    polygon_check["absolute_difference_to_tip_fill_m2"] = abs(polygon_area-filled_area) if polygon_area is not None else None
    polygon_check["relative_difference_to_tip_fill"] = (abs(polygon_area-filled_area)/filled_area
        if polygon_area is not None and filled_area > 0 else None)
    result = {"state_file": path.name, "time_s": float(state["time_s"]),
        "mesh_hx_m": hx, "mesh_hy_m": hy, "sample_step_m": step,
        "length_m": float(front[:, [0, 2]].max()-front[:, [0, 2]].min()),
        "height_m": bottom-top, "top_depth_m": top, "bottom_depth_m": bottom,
        "area_tip_filled_m2": filled_area, "area_segment_scan_m2": front_area,
        "closed_loop_polygon_check": polygon_check,
        "segment_area_relative_difference": abs(front_area-filled_area)/filled_area if front_area is not None and filled_area > 0 else None,
        "volume_m3": float(np.sum(width)*hx*hy),
        "sample_count": len(rows), "invalid_sample_count": sum(not row["valid"] for row in rows),
        "maximum_interval_count": max((row["interval_count"] or 0) for row in rows),
        "invalid_area_strip_count": area_invalid, "layers": layer_metrics, "necks": necks}
    return result, rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def comparable_config(base: dict, other: dict) -> tuple[bool, list[str]]:
    ignored = {"name", "description", "mesh", "snapshot_times_s"}
    keys = (base.keys() | other.keys())-ignored
    changed = [key for key in sorted(keys) if base.get(key) != other.get(key)]
    for key in ("half_length_m", "half_height_m"):
        if base["mesh"][key] != other["mesh"][key]:
            changed.append("mesh."+key)
    return not changed, changed


def compare_cases(results: Path, other: Path, report: dict,
                  difference_limit: float, curve_limit: float,
                  other_config_path: Path | None = None) -> dict:
    config = report["config"]
    other_config = json.loads((other_config_path or other/"config.json").read_text(encoding="utf-8"))
    same_physics, changed = comparable_config(config, other_config)
    other_paths = [(float(read_state(path)["time_s"]), path) for path in sorted(other.glob("state_*.npz"))]
    times = []
    csv_rows = []
    for base_metrics in report["states"]:
        matches = [(t, path) for t, path in other_paths if np.isclose(t, base_metrics["time_s"], atol=1e-7, rtol=0)]
        if not matches:
            continue
        _, other_path = matches[0]
        other_metrics, _ = analyze_state(other_path, other_config["layers"], report["neck_ratio_threshold"], None)
        state0 = read_state(results/base_metrics["state_file"])
        state1 = read_state(other_path)
        f0, f1 = state0["front_segments_m"], state1["front_segments_m"]
        lo = max(base_metrics["top_depth_m"], other_metrics["top_depth_m"])
        hi = min(base_metrics["bottom_depth_m"], other_metrics["bottom_depth_m"])
        common_step = min(base_metrics["mesh_hy_m"], other_metrics["mesh_hy_m"])/4
        if hi <= lo:
            raise ValueError("Compared states have no shared depth extent")
        # Use the same physical depths, omit boundary endpoints, and keep only
        # slices that are valid in both cases and occupied in at least one.
        depths = np.linspace(lo, hi, max(3, int(np.ceil((hi-lo)/common_step))+1))[1:-1]
        spans0, spans1 = [], []
        max_intervals0 = max_intervals1 = 0
        invalid = 0
        for depth in depths:
            a = slice_front(f0, float(depth), base_metrics["mesh_hy_m"])
            b = slice_front(f1, float(depth), other_metrics["mesh_hy_m"])
            valid = a["valid"] and b["valid"] and (a["interval_count"] or b["interval_count"])
            if not valid:
                invalid += 1
                continue
            spans0.append(a["span_m"])
            spans1.append(b["span_m"])
            max_intervals0 = max(max_intervals0, a["interval_count"])
            max_intervals1 = max(max_intervals1, b["interval_count"])
            csv_rows.append({"time_s": base_metrics["time_s"], "depth_m": float(depth),
                "base_span_m": a["span_m"], "other_span_m": b["span_m"],
                "absolute_difference_m": abs(a["span_m"]-b["span_m"]),
                "base_interval_count": a["interval_count"], "other_interval_count": b["interval_count"]})
        s0, s1 = np.asarray(spans0), np.asarray(spans1)
        if not s0.size:
            raise ValueError("No valid common slices for front comparison")
        norm = float(np.linalg.norm(s1))
        l2 = float(np.linalg.norm(s0-s1)/norm) if norm > 0 else None
        scalar = {key: {"base": base_metrics[key], "other": other_metrics[key],
                       "relative_difference_to_other": abs(base_metrics[key]-other_metrics[key])/max(abs(other_metrics[key]), 1e-15)}
                  for key in ("length_m", "height_m", "area_tip_filled_m2", "volume_m3")}
        hx_ratio = base_metrics["mesh_hx_m"]/other_metrics["mesh_hx_m"]
        hy_ratio = base_metrics["mesh_hy_m"]/other_metrics["mesh_hy_m"]
        uniform = bool(np.isclose(hx_ratio, hy_ratio, rtol=1e-6, atol=1e-9))
        refinement = "uniform" if uniform else (
            "vertical_only" if np.isclose(hx_ratio, 1.0, rtol=1e-6, atol=1e-9) else (
            "horizontal_only" if np.isclose(hy_ratio, 1.0, rtol=1e-6, atol=1e-9) else "mixed"))
        other_necks = {neck["layer_index"]: neck for neck in other_metrics["necks"]}
        neck_comparisons = []
        for neck in base_metrics["necks"]:
            other_neck = other_necks.get(neck["layer_index"])
            if other_neck is None:
                continue
            a_ratio = neck["strict_minimum_ratio_to_smaller_adjacent_peak"]
            b_ratio = other_neck["strict_minimum_ratio_to_smaller_adjacent_peak"]
            neck_comparisons.append({"layer_name": neck["layer_name"],
                "base_strict_minimum_ratio": a_ratio, "other_strict_minimum_ratio": b_ratio,
                "absolute_ratio_difference": abs(a_ratio-b_ratio) if a_ratio is not None and b_ratio is not None else None,
                "base_neck_detected": neck["strict_local_neck_detected_inside_layer"],
                "other_neck_detected": other_neck["strict_local_neck_detected_inside_layer"]})
        times.append({"time_s": base_metrics["time_s"], "base_state_file": base_metrics["state_file"],
            "other_state_file": other_path.name, "scalars": scalar,
            "mesh_hx_ratio_base_over_other": hx_ratio, "mesh_hy_ratio_base_over_other": hy_ratio,
            "uniform_spacing_ratio": uniform, "refinement_kind": refinement,
            "common_depth_range_m": [lo, hi], "common_sample_count": len(s0),
            "excluded_invalid_or_empty_sample_count": invalid, "span_curve_relative_l2_to_other": l2,
            "span_curve_max_absolute_difference_m": float(np.max(np.abs(s0-s1))),
            "maximum_interval_count_base": max_intervals0, "maximum_interval_count_other": max_intervals1,
            "neck_geometry_comparisons": neck_comparisons,
            "within_descriptive_difference_limits": bool(all(item["relative_difference_to_other"] <= difference_limit
                for item in scalar.values()) and l2 is not None and l2 <= curve_limit)})
    if not times:
        raise ValueError("Cases have no matching exported times")
    comparison = {"base_results": str(results), "other_results": str(other),
        "same_physical_inputs_except_grid": same_physics, "changed_physical_keys": changed,
        "scalar_relative_difference_limit": difference_limit, "span_curve_relative_l2_limit": curve_limit,
        "states": times,
        "common_times_s": [item["time_s"] for item in times],
        "all_base_exported_times_compared": len(times) == len(report["states"]),
        "all_requested_snapshot_times_compared": bool(all(any(np.isclose(item["time_s"], target, atol=1e-7, rtol=0)
            for item in times) for target in config["snapshot_times_s"])),
        "within_limits_at_all_common_times": bool(same_physics and all(item["within_descriptive_difference_limits"] for item in times)),
        "note": "只进行两网格结果差异比较；阈值是本项目描述标准，不能推出收敛阶数、网格无关性或准确性。只加密垂向时无法验证横向网格依赖。曲线比较限于两个轮廓的共同深度范围，未覆盖范围由整体缝高差异反映。"}
    write_csv(results/"front_width_comparison.csv", csv_rows, list(csv_rows[0]))
    return comparison


def markdown_report(report: dict) -> str:
    lines = ["# 真实裂缝轮廓跨度分析", "", "轮廓来自导出的前缘线段，没有平滑、拟合或按开度色带重新划边界。",
        "水平扫描记录完整左右跨度以及内部实际占据宽度；多区间时两者可能不同。端点/水平边界处采用已记录的微小深度偏移，避免交点重复。",
        "面积采用求解器的 tip fill fraction；前缘扫线积分面积单列供一致性检查。", "",
        f"收腰描述阈值为 {report['neck_ratio_threshold']:.2f}：夹层内最小有效跨度须低于上下两侧低应力层各自最大跨度的这一倍数，并夹在两个邻层峰值深度之间。中点跨度也单独报告。这个阈值不是断裂判据。",
        "仅开度变小、出现冷色色带并不代表外轮廓发生几何收腰。", "",
        "| 时间 (s) | 总缝长 (m) | 总缝高 (m) | 足迹面积 (m²) | 前缘扫线面积差 | 最大区间数 | 无效采样数 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for state in report["states"]:
        delta = state["segment_area_relative_difference"]
        lines.append(f"| {state['time_s']:.6g} | {state['length_m']:.4f} | {state['height_m']:.4f} | "
                     f"{state['area_tip_filled_m2']:.4f} | {delta:.3%} | {state['maximum_interval_count']} | {state['invalid_sample_count']} |" if delta is not None else
                     f"| {state['time_s']:.6g} | {state['length_m']:.4f} | {state['height_m']:.4f} | {state['area_tip_filled_m2']:.4f} | 未计算 | {state['maximum_interval_count']} | {state['invalid_sample_count']} |")
    lines.extend(["", "独立面积核查：按原始端点连接图重排闭环，再用鞋带公式计算多边形面积。没有端点吸附、补边或平滑；该算法不使用水平交点或 FillF。",
        "早期个别状态的导出轮廓面积与 FillF 记录有小差异；应分别记录，不假定两个独立几何记录始终完全相同。若鞋带面积与水平扫线面积吻合，差异不能归因于扫描漏区间。",
        "", "| 时间 (s) | 鞋带前缘面积 (m²) | 鞋带与扫线绝对差 (m²) | 鞋带与 FillF 绝对差 (m²) | 鞋带与 FillF 相对差 | 闭环数 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |"])
    for state in report["states"]:
        check = state["closed_loop_polygon_check"]
        vals = [check[key] for key in ("area_m2", "absolute_difference_to_strip_m2",
                "absolute_difference_to_tip_fill_m2", "relative_difference_to_tip_fill")]
        labels = [f"{value:.12g}" if value is not None else "未计算" for value in vals]
        lines.append(f"| {state['time_s']:.6g} | {' | '.join(labels)} | {check['loop_count']} |")
    for state in report["states"]:
        lines.extend(["", f"## {state['time_s']:.6g} s", "", "| 层段 | 有前缘覆盖的深度 (m) | 层中点跨度 (m) | 层内最大跨度 (m) | 层厚/网格高 | 平均网格开度 (mm) |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for item in state["layers"]:
            extent = item["front_overlap_depth_range_m"]
            span = item["center_slice"]["span_m"] if item["center_slice"]["valid"] else None
            maximum, aperture = item["maximum_span_m"], item["mean_active_cell_aperture_mm"]
            extent_s = f"{extent[0]:.4f}–{extent[1]:.4f}" if extent else "无"
            lines.append(f"| {item['name']} | {extent_s} | {span:.4f} | {maximum:.4f} | {item['cells_per_layer_height']:.2f} | {aperture:.4f} |" if span is not None and maximum is not None and aperture is not None else
                         f"| {item['name']} | {extent_s} | {span if span is not None else '未计算'} | {maximum if maximum is not None else '无'} | {item['cells_per_layer_height']:.2f} | {aperture if aperture is not None else '无'} |")
        if state["necks"]:
            lines.extend(["", "| 应力较高的夹层 | 中点/相邻中点均值 | 最大/相邻最大均值 | 中点/较小邻层峰值 | 层内最小/较小邻层峰值 | 最小跨度深度 (m) | 层内几何收腰 |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | --- |"])
            for neck in state["necks"]:
                vals = [neck[key] for key in ("center_neck_ratio_to_adjacent_centers", "maximum_neck_ratio_to_adjacent_maxima",
                        "strict_center_ratio_to_smaller_adjacent_peak", "strict_minimum_ratio_to_smaller_adjacent_peak")]
                labels = [f"{value:.4f}" if value is not None else "未贯通相邻层" for value in vals]
                depth = neck["depth_of_minimum_positive_span_m"]
                depth_label = f"{depth:.4f}" if depth is not None else "无"
                lines.append(f"| {neck['layer_name']} | {' | '.join(labels)} | {depth_label} | {'是' if neck['strict_local_neck_detected_inside_layer'] else '未达到阈值'} |")
    comparison = report.get("comparison")
    if comparison:
        lines.extend(["", "## 两网格比较", "", comparison["note"], "",
            f"物理输入一致：{'是' if comparison['same_physical_inputs_except_grid'] else '否'}。变化项：{', '.join(comparison['changed_physical_keys']) or '仅网格'}。",
            f"全部请求时刻已有对比：{'是' if comparison['all_requested_snapshot_times_compared'] else '否，当前仅比较已有共同导出时刻'}。",
            f"整体量相对差阈值 {comparison['scalar_relative_difference_limit']:.1%}；共同深度跨度曲线相对 L2 差阈值 {comparison['span_curve_relative_l2_limit']:.1%}。",
            "", "| 时间 (s) | 缝长差 | 缝高差 | 面积差 | 体积差 | 跨度曲线 L2 差 | 最大跨度差 (m) | 细化类型 | 阈值比较 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
        for item in comparison["states"]:
            scalar = item["scalars"]
            values = [scalar[key]["relative_difference_to_other"] for key in ("length_m", "height_m", "area_tip_filled_m2", "volume_m3")]
            labels = [f"{value:.3%}" for value in values]
            kind = {"uniform": "两个方向同倍率", "vertical_only": "仅垂向", "horizontal_only": "仅横向", "mixed": "不同倍率"}[item["refinement_kind"]]
            lines.append(f"| {item['time_s']:.6g} | {' | '.join(labels)} | {item['span_curve_relative_l2_to_other']:.3%} | {item['span_curve_max_absolute_difference_m']:.4f} | {kind} | {'阈值内' if item['within_descriptive_difference_limits'] else '超出'} |")
        lines.extend(["", f"| 时间 (s) | 夹层 | 基础网格严格收腰比 | 对比网格严格收腰比 | 比值绝对差 | {report['neck_ratio_threshold']:.2f} 阈值判读一致 |",
                      "| ---: | --- | ---: | ---: | ---: | --- |"])
        for item in comparison["states"]:
            for neck in item["neck_geometry_comparisons"]:
                vals = [neck[key] for key in ("base_strict_minimum_ratio", "other_strict_minimum_ratio", "absolute_ratio_difference")]
                labels = [f"{value:.5f}" if value is not None else "未计算" for value in vals]
                consistent = neck["base_neck_detected"] == neck["other_neck_detected"]
                lines.append(f"| {item['time_s']:.6g} | {neck['layer_name']} | {' | '.join(labels)} | {'是' if consistent else '否'} |")
    lines.extend(["", "完整样本：`front_width_by_depth.csv`。多区间坐标与逐层指标：`morphology.json`。", ""])
    return "\n".join(lines)


def analyze(results: Path, compare: Path | None = None, neck_threshold: float = 0.90,
            sample_step: float | None = None, difference_limit: float = 0.05,
            curve_limit: float = 0.05, config_path: Path | None = None,
            compare_config_path: Path | None = None) -> dict:
    results = results.resolve()
    config = json.loads((config_path or results/"config.json").read_text(encoding="utf-8"))
    files = sorted(results.glob("state_*.npz"))
    if not files:
        raise ValueError("No exported state_*.npz files")
    report = {"results_directory": str(results), "config": config,
              "neck_ratio_threshold": neck_threshold,
              "threshold_note": "描述阈值，不是物理断裂判据；夹层内最小跨度须同时窄于上下邻层峰值且夹在两峰值深度之间。",
              "states": [], "samples": []}
    for path in files:
        metrics, samples = analyze_state(path, config["layers"], neck_threshold, sample_step)
        report["states"].append(metrics)
        report["samples"].extend(samples)
    if compare is not None:
        report["comparison"] = compare_cases(results, compare.resolve(), report, difference_limit, curve_limit, compare_config_path)
    fields = ["time_s", "state_file", "depth_m", "evaluated_depth_m", "depth_shift_m", "layer_name",
              "left_x_m", "right_x_m", "span_m", "occupied_width_m", "intersection_count",
              "interval_count", "valid", "reason"]
    write_csv(results/"front_width_by_depth.csv", report["samples"], fields)
    (results/"morphology.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (results/"裂缝轮廓分析.md").write_text(markdown_report(report), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="For in-progress results before run.py exports config.json")
    parser.add_argument("--compare-config", type=Path, help="Configuration of an in-progress comparison run")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--neck-threshold", type=float, default=0.90)
    parser.add_argument("--sample-step-m", type=float)
    parser.add_argument("--difference-limit", type=float, default=0.05)
    parser.add_argument("--curve-limit", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.neck_threshold < 1:
        parser.error("--neck-threshold must be between 0 and 1")
    if args.sample_step_m is not None and args.sample_step_m <= 0:
        parser.error("--sample-step-m must be positive")
    if args.difference_limit <= 0 or args.curve_limit <= 0:
        parser.error("difference limits must be positive")
    report = analyze(args.results, args.compare, args.neck_threshold, args.sample_step_m,
                     args.difference_limit, args.curve_limit, args.config, args.compare_config)
    print(json.dumps({"results": report["results_directory"], "state_count": len(report["states"]),
        "latest_available_time_s": report["states"][-1]["time_s"],
        "invalid_sample_count": sum(item["invalid_sample_count"] for item in report["states"]),
        "final_necks": report["states"][-1]["necks"],
        "comparison_within_limits": report.get("comparison", {}).get("within_limits_at_all_common_times")},
        ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if all(item["invalid_sample_count"] == 0 for item in report["states"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
