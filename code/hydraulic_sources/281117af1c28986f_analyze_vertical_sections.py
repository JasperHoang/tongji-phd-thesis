"""All occupied depth intervals of vertical cuts through actual front segments.

The fracture face can be connected while one vertical line crosses two or
three separated occupied depth intervals. Neither the bounding depth range nor
aperture colours establish this. Critical vertex/collinear cuts are reported
with both one-sided limits, rather than given an invented interval count.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .analyze_morphology import read_state, sample_depths, slice_front
else:
    from analyze_morphology import read_state, sample_depths, slice_front


def _front_array(front: np.ndarray) -> np.ndarray:
    result = np.asarray(front, dtype=float)
    if result.ndim != 2 or result.shape[1] != 4 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError("Front must contain finite nonempty Nx4 x/depth segments")
    return result


def _generic_vertical_slice(front: np.ndarray, x: float) -> dict:
    x1, z1, x2, z2 = front.T
    crossing = (np.minimum(x1, x2) <= x) & (x < np.maximum(x1, x2))
    values = np.sort(z1[crossing]+(x-x1[crossing])*(z2[crossing]-z1[crossing])/(x2[crossing]-x1[crossing]))
    if len(values) % 2:
        return {"valid": False, "reason": "odd_intersection_count", "interval_count": None,
                "depth_intervals_m": [], "gaps_m": [], "occupied_height_m": None,
                "bounding_height_m": None, "intersection_depths_m": values.tolist(),
                "intersection_count": int(len(values)), "zero_depth_pair_count": 0}
    pairs = values.reshape(-1, 2)
    zero_count = int(np.count_nonzero(pairs[:, 1] == pairs[:, 0]))
    pairs = pairs[pairs[:, 1] > pairs[:, 0]]
    intervals: list[list[float]] = []
    # A zero-depth gap cannot establish two separated occupied intervals.
    # No positive-depth gap or interval is rounded away or thresholded.
    for lo, hi in pairs:
        if intervals and float(lo) == intervals[-1][1]:
            intervals[-1][1] = float(hi)
        else:
            intervals.append([float(lo), float(hi)])
    gaps = [{"top_depth_m": a[1], "bottom_depth_m": b[0], "height_m": b[0]-a[1]}
            for a, b in zip(intervals[:-1], intervals[1:])]
    return {"valid": True, "reason": "occupied" if intervals else "outside_or_zero_depth_tangency",
            "interval_count": len(intervals), "depth_intervals_m": intervals, "gaps_m": gaps,
            "occupied_height_m": float(sum(b-a for a, b in intervals)),
            "bounding_height_m": intervals[-1][1]-intervals[0][0] if intervals else 0.0,
            "intersection_depths_m": values.tolist(), "intersection_count": int(len(values)),
            "zero_depth_pair_count": zero_count}


def _one_sided_x(events: np.ndarray, event: float, side: str, hx: float) -> float | None:
    sign = -1 if side == "left" else 1
    nearby = events[events < event] if sign < 0 else events[events > event]
    gap = abs(event-(nearby[-1] if sign < 0 else nearby[0])) if len(nearby) else np.inf
    shift = min(max(hx*1e-7, 32*abs(float(np.spacing(event)))), gap/4)
    result = float(event+sign*shift)
    if result == event or (np.isfinite(gap) and abs(result-event) >= gap):
        return None
    return result


def vertical_slice(front: np.ndarray, x: float, hx: float, side: str = "strict") -> dict:
    """Return all occupied depth intervals; critical cuts need a named side.

    ``side='strict'`` (default) leaves a critical cut unclassified and exposes
    both one-sided limits. ``left`` or ``right`` explicitly selects a reported
    limiting query, bounded by the nearest other vertex x coordinate. Generic
    cuts are evaluated at the requested x without moving it.
    """
    f = _front_array(front)
    if not np.isfinite(x) or not np.isfinite(hx) or hx <= 0:
        raise ValueError("x must be finite and hx must be finite and positive")
    if side not in {"strict", "left", "right"}:
        raise ValueError("side must be strict, left or right")
    events = np.unique(f[:, [0, 2]].ravel())
    scale = max(1.0, abs(float(x)), float(np.max(np.abs(events))))
    tolerance = 8*abs(float(np.spacing(scale)))
    nearest = float(events[np.argmin(np.abs(events-x))])
    critical = abs(nearest-x) <= tolerance
    base = {"query_x_m": float(x), "critical_query": bool(critical),
            "critical_detection_tolerance_m": tolerance, "critical_vertex_x_m": nearest if critical else None,
            "collinear_segment_count_at_query": int(np.count_nonzero((f[:, 0] == x) & (f[:, 2] == x))),
            "coordinate_rule": "x and absolute physical depth in metres; no vertical depth alignment"}
    if not critical:
        return {**base, "evaluated_x_m": float(x), "x_shift_m": 0.0,
                "selected_one_sided_limit": None, **_generic_vertical_slice(f, float(x))}
    limits = {}
    for choice in ("left", "right"):
        evaluated = _one_sided_x(events, nearest, choice, float(hx))
        limits[choice] = ({"valid": False, "reason": "no_representable_one_sided_x",
            "evaluated_x_m": None, "x_shift_m": None, "interval_count": None,
            "depth_intervals_m": [], "gaps_m": [], "occupied_height_m": None,
            "bounding_height_m": None, "intersection_count": None, "intersection_depths_m": []} if evaluated is None else
            {"evaluated_x_m": evaluated, "x_shift_m": evaluated-x, **_generic_vertical_slice(f, evaluated)})
    if side == "strict":
        return {**base, "evaluated_x_m": None, "x_shift_m": None,
                "selected_one_sided_limit": None, "valid": False,
                "reason": "critical_x_requires_explicit_one_sided_limit", "interval_count": None,
                "depth_intervals_m": [], "gaps_m": [], "occupied_height_m": None,
                "bounding_height_m": None, "intersection_count": None, "intersection_depths_m": [],
                "one_sided_limits": limits}
    return {**base, **limits[side], "selected_one_sided_limit": side, "one_sided_limits": limits}


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0]*b[1]-a[1]*b[0])


def _segment_contact(first: np.ndarray, second: np.ndarray) -> str | None:
    a, b, c, d = first[:2], first[2:], second[:2], second[2:]
    r, s, offset = b-a, d-c, c-a
    denominator = _cross(r, s)
    shared_endpoint = any(np.array_equal(p, q) for p in (a, b) for q in (c, d))
    if denominator != 0:
        if shared_endpoint:
            return None
        t, u = _cross(offset, s)/denominator, _cross(offset, r)/denominator
        if 0 < t < 1 and 0 < u < 1:
            return "proper_interior_crossing"
        if 0 <= t <= 1 and 0 <= u <= 1:
            return "nonadjacent_endpoint_or_interior_touch"
        return None
    if _cross(offset, r) != 0:
        return None
    axis = int(np.argmax(np.abs(r)))
    if r[axis] == 0:
        return "zero_length_segment"
    t0, t1 = (c[axis]-a[axis])/r[axis], (d[axis]-a[axis])/r[axis]
    lo, hi = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
    if lo < hi:
        return "collinear_positive_length_overlap"
    if lo == hi and not shared_endpoint:
        return "nonadjacent_collinear_touch"
    return None


def front_topology(front: np.ndarray) -> dict:
    """Audit exact endpoint loops and float64 geometric self-intersections."""
    f = _front_array(front)
    adjacency: dict[tuple[float, float], list[int]] = defaultdict(list)
    zero_edges = []
    for index, segment in enumerate(f):
        a, b = tuple(segment[:2]), tuple(segment[2:])
        adjacency[a].append(index); adjacency[b].append(index)
        if a == b:
            zero_edges.append(index)
    bad = [{"vertex_x_depth_m": list(v), "degree": len(edges)} for v, edges in adjacency.items() if len(edges) != 2]
    remaining_vertices = set(adjacency)
    components = 0
    while remaining_vertices:
        components += 1
        queue = [remaining_vertices.pop()]
        while queue:
            vertex = queue.pop()
            for index in adjacency[vertex]:
                a, b = tuple(f[index, :2]), tuple(f[index, 2:])
                other = b if vertex == a else a
                if other in remaining_vertices:
                    remaining_vertices.remove(other); queue.append(other)
    loops = []
    walk_valid = not bad and not zero_edges
    if walk_valid:
        unused = set(range(len(f)))
        while unused:
            index = min(unused)
            start = tuple(f[index, :2]); vertex = start; ordered = []
            while True:
                ordered.append(vertex)
                candidates = [i for i in adjacency[vertex] if i in unused]
                if not candidates:
                    walk_valid = False; break
                index = candidates[0]; unused.remove(index)
                a, b = tuple(f[index, :2]), tuple(f[index, 2:])
                vertex = b if vertex == a else a
                if vertex == start:
                    break
            if not walk_valid:
                break
            vertices = np.asarray(ordered, dtype=float)
            shifted = vertices-np.mean(vertices, axis=0)
            area = abs(float(np.sum(shifted[:, 0]*np.roll(shifted[:, 1], -1)-
                                    shifted[:, 1]*np.roll(shifted[:, 0], -1))/2))
            loops.append({"vertex_count": len(vertices), "absolute_shoelace_area_m2": area,
                          "ordered_vertices_x_depth_m": vertices.tolist()})
            if len(vertices) < 3 or area == 0:
                walk_valid = False
    lo, hi = np.minimum(f[:, :2], f[:, 2:]), np.maximum(f[:, :2], f[:, 2:])
    candidates = np.triu(np.all(hi[:, None, :] >= lo[None, :, :], axis=2) &
                         np.all(hi[None, :, :] >= lo[:, None, :], axis=2), k=1)
    contacts = []
    for first, second in zip(*np.nonzero(candidates)):
        reason = _segment_contact(f[first], f[second])
        if reason is not None:
            contacts.append({"segment_indices": [int(first), int(second)], "reason": reason})
    single = bool(walk_valid and len(loops) == 1 and not contacts)
    return {"exact_endpoint_graph_component_count": components, "endpoint_vertex_count": len(adjacency),
            "segment_count": len(f), "all_endpoint_degrees_two": not bad, "bad_endpoint_degrees": bad,
            "zero_length_segment_indices": zero_edges, "closed_loop_walk_valid": walk_valid,
            "closed_loop_count": len(loops) if walk_valid else None, "loops": loops,
            "geometric_contact_count": len(contacts), "geometric_contacts": contacts,
            "single_simple_closed_loop": single, "single_connected_planar_region_supported": single,
            "single_loop_area_m2": loops[0]["absolute_shoelace_area_m2"] if single else None,
            "scope": "Exact exported endpoint identity, no snapping or fabricated closure. Geometric contacts use float64 segment predicates. A single nondegenerate simple loop supports one connected filled region; multiple loops are not assumed to be holes or disconnected faces."}


def _layer_overlaps(lo: float, hi: float, layers: list[dict]) -> list[dict]:
    return [{"layer_name": str(item.get("name", index)),
             "top_depth_m": max(lo, float(item["top_depth_m"])),
             "bottom_depth_m": min(hi, float(item["bottom_depth_m"])),
             "height_m": min(hi, float(item["bottom_depth_m"]))-max(lo, float(item["top_depth_m"]))}
            for index, item in enumerate(layers)
            if min(hi, float(item["bottom_depth_m"])) > max(lo, float(item["top_depth_m"]))]


def _annotate_slice(section: dict, layers: list[dict]) -> dict:
    return {**section,
            "interval_layer_overlaps": [{"depth_interval_m": interval, "layers": _layer_overlaps(*interval, layers)}
                                        for interval in section["depth_intervals_m"]],
            "gap_layer_overlaps": [{**gap, "layers": _layer_overlaps(gap["top_depth_m"], gap["bottom_depth_m"], layers)}
                                   for gap in section["gaps_m"]]}


def _merge_support_ranges(ranges: list[tuple[float, float]], front: np.ndarray,
                          layers: list[dict]) -> list[dict]:
    bands = []
    for lo, hi in sorted(ranges):
        width = hi-lo
        section = _annotate_slice({"query_x_m": (lo+hi)/2, "evaluated_x_m": (lo+hi)/2,
            "x_shift_m": 0.0, "critical_query": False, **_generic_vertical_slice(front, (lo+hi)/2)}, layers)
        if bands and bands[-1]["x_range_m"][1] == lo:
            band = bands[-1]; band["x_range_m"][1] = hi
            band["nonzero_x_measure_m"] += width; band["constituent_open_x_ranges_m"].append([lo, hi])
            if width > band["representative_strip_width_m"]:
                band["representative_strip_width_m"] = width; band["representative_section"] = section
        else:
            bands.append({"x_range_m": [lo, hi], "nonzero_x_measure_m": width,
                "constituent_open_x_ranges_m": [[lo, hi]], "representative_strip_width_m": width,
                "representative_section": section})
    return bands


def _genuine_leaf_support(front: np.ndarray, hx: float, hy: float, layers: list[dict],
                          leaf_layer_indices: list[int] | tuple[int, ...], count: int) -> dict:
    """Exact occupied intervals assigned to distinct physical leaf layers.

    Layer-crossing x coordinates supplement the vertex partition, so positive
    overlap with each physical leaf layer cannot change unnoticed inside a
    strip. Within each strip the depth gaps are linear in x. Intersecting
    their gap>=hy inequalities gives actual qualifying x support, rather than
    classifying a whole band by a favourable representative cut.
    """
    f = _front_array(front)
    indices = [int(i) for i in leaf_layer_indices]
    if count not in (2, 3) or len(indices) != count or len(set(indices)) != count or any(i < 0 or i >= len(layers) for i in indices):
        raise ValueError(f"{count} distinct valid leaf layer indices are required")
    selected = [layers[i] for i in indices]
    limits = [(float(s["top_depth_m"]), float(s["bottom_depth_m"])) for s in selected]
    if (not all(np.isfinite(lo) and np.isfinite(hi) and lo < hi for lo, hi in limits) or
            not all(first[1] <= second[0] for first, second in zip(limits[:-1], limits[1:]))):
        raise ValueError("Leaf layers must be nonoverlapping and ordered by physical depth")
    if not np.isfinite(hx) or not np.isfinite(hy) or min(hx, hy) <= 0:
        raise ValueError("Mesh spacings must be finite and positive")
    topology = front_topology(f)
    events = list(f[:, [0, 2]].ravel())
    for depth in sorted({z for item in limits for z in item}):
        for x0, z0, x1, z1 in f:
            if z0 != z1 and min(z0, z1) < depth < max(z0, z1):
                events.append(float(x0+(depth-z0)*(x1-x0)/(z1-z0)))
    events = np.unique(events)
    raw_ranges, resolved_ranges, unresolved = [], [], []
    for lo, hi in zip(events[:-1], events[1:]):
        lo, hi = float(lo), float(hi)
        middle = lo+(hi-lo)/2
        if not lo < middle < hi:
            unresolved.append({"x_range_m": [lo, hi], "reason": "no_representable_interior_x"}); continue
        section = _generic_vertical_slice(f, middle)
        if not section["valid"]:
            unresolved.append({"x_range_m": [lo, hi], "reason": section["reason"]}); continue
        if section["interval_count"] != count:
            continue
        overlaps = [min(interval[1], layer[1])-max(interval[0], layer[0])
                    for interval, layer in zip(section["depth_intervals_m"], limits)]
        if not all(overlap > 0 for overlap in overlaps):
            continue
        raw_ranges.append((lo, hi))
        x0, x1 = lo+(hi-lo)/4, lo+3*(hi-lo)/4
        if not lo < x0 < x1 < hi:
            unresolved.append({"x_range_m": [lo, hi], "reason": "no_representable_gap_fit_points"}); continue
        s0, s1 = _generic_vertical_slice(f, x0), _generic_vertical_slice(f, x1)
        if not s0["valid"] or not s1["valid"] or s0["interval_count"] != count or s1["interval_count"] != count:
            unresolved.append({"x_range_m": [lo, hi], "reason": "unstable_interior_interval_count"}); continue
        good_lo, good_hi = lo, hi
        for gap0, gap1 in zip(s0["gaps_m"], s1["gaps_m"]):
            g0, g1 = gap0["height_m"], gap1["height_m"]
            slope = (g1-g0)/(x1-x0)
            if slope == 0:
                if g0 < hy:
                    good_hi = good_lo; break
            else:
                root = x0+(hy-g0)/slope
                if slope > 0:
                    good_lo = max(good_lo, root)
                else:
                    good_hi = min(good_hi, root)
        if good_lo < good_hi:
            resolved_ranges.append((float(good_lo), float(good_hi)))
    raw_bands = _merge_support_ranges(raw_ranges, f, layers)
    resolved_bands = _merge_support_ranges(resolved_ranges, f, layers)
    for band in raw_bands+resolved_bands:
        band["band_width_at_least_hx"] = band["nonzero_x_measure_m"] >= hx
        section = band["representative_section"]
        band["representative_role_overlap_heights_m"] = [max(0.0, min(interval[1], layer[1])-max(interval[0], layer[0]))
                                                        for interval, layer in zip(section["depth_intervals_m"], limits)]
        band["representative_gap_heights_m"] = [gap["height_m"] for gap in section["gaps_m"]]
    supported = topology["single_simple_closed_loop"] and not unresolved
    word = "two" if count == 2 else "three"
    return {"leaf_layer_indices": indices, "leaf_layer_names": [str(s.get("name", i)) for i, s in zip(indices, selected)],
        "leaf_layer_depth_ranges_m": [list(item) for item in limits], "mesh_hx_m": float(hx), "required_gap_m": float(hy),
        "single_simple_closed_loop": topology["single_simple_closed_loop"], "unresolved_open_x_ranges": unresolved,
        "layer_augmented_x_partition_count": len(events),
        "occupied_interval_count": count,
        f"raw_genuine_{word}_leaf_bands": raw_bands, f"raw_genuine_{word}_leaf_x_measure_m": float(sum(hi-lo for lo, hi in raw_ranges)),
        f"gap_resolved_{word}_leaf_bands": resolved_bands, f"gap_resolved_{word}_leaf_x_measure_m": float(sum(hi-lo for lo, hi in resolved_ranges)),
        "largest_gap_resolved_band_width_m": max((b["nonzero_x_measure_m"] for b in resolved_bands), default=0.0),
        "satisfies_geometric_band_and_gap_criteria": bool(supported and any(b["band_width_at_least_hx"] for b in resolved_bands)),
        "scope": f"Exactly {word} occupied depth intervals, each overlapping a different ordered physical leaf layer. Layer-crossing events prevent unnoticed membership changes. Every real gap must be >=hy throughout every qualifying constituent open x interval; the band must be >=hx. Float64 piecewise-linear intersections; no shape prescription, smoothing, threshold relaxation, PDE validation or numerical-convergence claim. Critical x values are excluded, as in the original interval-count diagnostic."}


def genuine_three_leaf_support(front: np.ndarray, hx: float, hy: float, layers: list[dict],
                               leaf_layer_indices: tuple[int, int, int] | list[int]) -> dict:
    """Three distinct physical leaves with two actual gap>=hy inequalities."""
    return _genuine_leaf_support(front, hx, hy, layers, leaf_layer_indices, 3)


def genuine_two_leaf_support(front: np.ndarray, hx: float, hy: float, layers: list[dict],
                             leaf_layer_indices: tuple[int, int] | list[int]) -> dict:
    """Two distinct physical leaves; same-layer side pockets do not qualify."""
    return _genuine_leaf_support(front, hx, hy, layers, leaf_layer_indices, 2)


def _horizontal_evidence(front: np.ndarray, hy: float, layers: list[dict], threshold: float) -> dict:
    if not layers:
        return {"layers": [], "neck_candidates": [], "neck_ratio_threshold": threshold}
    rows = [slice_front(front, float(depth), hy) for depth in sample_depths(front, layers, hy, hy/4)]
    bands = []
    for index, layer in enumerate(layers):
        top, bottom = float(layer["top_depth_m"]), float(layer["bottom_depth_m"])
        valid = [s for s in rows if top <= s["depth_m"] < bottom and s["valid"] and s["interval_count"] > 0]
        bands.append({"index": index, "name": str(layer.get("name", index)), "top_depth_m": top, "bottom_depth_m": bottom,
            "baseline_stress_pa": float(layer["stress_pa"]) if "stress_pa" in layer else None,
            "positive_sample_count": len(valid), "center_slice": slice_front(front, (top+bottom)/2, hy),
            "maximum_outer_span_slice": max(valid, key=lambda s: s["span_m"]) if valid else None,
            "minimum_positive_outer_span_slice": min(valid, key=lambda s: s["span_m"]) if valid else None})
    necks = []
    for index in range(1, len(bands)-1):
        above, band, below = bands[index-1:index+2]
        peak0, current, peak1 = above["maximum_outer_span_slice"], band["minimum_positive_outer_span_slice"], below["maximum_outer_span_slice"]
        available = peak0 is not None and current is not None and peak1 is not None
        denominator = min(peak0["span_m"], peak1["span_m"]) if available else None
        ratio = current["span_m"]/denominator if denominator else None
        bracketed = bool(available and peak0["depth_m"] < current["depth_m"] < peak1["depth_m"])
        stresses = [s["baseline_stress_pa"] for s in (above, band, below)]
        necks.append({"layer_index": index, "layer_name": band["name"],
            "above_layer_name": above["name"], "below_layer_name": below["name"],
            "higher_baseline_stress_than_both_neighbors": bool(all(s is not None for s in stresses) and stresses[1] > max(stresses[0], stresses[2])),
            "minimum_outer_span_slice": current, "above_peak_outer_span_slice": peak0, "below_peak_outer_span_slice": peak1,
            "ratio_to_smaller_adjacent_peak": ratio, "minimum_bracketed_by_adjacent_peaks": bracketed,
            "strict_local_outer_span_neck": bool(ratio is not None and ratio <= threshold and bracketed),
            "one_occupied_horizontal_interval_at_neck": bool(current and current["interval_count"] == 1)})
    return {"layers": bands, "neck_candidates": necks, "neck_ratio_threshold": threshold,
            "invalid_horizontal_sample_count": sum(not row["valid"] for row in rows),
            "scope": "Measured actual horizontal outer span, occupied width and interval count; aperture colours do not define a neck. Minimum must be bracketed by both neighbouring layer peaks and compared with their smaller span. The threshold is a descriptive geometry criterion."}


def analyze_front_sections(front: np.ndarray, hx: float, hy: float, layers: list[dict] | None = None,
                           neck_ratio_threshold: float = 0.9) -> dict:
    f = _front_array(front)
    if not np.isfinite(hx) or not np.isfinite(hy) or min(hx, hy) <= 0:
        raise ValueError("Mesh spacings must be finite and positive")
    if not 0 < neck_ratio_threshold <= 1:
        raise ValueError("Neck ratio threshold must be in (0,1]")
    layers = layers or []
    topology = front_topology(f)
    events = np.unique(f[:, [0, 2]].ravel())
    strips = []
    bands = []
    unresolved = []
    vertical_area = 0.0
    for lo, hi in zip(events[:-1], events[1:]):
        x = float(lo+(hi-lo)/2)
        if not lo < x < hi:
            unresolved.append({"x_range_m": [float(lo), float(hi)], "reason": "no_representable_interior_x"})
            continue
        section = _generic_vertical_slice(f, x)
        if not section["valid"]:
            unresolved.append({"x_range_m": [float(lo), float(hi)], "reason": section["reason"]})
            continue
        section = _annotate_slice({"query_x_m": x, "evaluated_x_m": x, "x_shift_m": 0.0,
                                   "critical_query": False, **section}, layers)
        width = float(hi-lo)
        strip = {"open_x_range_m": [float(lo), float(hi)], "x_width_m": width,
                 "interval_count": section["interval_count"], "representative_section": section}
        strips.append(strip)
        vertical_area += section["occupied_height_m"]*width
        if bands and bands[-1]["interval_count"] == section["interval_count"] and bands[-1]["x_range_m"][1] == lo:
            band = bands[-1]; band["x_range_m"][1] = float(hi)
            band["nonzero_x_measure_m"] += width; band["constituent_open_x_ranges_m"].append([float(lo), float(hi)])
            if width > band["representative_strip_width_m"]:
                band["representative_strip_width_m"] = width; band["representative_section"] = section
        else:
            bands.append({"x_range_m": [float(lo), float(hi)], "interval_count": section["interval_count"],
                "nonzero_x_measure_m": width, "constituent_open_x_ranges_m": [[float(lo), float(hi)]],
                "representative_strip_width_m": width, "representative_section": section})
    counts = sorted({item["interval_count"] for item in bands})
    support = {str(count): {"total_nonzero_x_measure_m": float(sum(b["nonzero_x_measure_m"] for b in bands if b["interval_count"] == count)),
                          "bands": [b for b in bands if b["interval_count"] == count]} for count in counts}
    topology_ok = topology["single_simple_closed_loop"]
    count_ranges_validated = bool(topology["closed_loop_walk_valid"] and not topology["geometric_contacts"])
    zero_unresolved = not unresolved
    count3 = support.get("3", {}).get("total_nonzero_x_measure_m", 0.0)
    count2 = support.get("2", {}).get("total_nonzero_x_measure_m", 0.0)
    area = topology["single_loop_area_m2"]
    return {"topology": topology, "x_extent_m": [float(events[0]), float(events[-1])],
        "depth_extent_m": [float(f[:, [1, 3]].min()), float(f[:, [1, 3]].max())],
        "mesh_hx_m": float(hx), "mesh_hy_m": float(hy), "critical_vertex_x_count": len(events),
        "open_x_strip_count": len(strips), "unresolved_open_x_ranges": unresolved,
        "count_ranges_constant_under_topology_audit": count_ranges_validated,
        "unresolved_x_measure_m": float(sum(b["x_range_m"][1]-b["x_range_m"][0] for b in unresolved)),
        "support_by_interval_count": support, "all_open_x_strips": strips,
        "maximum_vertical_interval_count": max(counts) if counts else None,
        "two_interval_nonzero_x_measure_m": count2, "three_interval_nonzero_x_measure_m": count3,
        "single_connected_two_interval_support": bool(topology_ok and zero_unresolved and count2 > 0),
        "single_connected_three_interval_support": bool(topology_ok and zero_unresolved and count3 > 0),
        "vertical_slice_area_m2": float(vertical_area) if zero_unresolved and count_ranges_validated else None,
        "vertical_area_absolute_difference_to_single_loop_m2": abs(vertical_area-area) if zero_unresolved and count_ranges_validated and area is not None else None,
        "horizontal_layer_and_neck_evidence": _horizontal_evidence(f, float(hy), layers, neck_ratio_threshold),
        "range_scope": "Counts are constant inside each constituent open x interval of the exact front vertex partition, provided the front is simple. Critical vertex x values are excluded and never used as positive-width support. Every positive representable strip is kept; no smoothing or minimum support-width cutoff.",
        "static_vs_temporal": {"static_concavity_description": "Separated occupied vertical intervals can be produced by lobes joined through a narrow neck at another x. A single simple closed loop proves this can be one connected planar fracture.",
            "temporal_retreat_claimed": False, "time_series_required": True,
            "scope": "A single exported front describes static concavity only. Temporal front retreat needs ordered earlier/later fronts at fixed physical coordinates, with numerical geometric differences and crack closure distinguished; it cannot be inferred from indentation, colours or disjoint cut intervals."}}


def geology_field_identity(config: dict, metadata: dict) -> dict:
    """Keep mapped-provider identity separate from actual lateral contrast."""
    geology = config.get("geology", {})
    mode = metadata.get("mode", geology.get("mode", geology.get("provider", "layered")))
    provider = metadata.get("provider", geology.get("provider", "layered"))
    contrast = metadata.get("contrast", {})
    stress_scale = contrast.get("stress_residual_scale", geology.get("stress_residual_scale"))
    k_exponent = contrast.get("toughness_multiplier_exponent", geology.get("toughness_multiplier_exponent"))
    if provider == "mapped_notebook31" or mode == "new_layer_stack_with_mapped_2d_fields":
        stress_varies = stress_scale != 0 if stress_scale is not None else None
        toughness_varies = k_exponent != 0 if k_exponent is not None else None
    else:
        stress_varies = mode in {"stress_2d", "stress_toughness_2d"}
        toughness_varies = mode == "stress_toughness_2d"
    if stress_varies is False and toughness_varies is False:
        effective = "layered_baseline_sigma_and_toughness_by_depth"
        label = "分层基线，σ/K随深度，无横向扰动"
    elif stress_varies is True or toughness_varies is True:
        effective = "layered_baseline_with_lateral_geological_variation"
        label = "分层基线叠加横向地质扰动"
    else:
        effective = "geology_provider_known_lateral_contrast_unverified"
        label = "地质提供器已知，横向扰动尚未核实"
    return {"geology_mode": mode, "geology_provider": provider,
        "geology_effective_field_kind": effective, "geology_effective_field_label_zh": label,
        "stress_has_declared_lateral_variation": stress_varies,
        "toughness_has_declared_lateral_variation": toughness_varies,
        "geology_field_identity_scope": "Exported provider/mode and explicitly declared contrast; provider name alone never establishes nonzero lateral heterogeneity. Actual material values require their independent exported-array audit."}


def analyze_results(results: Path, time_s: float | None = None, query_x: list[float] | None = None,
                    neck_ratio_threshold: float = 0.9, leaf_layer_indices: list[int] | tuple[int, int, int] | None = None) -> dict:
    directory = Path(results).resolve()
    config_path = directory/"config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    times = []
    for path in directory.glob("state_*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            t = float(archive["time_s"])
        if not np.isfinite(t):
            raise ValueError(f"Nonfinite state time in {path.name}")
        times.append((t, path))
    if not times:
        raise ValueError("No exported state_*.npz fronts")
    matches = sorted(times) if time_s is None else [item for item in times if np.isclose(item[0], time_s, atol=1e-7, rtol=0)]
    if not matches:
        raise ValueError(f"No exported state at the requested time {time_s}")
    if time_s is not None and len(matches) != 1:
        raise ValueError("Duplicate exported states at the requested time")
    t, path = matches[-1]
    state = read_state(path)
    front = np.asarray(state["front_segments_m"], dtype=float)
    hx, hy = float(state["hx_m"]), float(state["hy_m"])
    analysis = analyze_front_sections(front, hx, hy, config.get("layers", []), neck_ratio_threshold)
    if leaf_layer_indices is not None:
        analysis["genuine_three_leaf_support"] = genuine_three_leaf_support(front, hx, hy, config.get("layers", []), leaf_layer_indices)
        indices = list(leaf_layer_indices)
        analysis["genuine_two_leaf_support_by_pair"] = [
            genuine_two_leaf_support(front, hx, hy, config.get("layers", []), pair)
            for pair in ((indices[0], indices[1]), (indices[1], indices[2]), (indices[0], indices[2]))]
    summary_path = directory/"summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    geology_path = directory/"geology_metadata.json"
    geology_metadata = json.loads(geology_path.read_text(encoding="utf-8")) if geology_path.exists() else {}
    geology_identity = geology_field_identity(config, geology_metadata)
    return {"analysis_completed": True, "results_directory": str(directory), "time_s": t,
        "state_path": str(path), "state_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "config_path": str(config_path), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "summary_reached_final_time": summary.get("reached_final_time") if summary else None,
        "injection_depth_m": config.get("injection_depth_m"), "layers": config.get("layers", []),
        **geology_identity,
        "geology_metadata_path": str(geology_path) if geology_path.exists() else None,
        "geology_metadata_sha256": hashlib.sha256(geology_path.read_bytes()).hexdigest() if geology_path.exists() else None,
        "analysis": analysis,
        "requested_x_sections": [_annotate_slice(vertical_slice(front, float(x), hx), config.get("layers", []))
                                 for x in (query_x or [])],
        "acceptance_scope": "Geometric description of this actual exported front only; not PDE validation, grid convergence, temporal retreat or field calibration."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time", type=float, default=None, help="Choose an actual snapshot; default latest exported snapshot")
    parser.add_argument("--x", nargs="*", type=float, default=[])
    parser.add_argument("--neck-ratio", type=float, default=0.9)
    parser.add_argument("--leaf-layer-indices", nargs=3, type=int, default=None,
                        help="Optional ordered upper/target/lower physical leaf layer indices, e.g. 1 3 5")
    args = parser.parse_args()
    cases = []
    for directory in args.results:
        try:
            cases.append(analyze_results(directory, args.time, args.x, args.neck_ratio, args.leaf_layer_indices))
        except (OSError, ValueError, KeyError, TypeError) as error:
            cases.append({"analysis_completed": False, "results_directory": str(directory.resolve()),
                          "error": f"{type(error).__name__}: {error}"})
    report = {"analysis_completed": all(case["analysis_completed"] for case in cases), "cases": cases,
              "method": "Actual segment even/odd intersections and exact vertex-x partition; critical cuts expose both one-sided limits. No PDE is run or modified."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"analysis_completed": report["analysis_completed"], "output": str(args.output.resolve()),
        "cases": [{"results_directory": case["results_directory"], "time_s": case.get("time_s"),
                   "single_simple_closed_loop": case.get("analysis", {}).get("topology", {}).get("single_simple_closed_loop"),
                   "two_interval_nonzero_x_measure_m": case.get("analysis", {}).get("two_interval_nonzero_x_measure_m"),
                   "three_interval_nonzero_x_measure_m": case.get("analysis", {}).get("three_interval_nonzero_x_measure_m"),
                   "error": case.get("error")} for case in cases]}, ensure_ascii=False, indent=2))
    return 0 if report["analysis_completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
