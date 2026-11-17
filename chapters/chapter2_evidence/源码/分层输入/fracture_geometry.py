"""Exact saved-front geometry shared by maps, depth animations and profiles.

The stitching follows the reference B106 renderer's ``front_path`` in
``single_fracture/plot_results.py``. No hull, ellipse, smoothing or reconstructed
opening is introduced. Width remains the saved whole-cell-average aperture.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath


REFERENCE_IMPLEMENTATION = "G:/thesis_code/Fortran转Python_sr311/single_fracture/plot_results.py:113"


def front_components(front: np.ndarray) -> list[np.ndarray]:
    """Stitch saved segment endpoints, retaining all original polygon corners."""
    front = np.asarray(front, dtype=float)
    if front.ndim != 2 or front.shape[1] != 4 or len(front) < 3 or not np.all(np.isfinite(front)):
        raise ValueError("Saved front must contain finite [x1,depth1,x2,depth2] segments")
    segments = front.reshape(-1, 2, 2)
    tolerance = max(float(np.ptp(front[:, [0, 2]])), float(np.ptp(front[:, [1, 3]])), 1.0) * 1e-8
    remaining = set(range(len(segments)))
    components = []
    while remaining:
        first_idx = min(remaining)
        remaining.remove(first_idx)
        first, end = segments[first_idx].copy()
        component = [first, end]
        while not np.allclose(end, first, atol=tolerance, rtol=0):
            next_idx = next((idx for idx in sorted(remaining)
                             if np.linalg.norm(segments[idx, 0] - end) <= tolerance
                             or np.linalg.norm(segments[idx, 1] - end) <= tolerance), None)
            if next_idx is None:
                raise ValueError("Saved front is not a connected closed polygon; exact clipping is unavailable")
            remaining.remove(next_idx)
            edge = segments[next_idx]
            end = edge[1].copy() if np.linalg.norm(edge[0] - end) <= tolerance else edge[0].copy()
            component.append(end)
        polygon = np.asarray(component, dtype=float)
        if len(polygon) < 4:
            raise ValueError("Saved front has a degenerate closed component")
        # CLOSEPOLY uses the first coordinate, not the trailing placeholder.
        polygon[-1] = polygon[0]
        components.append(polygon)
    return components


def signed_area(vertices: np.ndarray) -> float:
    points = np.asarray(vertices, dtype=float)
    if len(points) < 3:
        return 0.0
    points = points - points[0]
    return float(.5 * np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1]))


def _oriented_components(front: np.ndarray) -> list[np.ndarray]:
    components = front_components(front)
    paths = [MplPath(polygon, closed=True) for polygon in components]
    output = []
    for index, polygon in enumerate(components):
        nesting = sum(path.contains_point(polygon[0]) for other, path in enumerate(paths) if other != index)
        positive = nesting % 2 == 0
        if (signed_area(polygon) > 0) != positive:
            polygon = polygon[::-1].copy()
        output.append(polygon)
    return output


def front_path(front: np.ndarray) -> MplPath:
    """Return exact, potentially nonconvex compound paths for clipping.

    Disjoint components and nested holes use the same saved coordinates; only
    winding direction is canonicalized so nonzero winding renders holes.
    """
    vertices, codes = [], []
    for component in _oriented_components(front):
        vertices.extend(component)
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(component) - 2) + [MplPath.CLOSEPOLY])
    return MplPath(np.asarray(vertices), np.asarray(codes, dtype=np.uint8))


front_rings = front_components


def clip_artist_to_front(artist: Artist, front: np.ndarray, ax: Axes) -> MplPath:
    """Clip a whole-cell field to the actual occupied front polygon."""
    path = front_path(front)
    artist.set_clip_path(PathPatch(path, transform=ax.transData))
    return path


def polygon_area(front: np.ndarray) -> float:
    return float(sum(signed_area(polygon) for polygon in _oriented_components(front)))


def _clip_half_plane(points: np.ndarray, axis: int, bound: float, keep_above: bool) -> np.ndarray:
    if not len(points):
        return np.empty((0, 2), dtype=float)
    result = []
    previous = points[-1]
    previous_inside = previous[axis] >= bound if keep_above else previous[axis] <= bound
    for current in points:
        inside = current[axis] >= bound if keep_above else current[axis] <= bound
        if inside != previous_inside:
            delta = current[axis] - previous[axis]
            ratio = (bound - previous[axis]) / delta
            intersection = previous + ratio * (current - previous)
            intersection[axis] = bound
            result.append(intersection)
        if inside:
            result.append(current)
        previous, previous_inside = current, inside
    return np.asarray(result, dtype=float).reshape(-1, 2)


def _components_rectangle_area(components: list[np.ndarray], xmin: float, xmax: float,
                               zmin: float, zmax: float) -> float:
    total = 0.0
    for polygon in components:
        points = polygon[:-1]
        for axis, bound, keep_above in ((0, xmin, True), (0, xmax, False), (1, zmin, True), (1, zmax, False)):
            points = _clip_half_plane(points, axis, bound, keep_above)
            if not len(points):
                break
        if len(points) >= 3:
            total += signed_area(np.vstack([points, points[0]]))
    return float(total)


def polygon_rectangle_area(front: np.ndarray, xmin: float, xmax: float, zmin: float, zmax: float) -> float:
    """Signed Sutherland–Hodgman clipping against an exact grid rectangle."""
    return _components_rectangle_area(_oriented_components(front), xmin, xmax, zmin, zmax)


def scanline_intervals(front: np.ndarray, coordinate: float, *, axis: str = "depth") -> list[tuple[float, float]]:
    """Exact occupied intervals along a horizontal depth row or vertical column.

    The half-open crossing convention avoids counting a shared vertex twice.
    Multiple occupied intervals and holes remain separate rather than using
    their outer envelope as occupied length.
    """
    if axis not in {"depth", "x"}:
        raise ValueError("axis must be depth or x")
    normal_axis = 1 if axis == "depth" else 0
    along_axis = 1 - normal_axis
    intersections = []
    for segment in np.asarray(front, dtype=float).reshape(-1, 2, 2):
        a, b = segment
        lo, hi = sorted((a[normal_axis], b[normal_axis]))
        if lo <= coordinate < hi:
            ratio = (coordinate - a[normal_axis]) / (b[normal_axis] - a[normal_axis])
            intersections.append(float(a[along_axis] + ratio * (b[along_axis] - a[along_axis])))
    intersections.sort()
    if len(intersections) % 2:
        raise ValueError("Saved front produces an odd scanline crossing count")
    return list(zip(intersections[::2], intersections[1::2]))


def geometry_audit(data: dict[str, np.ndarray], *, fraction_tolerance: float = 1e-7,
                   area_tolerance_m2: float = 1e-7) -> dict[str, Any]:
    """Audit FillF against the saved polygon without altering either array."""
    front = np.asarray(data["front_segments_m"], dtype=float)
    hx, hy = float(data["hx_m"]), float(data["hy_m"])
    fill = np.asarray(data["fill_fraction"], dtype=float)
    x, depth = np.asarray(data["x_m"]), np.asarray(data["depth_m"])
    partial = np.flatnonzero((fill > 0) & (fill < 1))
    components = _oriented_components(front)
    errors = []
    for cell in partial:
        area = _components_rectangle_area(components, float(x[cell] - hx / 2), float(x[cell] + hx / 2),
                                          float(depth[cell] - hy / 2), float(depth[cell] + hy / 2))
        errors.append(abs(area / (hx * hy) - float(fill[cell])))
    geometric_area, fill_area = polygon_area(front), float(np.sum(fill) * hx * hy)
    maximum = max(errors, default=0.0)
    area_error = abs(geometric_area - fill_area)
    return {"component_count": len(front_components(front)), "segment_count": len(front),
            "partial_cells_checked": len(partial), "max_partial_fraction_error": maximum,
            "polygon_area_m2": geometric_area, "fill_area_m2": fill_area, "area_error_m2": area_error,
            "fraction_tolerance": fraction_tolerance, "area_tolerance_m2": area_tolerance_m2,
            "passed": bool(maximum <= fraction_tolerance and area_error <= area_tolerance_m2),
            "width_unchanged": True, "extra_fill_width_scaling": False}
