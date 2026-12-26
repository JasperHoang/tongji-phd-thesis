"""Conservative rectangular clipping and face integration of a simple ring.

This computes the same polygon measures as the GEOS intersection route, without
calling GEOS overlay. No fracture vertices, widths or pressures are changed.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _clip(poly, axis, bound, keep_less):
    if len(poly) == 0:
        return poly
    result = np.empty((2 * len(poly) + 2, 2), dtype=np.float64)
    count = 0
    a = poly[-1]
    ain = a[axis] <= bound if keep_less else a[axis] >= bound
    for i in range(len(poly)):
        b = poly[i]
        bin_ = b[axis] <= bound if keep_less else b[axis] >= bound
        if ain != bin_:
            t = (bound - a[axis]) / (b[axis] - a[axis])
            result[count, 0] = a[0] + t * (b[0] - a[0])
            result[count, 1] = a[1] + t * (b[1] - a[1])
            result[count, axis] = bound
            count += 1
        if bin_:
            result[count] = b
            count += 1
        a = b
        ain = bin_
    return result[:count]


@njit(cache=True)
def _covered(x, y, ring):
    inside = False
    for i in range(len(ring)):
        a, b = ring[i - 1], ring[i]
        dx, dy = b[0] - a[0], b[1] - a[1]
        cross = (x - a[0]) * dy - (y - a[1]) * dx
        # Arithmetic allowance only for points on a polygon boundary.
        eps = 64 * np.finfo(np.float64).eps * max(1., abs(dx), abs(dy))
        if abs(cross) <= eps * max(1., abs(x-a[0]), abs(y-a[1])):
            if min(a[0], b[0])-eps <= x <= max(a[0], b[0])+eps and min(a[1], b[1])-eps <= y <= max(a[1], b[1])+eps:
                return True
        if (a[1] > y) != (b[1] > y):
            crossing_x = a[0] + (y - a[1]) * dx / dy
            if crossing_x > x:
                inside = not inside
    return inside


@njit(cache=True)
def _face(ring, axis, fixed, lo, hi):
    """Length fraction on an axis-aligned closed face, including boundary."""
    cuts = np.empty(2 * len(ring) + 2, dtype=np.float64)
    cuts[0], cuts[1] = lo, hi
    count = 2
    other = 1 - axis
    for i in range(len(ring)):
        a, b = ring[i-1], ring[i]
        change = b[axis] - a[axis]
        if change != 0.:
            t = (fixed - a[axis]) / change
            if 0. <= t <= 1.:
                v = a[other] + t * (b[other] - a[other])
                if lo < v < hi:
                    cuts[count] = v
                    count += 1
        elif a[axis] == fixed:
            for v in (a[other], b[other]):
                if lo < v < hi:
                    cuts[count] = v
                    count += 1
    cuts = np.sort(cuts[:count])
    length = 0.
    for i in range(1, len(cuts)):
        if cuts[i] <= cuts[i-1]:
            continue
        mid = .5 * (cuts[i] + cuts[i-1])
        x, y = (fixed, mid) if axis == 0 else (mid, fixed)
        if _covered(x, y, ring):
            length += cuts[i] - cuts[i-1]
    return length / (hi-lo)


@njit(cache=True)
def _measure(ring, centers, hx, hy):
    area = np.empty(len(centers), dtype=np.float64)
    faces = np.empty((len(centers), 4), dtype=np.float64)
    for k in range(len(centers)):
        x, y = centers[k]
        left, right, bottom, top = x-hx/2, x+hx/2, y-hy/2, y+hy/2
        clipped = _clip(ring, 0, left, False)
        clipped = _clip(clipped, 0, right, True)
        clipped = _clip(clipped, 1, bottom, False)
        clipped = _clip(clipped, 1, top, True)
        twice = 0.
        for i in range(len(clipped)):
            a, b = clipped[i-1], clipped[i]
            twice += (a[0]-x)*(b[1]-y) - (a[1]-y)*(b[0]-x)
        area[k] = abs(twice)/(2*hx*hy)
        faces[k, 0] = _face(ring, 0, left, bottom, top)
        faces[k, 1] = _face(ring, 0, right, bottom, top)
        faces[k, 2] = _face(ring, 1, bottom, left, right)
        faces[k, 3] = _face(ring, 1, top, left, right)
    return area, faces


def numeric_measures(ring: np.ndarray, centers: np.ndarray, hx: float, hy: float):
    ring = np.asarray(ring, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 or not np.isfinite(ring).all():
        raise ValueError('Finite simple polygon ring required')
    if np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    area, faces = _measure(np.ascontiguousarray(ring), np.ascontiguousarray(centers), float(hx), float(hy))
    for values in (area, faces):
        if not np.isfinite(values).all() or np.any(values < -1.e-11) or np.any(values > 1+1.e-11):
            raise ValueError('Polygon measure outside cell bounds')
    # This is the same geometric-roundoff allowance as the original route.
    return np.clip(area, 0., 1.), np.clip(faces, 0., 1.)
