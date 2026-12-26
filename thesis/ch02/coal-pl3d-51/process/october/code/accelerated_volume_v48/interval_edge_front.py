"""Offline candidate: shared-edge roots of old true SDF plus FMM increments.

No EHL adapter is provided. This is a changed spatial interpolation, not a
claim of equivalence to stock ILSA. Unsupported multiple-root/segment cells
are rejected, never fitted, unioned, snapped or converted by stock rebuild.
"""
from __future__ import annotations

from collections import defaultdict, Counter
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import shapely
from shapely.geometry import LineString, Point, box
from shapely.geometry.polygon import orient
from shapely.ops import polygonize
from shapely.strtree import STRtree


class UnsupportedGeometry(ValueError):
    pass


def verify_all_segments_consumed(front, poly):
    """Reject polygonize leftovers, duplicate edges and non-degree-two nodes."""
    rows = np.asarray(front, dtype=float).reshape(-1, 2, 2)
    key = lambda pair: tuple(sorted(map(tuple, pair)))
    raw = Counter(key(pair) for pair in rows)
    points = np.asarray(poly.exterior.coords)
    ring = Counter(key(pair) for pair in zip(points[:-1], points[1:]))
    degree = Counter(tuple(point) for pair in rows for point in pair)
    if raw != ring or any(value != 2 for value in degree.values()):
        raise UnsupportedGeometry('Every raw front segment must be consumed exactly once by one degree-two ring')


def true_sdf(poly, points):
    shape = np.asarray(points).shape[:-1]
    points = shapely.points(np.asarray(points).reshape(-1, 2))
    values = np.asarray(shapely.distance(points, poly.boundary), dtype=float)
    values[shapely.contains(poly, points)] *= -1
    return values.reshape(shape)


def interpolator(mesh, delta):
    x = np.unique(mesh.CenterCoor[:, 0])
    y = np.unique(mesh.CenterCoor[:, 1])
    expected = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    if not np.array_equal(expected, mesh.CenterCoor):
        raise UnsupportedGeometry("Unexpected native center ordering")
    f = RegularGridInterpolator((y, x), np.asarray(delta).reshape(len(y), len(x)), bounds_error=False, fill_value=np.nan)
    return lambda p: np.asarray(f(np.asarray(p)[..., ::-1]), dtype=float)


def quadratic_roots(a, b, c):
    # Coefficients use an origin at the endpoint's perpendicular projection,
    # avoiding cancellation of O(1) terms for O(dt) offsets near old vertices.
    scale = max(abs(a), abs(b), abs(c), 1e-300)
    tiny = 32*np.finfo(float).eps*scale
    if abs(a) <= tiny:
        if abs(b) <= tiny:
            if abs(c) <= tiny:
                return None
            return []
        return [-c/b]
    discriminant = b*b-4*a*c
    if discriminant < 0:
        return []
    root = math.sqrt(discriminant)
    q = -.5*(b+math.copysign(root, b))
    return [-b/(2*a)] if q == 0 else [q/a, c/q]


def edge_roots(p0, p1, delta_samples, poly, segments, segment_tree, max_delta, scale):
    """Enumerate linear/endpoint-quadratic roots and check closest-front SDF.

    On a physical grid edge the bilinear center-field increment is piecewise
    linear, split at the edge midpoint. The old distance is either distance
    to a segment interior or to a vertex. All segment candidates whose boxes
    are within max_delta are enumerated; no sampling-only root count is used.
    """
    e = p1-p0
    length2 = float(e@e)
    tol = 256*np.finfo(float).eps*scale
    query = box(*(np.minimum(p0, p1)-max_delta-tol), *(np.maximum(p0, p1)+max_delta+tol))
    indexes = segment_tree.query(query)
    candidates = []
    origins = []
    continua = []
    for ta, tb, da, db in ((0., .5, delta_samples[0], delta_samples[1]), (.5, 1., delta_samples[1], delta_samples[2])):
        slope = (db-da)/(tb-ta)
        intercept = da-slope*ta
        for index in indexes:
            a, b = segments[int(index)]
            tangent = b-a
            seglength = float(np.linalg.norm(tangent))
            n = np.array([tangent[1], -tangent[0]])/seglength
            d0, d1 = float((p0-a)@n), float(e@n)
            denominator = d1+slope
            numerator = d0+intercept
            if denominator != 0:
                t = -numerator/denominator
                projection = float((p0+t*e-a)@tangent)/(seglength*seglength)
                if ta-tol <= t <= tb+tol and -tol <= projection <= 1+tol:
                    candidates.append(t)
                    origins.append(dict(kind="linear", segment=int(index), ta=ta, tb=tb, da=da, db=db, t=t))
            elif numerator == 0:
                # A whole front lies on a grid edge; a distinct representation
                # contract is required, never replace it by one arbitrary root.
                continua.append((int(index), ta, tb))
            for endpoint, sense in ((a, -1), (b, 1)):
                tref = float((endpoint-p0)@e)/length2
                perpendicular = p0+tref*e-endpoint
                delta_ref = intercept+slope*tref
                coefficients = (length2-slope*slope, -2*delta_ref*slope, float(perpendicular@perpendicular)-delta_ref*delta_ref)
                roots = quadratic_roots(*coefficients)
                if roots is None:
                    continua.append((int(index), ta, tb))
                    continue
                for root_slot, s in enumerate(roots):
                    t = s+tref
                    projection = float((p0+t*e-a)@tangent)/(seglength*seglength)
                    if ta-tol <= t <= tb+tol and ((sense == -1 and projection <= tol) or (sense == 1 and projection >= 1-tol)):
                        candidates.append(t)
                        origins.append(dict(kind="endpoint", segment=int(index), sense=sense, endpoint=endpoint.tolist(), ta=ta, tb=tb, da=da, db=db, t=t, root_slot=root_slot, quadratic_root_count=len(roots), stable_q_sign=math.copysign(1., coefficients[1]), native_coefficients=[float(x) for x in coefficients], native_mode="stable_quadratic_two" if len(roots)==2 else "linear_or_zero_q"))
    def original_filter(candidates):
        roots = []
        eligible_indices = []
        for candidate_index, t in enumerate(candidates):
            t = min(1., max(0., float(t)))
            point = p0+t*e
            old = float(true_sdf(poly, point[None, :])[0])
            delta = float(np.interp(t, [0., .5, 1.], delta_samples))
            # Squared endpoint roots can have the wrong sign; keep the unsquared
            # signed-distance equation, not only its squared polynomial.
            if old*delta > tol*tol or abs(old+delta) > tol:
                continue
            eligible_indices.append(candidate_index)
            if not any(np.linalg.norm(point-q) <= tol for _, q in roots):
                roots.append((t, point))
        roots.sort(key=lambda x: x[0])
        return roots, eligible_indices
    roots, eligible = original_filter(candidates)
    if len(roots) > 1:
        from root_certificate import certify_nonroot
        proofs = {i: certify_nonroot(origins[i], p0, p1, segments) for i in eligible}
        rejected = {i for i, proof in proofs.items() if proof['proved_nonroot']}
        if rejected:
            roots, _ = original_filter([t for i, t in enumerate(candidates) if i not in rejected])
        import os, json
        from pathlib import Path
        journal = os.environ.get('ROOT_CERTIFICATE_JOURNAL')
        if journal:
            with Path(journal).open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(p0=p0.tolist(), p1=p1.tolist(), original_multiple=True,
                    original_tolerance_m=tol, rejected_candidate_indices=sorted(rejected),
                    proofs=list(proofs.values()), retained_roots=[x[1].tolist() for x in roots],
                    physical_arrays_changed=False, root_coordinates_snapped=False), allow_nan=False)+'\n')
    if continua:
        # Verify actual zero intervals; an unrelated segment extension is not
        # sufficient to call the complete signed-distance equation degenerate.
        for _, ta, tb in continua:
            ts = np.array([ta+.2*(tb-ta), ta+.5*(tb-ta), ta+.8*(tb-ta)])
            residual = true_sdf(poly, p0[None, :]+ts[:, None]*e)+np.interp(ts,[0.,.5,1.],delta_samples)
            if np.all(np.abs(residual) <= tol):
                raise UnsupportedGeometry("Coincident grid-edge front interval")
    return roots


def reconstruct_from_increment(old, delta):
    pieces = list(polygonize([LineString(row.reshape(2, 2)) for row in old.Ffront]))
    if len(pieces) != 1 or not pieces[0].is_valid or pieces[0].interiors:
        raise UnsupportedGeometry("Old front is not one simple closed polygon")
    oldpoly = orient(pieces[0], sign=1)
    ordered = np.asarray(oldpoly.exterior.coords)
    verify_all_segments_consumed(old.Ffront, oldpoly)
    segments = np.stack((ordered[:-1], ordered[1:]), axis=1)
    segment_tree = STRtree([LineString(x) for x in segments])
    finite = np.isfinite(delta)
    if not np.any(finite):
        raise UnsupportedGeometry("No finite FMM increment")
    max_delta = float(np.max(np.abs(delta[finite])))
    scale = max(old.mesh.hx, old.mesh.hy, float(np.max(np.abs(old.mesh.VertexCoor))), 1.)
    tol = 256*np.finfo(float).eps*scale
    evaluate_delta = interpolator(old.mesh, delta)
    mesh = old.mesh
    edge_points = mesh.VertexCoor[mesh.Connectivityedgesnodes]
    edge_lines = shapely.linestrings(edge_points)
    distances = np.asarray(shapely.distance(edge_lines, oldpoly.boundary))
    eligible = np.flatnonzero(distances <= max_delta+tol)
    centers = edge_points[eligible].mean(axis=1)
    samples = np.stack((edge_points[eligible, 0], centers, edge_points[eligible, 1]), axis=1)
    values = evaluate_delta(samples.reshape(-1, 2)).reshape(-1, 3)
    if not np.all(np.isfinite(values)):
        raise UnsupportedGeometry("FMM increment not finite on possible-front edge")
    edge_crossings, multiple_edges = {}, []
    for edge, d in zip(eligible, values):
        p0, p1 = edge_points[edge]
        roots = edge_roots(p0, p1, d, oldpoly, segments, segment_tree, max_delta, scale)
        if len(roots) > 1:
            multiple_edges.append({"edge": int(edge), "roots": [x[1].tolist() for x in roots]})
        if roots:
            edge_crossings[int(edge)] = roots
    if multiple_edges:
        raise UnsupportedGeometry(f"Multiple roots on shared edge: {multiple_edges[:3]}")
    potential_cells = np.unique(mesh.Connectivityedgeselem[list(edge_crossings)].ravel())
    front, front_cells = [], []
    for cell in potential_cells:
        roots = []
        for edge in mesh.Connectivityelemedges[cell]:
            for _, point in edge_crossings.get(int(edge), []):
                if not any(np.linalg.norm(point-q) <= tol for q in roots):
                    roots.append(point)
        if len(roots) > 2:
            raise UnsupportedGeometry(f"Cell {cell} requires more than one segment")
        if len(roots) == 2:
            front.append(np.r_[roots[0], roots[1]])
            front_cells.append(int(cell))
    if not front:
        raise UnsupportedGeometry("No reconstructed front")
    front = np.asarray(front)
    polygons = list(polygonize([LineString(row.reshape(2, 2)) for row in front]))
    if len(polygons) != 1 or not polygons[0].is_valid or polygons[0].interiors:
        raise UnsupportedGeometry(f"Front has {len(polygons)} polygonized loops or invalid topology")
    newpoly = polygons[0]
    verify_all_segments_consumed(front, newpoly)
    required = np.union1d(np.flatnonzero(old.w != 0), old.closed).astype(int)
    c = mesh.CenterCoor[required]
    cells = shapely.box(c[:,0]-mesh.hx/2,c[:,1]-mesh.hy/2,c[:,0]+mesh.hx/2,c[:,1]+mesh.hy/2)
    fractions = np.asarray(shapely.area(shapely.intersection(cells,newpoly)))/mesh.EltArea
    old_boundary_samples = np.vstack((ordered[:-1], (ordered[:-1]+ordered[1:])/2))
    boundary_increment = evaluate_delta(old_boundary_samples)
    midpoints = front.reshape(-1,2,2).mean(axis=1)
    residual = true_sdf(oldpoly,midpoints)+evaluate_delta(midpoints)
    return {"Ffront": front, "front_cells": np.asarray(front_cells), "polygon": newpoly,
            "diagnostics": {"max_abs_fmm_increment_m": max_delta,
                "old_boundary_increment_min_m": float(np.min(boundary_increment)), "old_boundary_increment_max_m": float(np.max(boundary_increment)),
                "new_chord_midpoint_psi_max_abs_m": float(np.max(np.abs(residual))),
                "old_minus_new_area_m2": float(oldpoly.difference(newpoly).area), "new_minus_old_area_m2": float(newpoly.difference(oldpoly).area),
                "boundary_hausdorff_m": float(oldpoly.boundary.hausdorff_distance(newpoly.boundary)),
                "lost_required_positive_area_cells": required[fractions<=0].tolist(),
                "min_required_cell_fill": float(np.min(fractions)), "candidate_edge_count": int(len(eligible)), "crossed_edge_count": int(len(edge_crossings)),
                "front_segment_count": int(len(front)), "one_simple_closed_loop": True,
                "no_multiple_edge_roots": True, "no_multiple_segments_in_cell": True,
                "numerical_coordinate_tolerance_m": tol,
                "scope": "Direct shared-edge reconstruction only. Partial single-line parameters and fully-traversed extension contract remain a separate derivation; do not pass to EHL."}}
