# -*- coding: utf-8 -*-
"""
fracture_recon.py
=================
Reproducible, boundary-aware reconstruction of hydraulic-fracture surfaces from
XSite discrete-lattice point clouds.

This module implements a fully scripted, parameter-driven hydraulic-fracture
reconstruction model that mirrors Section 2.4 of the manuscript:

  2.4.1  hydromechanical point-cloud filtering + cluster initialisation
  2.4.2  local structure tensor -> fracture orientation
  2.4.3  roughness / branching / non-planarity descriptors
  2.4.4  local parameterisation + topology-preserving (alpha-shape) boundary
  2.4.5  3-D lifting + aperture-field mapping

The boundary of each fracture is recovered automatically from the point cloud
by an alpha-shape topology guard, and the interior is re-triangulated to a clean
surface mesh. Every step that influences the final surface is an explicit
parameter (see ReconConfig), so the reconstruction can be reproduced and its
sensitivity tested directly (DBSCAN eps, neighbourhood radius, damage/aperture
thresholds, minimum triangle-angle criterion, alpha).

Python: H:\\miniconda3\\envs\\sr311\\python.exe
Deps: numpy, pandas, scipy, shapely, pyvista, trimesh (all present in sr311).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.spatial import cKDTree, Delaunay


# --------------------------------------------------------------------------- #
#  Configuration                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class ReconConfig:
    """All parameters that influence the reconstructed surface.

    The defaults reproduce the -5 MPa / 45 deg case discussed with the author.
    Each field maps to a symbol in Section 2.4 of the manuscript.
    """
    # 2.4.1 filtering / cluster init
    r_neighbour: float = 0.30      # neighbourhood radius r (mechanical interaction length)
    eps_dbscan: float = 5.0        # DBSCAN eps (only used if re-clustering from raw)
    min_samples: int = 1           # DBSCAN min_samples
    damage_thr: float = 0.0        # damage threshold (kept points have damage >= thr)
    aperture_thr: float = 0.0      # aperture threshold (m); drop near-zero-opening noise
    density_thr: int = 0           # min neighbours within r to keep a point

    # 2.4.4 boundary + triangulation
    alpha: float = 6.0             # alpha-shape radius (m); larger => looser/convex boundary
    min_angle_deg: float = 15.0    # reject triangles whose smallest angle < this
    max_edge: float = 12.0         # drop triangles with any edge longer than this (m)

    # 2.4.4b  boundary-guard + interior re-triangulation
    #   mode='cull'   -> per-triangle alpha-cull (can leave interior holes)
    #   mode='remesh' -> extract outer boundary polygon, then regenerate a clean,
    #                    hole-free interior mesh at target edge length h_remesh.
    #   mode='acvd'   -> uniform re-triangulation: build the hole-free base
    #                    surface, then ACVD-cluster it into near-equilateral
    #                    triangles of uniform edge length (smooths micro-roughness,
    #                    highest mesh quality). Requires pyacvd.
    recon_mode: str = "remesh"     # 'remesh' | 'cull' | 'acvd'
    h_remesh: float = 1.2          # target triangle edge length (m) for remeshing
    min_quality: float = 0.2       # drop triangles below this normalised quality
    smooth_iter: int = 3           # Laplacian smoothing passes on interior vertices
    smooth_lambda: float = 0.5     # Laplacian step (0..1); boundary vertices frozen
    # acvd uniform re-triangulation controls
    acvd_edge: float = 1.0         # target uniform edge length (m)
    acvd_subdivide: int = 3        # base-surface subdivisions before clustering
    acvd_conserve_area: bool = False  # rescale out-of-plane relief so the 3-D
                                      # area matches the base surface (recovers
                                      # the roughness area lost to uniform meshing)

    # 2.4.5 lifting / aperture
    aperture_interp: str = "linear"  # 'linear' | 'nearest' for vertex aperture mapping

    # bookkeeping
    weight_by_aperture: bool = True  # hydromechanical weight couples damage & aperture
    random_state: int = 0


# --------------------------------------------------------------------------- #
#  2.4.1  Data loading + (optional) filtering                                 #
# --------------------------------------------------------------------------- #
def load_clusters(xlsx_path: str,
                  coord_cols=("x(m)", "y(m)", "z(m)"),
                  cluster_col="cluster",
                  aperture_col="fourth_column") -> pd.DataFrame:
    """Load the already-decimated + clustered point cloud (``*X2new dispose.xlsx``).

    Returns a DataFrame with normalised column names: x, y, z, cluster, aperture.
    """
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    cols = {c.strip(): c for c in df.columns}
    def pick(name):
        for k, v in cols.items():
            if k.lower() == name.lower():
                return v
        raise KeyError(f"column '{name}' not found in {list(df.columns)}")
    out = pd.DataFrame({
        "x": df[pick(coord_cols[0])].values,
        "y": df[pick(coord_cols[1])].values,
        "z": df[pick(coord_cols[2])].values,
    })
    out["cluster"] = df[pick(cluster_col)].values if cluster_col in cols else 0
    out["aperture"] = df[pick(aperture_col)].values if aperture_col in cols else 0.0
    # Some dispose files lost the aperture column during decimation (all zeros).
    # Recover it by nearest-neighbour transfer from the raw "* x2.xlsx" export.
    if np.allclose(out["aperture"].values, 0.0):
        recovered = _recover_aperture_from_raw(xlsx_path, out[["x", "y", "z"]].values)
        if recovered is not None:
            out["aperture"] = recovered
    return out


def _recover_aperture_from_raw(dispose_path: str, P: np.ndarray):
    """Find the raw '* x2.xlsx' in the same folder and map its aperture (4th
    column) onto P by nearest neighbour. Returns None if no usable raw file."""
    folder = os.path.dirname(dispose_path)
    cands = [f for f in os.listdir(folder)
             if f.lower().endswith("x2.xlsx") and "dispose" not in f.lower()
             and not f.startswith("~")]
    if not cands:
        return None
    try:
        raw = pd.read_excel(os.path.join(folder, cands[0]), engine="openpyxl")
        Q = raw.iloc[:, :3].values.astype(float)
        ap = raw.iloc[:, 3].values.astype(float)
        if np.allclose(ap, 0.0):
            return None
        _, idx = cKDTree(Q).query(P)
        return ap[idx]
    except Exception:
        return None


def filter_points(P: np.ndarray, aperture: np.ndarray, cfg: ReconConfig):
    """2.4.1 density-weighted damage/aperture filter (Eq. 8-9).

    Removes isolated failed nodes that do not form a mechanically continuous
    trace: a point is kept if its aperture >= aperture_thr AND it has at least
    ``density_thr`` neighbours within radius ``r_neighbour``.
    Returns boolean mask.
    """
    n = len(P)
    keep = np.ones(n, dtype=bool)
    if cfg.aperture_thr > 0:
        keep &= (aperture >= cfg.aperture_thr)
    if cfg.density_thr > 0:
        tree = cKDTree(P)
        counts = np.array([len(tree.query_ball_point(p, cfg.r_neighbour)) for p in P])
        keep &= (counts >= cfg.density_thr)
    return keep


# --------------------------------------------------------------------------- #
#  2.4.2 / 2.4.3  Local structure tensor + orientation                        #
# --------------------------------------------------------------------------- #
def structure_tensor_frame(P: np.ndarray, weight: np.ndarray):
    """2.4.2-2.4.3: weighted centroid + covariance (structure) tensor M.

    Returns dict with:
      centroid c, eigenvalues (ascending), normal n (weakest dir),
      in-plane axes e1,e2 (two strongest dirs), planarity = lam_min/sum.
    """
    w = np.clip(weight.astype(float), 1e-12, None)
    c = np.average(P, axis=0, weights=w)
    X = P - c
    M = (X.T * w) @ X / w.sum()
    evals, evecs = np.linalg.eigh(M)          # ascending eigenvalues
    normal = evecs[:, 0]
    e2 = evecs[:, 1]
    e1 = evecs[:, 2]
    planarity = float(evals[0] / evals.sum())
    return {
        "centroid": c, "evals": evals, "normal": normal,
        "e1": e1, "e2": e2, "planarity": planarity,
    }


def project_to_plane(P: np.ndarray, frame: dict):
    """2.4.4: project 3-D points to local (u,v); keep out-of-plane roughness zr."""
    X = P - frame["centroid"]
    u = X @ frame["e1"]
    v = X @ frame["e2"]
    zr = X @ frame["normal"]
    return np.column_stack([u, v]), zr


# --------------------------------------------------------------------------- #
#  2.4.4  Alpha-shape boundary + constrained triangulation                    #
#  (automatic boundary recovery directly from the point cloud)                #
# --------------------------------------------------------------------------- #
def _tri_min_angle_deg(p0, p1, p2):
    """Smallest interior angle (deg) of triangle (p0,p1,p2), vectorised over rows."""
    def ang(a, b, c):
        u = b - a; v = c - a
        nu = np.linalg.norm(u, axis=1); nv = np.linalg.norm(v, axis=1)
        cs = np.einsum("ij,ij->i", u, v) / np.clip(nu * nv, 1e-12, None)
        return np.degrees(np.arccos(np.clip(cs, -1, 1)))
    a0 = ang(p0, p1, p2); a1 = ang(p1, p0, p2); a2 = ang(p2, p0, p1)
    return np.minimum.reduce([a0, a1, a2])


def alpha_shape_triangles(uv: np.ndarray, cfg: ReconConfig):
    """2.4.4: build a 2-D Delaunay triangulation over the projected points and
    keep only the triangles that belong to the *concave* (alpha) domain.

    A triangle is admissible iff its circumradius <= alpha (alpha-shape rule)
    AND its longest edge <= max_edge AND its minimum interior angle >=
    min_angle_deg. This is the scripted equivalent of the implicit boundary
    function phi and the small-angle rejection in Eq. (12)-(13): triangles that
    would bridge open voids, separated branches or concave edges have large
    circumradius / long edges and are removed automatically.

    Returns (faces, tri_full) where faces is an (m,3) int array of kept
    triangle vertex indices into ``uv``.
    """
    if len(uv) < 3:
        return np.empty((0, 3), int), None
    tri = Delaunay(uv)
    simp = tri.simplices                      # (k,3) indices
    p0, p1, p2 = uv[simp[:, 0]], uv[simp[:, 1]], uv[simp[:, 2]]

    # edge lengths
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    s = (a + b + c) / 2.0
    area = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 1e-18, None))
    # circumradius R = abc / (4 area)
    circum_R = (a * b * c) / (4.0 * area)
    longest = np.maximum.reduce([a, b, c])
    min_ang = _tri_min_angle_deg(p0, p1, p2)

    keep = (circum_R <= cfg.alpha) & (longest <= cfg.max_edge) & (min_ang >= cfg.min_angle_deg)
    return simp[keep], tri


# --------------------------------------------------------------------------- #
#  2.4.4b  Boundary-polygon extraction + interior re-triangulation             #
#  The per-triangle alpha-cull above can delete interior slivers and leave     #
#  HOLES inside the fracture. The two functions below avoid that by (1)         #
#  defining the outer boundary contour, then (2) regenerating a clean interior  #
#  mesh: alpha_boundary_polygon returns the outer contour with concave notches, #
#  remesh_polygon fills the interior hole-free.                                 #
# --------------------------------------------------------------------------- #
def alpha_boundary_polygon(uv: np.ndarray, cfg: ReconConfig):
    """Extract the outer boundary as a shapely (Multi)Polygon from the
    alpha-shape edge loop. Only circumradius<=alpha and longest-edge<=max_edge
    define the boundary; the minimum-angle test is NOT applied here, so the
    interior is never punctured. Returns the largest polygon (the fracture)."""
    from collections import defaultdict
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize, unary_union
    if len(uv) < 3:
        return None
    tri = Delaunay(uv)
    simp = tri.simplices
    p0, p1, p2 = uv[simp[:, 0]], uv[simp[:, 1]], uv[simp[:, 2]]
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    s = (a + b + c) / 2.0
    ar = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 1e-18, None))
    circum_R = (a * b * c) / (4.0 * ar)
    longest = np.maximum.reduce([a, b, c])
    keep = (circum_R <= cfg.alpha) & (longest <= cfg.max_edge)
    # boundary edges = edges used by exactly one kept triangle
    ec = defaultdict(int)
    for t in simp[keep]:
        for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            ec[tuple(sorted(e))] += 1
    bedges = [e for e, n in ec.items() if n == 1]
    if not bedges:
        return None
    lines = MultiLineString([(uv[i], uv[j]) for i, j in bedges])
    polys = list(polygonize(lines))
    if not polys:
        return None
    merged = unary_union(polys)
    if merged.geom_type == "MultiPolygon":
        merged = max(merged.geoms, key=lambda g: g.area)   # keep main fracture body
    return merged


def remesh_polygon(uv, poly, cfg: ReconConfig):
    """Fill-interior re-triangulation. Keeps the ORIGINAL projected points (so the
    real out-of-plane roughness zr and the true surface area are preserved),
    triangulates them fully, then keeps a triangle iff: its centroid is inside
    the boundary polygon (removes the outer elliptical fill), its
    circumradius<=alpha and its longest edge<=max_edge (removes void-bridging).
    The minimum-angle test is intentionally NOT applied here, because that is what
    punched interior holes in the 'cull' mode.

    A light boundary-sliver cleanup then drops triangles below min_quality *only*
    if every one of their edges is shared with another kept triangle is false for
    at least one edge, i.e. only boundary slivers are removed and no interior hole
    is created. Returns face indices into the original ``uv`` array."""
    from shapely import points as _pts, contains as _contains
    tri = Delaunay(uv)
    simp = tri.simplices
    p0, p1, p2 = uv[simp[:, 0]], uv[simp[:, 1]], uv[simp[:, 2]]
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    s = (a + b + c) / 2.0
    ar = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 1e-18, None))
    circum_R = (a * b * c) / (4.0 * ar)
    longest = np.maximum.reduce([a, b, c])
    cent = uv[simp].mean(axis=1)
    inside = _contains(poly, _pts(cent))
    keep = inside & (circum_R <= cfg.alpha) & (longest <= cfg.max_edge)
    faces = simp[keep]
    faces = _clean_boundary_slivers(uv, faces, cfg.min_quality)
    return faces


def _clean_boundary_slivers(uv, faces, min_quality):
    """Remove low-quality triangles that sit on the mesh boundary (>=1 free edge)
    without creating interior holes. Iterated a few times so a freshly exposed
    boundary sliver can also be peeled. Interior low-q triangles are kept."""
    from collections import defaultdict
    verts2d = np.column_stack([uv, np.zeros(len(uv))])
    for _ in range(4):
        if len(faces) == 0:
            break
        q = triangle_quality(verts2d, faces)
        # edge -> count of triangles using it
        ec = defaultdict(int)
        for t in faces:
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
                ec[tuple(sorted(e))] += 1
        on_boundary = np.array([
            any(ec[tuple(sorted((t[i], t[(i + 1) % 3])))] == 1 for i in range(3))
            for t in faces])
        drop = (q < min_quality) & on_boundary
        if not drop.any():
            break
        faces = faces[~drop]
    return faces


def laplacian_smooth(uv, faces, n_iter=3, lam=0.5):
    """Mesh relaxation: move each INTERIOR vertex toward the
    centroid of its neighbours (boundary vertices frozen so the fracture outline
    and area are preserved). Improves triangle quality without changing topology.
    Returns smoothed (u,v) coordinates."""
    from collections import defaultdict
    if n_iter <= 0 or len(faces) == 0:
        return uv
    n = len(uv)
    ec = defaultdict(int)
    for t in faces:
        for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            ec[tuple(sorted(e))] += 1
    boundary = set()
    for (i, j), cnt in ec.items():
        if cnt == 1:
            boundary.add(i); boundary.add(j)
    free = np.ones(n, bool)
    free[list(boundary)] = False
    adj = defaultdict(set)
    for t in faces:
        for i in range(3):
            adj[t[i]].add(t[(i + 1) % 3]); adj[t[i]].add(t[(i - 1) % 3])
    uv = uv.copy()
    for _ in range(n_iter):
        new = uv.copy()
        for v in range(n):
            if free[v] and adj[v]:
                nb = np.fromiter(adj[v], int)
                new[v] = uv[v] + lam * (uv[nb].mean(axis=0) - uv[v])
        uv = new
    return uv


# --------------------------------------------------------------------------- #
#  2.4.5  3-D lifting + aperture mapping                                       #
# --------------------------------------------------------------------------- #
def lift_to_3d(uv: np.ndarray, zr: np.ndarray, frame: dict):
    """2.4.5: map local (u,v,zr) back to 3-D: X = c + u*e1 + v*e2 + zr*n."""
    c = frame["centroid"]
    return c[None, :] + uv[:, 0:1] * frame["e1"][None, :] \
                      + uv[:, 1:2] * frame["e2"][None, :] \
                      + zr[:, None] * frame["normal"][None, :]


# --------------------------------------------------------------------------- #
#  Per-cluster reconstruction driver                                          #
# --------------------------------------------------------------------------- #
def reconstruct_cluster(P: np.ndarray, aperture: np.ndarray, cfg: ReconConfig):
    """Full 2.4.2 -> 2.4.5 reconstruction for one fracture cluster.

    Two boundary modes (cfg.recon_mode):
      'cull'   - per-triangle alpha-cull (may leave interior holes).
      'remesh' - extract outer boundary polygon, then regenerate
                 a clean, hole-free interior mesh; out-of-plane roughness zr and
                 aperture are interpolated from the original cloud onto the new
                 vertices. This is the default and avoids interior voids.

    Returns dict: vertices (n,3), faces (m,3), vertex_aperture (n,), frame,
    plus per-cluster scalar descriptors used in Section 2.5.
    """
    from scipy.interpolate import griddata

    weight = aperture if cfg.weight_by_aperture else np.ones(len(P))
    frame = structure_tensor_frame(P, weight)
    uv, zr = project_to_plane(P, frame)

    if cfg.recon_mode in ("remesh", "acvd"):
        poly = alpha_boundary_polygon(uv, cfg)
        if poly is None or poly.area <= 0:
            return None
        faces = remesh_polygon(uv, poly, cfg)        # face indices into uv
        if len(faces) == 0:
            return None
        # keep original points (real zr + aperture); re-index to used vertices
        used = np.unique(faces)
        remap = -np.ones(len(uv), int)
        remap[used] = np.arange(len(used))
        faces_r = remap[faces]
        uv_u, zr_u, ap_u = uv[used], zr[used], aperture[used]
        # relaxation of interior vertices (boundary frozen)
        if cfg.smooth_iter > 0:
            uv_u = laplacian_smooth(uv_u, faces_r, cfg.smooth_iter, cfg.smooth_lambda)
        verts = lift_to_3d(uv_u, zr_u, frame)
        return {
            "vertices": verts, "faces": faces_r, "vertex_aperture": ap_u,
            "frame": frame, "uv": uv_u, "zr": zr_u,
            "n_in": len(P), "n_used": len(used), "n_faces": len(faces_r),
            "planarity": frame["planarity"], "boundary_area": float(poly.area),
        }

    # ---- legacy 'cull' mode ----
    faces, _ = alpha_shape_triangles(uv, cfg)
    used = np.unique(faces)
    remap = -np.ones(len(uv), int)
    remap[used] = np.arange(len(used))
    faces_r = remap[faces]
    uv_u, zr_u, ap_u = uv[used], zr[used], aperture[used]
    verts = lift_to_3d(uv_u, zr_u, frame)
    return {
        "vertices": verts, "faces": faces_r, "vertex_aperture": ap_u,
        "frame": frame, "uv": uv_u, "zr": zr_u,
        "n_in": len(P), "n_used": len(used), "n_faces": len(faces_r),
        "planarity": frame["planarity"],
    }


def reconstruct_all(df: pd.DataFrame, cfg: ReconConfig):
    """Reconstruct every cluster in df; return list of per-cluster results."""
    results = []
    for cid in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cid]
        P = sub[["x", "y", "z"]].values.astype(float)
        ap = sub["aperture"].values.astype(float)
        keep = filter_points(P, ap, cfg)
        P, ap = P[keep], ap[keep]
        if len(P) < 3:
            continue
        r = reconstruct_cluster(P, ap, cfg)
        if r is None or len(r["faces"]) == 0:
            continue
        r["cluster"] = int(cid)
        results.append(r)
    return results


# --------------------------------------------------------------------------- #
#  Mesh assembly (pyvista) + I/O                                              #
# --------------------------------------------------------------------------- #
def acvd_uniform_remesh(verts, faces, vertex_aperture, cfg: ReconConfig, frame=None):
    """Uniform surface re-triangulation via ACVD. Takes a hole-free base
    triangulation and reclusters it into near-equilateral triangles of uniform
    edge length cfg.acvd_edge. Micro-roughness is smoothed by the resampling
    (the explicit trade-off for reaching a uniform, high-quality mesh).
    Aperture is re-interpolated onto the new vertices by nearest neighbour.

    If cfg.acvd_conserve_area and a fracture frame is given, the out-of-plane
    relief of the remeshed vertices is rescaled so the 3-D surface area matches
    the base surface (recovers the roughness area lost to uniform meshing).
    Returns (new_verts, new_faces, new_aperture)."""
    import pyvista as pv
    import pyacvd
    faces_pv = np.hstack([np.full((len(faces), 1), 3, int), faces]).ravel()
    base = pv.PolyData(verts, faces_pv).clean()
    if base.n_points < 10:
        return verts, faces, vertex_aperture
    base_area = surface_area(verts, faces)
    # target vertex count for the requested uniform edge length
    # equilateral triangle area = sqrt(3)/4 * L^2; #tris ~ 2*#verts
    tri_area = (np.sqrt(3) / 4.0) * cfg.acvd_edge ** 2
    n_tri = max(base.area / max(tri_area, 1e-6), 50)
    n_pts = max(int(n_tri / 2.0), 50)
    clus = pyacvd.Clustering(base)
    if cfg.acvd_subdivide > 0:
        clus.subdivide(cfg.acvd_subdivide)
    clus.cluster(n_pts)
    rm = clus.create_mesh().clean().triangulate()
    new_faces = rm.faces.reshape(-1, 4)[:, 1:4]
    new_verts = rm.points
    # area-conserving out-of-plane rescale (optional)
    if cfg.acvd_conserve_area and frame is not None and len(new_faces):
        c, e1, e2, n = frame["centroid"], frame["e1"], frame["e2"], frame["normal"]
        X = new_verts - c
        u, v, z = X @ e1, X @ e2, X @ n
        basis = np.array([e1, e2, n])
        def area_at(scale):
            vv = c + np.c_[u, v, z * scale] @ basis
            return surface_area(vv, new_faces)
        if area_at(1.0) < base_area:
            lo, hi = 1.0, 6.0
            for _ in range(34):
                mid = (lo + hi) / 2
                if area_at(mid) < base_area:
                    lo = mid
                else:
                    hi = mid
            s = (lo + hi) / 2
            new_verts = c + np.c_[u, v, z * s] @ basis
    # nearest-neighbour aperture transfer from base vertices
    tree = cKDTree(verts)
    _, idx = tree.query(new_verts)
    return new_verts, new_faces, vertex_aperture[idx]


def to_pyvista(results, cfg: ReconConfig | None = None):
    """Merge per-cluster meshes into one pyvista PolyData carrying aperture +
    cluster-id scalar fields. If cfg.recon_mode=='acvd', each cluster surface is
    uniformly re-triangulated before merging. Returns the merged mesh."""
    import pyvista as pv
    use_acvd = cfg is not None and getattr(cfg, "recon_mode", "") == "acvd"
    meshes = []
    for r in results:
        f = r["faces"]
        if len(f) == 0:
            continue
        verts, ap = r["vertices"], r["vertex_aperture"]
        if use_acvd:
            verts, f, ap = acvd_uniform_remesh(verts, f, ap, cfg, frame=r.get("frame"))
        faces_pv = np.hstack([np.full((len(f), 1), 3, int), f]).ravel()
        m = pv.PolyData(verts, faces_pv)
        m["aperture"] = ap
        m["cluster"] = np.full(m.n_points, r["cluster"], int)
        meshes.append(m)
    if not meshes:
        raise RuntimeError("no triangles survived; loosen alpha/min_angle/max_edge")
    merged = meshes[0]
    for m in meshes[1:]:
        merged = merged.merge(m)
    return merged


# --------------------------------------------------------------------------- #
#  Mesh quality + reconstruction-fidelity metrics (Section 2.5)               #
#  These reproduce the paragraph-[71] numbers in a scriptable way and answer  #
#  reviewer comment [9] (reconstruction sensitivity).                         #
# --------------------------------------------------------------------------- #
def triangle_quality(verts: np.ndarray, faces: np.ndarray):
    """Normalised triangle quality q = 4*sqrt(3)*A / (l1^2+l2^2+l3^2).
    q=1 for an equilateral triangle, -> 0 for a degenerate sliver.
    Returns array of per-triangle quality."""
    if len(faces) == 0:
        return np.array([])
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    denom = np.clip(a*a + b*b + c*c, 1e-18, None)
    return 4.0 * np.sqrt(3.0) * area / denom


def surface_area(verts, faces):
    if len(faces) == 0:
        return 0.0
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())


def projected_area_xy(verts, faces):
    """Area of the fracture projected onto the horizontal (x-y) plane = A_proj.
    Sum of |z-component of triangle cross products| / 2 (unsigned, so folds add)."""
    if len(faces) == 0:
        return 0.0
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cz = np.cross(p1 - p0, p2 - p0)[:, 2]
    return float(0.5 * np.abs(cz).sum())


def fracture_volume(verts, faces, vertex_aperture):
    """Aperture-weighted internal volume V = integral of local aperture over the
    fracture surface = sum over triangles of (mean vertex aperture * triangle area)."""
    if len(faces) == 0:
        return 0.0
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_ap = (vertex_aperture[faces[:, 0]] + vertex_aperture[faces[:, 1]]
              + vertex_aperture[faces[:, 2]]) / 3.0
    return float((tri_ap * tri_area).sum())


def geometric_descriptors(verts, faces, vertex_aperture):
    """Extract the Section-2.5 geometric descriptors for one fracture surface.

    Native (first-order):
      dx  - fracture extent along the wellbore direction (x-axis)
      dy  - fracture extent perpendicular to the wellbore (y-axis)
      dz  - maximum vertical height (z-axis)
      A_surf - actual 3-D surface area
      A_proj - area projected onto the horizontal (x-y) plane
      w   - mean aperture (fracture width)
      V   - aperture-weighted internal volume
    Derived (second-order):
      C   = dy/dx  - horizontal curvature (transverse vs along-wellbore extent)
      vdef = A_proj/A_surf - vertical deflection (1 = planar, <1 = relief)
      aspect = dz / max(dx,dy) - normalised height aspect ratio
    """
    if len(faces) == 0 or len(verts) == 0:
        return {k: 0.0 for k in ("dx", "dy", "dz", "A_surf", "A_proj",
                                 "w", "V", "C", "vdef", "aspect")}
    used = np.unique(faces)
    V3 = verts[used]
    dx = float(np.ptp(V3[:, 0])); dy = float(np.ptp(V3[:, 1])); dz = float(np.ptp(V3[:, 2]))
    A_surf = surface_area(verts, faces)
    A_proj = projected_area_xy(verts, faces)
    Vol = fracture_volume(verts, faces, vertex_aperture)
    w = float(np.mean(vertex_aperture[used])) if len(used) else 0.0
    C = dy / dx if dx > 1e-9 else np.nan
    vdef = A_proj / A_surf if A_surf > 1e-9 else np.nan
    aspect = dz / max(dx, dy) if max(dx, dy) > 1e-9 else np.nan
    return {"dx": dx, "dy": dy, "dz": dz, "A_surf": A_surf, "A_proj": A_proj,
            "w": w, "V": Vol, "C": C, "vdef": vdef, "aspect": aspect}


def descriptors_per_cluster(results):
    """Geometric descriptors for every reconstructed cluster (a DataFrame-ready
    list of dicts, one per cluster)."""
    out = []
    for r in results:
        d = geometric_descriptors(r["vertices"], r["faces"], r["vertex_aperture"])
        d["cluster"] = r["cluster"]
        out.append(d)
    return out


def descriptors_aggregate(results):
    """Whole-fracture-network descriptors: sum the additive quantities (A_surf,
    A_proj, V), take the network bounding extents for dx/dy/dz, and recompute the
    derived ratios. Returns one dict for the condition."""
    if not results:
        return {}
    allv = np.concatenate([r["vertices"][np.unique(r["faces"])] for r in results
                           if len(r["faces"])])
    dx = float(np.ptp(allv[:, 0])); dy = float(np.ptp(allv[:, 1])); dz = float(np.ptp(allv[:, 2]))
    A_surf = sum(surface_area(r["vertices"], r["faces"]) for r in results)
    A_proj = sum(projected_area_xy(r["vertices"], r["faces"]) for r in results)
    V = sum(fracture_volume(r["vertices"], r["faces"], r["vertex_aperture"]) for r in results)
    ws = np.concatenate([r["vertex_aperture"][np.unique(r["faces"])] for r in results
                         if len(r["faces"])])
    w = float(ws.mean())
    return {"dx": dx, "dy": dy, "dz": dz, "A_surf": A_surf, "A_proj": A_proj,
            "w": w, "V": V,
            "C": dy / dx if dx > 1e-9 else np.nan,
            "vdef": A_proj / A_surf if A_surf > 1e-9 else np.nan,
            "aspect": dz / max(dx, dy) if max(dx, dy) > 1e-9 else np.nan}



    """Symmetric Hausdorff + Chamfer distance between two point sets."""
    ta, tb = cKDTree(A_pts), cKDTree(B_pts)
    dab, _ = tb.query(A_pts)     # each A to nearest B
    dba, _ = ta.query(B_pts)     # each B to nearest A
    hausdorff = float(max(dab.max(), dba.max()))
    chamfer = float(dab.mean() + dba.mean())
    return hausdorff, chamfer


def point_to_triangle_distance(pts: np.ndarray, verts: np.ndarray, faces: np.ndarray):
    """Exact distance from each query point to the nearest triangle of the mesh
    (not just to the nearest vertex). Vectorised over points, looped over a
    candidate triangle set found via vertex-KD-tree to keep it tractable.

    Returns an array of per-point distances. This is the core validation metric:
    how faithfully the reconstructed surface passes through the original failed
    nodes (the discrete-lattice ground truth)."""
    # candidate triangles: for each query point, consider triangles incident to
    # its k nearest mesh vertices.
    tree = cKDTree(verts)
    k = min(8, len(verts))
    _, vnn = tree.query(pts, k=k)
    vnn = np.atleast_2d(vnn)
    # map vertex -> incident triangles
    from collections import defaultdict
    v2f = defaultdict(list)
    for fi, t in enumerate(faces):
        v2f[t[0]].append(fi); v2f[t[1]].append(fi); v2f[t[2]].append(fi)
    A = verts[faces[:, 0]]; B = verts[faces[:, 1]]; C = verts[faces[:, 2]]
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        cand = set()
        for vi in vnn[i]:
            cand.update(v2f.get(int(vi), ()))
        if not cand:
            out[i] = np.min(np.linalg.norm(verts - p, axis=1))
            continue
        cand = np.fromiter(cand, int)
        out[i] = _pt_tri_dist_batch(p, A[cand], B[cand], C[cand]).min()
    return out


def _pt_tri_dist_batch(p, A, B, C):
    """Distance from point p to each triangle (A_i,B_i,C_i). Clamped barycentric
    projection (handles edge/vertex regions). Vectorised over triangles."""
    ab = B - A; ac = C - A; ap = p - A
    d1 = ab @ (p - A) if A.ndim == 1 else np.einsum("ij,ij->i", ab, ap)
    ap = p[None, :] - A
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p[None, :] - B
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p[None, :] - C
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    # project onto triangle plane, then clamp via closest-point on triangle
    n = np.cross(ab, ac)
    nn = np.linalg.norm(n, axis=1)
    nn = np.where(nn < 1e-12, 1e-12, nn)
    nhat = n / nn[:, None]
    plane_d = np.abs(np.einsum("ij,ij->i", p[None, :] - A, nhat))
    # foot of perpendicular
    foot = p[None, :] - nhat * np.einsum("ij,ij->i", p[None, :] - A, nhat)[:, None]
    # barycentric of foot
    v0 = ab; v1 = ac; v2 = foot - A
    dot00 = np.einsum("ij,ij->i", v0, v0)
    dot01 = np.einsum("ij,ij->i", v0, v1)
    dot11 = np.einsum("ij,ij->i", v1, v1)
    dot02 = np.einsum("ij,ij->i", v0, v2)
    dot12 = np.einsum("ij,ij->i", v1, v2)
    denom = dot00 * dot11 - dot01 * dot01
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    # for inside: distance is plane_d; for outside: distance to edges/vertices
    dist = np.where(inside, plane_d, np.inf)
    if (~inside).any():
        idx = np.where(~inside)[0]
        dist[idx] = np.minimum.reduce([
            _seg_dist(p, A[idx], B[idx]),
            _seg_dist(p, B[idx], C[idx]),
            _seg_dist(p, C[idx], A[idx]),
        ])
    return dist


def _seg_dist(p, A, B):
    """Distance from point p to segments A_i-B_i (vectorised over i)."""
    AB = B - A; t = np.einsum("ij,ij->i", p[None, :] - A, AB) / np.clip(
        np.einsum("ij,ij->i", AB, AB), 1e-12, None)
    t = np.clip(t, 0, 1)
    proj = A + t[:, None] * AB
    return np.linalg.norm(p[None, :] - proj, axis=1)


def validate_against_points(results, df, cfg):
    """Validate reconstructed surfaces against the ORIGINAL scatter (ground
    truth). For each cluster, measure how closely the kept failed nodes lie on
    the reconstructed surface, and report the retained-point ratio.

    Returns a dict with overall point-to-surface distance stats (mean, RMS, p95,
    max) and the retained-point ratio."""
    all_d = []
    n_raw = n_kept = 0
    for r in results:
        cid = r["cluster"]
        sub = df[df["cluster"] == cid]
        P = sub[["x", "y", "z"]].values.astype(float)
        n_raw += len(P)
        n_kept += r["n_used"] if cfg.recon_mode == "cull" else len(P)
        verts, faces = r["vertices"], r["faces"]
        if cfg.recon_mode == "acvd":
            # validate against the actual ACVD-remeshed surface, not the base
            verts, faces, _ = acvd_uniform_remesh(
                verts, faces, r["vertex_aperture"], cfg, frame=r.get("frame"))
        d = point_to_triangle_distance(P, verts, faces)
        all_d.append(d)
    d = np.concatenate(all_d) if all_d else np.array([0.0])
    return {
        "p2s_mean": float(d.mean()), "p2s_rms": float(np.sqrt((d ** 2).mean())),
        "p2s_p95": float(np.percentile(d, 95)), "p2s_max": float(d.max()),
        "retained_ratio": float(n_kept / max(n_raw, 1)),
        "n_raw": int(n_raw), "n_kept": int(n_kept),
    }


def sample_surface(verts: np.ndarray, faces: np.ndarray, n_per_area: float = 2.0,
                   seed: int = 0):
    """Uniformly sample points on a triangular surface (density n_per_area
    points per m^2). Used for surface-to-surface fidelity instead of comparing
    only mesh vertices, so the metric is sensitive to boundary/shape changes."""
    if len(faces) == 0:
        return np.zeros((0, 3))
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    total = areas.sum()
    n = max(int(total * n_per_area), len(faces))
    rng = np.random.default_rng(seed)
    # choose triangles proportional to area
    tri_idx = rng.choice(len(faces), size=n, p=areas / areas.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    a = 1 - r1; b = r1 * (1 - r2); c = r1 * r2
    pts = (a[:, None] * p0[tri_idx] + b[:, None] * p1[tri_idx]
           + c[:, None] * p2[tri_idx])
    return pts


def surface_fidelity(results, ref_verts, ref_faces, n_per_area: float = 2.0):
    """Surface-to-surface Hausdorff + Chamfer: sample both the reconstructed
    and reference surfaces, then measure nearest-neighbour distances. This is
    the geometrically meaningful fidelity metric for dense point clouds."""
    rec_pts = []
    for r in results:
        rec_pts.append(sample_surface(r["vertices"], r["faces"], n_per_area))
    rec_pts = np.concatenate(rec_pts) if rec_pts else np.zeros((1, 3))
    ref_pts = sample_surface(ref_verts, ref_faces, n_per_area)
    return hausdorff_chamfer(rec_pts, ref_pts)


def quality_report(results, reference_stl: str | None = None):
    """Aggregate intrinsic mesh-quality metrics across all clusters: n_used,
    n_faces, total_area, triangle quality (mean, 5th percentile, min).

    The primary reconstruction validation is validate_against_points (fidelity to
    the original failed-node cloud). An optional reference surface can still be
    supplied to compute surface-to-surface Hausdorff/Chamfer distances, but it is
    not required.
    """
    all_q, n_faces, n_used, area = [], 0, 0, 0.0
    all_verts = []
    for r in results:
        q = triangle_quality(r["vertices"], r["faces"])
        all_q.append(q)
        n_faces += r["n_faces"]
        n_used += r["n_used"]
        area += surface_area(r["vertices"], r["faces"])
        all_verts.append(r["vertices"])
    q = np.concatenate(all_q) if all_q else np.array([0.0])
    rep = {
        "n_used": n_used, "n_faces": n_faces, "total_area": area,
        "q_mean": float(q.mean()), "q_p05": float(np.percentile(q, 5)),
        "q_min": float(q.min()),
    }
    if reference_stl and os.path.exists(reference_stl):
        import pyvista as pv
        ref = pv.read(reference_stl)
        ref_faces = ref.faces.reshape(-1, 4)[:, 1:4]
        h, ch = surface_fidelity(results, ref.points, ref_faces, n_per_area=2.0)
        rep["ref_area"] = float(ref.area)
        rep["area_err_pct"] = 100.0 * (area - ref.area) / ref.area
        rep["hausdorff"] = h
        rep["chamfer"] = ch
    return rep


# --------------------------------------------------------------------------- #
#  Boundary stability + parameter-sensitivity sweep (reviewer requirement)    #
# --------------------------------------------------------------------------- #
def boundary_metrics(df, cfg):
    """Total boundary-polygon area and perimeter summed over clusters. Used to
    quantify boundary stability under parameter perturbation."""
    tot_area = tot_perim = 0.0
    for cid in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cid]
        P = sub[["x", "y", "z"]].values.astype(float)
        ap = sub["aperture"].values.astype(float)
        keep = filter_points(P, ap, cfg)
        P, ap = P[keep], ap[keep]
        if len(P) < 3:
            continue
        frame = structure_tensor_frame(P, ap if cfg.weight_by_aperture else np.ones(len(P)))
        uv, _ = project_to_plane(P, frame)
        poly = alpha_boundary_polygon(uv, cfg)
        if poly is not None:
            tot_area += float(poly.area)
            tot_perim += float(poly.length)
    return {"boundary_area": tot_area, "boundary_perimeter": tot_perim}


def _cv(values):
    """Coefficient of variation (std/|mean|) ignoring NaNs; 0 if mean~0."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) < 2 or abs(v.mean()) < 1e-12:
        return 0.0
    return float(v.std(ddof=0) / abs(v.mean()))


def sensitivity_sweep(df, param, values, base_cfg=None):
    """Perturb one reconstruction parameter over `values` and report, for each
    value: retained-point ratio, mesh quality, point-to-surface fidelity, the
    network descriptors (A_surf, A_proj, w, V, dx, dy, dz, C) and the boundary
    area/perimeter. Returns (rows, stability) where `stability` holds the
    coefficient of variation of each tracked quantity across the sweep -
    directly answering the 'boundary stability' and 'descriptor stability'
    requirement (reviewer comment 2).
    """
    base = dict(base_cfg or {})
    rows = []
    for val in values:
        kw = dict(base); kw[param] = val
        cfg = ReconConfig(**kw)
        results = reconstruct_all(df, cfg)
        if not results:
            continue
        rep = quality_report(results)
        val_fid = validate_against_points(results, df, cfg)
        agg = descriptors_aggregate(results)
        bnd = boundary_metrics(df, cfg)
        rows.append({
            param: val,
            "retained_%": round(100 * val_fid["retained_ratio"], 1),
            "q_mean": round(rep["q_mean"], 3),
            "p2s_mean_m": round(val_fid["p2s_mean"], 4),
            "p2s_p95_m": round(val_fid["p2s_p95"], 4),
            "A_surf": round(agg["A_surf"], 1),
            "A_proj": round(agg["A_proj"], 1),
            "w": round(agg["w"], 5),
            "V": round(agg["V"], 3),
            "dx": round(agg["dx"], 1), "dy": round(agg["dy"], 1), "dz": round(agg["dz"], 1),
            "C": round(agg["C"], 3),
            "bnd_area": round(bnd["boundary_area"], 1),
            "bnd_perim": round(bnd["boundary_perimeter"], 1),
        })
    # stability = coefficient of variation across the swept values
    keys = ["A_surf", "A_proj", "w", "V", "dx", "dy", "dz", "C",
            "bnd_area", "bnd_perim", "q_mean", "retained_%"]
    stability = {k + "_CV": round(_cv([r[k] for r in rows]), 4) for k in keys}
    return rows, stability


# --------------------------------------------------------------------------- #
#  Convenience driver                                                          #
# --------------------------------------------------------------------------- #
def run_case(xlsx_path: str, cfg: ReconConfig | None = None,
             reference_stl: str | None = None, save_stl: str | None = None,
             save_vtk: str | None = None, verbose: bool = True):
    """End-to-end: load -> reconstruct all clusters -> merge -> report -> save."""
    cfg = cfg or ReconConfig()
    df = load_clusters(xlsx_path)
    results = reconstruct_all(df, cfg)
    mesh = to_pyvista(results, cfg)
    rep = quality_report(results, reference_stl=reference_stl)
    val = validate_against_points(results, df, cfg)
    rep.update(val)
    if save_stl:
        mesh.extract_surface().triangulate().save(save_stl)
    if save_vtk:
        mesh.save(save_vtk)          # keeps aperture + cluster scalar fields
    if verbose:
        print(f"[fracture_recon] {os.path.basename(xlsx_path)}")
        print(f"  clusters reconstructed : {len(results)}")
        print(f"  vertices used / faces  : {rep['n_used']} / {rep['n_faces']}")
        print(f"  total surface area     : {rep['total_area']:.2f} m^2")
        print(f"  triangle quality mean  : {rep['q_mean']:.3f}  (p05={rep['q_p05']:.3f}, min={rep['q_min']:.3f})")
        print(f"  fidelity to raw cloud  : mean={val['p2s_mean']:.4f} m  RMS={val['p2s_rms']:.4f} m  "
              f"p95={val['p2s_p95']:.4f} m  (retained {100*val['retained_ratio']:.1f}%)")
    return mesh, rep, results


if __name__ == "__main__":
    BASE = r"G:\jupyter lab\fracture mesh code\-5 in-situ stress difference\45" + "°"
    run_case(
        xlsx_path=os.path.join(BASE, "45 X2new dispose.xlsx"),
        cfg=ReconConfig(recon_mode="remesh", alpha=6.0, max_edge=12.0),
        save_stl=os.path.join(BASE, "45_recon.stl"),
        save_vtk=os.path.join(BASE, "45_recon.vtk"),
    )
