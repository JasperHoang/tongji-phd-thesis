"""Topological split, trace audit and portable (non-pickle) V6 mesh I/O."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def trace_from_cells(vertices: np.ndarray, cells: np.ndarray,
                     tet_orig: np.ndarray, tet_mech: np.ndarray) -> np.ndarray:
    matches = vertices[:, :, None] == tet_orig[cells, None, :]
    if not (matches.sum(axis=2) == 1).all():
        raise ValueError("Declared face vertex is absent from its adjacent tetrahedron")
    return np.take_along_axis(tet_mech[cells], matches.argmax(axis=2), axis=1)


def trace_nodes(triangles, tet_orig, tet_mech, plus_cells, minus_cells):
    return (trace_from_cells(triangles, plus_cells, tet_orig, tet_mech),
            trace_from_cells(triangles, minus_cells, tet_orig, tet_mech))


def split_vertex_stars(tets: np.ndarray, nodes: np.ndarray, triangles: np.ndarray,
                      face_nodes: np.ndarray, face_cells: np.ndarray,
                      face_is_fracture: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Cut cell adjacency across fracture faces, separately at each vertex.

    Connected components are the displacement copies. Crack tips stay tied
    when an intact-face path surrounds them; intersections can have >2 copies.
    PCA normals and globally labelled plus/minus half spaces are not used.
    """
    result = tets.copy()
    copies = [x.copy() for x in nodes]
    first_copy = {}  # compatibility metadata only; never used to recover traces
    candidates = np.unique(triangles)
    relevant = np.zeros(len(nodes), dtype=bool)
    relevant[candidates] = True
    stars = {int(v): [] for v in candidates}
    links = {int(v): [] for v in candidates}
    for cell, local in np.argwhere(relevant[tets]):
        stars[int(tets[cell, local])].append((int(cell), int(local)))
    intact = (~face_is_fracture) & (face_cells[:, 1] >= 0)
    for face in np.flatnonzero(intact & relevant[face_nodes].any(axis=1)):
        a, b = (int(x) for x in face_cells[face])
        for v in face_nodes[face]:
            if relevant[v]:
                links[int(v)].append((a, b))
    for vertex in candidates:
        v = int(vertex)
        star = stars[v]
        parent = {c: c for c, _ in star}
        def find(c: int) -> int:
            while parent[c] != c:
                parent[c] = parent[parent[c]]
                c = parent[c]
            return c
        for a, b in links[v]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        allocated = {}
        for cell, local in star:
            root = find(cell)
            if root not in allocated:
                node_id = v if not allocated else len(copies)
                if allocated:
                    copies.append(nodes[v].copy())
                    first_copy.setdefault(v, node_id)
                allocated[root] = node_id
            result[cell, local] = allocated[root]
    return np.asarray(copies), result, first_copy


def rebuild_mechanics(mesh):
    from mesh import _tri_sides
    mesh.tri_plus_cell, mesh.tri_minus_cell = _tri_sides(
        mesh.tri_to_face, mesh.tri_normals, mesh.face_to_cells,
        mesh.cell_centers, mesh.face_centers)
    mesh.nodes_mech, mesh.tet_to_node_mech, mesh.orig_to_plus = split_vertex_stars(
        mesh.tet_to_node_orig, mesh.nodes_orig, mesh.tri_to_nodes,
        mesh.face_to_nodes, mesh.face_to_cells, mesh.face_is_fracture)
    mesh.tri_plus_mech_nodes, mesh.tri_minus_mech_nodes = trace_nodes(
        mesh.tri_to_nodes, mesh.tet_to_node_orig, mesh.tet_to_node_mech,
        mesh.tri_plus_cell, mesh.tri_minus_cell)
    return mesh


def audit_mesh(mesh) -> dict:
    if not (np.isfinite(mesh.nodes_orig).all() and np.isfinite(mesh.cell_volumes).all()
            and (mesh.cell_volumes > 0).all() and (mesh.face_areas > 0).all()):
        raise ValueError("Invalid/degenerate geometry")
    plus, minus = trace_nodes(mesh.tri_to_nodes, mesh.tet_to_node_orig,
                             mesh.tet_to_node_mech, mesh.tri_plus_cell, mesh.tri_minus_cell)
    pm = plus != mesh.tri_plus_mech_nodes
    mm = minus != mesh.tri_minus_mech_nodes
    intact = np.flatnonzero((~mesh.face_is_fracture) & (mesh.face_to_cells[:, 1] >= 0))
    a = trace_from_cells(mesh.face_to_nodes[intact], mesh.face_to_cells[intact, 0],
                         mesh.tet_to_node_orig, mesh.tet_to_node_mech)
    b = trace_from_cells(mesh.face_to_nodes[intact], mesh.face_to_cells[intact, 1],
                         mesh.tet_to_node_orig, mesh.tet_to_node_mech)
    broken = a != b
    displacement = mesh.cell_centers[mesh.face_to_cells[intact, 1]] - mesh.cell_centers[mesh.face_to_cells[intact, 0]]
    cos = np.abs(np.einsum("ij,ij->i", displacement, mesh.face_normals[intact])) / np.linalg.norm(displacement, axis=1)
    angles = np.degrees(np.arccos(np.clip(cos, 0, 1)))
    return {"n_cells": mesh.n_cells, "n_fractures": mesh.n_fractures,
            "n_fracture_triangles": mesh.n_tris, "n_mechanics_nodes": mesh.n_nodes_mech,
            "plus_trace_bad_entries": int(pm.sum()), "minus_trace_bad_entries": int(mm.sum()),
            "plus_trace_bad_triangles": int(pm.any(axis=1).sum()),
            "minus_trace_bad_triangles": int(mm.any(axis=1).sum()),
            "intact_face_bad_entries": int(broken.sum()), "intact_face_bad_faces": int(broken.any(axis=1).sum()),
            "max_nonorthogonality_degrees": float(angles.max(initial=0)),
            "mean_nonorthogonality_degrees": float(angles.mean()) if len(angles) else 0.0,
            "valid_displacement_topology": not (pm.any() or mm.any() or broken.any())}


def from_arrays(nodes, tets, triangles, aperture, fracture_ids=None):
    from mesh import (Mesh, _cell_geometry, _build_face_topology, _face_geometry,
                      _identify_coplanar_faces, _pca_normals, _tri_geometry, _tri_sides)
    nodes = np.asarray(nodes, dtype=float)
    tets = np.asarray(tets, dtype=np.int64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if tets.ndim != 2 or tets.shape[1] != 4 or nodes.ndim != 2 or nodes.shape[1] != 3 or len(tets) == 0:
        raise ValueError("Expected tetrahedra (n,4) and coordinates (n,3)")
    if not np.isfinite(nodes).all():
        raise ValueError("Node coordinates must be finite")
    if (tets < 0).any() or (tets >= len(nodes)).any():
        raise ValueError("Tetrahedron node index out of range")
    cc, vol = _cell_geometry(tets, nodes)
    if (vol <= 1e-18).any():
        raise ValueError("Degenerate tetrahedron")
    fn, fc, _ = _build_face_topology(tets)
    fa, normals, centers = _face_geometry(fn, fc, cc, nodes)
    ntri = len(triangles)
    ids = np.zeros(ntri, dtype=np.int64) if fracture_ids is None else np.asarray(fracture_ids, dtype=np.int64)
    if ids.shape != (ntri,) or (ids < 0).any():
        raise ValueError("Invalid fracture ids")
    nfrac = int(ids.max()+1) if ntri else 0
    if ntri and not np.array_equal(np.unique(ids), np.arange(nfrac)):
        raise ValueError("Fracture ids must be consecutive from zero")
    if ntri:
        face_tid, tf = _identify_coplanar_faces(fn, triangles)
        if len(np.unique(tf)) != ntri:
            raise ValueError("Duplicate fracture triangle")
        pca = _pca_normals(triangles, ids, nodes, nfrac)
        ta, tn, tc = _tri_geometry(triangles, ids, pca, nodes)
        plus, minus = _tri_sides(tf, tn, fc, cc, centers)
    else:
        face_tid = np.full(len(fn), -1, dtype=np.int64)
        tf = plus = minus = np.empty(0, dtype=np.int64)
        pca = tn = tc = np.empty((0, 3))
        ta = np.empty(0)
    ap = np.broadcast_to(np.asarray(aperture, dtype=float), (ntri,)).copy()
    if not np.isfinite(ap).all() or (ap <= 0).any():
        raise ValueError("Apertures must be finite and positive")
    ffid = np.full(len(fn), -1, dtype=np.int64)
    ffid[tf] = ids
    m = Mesh(nodes, tets, cc, vol, fn, fc, fa, normals, centers,
             face_tid >= 0, ffid, face_tid, triangles, tf, ids, ta, tn, tc, ap,
             plus, minus, [np.flatnonzero(ids == i) for i in range(nfrac)], pca,
             nodes.copy(), tets.copy(), {}, triangles.copy(), triangles.copy())
    return rebuild_mechanics(m)


def save_mesh(mesh, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, nodes=mesh.nodes_orig, tets=mesh.tet_to_node_orig,
                        triangles=mesh.tri_to_nodes, aperture=mesh.tri_aperture,
                        fracture_ids=mesh.tri_fracture_id)


def load_mesh(path: Path | str):
    with np.load(path, allow_pickle=False) as z:
        return from_arrays(z["nodes"], z["tets"], z["triangles"], z["aperture"], z["fracture_ids"])
