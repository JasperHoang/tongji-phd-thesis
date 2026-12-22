"""Mesh assembly: load conforming TetGen output + STL fracture surfaces,
build face topology, identify coplanar fracture faces, split nodes on
fracture interiors for mechanics DOFs.

Produces a Mesh dataclass pickled to mesh.pkl for downstream modules.

Conventions
-----------
- Tension positive (continuum mechanics).
- Tet node ids run 0..n_nodes_orig-1 (from vtu).
- Mechanics node ids: connected components of each cut vertex star;
  interface traces are extracted from adjacent cell connectivity.
- Face normal orientation: outward of face_to_cells[:, 0].
- Fracture face = matrix tet face coplanar with an STL triangle (1:1).
"""
from __future__ import annotations
import sys, pickle
from pathlib import Path
from dataclasses import dataclass
from time import time

import numpy as np


HERE = Path(__file__).parent
VTU = HERE / "tetgen_matrix.vtu"
VTP = HERE / "tetgen_fractures.vtp"
PKL = HERE / "mesh.pkl"


# ---------------------------------------------------------------------------
# Output data structure
# ---------------------------------------------------------------------------

@dataclass
class Mesh:
    # Original node positions (pre-split)
    nodes_orig: np.ndarray            # (n_orig, 3)
    tet_to_node_orig: np.ndarray      # (n_cells, 4) → orig node ids

    # Cell geometry
    cell_centers: np.ndarray          # (n_cells, 3)
    cell_volumes: np.ndarray          # (n_cells,)

    # Face topology (built from tet connectivity)
    face_to_nodes: np.ndarray         # (n_faces, 3) sorted orig node ids
    face_to_cells: np.ndarray         # (n_faces, 2) tet ids; -1 if boundary
    face_areas: np.ndarray            # (n_faces,)
    face_normals: np.ndarray          # (n_faces, 3) outward of face_to_cells[:,0]
    face_centers: np.ndarray          # (n_faces, 3)

    # Fracture face identification
    face_is_fracture: np.ndarray      # (n_faces,) bool
    face_fracture_id: np.ndarray      # (n_faces,) int, -1 if not fracture
    face_tri_id: np.ndarray           # (n_faces,) STL tri id; -1 if not fracture

    # STL triangle data
    tri_to_nodes: np.ndarray          # (n_tris, 3) orig node ids
    tri_to_face: np.ndarray           # (n_tris,) corresponding matrix face id
    tri_fracture_id: np.ndarray       # (n_tris,) which fracture 0..n_frac-1
    tri_areas: np.ndarray             # (n_tris,)
    tri_normals: np.ndarray           # (n_tris, 3) STL local normal, aligned per fracture
    tri_centers: np.ndarray           # (n_tris, 3)
    tri_aperture: np.ndarray          # (n_tris,) initial aperture [m]
    tri_plus_cell: np.ndarray         # (n_tris,) tet on '+' side
    tri_minus_cell: np.ndarray        # (n_tris,) tet on '-' side

    # Per-fracture aggregates
    fracture_tris: list                # list of (np.ndarray of tri ids)
    fracture_normals_pca: np.ndarray   # (n_fractures, 3) mean normal

    # Mechanics node splitting
    nodes_mech: np.ndarray            # (n_mech, 3)
    tet_to_node_mech: np.ndarray      # (n_cells, 4) → mech node ids
    orig_to_plus: dict                # orig_node_id -> mech_id on "+" side (only if split)

    # STL triangle → mech nodes per side
    tri_plus_mech_nodes: np.ndarray   # (n_tris, 3) mech node ids on '+' side
    tri_minus_mech_nodes: np.ndarray  # (n_tris, 3) mech node ids on '-' side

    @property
    def n_cells(self) -> int: return int(self.tet_to_node_orig.shape[0])
    @property
    def n_faces(self) -> int: return int(self.face_to_nodes.shape[0])
    @property
    def n_tris(self) -> int: return int(self.tri_to_nodes.shape[0])
    @property
    def n_fractures(self) -> int: return len(self.fracture_tris)
    @property
    def n_nodes_orig(self) -> int: return int(self.nodes_orig.shape[0])
    @property
    def n_nodes_mech(self) -> int: return int(self.nodes_mech.shape[0])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_raw():
    import pyvista as pv
    matrix = pv.read(str(VTU))
    frac = pv.read(str(VTP))

    nodes = np.asarray(matrix.points, dtype=np.float64)

    cells = matrix.cells.reshape(-1, 5)
    assert (cells[:, 0] == 4).all(), "expected all-tet mesh"
    tet_to_node = cells[:, 1:].astype(np.int64)

    tris = frac.faces.reshape(-1, 4)
    assert (tris[:, 0] == 3).all(), "expected all-triangle stl"
    tri_to_node = tris[:, 1:].astype(np.int64)

    # Aperture is stored as point data on the vtp (mm). Average to per-triangle.
    ap_mm = np.asarray(frac.point_data["Aperture (mm)"], dtype=np.float64)
    tri_aperture_m = ap_mm[tri_to_node].mean(axis=1) * 1e-3

    return nodes, tet_to_node, tri_to_node, tri_aperture_m, frac


# ---------------------------------------------------------------------------
# Face topology
# ---------------------------------------------------------------------------

def _build_face_topology(tet_to_node: np.ndarray):
    """Build unique face list + face↔cell + tet↔face maps from tet connectivity.

    Each tet contributes 4 faces. Internal faces are shared by 2 tets.
    """
    n_tet = tet_to_node.shape[0]
    # opposite-vertex convention: face k is the face opposite vertex k
    templates = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)
    all_faces = tet_to_node[:, templates].reshape(-1, 3)
    all_faces_sorted = np.sort(all_faces, axis=1)
    tet_of_face_inst = np.repeat(np.arange(n_tet, dtype=np.int64), 4)

    unique_faces, inv_idx, counts = np.unique(
        all_faces_sorted, axis=0, return_inverse=True, return_counts=True
    )
    assert counts.max() <= 2, "non-manifold: face shared by >2 tets"
    n_faces = unique_faces.shape[0]

    tet_to_face = inv_idx.reshape(n_tet, 4)

    face_to_cells = np.full((n_faces, 2), -1, dtype=np.int64)
    order = np.argsort(inv_idx, kind="stable")
    sorted_tet = tet_of_face_inst[order]
    starts = np.concatenate(([0], np.cumsum(counts[:-1])))
    face_to_cells[:, 0] = sorted_tet[starts]
    has_second = counts == 2
    face_to_cells[has_second, 1] = sorted_tet[starts[has_second] + 1]

    return unique_faces, face_to_cells, tet_to_face


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _cell_geometry(tet_to_node, nodes):
    p = nodes[tet_to_node]
    centers = p.mean(axis=1)
    v01 = p[:, 1] - p[:, 0]
    v02 = p[:, 2] - p[:, 0]
    v03 = p[:, 3] - p[:, 0]
    volumes = np.abs(np.einsum("ij,ij->i", np.cross(v01, v02), v03)) / 6.0
    return centers, volumes


def _face_geometry(face_to_nodes, face_to_cells, cell_centers, nodes):
    a = nodes[face_to_nodes[:, 0]]
    b = nodes[face_to_nodes[:, 1]]
    c = nodes[face_to_nodes[:, 2]]
    cr = np.cross(b - a, c - a)
    norm = np.linalg.norm(cr, axis=1)
    areas = 0.5 * norm
    n_raw = cr / norm[:, None]
    centers = (a + b + c) / 3.0

    # Orient out of cell K = face_to_cells[:, 0]
    K = face_to_cells[:, 0]
    to_face = centers - cell_centers[K]
    sign = np.sign(np.einsum("ij,ij->i", to_face, n_raw))
    sign[sign == 0] = 1.0
    normals = n_raw * sign[:, None]
    return areas, normals, centers


# ---------------------------------------------------------------------------
# Coplanar face identification (STL tri ↔ matrix tet face)
# ---------------------------------------------------------------------------

def _identify_coplanar_faces(face_to_nodes, tri_to_node):
    n_max = int(max(face_to_nodes.max(), tri_to_node.max())) + 1
    assert n_max < 2**21, "node count > 2M: int64 packing unsafe"
    tri_sorted = np.sort(tri_to_node, axis=1)

    def pack(a):
        return (a[:, 0].astype(np.int64) * n_max + a[:, 1]) * n_max + a[:, 2]

    face_key = pack(face_to_nodes)
    tri_key = pack(tri_sorted)

    order = np.argsort(face_key)
    pos = np.searchsorted(face_key[order], tri_key)
    pos_clipped = np.minimum(pos, len(face_key) - 1)
    matched = face_key[order[pos_clipped]] == tri_key
    assert matched.all(), f"{(~matched).sum()} STL tris have no coplanar tet face"

    tri_to_face = order[pos]
    face_tri_id = np.full(face_to_nodes.shape[0], -1, dtype=np.int64)
    face_tri_id[tri_to_face] = np.arange(len(tri_to_face), dtype=np.int64)
    return face_tri_id, tri_to_face


# ---------------------------------------------------------------------------
# Fracture connected components + per-fracture geometry
# ---------------------------------------------------------------------------

def _identify_components(stl_polydata):
    conn = stl_polydata.connectivity()
    return np.asarray(conn.cell_data["RegionId"], dtype=np.int64)


def _pca_normals(tri_to_node, tri_fracture_id, nodes, n_frac):
    out = np.zeros((n_frac, 3), dtype=np.float64)
    for fid in range(n_frac):
        mask = tri_fracture_id == fid
        used = np.unique(tri_to_node[mask].ravel())
        pts = nodes[used]
        c = pts.mean(axis=0)
        cov = np.cov((pts - c).T)
        evals, evecs = np.linalg.eigh(cov)
        n = evecs[:, 0]                  # smallest eigenvalue ⇒ normal direction
        if n[0] < 0:                     # convention: prefer +x (our fractures)
            n = -n
        out[fid] = n
    return out


def _tri_geometry(tri_to_node, tri_fracture_id, fracture_normals_pca, nodes):
    a = nodes[tri_to_node[:, 0]]
    b = nodes[tri_to_node[:, 1]]
    c = nodes[tri_to_node[:, 2]]
    cr = np.cross(b - a, c - a)
    nrm = np.linalg.norm(cr, axis=1)
    areas = 0.5 * nrm
    raw_n = cr / nrm[:, None]
    centers = (a + b + c) / 3.0

    # Align every triangle's normal to PCA mean of its fracture.
    n_pca_per_tri = fracture_normals_pca[tri_fracture_id]
    flip = np.einsum("ij,ij->i", raw_n, n_pca_per_tri) < 0
    raw_n[flip] *= -1
    return areas, raw_n, centers


# ---------------------------------------------------------------------------
# +/- side determination
# ---------------------------------------------------------------------------

def _tri_sides(tri_to_face, tri_normals, face_to_cells, cell_centers, face_centers):
    F = tri_to_face
    K = face_to_cells[F, 0]
    L = face_to_cells[F, 1]
    assert (L != -1).all(), "fracture face on domain boundary — unexpected"
    cK_to_f = face_centers[F] - cell_centers[K]
    dot = np.einsum("ij,ij->i", cK_to_f, tri_normals)
    # if K-face vector aligns with normal, K is on '-' side of fracture
    tri_plus = np.where(dot > 0, L, K)
    tri_minus = np.where(dot > 0, K, L)
    return tri_plus, tri_minus


# ---------------------------------------------------------------------------
# Boundary node identification (open edges)
# ---------------------------------------------------------------------------

def _boundary_nodes_per_fracture(tri_to_node, tri_fracture_id, n_frac):
    """Return list[set]: per-fracture set of nodes on the open boundary."""
    out = []
    for fid in range(n_frac):
        mask = tri_fracture_id == fid
        tris = tri_to_node[mask]
        edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]])
        edges_sorted = np.sort(edges, axis=1)
        uniq, cnt = np.unique(edges_sorted, axis=0, return_counts=True)
        bdry_edges = uniq[cnt == 1]
        out.append(set(bdry_edges.ravel().tolist()))
    return out


# ---------------------------------------------------------------------------
# Node splitting
# ---------------------------------------------------------------------------

from mesh_tools import trace_nodes, split_vertex_stars


def _split_nodes(tet_to_node, nodes, tri_to_node, tri_fracture_id,
                 tri_plus_cell, tri_minus_cell, fracture_normals_pca,
                 cell_centers, boundary_node_sets, n_frac):
    face_nodes, face_cells, _ = _build_face_topology(tet_to_node)
    if len(tri_to_node):
        face_tid, _ = _identify_coplanar_faces(face_nodes, tri_to_node)
        fractured = face_tid >= 0
    else:
        fractured = np.zeros(len(face_nodes), dtype=bool)
    return split_vertex_stars(tet_to_node, nodes, tri_to_node,
                              face_nodes, face_cells, fractured)


# ---------------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------------

def build_mesh(verbose: bool = True) -> Mesh:
    def log(msg):
        if verbose:
            print(msg)

    t0 = time()
    log("[1/8] loading raw mesh ...")
    nodes, tet_to_node, tri_to_node, tri_aperture, stl_pd = _load_raw()
    log(f"      nodes={nodes.shape[0]}, tets={tet_to_node.shape[0]}, "
        f"tris={tri_to_node.shape[0]}, "
        f"ap range=[{tri_aperture.min()*1000:.3f}, {tri_aperture.max()*1000:.3f}] mm")

    log("[2/8] cell geometry ...")
    cell_centers, cell_volumes = _cell_geometry(tet_to_node, nodes)
    log(f"      V_total={cell_volumes.sum():.2e} m³, "
        f"V_mean={cell_volumes.mean():.2e} m³")

    log("[3/8] face topology ...")
    face_to_nodes, face_to_cells, tet_to_face = _build_face_topology(tet_to_node)
    n_internal = int((face_to_cells[:, 1] != -1).sum())
    n_bdry = int((face_to_cells[:, 1] == -1).sum())
    log(f"      faces={face_to_nodes.shape[0]} (interior={n_internal}, "
        f"boundary={n_bdry})")

    log("[4/8] face geometry ...")
    face_areas, face_normals, face_centers = _face_geometry(
        face_to_nodes, face_to_cells, cell_centers, nodes
    )

    log("[5/8] coplanar face matching (STL ↔ tet face) ...")
    face_tri_id, tri_to_face = _identify_coplanar_faces(face_to_nodes, tri_to_node)
    face_is_fracture = face_tri_id >= 0
    log(f"      fracture faces matched: {face_is_fracture.sum()} / {tri_to_node.shape[0]}")

    log("[6/8] fracture components + per-tri geometry ...")
    tri_fracture_id = _identify_components(stl_pd)
    n_frac = int(tri_fracture_id.max() + 1)
    fracture_normals_pca = _pca_normals(tri_to_node, tri_fracture_id, nodes, n_frac)
    tri_areas, tri_normals, tri_centers = _tri_geometry(
        tri_to_node, tri_fracture_id, fracture_normals_pca, nodes
    )

    face_fracture_id = np.full(face_to_nodes.shape[0], -1, dtype=np.int64)
    face_fracture_id[tri_to_face] = tri_fracture_id

    log(f"      {n_frac} fractures:")
    for fid in range(n_frac):
        n_t = int((tri_fracture_id == fid).sum())
        npca = fracture_normals_pca[fid]
        log(f"        frac {fid}: tris={n_t}, "
            f"n_pca=({npca[0]:+.3f},{npca[1]:+.3f},{npca[2]:+.3f})")

    log("[7/8] +/- side determination ...")
    tri_plus_cell, tri_minus_cell = _tri_sides(
        tri_to_face, tri_normals, face_to_cells, cell_centers, face_centers
    )

    boundary_node_sets = _boundary_nodes_per_fracture(tri_to_node, tri_fracture_id, n_frac)
    for fid in range(n_frac):
        all_n = set(tri_to_node[tri_fracture_id == fid].ravel().tolist())
        bs = boundary_node_sets[fid]
        log(f"        frac {fid}: nodes total={len(all_n)}, "
            f"boundary={len(bs)}, interior={len(all_n - bs)}")

    log("[8/8] node splitting ...")
    nodes_mech, tet_to_node_mech, orig_to_plus = _split_nodes(
        tet_to_node, nodes,
        tri_to_node, tri_fracture_id, tri_plus_cell, tri_minus_cell,
        fracture_normals_pca, cell_centers,
        boundary_node_sets, n_frac,
    )
    log(f"      mech nodes: {nodes.shape[0]} → {nodes_mech.shape[0]} "
        f"(+{nodes_mech.shape[0] - nodes.shape[0]} duplicates)")

    tri_plus_mech, tri_minus_mech = trace_nodes(
        tri_to_node, tet_to_node, tet_to_node_mech, tri_plus_cell, tri_minus_cell)

    # Per-fracture triangle id lists
    fracture_tris = [np.where(tri_fracture_id == fid)[0] for fid in range(n_frac)]

    log(f"\nbuild_mesh: total {time()-t0:.1f} s")

    return Mesh(
        nodes_orig=nodes,
        tet_to_node_orig=tet_to_node,
        cell_centers=cell_centers,
        cell_volumes=cell_volumes,
        face_to_nodes=face_to_nodes,
        face_to_cells=face_to_cells,
        face_areas=face_areas,
        face_normals=face_normals,
        face_centers=face_centers,
        face_is_fracture=face_is_fracture,
        face_fracture_id=face_fracture_id,
        face_tri_id=face_tri_id,
        tri_to_nodes=tri_to_node,
        tri_to_face=tri_to_face,
        tri_fracture_id=tri_fracture_id,
        tri_areas=tri_areas,
        tri_normals=tri_normals,
        tri_centers=tri_centers,
        tri_aperture=tri_aperture,
        tri_plus_cell=tri_plus_cell,
        tri_minus_cell=tri_minus_cell,
        fracture_tris=fracture_tris,
        fracture_normals_pca=fracture_normals_pca,
        nodes_mech=nodes_mech,
        tet_to_node_mech=tet_to_node_mech,
        orig_to_plus=orig_to_plus,
        tri_plus_mech_nodes=tri_plus_mech,
        tri_minus_mech_nodes=tri_minus_mech,
    )


def main():
    mesh = build_mesh(verbose=True)

    print("\n=== sanity checks ===")
    # 1. All fracture faces are interior
    assert (mesh.face_to_cells[mesh.face_is_fracture, 1] != -1).all()
    print(f"  ✓ all {mesh.face_is_fracture.sum()} fracture faces interior")

    # 2. STL tri count matches matched faces
    assert mesh.face_is_fracture.sum() == mesh.n_tris
    print(f"  ✓ co-face count = STL tri count = {mesh.n_tris}")

    # 3. Per-fracture closures (each fracture's triangles share consistent normal)
    for fid, tris in enumerate(mesh.fracture_tris):
        n_pca = mesh.fracture_normals_pca[fid]
        dots = mesh.tri_normals[tris] @ n_pca
        assert (dots > 0).all(), f"fracture {fid} has triangles with normal misaligned"
    print(f"  ✓ all {mesh.n_fractures} fracture normals aligned with PCA mean")

    # 4. +/- side cells are different
    assert (mesh.tri_plus_cell != mesh.tri_minus_cell).all()
    print(f"  ✓ all triangle ± cells distinct")

    # 5. Node splitting count plausible
    n_dup = mesh.n_nodes_mech - mesh.n_nodes_orig
    n_stl_nodes = len(np.unique(mesh.tri_to_nodes.ravel()))
    print(f"  ℹ STL nodes: {n_stl_nodes}, duplicated: {n_dup}, ratio: {n_dup/n_stl_nodes:.2%}")

    print(f"\n=== pickling to {PKL.name} ===")
    with open(PKL, "wb") as f:
        pickle.dump(mesh, f, protocol=pickle.HIGHEST_PROTOCOL)
    sz = PKL.stat().st_size / 1e6
    print(f"  written {sz:.1f} MB")


if __name__ == "__main__":
    main()

