"""elasticity_fem.py — P1 linear-tetrahedral FEM stiffness for the solid block.

MODEL.md §6.3: K_matrix from ∫_Ω C·ε:ε(δu) dV (bulk drained elasticity, tension
positive). Fracture springs K_n / K_s live in fracture_mech.py and add into K
separately. Biot α·Bᵀ·p coupling is in biot_coupling.py.

Public API
----------
MechParams                drained-elasticity material constants
compute_grad_N_from       per-tet P1 shape-function gradients & volume
assemble_K_matrix_from    generic CSR assembly given (nodes, conn, n_dof)
assemble_K_matrix         convenience wrapper around a Mesh
assemble_traction_rhs     f_traction for east/north/top Neumann faces
find_dirichlet_dofs       roller DOFs on west/south/bottom
apply_zero_dirichlet      symmetric reduction (skip rows/cols, no RHS shift)
extend_solution           put reduced u back into the full DOF vector
compute_stress_per_tet    σ = D · ε in Voigt (xx, yy, zz, xy, yz, xz)
compute_strain_per_tet    ε = sym(∇u) per tet

Notes
-----
- "use_split=True" → mech nodes (post-split); only well-posed once fracture
  springs are wired in. "use_split=False" → orig nodes; valid for pure
  mechanics patch-test on the matrix alone.
- Vectorized over tets in chunks to keep peak memory < 1 GB.

Layered mode (v5_layered)
-------------------------
- assemble_K_matrix(_from) accepts optional (lam_per_cell, mu_per_cell)
  arrays that override the scalar params.lambda_/mu_lame.
- assemble_traction_rhs and find_dirichlet_dofs accept an optional
  `layer_cfg` (LayerConfig). When supplied they switch to Option A BC:
  5-face Neumann (lateral σ_h/σ_H z-dependent, top σ_V_top) + bottom
  u_z=0 roller + corner pins from layer_cfg.bc.corner_pins.
"""
from __future__ import annotations
import pickle
from dataclasses import dataclass
from pathlib import Path
from time import time

import numpy as np
import scipy.sparse as sp

try:
    import pypardiso
    _HAS_PARDISO = True
except ImportError:
    _HAS_PARDISO = False

from mesh import Mesh


HERE = Path(__file__).parent
PKL = HERE / "mesh.pkl"


# ---------------------------------------------------------------------------
# Material constants
# ---------------------------------------------------------------------------

@dataclass
class MechParams:
    """Drained Lamé parameters (MODEL.md §4)."""
    E_d: float = 30.0e9
    nu_d: float = 0.25

    # Far-field geostatic stress magnitudes (positive numbers; stress tensor
    # components are negative in compression).  sigma_h is the x-direction
    # horizontal stress for backward compatibility; sigma_H, when provided,
    # is the y-direction horizontal stress.  If sigma_H is None the model uses
    # the old horizontal-isotropic setting sigma_x = sigma_y = sigma_h.
    sigma_h: float = 3.0e7
    sigma_H: float | None = None
    sigma_v: float = 4.0e7

    @property
    def sigma_x(self) -> float:
        return self.sigma_h

    @property
    def sigma_y(self) -> float:
        return self.sigma_h if self.sigma_H is None else self.sigma_H

    @property
    def lambda_(self) -> float:
        nu = self.nu_d
        return self.E_d * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def mu_lame(self) -> float:
        return self.E_d / (2.0 * (1.0 + self.nu_d))

    @property
    def K_dr(self) -> float:
        return self.E_d / (3.0 * (1.0 - 2.0 * self.nu_d))

    @property
    def D_voigt(self) -> np.ndarray:
        """6×6 isotropic stiffness in Voigt order (xx, yy, zz, xy, yz, xz).
        Engineering shear strains: γ_ij = 2 ε_ij."""
        lam, mu = self.lambda_, self.mu_lame
        D = np.zeros((6, 6))
        D[0:3, 0:3] = lam
        np.fill_diagonal(D[0:3, 0:3], lam + 2.0 * mu)
        D[3, 3] = mu
        D[4, 4] = mu
        D[5, 5] = mu
        return D


# ---------------------------------------------------------------------------
# P1 shape-function gradients (constant in each tet)
# ---------------------------------------------------------------------------

# Reference tet at (0,0,0), (1,0,0), (0,1,0), (0,0,1)
# N̂_0 = 1−ξ−η−ζ, N̂_1 = ξ, N̂_2 = η, N̂_3 = ζ
# ∇_ref N̂_i (rows i = 0..3):
_REF_GRAD = np.array([
    [-1.0, -1.0, -1.0],
    [ 1.0,  0.0,  0.0],
    [ 0.0,  1.0,  0.0],
    [ 0.0,  0.0,  1.0],
], dtype=np.float64)


def compute_grad_N_from(nodes: np.ndarray, tet_to_node: np.ndarray):
    """Per-tet P1 gradients in PHYSICAL coords + volume.

    Returns
    -------
    grad_N : (n_tets, 4, 3)   ∇N_a |_K for each tet, each node
    V      : (n_tets,)        |det J| / 6
    """
    p = nodes[tet_to_node]                              # (n_tets, 4, 3)
    # J columns = edge vectors from p0 to p1, p2, p3
    J = np.stack([p[:, 1] - p[:, 0],
                   p[:, 2] - p[:, 0],
                   p[:, 3] - p[:, 0]], axis=2)          # (n_tets, 3, 3)
    detJ = np.linalg.det(J)
    V = np.abs(detJ) / 6.0
    invJ = np.linalg.inv(J)                              # (n_tets, 3, 3)
    invJ_T = invJ.transpose(0, 2, 1)
    # ∇_x N_a = J^{-T} · ∇_ref N_a
    grad_N = np.einsum("nij,aj->nai", invJ_T, _REF_GRAD)  # (n_tets, 4, 3)
    return grad_N, V


# v4 cache: grad_N / V per (nodes, tet_to_node) pair. compute_grad_N_from
# costs ~5 s on 390k tets; we'd otherwise call it from every IO dump and
# every strain/stress evaluation. Keyed by id() of the underlying arrays
# so it survives multiple calls within a process but is invalidated if a
# fresh mesh is loaded.
_GRAD_N_CACHE: dict = {}


def get_grad_N_cached(nodes: np.ndarray, tet_to_node: np.ndarray):
    """Memoized wrapper around compute_grad_N_from."""
    key = (id(nodes), id(tet_to_node))
    cached = _GRAD_N_CACHE.get(key)
    if cached is None or cached[0] is not nodes or cached[1] is not tet_to_node:
        result = compute_grad_N_from(nodes, tet_to_node)
        _GRAD_N_CACHE.clear()  # bounded cache; strong references prevent id reuse
        cached = (nodes, tet_to_node, result)
        _GRAD_N_CACHE[key] = cached
    return cached[2]


# ---------------------------------------------------------------------------
# K_matrix assembly (chunked vectorized COO → CSR)
# ---------------------------------------------------------------------------

def assemble_K_matrix_from(nodes: np.ndarray, tet_to_node: np.ndarray,
                            n_nodes: int, params: MechParams,
                            *,
                            lam_per_cell: np.ndarray | None = None,
                            mu_per_cell: np.ndarray | None = None,
                            chunk_size: int = 30000,
                            verbose: bool = False) -> sp.csr_matrix:
    """Bulk-elasticity K from any (nodes, connectivity) pair.

    Element matrix (isotropic, P1):
        K_e[a,i,b,j] = V · [ λ G[a,i] G[b,j]
                            + μ G[a,j] G[b,i]
                            + μ (G[a,:]·G[b,:]) δ_ij ]
    where G[a,:] = ∇N_a in physical coords (constant in tet).
    Symmetric in (ai)↔(bj).

    If lam_per_cell / mu_per_cell (shape (n_tets,)) are supplied, they
    override params.lambda_ / params.mu_lame. Must be both or neither.
    """
    n_tets = tet_to_node.shape[0]
    n_dof = n_nodes * 3
    if (lam_per_cell is None) ^ (mu_per_cell is None):
        raise ValueError("supply both lam_per_cell and mu_per_cell, or neither")
    use_layered = lam_per_cell is not None
    if use_layered:
        if lam_per_cell.shape != (n_tets,) or mu_per_cell.shape != (n_tets,):
            raise ValueError(
                f"lam/mu_per_cell shape {lam_per_cell.shape}/{mu_per_cell.shape}"
                f" != ({n_tets},)"
            )
    else:
        lam_scalar = params.lambda_
        mu_scalar = params.mu_lame
    delta = np.eye(3, dtype=np.float64)

    grad_N_all, V_all = get_grad_N_cached(nodes, tet_to_node)

    rows_list, cols_list, vals_list = [], [], []
    for start in range(0, n_tets, chunk_size):
        end = min(start + chunk_size, n_tets)
        G = grad_N_all[start:end]                       # (m, 4, 3)
        V = V_all[start:end]                            # (m,)

        # Three additive terms (m, 4, 3, 4, 3); finally scale by V
        if use_layered:
            lam_c = lam_per_cell[start:end][:, None, None, None, None]
            mu_c = mu_per_cell[start:end][:, None, None, None, None]
            T1 = lam_c * np.einsum("nai,nbj->naibj", G, G)
            T2 = mu_c * np.einsum("naj,nbi->naibj", G, G)
            dot = np.einsum("nak,nbk->nab", G, G)        # (m, 4, 4)
            T3 = mu_c * np.einsum("nab,ij->naibj", dot, delta)
        else:
            T1 = lam_scalar * np.einsum("nai,nbj->naibj", G, G)
            T2 = mu_scalar * np.einsum("naj,nbi->naibj", G, G)
            dot = np.einsum("nak,nbk->nab", G, G)        # (m, 4, 4)
            T3 = mu_scalar * np.einsum("nab,ij->naibj", dot, delta)
        K_e = (T1 + T2 + T3) * V[:, None, None, None, None]
        K_e = K_e.reshape(-1, 12, 12)                   # (m, 12, 12)

        # DOF indices per tet: 4 nodes × 3 dirs
        nodes_chunk = tet_to_node[start:end]            # (m, 4)
        dofs = (nodes_chunk[:, :, None] * 3
                + np.arange(3)).reshape(-1, 12)         # (m, 12)

        rows_list.append(np.repeat(dofs[:, :, None], 12, axis=2).ravel())
        cols_list.append(np.repeat(dofs[:, None, :], 12, axis=1).ravel())
        vals_list.append(K_e.ravel())

        if verbose and (start // chunk_size) % 4 == 0:
            print(f"    chunk {start}-{end} / {n_tets}")

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    # CSR constructor sums duplicate (row, col) entries automatically
    K = sp.csr_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    return K


def assemble_K_matrix(mesh: Mesh, params: MechParams,
                       use_split: bool = True,
                       *,
                       lam_per_cell: np.ndarray | None = None,
                       mu_per_cell: np.ndarray | None = None,
                       verbose: bool = False) -> sp.csr_matrix:
    """Wrapper: pick split (mech) or original nodes.

    lam_per_cell / mu_per_cell are per-tet arrays (length n_cells) that
    override the scalar MechParams when supplied.
    """
    if use_split:
        return assemble_K_matrix_from(
            mesh.nodes_mech, mesh.tet_to_node_mech,
            mesh.n_nodes_mech, params,
            lam_per_cell=lam_per_cell, mu_per_cell=mu_per_cell,
            verbose=verbose,
        )
    return assemble_K_matrix_from(
        mesh.nodes_orig, mesh.tet_to_node_orig,
        mesh.n_nodes_orig, params,
        lam_per_cell=lam_per_cell, mu_per_cell=mu_per_cell,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------

def find_dirichlet_dofs(mesh: Mesh, use_split: bool = True,
                         *,
                         layer_cfg: "LayerConfig | None" = None,
                         tol_frac: float = 1.0e-8,
                         verbose: bool = False) -> np.ndarray:
    """Dirichlet (u=0) DOFs for elasticity.

    Default (layer_cfg=None, v4 roller): u_x=0 on west, u_y=0 on south,
    u_z=0 on bottom (3-face roller, removes 6 RBM by symmetry).

    Layered/Option A (layer_cfg supplied): u_z=0 on bottom + per-pin
    DOFs from layer_cfg.bc.corner_pins. Each pin = nearest mech node to
    target xyz; user-specified DOFs zeroed. Returns may contain duplicates
    (e.g. bottom node also pinned in x/y) — harmless for apply_zero_dirichlet.
    """
    nodes = mesh.nodes_mech if use_split else mesh.nodes_orig
    bbox_min = nodes.min(axis=0)
    bbox_max = nodes.max(axis=0)
    tol = tol_frac * (bbox_max - bbox_min).max()

    if layer_cfg is None:
        west = np.where(nodes[:, 0] < bbox_min[0] + tol)[0]
        south = np.where(nodes[:, 1] < bbox_min[1] + tol)[0]
        bottom = np.where(nodes[:, 2] < bbox_min[2] + tol)[0]
        return np.concatenate([
            west * 3 + 0,
            south * 3 + 1,
            bottom * 3 + 2,
        ])

    bottom = np.where(nodes[:, 2] < bbox_min[2] + tol)[0]
    dofs = [bottom * 3 + 2]
    _comp_map = {"ux": 0, "uy": 1, "uz": 2}
    for pin in layer_cfg.corner_pin_specs():
        target = np.array(pin["location_xyz"], dtype=np.float64)
        d = np.linalg.norm(nodes - target[None, :], axis=1)
        node_id = int(np.argmin(d))
        if verbose:
            print(f"  pin {pin['fix']} @ {target.tolist()} → "
                  f"node {node_id} (dist {d[node_id]:.3f} m)")
        for comp in pin["fix"]:
            dofs.append(np.array([node_id * 3 + _comp_map[comp]], dtype=np.int64))
    return np.concatenate(dofs)


def assemble_traction_rhs(mesh: Mesh, params: MechParams,
                           use_split: bool = True,
                           *,
                           layer_cfg: "LayerConfig | None" = None,
                           tol_frac: float = 1.0e-8) -> np.ndarray:
    """Neumann traction RHS.

    Default (layer_cfg=None, v4 legacy):
        East (n=+x̂): t = -σ_x x̂; North (+ŷ): -σ_y ŷ; Top (+ẑ): -σ_v ẑ.
        West / South / Bottom are roller (handled in find_dirichlet_dofs).

    Layered/Option A (layer_cfg supplied):
        5-face Neumann. Each lateral face f at z = face_centers[f, 2]
        receives traction looked up per layer:
            ±X faces: t·n_out = -σ_h(z)   → DOF contribution -σ_h·A/3 on ux
            ±Y faces: t·n_out = -σ_H(z)   → -σ_H·A/3 on uy
        Top face (+ẑ): t·n_out = -σ_V_top → -σ_V·A/3 on uz.
        Bottom (-ẑ): roller (no traction here).

    Each face's contribution is A·t_i/3 per node (P1 linear).
    """
    n_dof = (mesh.n_nodes_mech if use_split else mesh.n_nodes_orig) * 3
    f = np.zeros(n_dof, dtype=np.float64)

    nodes = mesh.nodes_orig          # boundary node IDs are unsplit either way
    bbox_max = nodes.max(axis=0)
    bbox_min = nodes.min(axis=0)
    tol = tol_frac * (bbox_max - bbox_min).max()

    bdry = np.where(mesh.face_to_cells[:, 1] == -1)[0]
    fc = mesh.face_centers[bdry]
    on_west = fc[:, 0] < bbox_min[0] + tol
    on_east = fc[:, 0] > bbox_max[0] - tol
    on_south = fc[:, 1] < bbox_min[1] + tol
    on_north = fc[:, 1] > bbox_max[1] - tol
    on_top = fc[:, 2] > bbox_max[2] - tol

    n_bdry = len(bdry)
    if layer_cfg is None:
        # v4 legacy: 3-face traction. The traction component along the
        # OUTWARD normal is -σ; we pass +σ scalars and the assembly loop
        # multiplies by -1 below.
        groups = [
            (on_east, 0, np.full(n_bdry, params.sigma_x)),
            (on_north, 1, np.full(n_bdry, params.sigma_y)),
            (on_top, 2, np.full(n_bdry, params.sigma_v)),
        ]
    else:
        # Option A: 5-face layered Neumann.
        # Lateral σ values are POSITIVE magnitudes; loop applies the
        # outward-normal sign per face. West/South have outward normals
        # along -x̂/-ŷ → flip sign of σ so the t component (along that
        # cartesian direction) is +σ (i.e. compresses inward).
        sig_h_face = layer_cfg.per_cell("sigma_h_Pa", fc[:, 2])
        sig_H_face = layer_cfg.per_cell("sigma_H_Pa", fc[:, 2])
        sig_V_top = layer_cfg.sigma_V_top_Pa
        groups = [
            (on_east, 0, sig_h_face),               # t_x = -σ_h
            (on_west, 0, -sig_h_face),              # t_x = +σ_h
            (on_north, 1, sig_H_face),              # t_y = -σ_H
            (on_south, 1, -sig_H_face),             # t_y = +σ_H
            (on_top, 2, np.full(n_bdry, sig_V_top)),  # t_z = -σ_V_top
        ]

    for mask, comp, sig in groups:
        ids = bdry[mask]
        if len(ids) == 0:
            continue
        areas = mesh.face_areas[ids]
        face_nodes = mesh.face_to_nodes[ids]
        if use_split:
            from mesh_tools import trace_from_cells
            face_nodes = trace_from_cells(face_nodes, mesh.face_to_cells[ids, 0],
                                          mesh.tet_to_node_orig, mesh.tet_to_node_mech)
        sig_loc = sig[mask]
        # Boundary nodes are never split → orig id == mech id
        contribs = -sig_loc * areas / 3.0
        for i in range(3):
            dofs_i = face_nodes[:, i] * 3 + comp
            np.add.at(f, dofs_i, contribs)
    return f


def apply_zero_dirichlet(K: sp.csr_matrix, b: np.ndarray,
                          fixed_dofs: np.ndarray):
    """Reduce system by removing zero-Dirichlet rows/cols (symmetric).

    Returns (K_red, b_red, free_mask).
    """
    n_dof = K.shape[0]
    free = np.ones(n_dof, dtype=bool)
    free[fixed_dofs] = False
    K_red = K[free][:, free]
    b_red = b[free]
    return K_red, b_red, free


def extend_solution(u_red: np.ndarray, free: np.ndarray) -> np.ndarray:
    u = np.zeros(free.size, dtype=np.float64)
    u[free] = u_red
    return u


# ---------------------------------------------------------------------------
# Strain / stress recovery (constant per tet, Voigt convention)
# ---------------------------------------------------------------------------

def compute_strain_per_tet(mesh: Mesh, u: np.ndarray,
                            use_split: bool = True) -> np.ndarray:
    """ε_K = sym(∇u)|_K per tet, returned in Voigt (xx, yy, zz, γ_xy, γ_yz, γ_xz)
    with engineering shear strains.

    v4: uses cached grad_N (first call ~5 s, subsequent calls ~0.2 s).
    """
    if use_split:
        nodes = mesh.nodes_mech
        tet_to_node = mesh.tet_to_node_mech
    else:
        nodes = mesh.nodes_orig
        tet_to_node = mesh.tet_to_node_orig
    grad_N, _ = get_grad_N_cached(nodes, tet_to_node)

    u_per_tet = u.reshape(-1, 3)[tet_to_node]           # (n_tets, 4, 3)
    # ∂u_i/∂x_j = Σ_a (∂N_a/∂x_j) u_{a,i}
    grad_u = np.einsum("naj,nai->nij", grad_N, u_per_tet)
    eps = 0.5 * (grad_u + grad_u.transpose(0, 2, 1))    # symmetric

    n = eps.shape[0]
    voigt = np.empty((n, 6))
    voigt[:, 0] = eps[:, 0, 0]
    voigt[:, 1] = eps[:, 1, 1]
    voigt[:, 2] = eps[:, 2, 2]
    voigt[:, 3] = 2.0 * eps[:, 0, 1]
    voigt[:, 4] = 2.0 * eps[:, 1, 2]
    voigt[:, 5] = 2.0 * eps[:, 0, 2]
    return voigt


def _stress_from_strain_layered(eps: np.ndarray, lam_pc: np.ndarray,
                                  mu_pc: np.ndarray) -> np.ndarray:
    """Apply per-cell isotropic Hooke's law to a (n_tet, 6) Voigt strain.

    σ_xx = (λ+2μ)·ε_xx + λ·(ε_yy + ε_zz)
    σ_yy, σ_zz analogous; σ_xy = μ·γ_xy etc. (γ = 2ε, engineering shear).
    """
    sigma = np.empty_like(eps)
    tr = eps[:, 0] + eps[:, 1] + eps[:, 2]
    lam_tr = lam_pc * tr
    two_mu = 2.0 * mu_pc
    sigma[:, 0] = lam_tr + two_mu * eps[:, 0]
    sigma[:, 1] = lam_tr + two_mu * eps[:, 1]
    sigma[:, 2] = lam_tr + two_mu * eps[:, 2]
    sigma[:, 3] = mu_pc * eps[:, 3]
    sigma[:, 4] = mu_pc * eps[:, 4]
    sigma[:, 5] = mu_pc * eps[:, 5]
    return sigma


def compute_stress_per_tet(mesh: Mesh, u: np.ndarray, params: MechParams,
                            use_split: bool = True,
                            *,
                            lam_per_cell: np.ndarray | None = None,
                            mu_per_cell: np.ndarray | None = None) -> np.ndarray:
    """Recover σ = D·ε per tet (Voigt). If lam/mu_per_cell are supplied,
    they override the scalar MechParams (matches layered K assembly)."""
    eps = compute_strain_per_tet(mesh, u, use_split=use_split)
    if lam_per_cell is not None and mu_per_cell is not None:
        return _stress_from_strain_layered(eps, lam_per_cell, mu_per_cell)
    return eps @ params.D_voigt.T   # D is symmetric so D.T == D


def compute_strain_stress_per_tet(mesh: Mesh, u: np.ndarray, params: MechParams,
                                     use_split: bool = True,
                                     *,
                                     lam_per_cell: np.ndarray | None = None,
                                     mu_per_cell: np.ndarray | None = None):
    """v4 one-pass strain + stress (only one grad_N lookup, one einsum).

    With lam/mu_per_cell, uses per-cell Hooke's law (layered)."""
    eps = compute_strain_per_tet(mesh, u, use_split=use_split)
    if lam_per_cell is not None and mu_per_cell is not None:
        sigma = _stress_from_strain_layered(eps, lam_per_cell, mu_per_cell)
    else:
        sigma = eps @ params.D_voigt.T
    return eps, sigma


# ---------------------------------------------------------------------------
# Validation (milestone 4: pure mechanics on unsplit mesh, no Biot)
# ---------------------------------------------------------------------------

def _solve(M: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    if _HAS_PARDISO:
        # mtype=11 (general nonsymmetric) takes the full matrix; mtype=2 (SPD)
        # would be faster but needs upper-triangle-only CSR.
        solver = pypardiso.PyPardisoSolver(mtype=11)
        solver.factorize(M)
        return solver.solve(M, b)
    return sp.linalg.spsolve(M.tocsc(), b)


def validate_patch_test(mesh: Mesh, params: MechParams):
    """Milestone 4 patch test: roller + traction on unsplit mesh → recover
    constant stress σ = diag(-σ_x, -σ_y, -σ_v)."""
    print(f"\n=== validate patch test (use_split=False, no fracture springs) ===")
    print(f"  E_d={params.E_d/1e9} GPa, ν_d={params.nu_d}, "
          f"σ_x={params.sigma_x/1e6} MPa, σ_y={params.sigma_y/1e6} MPa, "
          f"σ_v={params.sigma_v/1e6} MPa")

    t0 = time()
    K = assemble_K_matrix(mesh, params, use_split=False, verbose=False)
    print(f"  assemble K (orig, {K.shape[0]} DOF, nnz={K.nnz}): {time()-t0:.1f}s")

    # Symmetry check
    sym_rel = abs(K - K.T).max() / abs(K).max()
    print(f"  symmetry  |K-Kᵀ|/|K| = {sym_rel:.2e}")
    assert sym_rel < 1e-12

    f = assemble_traction_rhs(mesh, params, use_split=False)
    fixed = find_dirichlet_dofs(mesh, use_split=False)
    print(f"  fixed DOFs (roller): {len(fixed)} of {K.shape[0]}")

    K_red, b_red, free = apply_zero_dirichlet(K, f, fixed)
    t0 = time()
    u_red = _solve(K_red, b_red)
    print(f"  solve K_red ({K_red.shape[0]} DOF): {time()-t0:.1f}s")
    u = extend_solution(u_red, free)

    # Residual
    r = K @ u - f
    r_free = r[free]
    rel = np.linalg.norm(r_free) / max(np.linalg.norm(f[free]), 1.0)
    print(f"  solver residual ‖Ku−f‖_free / ‖f‖ = {rel:.2e}")

    # Stress recovery
    sigma = compute_stress_per_tet(mesh, u, params, use_split=False)
    # Average σ over interior tets (avoid boundary effects by using middle 80%)
    cc = mesh.cell_centers
    bbox_min = cc.min(axis=0); bbox_max = cc.max(axis=0)
    margin = 0.1 * (bbox_max - bbox_min)
    interior = (
        (cc[:, 0] > bbox_min[0] + margin[0]) &
        (cc[:, 0] < bbox_max[0] - margin[0]) &
        (cc[:, 1] > bbox_min[1] + margin[1]) &
        (cc[:, 1] < bbox_max[1] - margin[1]) &
        (cc[:, 2] > bbox_min[2] + margin[2]) &
        (cc[:, 2] < bbox_max[2] - margin[2])
    )
    s_int = sigma[interior]
    print(f"  interior tets: {interior.sum()} (10% margin per axis)")
    print(f"  σ_xx: mean={s_int[:, 0].mean()/1e6:+.4f} MPa "
          f"(target {-params.sigma_x/1e6:+.4f}), "
          f"std={s_int[:, 0].std()/1e6:.4e}")
    print(f"  σ_yy: mean={s_int[:, 1].mean()/1e6:+.4f} MPa "
          f"(target {-params.sigma_y/1e6:+.4f}), "
          f"std={s_int[:, 1].std()/1e6:.4e}")
    print(f"  σ_zz: mean={s_int[:, 2].mean()/1e6:+.4f} MPa "
          f"(target {-params.sigma_v/1e6:+.4f}), "
          f"std={s_int[:, 2].std()/1e6:.4e}")
    print(f"  σ_xy: mean={s_int[:, 3].mean()/1e6:+.6f} MPa "
          f"(target +0.0), max={abs(s_int[:, 3]).max()/1e6:.4e}")
    print(f"  σ_yz: mean={s_int[:, 4].mean()/1e6:+.6f} MPa, "
          f"max={abs(s_int[:, 4]).max()/1e6:.4e}")
    print(f"  σ_xz: mean={s_int[:, 5].mean()/1e6:+.6f} MPa, "
          f"max={abs(s_int[:, 5]).max()/1e6:.4e}")

    # Patch test pass criterion: ‖σ - σ_target‖_∞ < 1% of σ scale
    s_target = np.array([-params.sigma_x, -params.sigma_y, -params.sigma_v,
                         0, 0, 0])
    scale = max(params.sigma_v, params.sigma_x, params.sigma_y)
    err = np.abs(s_int - s_target[None, :]).max()
    rel_err = err / scale
    print(f"  max abs stress error: {err/1e6:.3e} MPa "
          f"(rel {rel_err:.2e}; pass < 1%)")

    # Displacement range (sanity)
    u_arr = u.reshape(-1, 3)
    print(f"  u_x range: [{u_arr[:, 0].min()*1e3:+.3f}, "
          f"{u_arr[:, 0].max()*1e3:+.3f}] mm")
    print(f"  u_y range: [{u_arr[:, 1].min()*1e3:+.3f}, "
          f"{u_arr[:, 1].max()*1e3:+.3f}] mm")
    print(f"  u_z range: [{u_arr[:, 2].min()*1e3:+.3f}, "
          f"{u_arr[:, 2].max()*1e3:+.3f}] mm")

    return rel_err < 1e-2, u, sigma


# ---------------------------------------------------------------------------
# Entry point — milestone 4 (pure mechanics) smoke test
# ---------------------------------------------------------------------------

def main():
    print(f"loading {PKL.name} ...")
    with open(PKL, "rb") as f:
        mesh: Mesh = pickle.load(f)
    print(f"  {mesh.n_cells} tets, {mesh.n_nodes_orig} orig nodes, "
          f"{mesh.n_nodes_mech} mech nodes")

    params = MechParams()
    print(f"  λ = {params.lambda_/1e9:.2f} GPa, "
          f"μ = {params.mu_lame/1e9:.2f} GPa, "
          f"K_dr = {params.K_dr/1e9:.2f} GPa")

    # Patch test (unsplit mesh, no fracture springs needed)
    ok, u, sigma = validate_patch_test(mesh, params)
    print(f"\n  PATCH TEST: {'PASS' if ok else 'FAIL'}")

    # Build the split-mesh K too, as a smoke test (would be rank-deficient
    # without fracture springs; just confirm assembly succeeds)
    print(f"\n=== assembling K on split mesh (HM-ready, would need K_frac) ===")
    t0 = time()
    K_split = assemble_K_matrix(mesh, params, use_split=True, verbose=True)
    print(f"  assemble K_split ({K_split.shape[0]} DOF, nnz={K_split.nnz}): "
          f"{time()-t0:.1f}s")
    sym_rel = abs(K_split - K_split.T).max() / abs(K_split).max()
    print(f"  symmetry  |K-Kᵀ|/|K| = {sym_rel:.2e}")
    diag_min = K_split.diagonal().min()
    print(f"  diag min = {diag_min:.3e} (will be 0 at boundary nodes of "
          f"fractures until K_frac is added)")


if __name__ == "__main__":
    main()
