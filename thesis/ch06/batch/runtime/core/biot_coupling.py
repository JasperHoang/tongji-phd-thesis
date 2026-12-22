"""biot_coupling.py — Biot coupling matrix B and fixed-stress coefficient.

MODEL.md §3.1, §6.2, §6.3, §6.6.

The B operator couples cell-centered pressure p (shape N_cells) to mech nodal
displacement u (shape 3·N_nodes_mech).  We store B with the cell volume already
baked in, so it slots directly into both the fluid time term (MODEL.md §6.6)
and the mechanics RHS (§6.3):

    B[K, 3a + i] := V_K · (∂N_a/∂x_i) |_K       a ∈ nodes(K), i ∈ {0,1,2}

Then
    (B u)_K = V_K · ∇·u |_K = V_K · ε_v,K        (volume-integrated vol. strain)
    (α·Bᵀ·p)[3a+i] = Σ_K α p_K · V_K · ∂N_a/∂x_i
                    = ∫_Ω α p · ∂N_a/∂x_i dV     ← FEM consistent Biot RHS

Fluid mass eq (per cell K, backward Euler, fixed-stress):
    V_K/Δt · (1/M + β_FS) (p^{k+1} - p^n)
      + α/Δt · ((Bu)^k - (Bu)^n)_K               ← V_K absorbed in B
      + Σ_f F_f^{k+1}
      = V_K · q_v + β_FS V_K/Δt · (p^k - p^n)

Mechanics weak form RHS:
    K · u = f_traction + α · Bᵀ · p + f_σ₀ + f_un₀ + f_ut₀+slip + f_Γ_plastic
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from mesh import Mesh
from elasticity_fem import MechParams, compute_grad_N_from, get_grad_N_cached


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class BiotParams:
    """Biot coefficients (MODEL.md §4).

    K_dr is the drained bulk modulus needed for β_FS = α² / K_dr.  Default
    20 GPa matches MechParams(E_d=30e9, ν_d=0.25)  → K_dr = E/(3(1−2ν)) = 20 GPa
    and α = 1 − K_dr/K_s = 1 − 20/100 = 0.8 self-consistent with c_s = 1e-11.

    Layered mode: pass alpha_per_cell / K_dr_per_cell (shape (n_cells,)).
    Properties `alpha_field` and `K_dr_field` return the per-cell array if
    present, else the scalar — call sites should use `*_field` to be
    layer-aware.
    """
    alpha: float = 0.8
    alpha_f: float = 1.0
    K_dr: float = 20.0e9

    # Optional per-cell overrides for layered mode.
    alpha_per_cell: np.ndarray | None = None
    K_dr_per_cell: np.ndarray | None = None

    @property
    def beta_FS(self) -> float:
        """Scalar fixed-stress coupling stabilizer α²/K_dr."""
        return self.alpha ** 2 / self.K_dr

    @property
    def beta_FS_per_cell(self) -> np.ndarray | None:
        """Per-cell β_FS = α_K² / K_dr_K when layered, else None."""
        if self.alpha_per_cell is None or self.K_dr_per_cell is None:
            return None
        return self.alpha_per_cell ** 2 / self.K_dr_per_cell

    @property
    def alpha_field(self):
        """Per-cell α array if layered, else scalar α. Use this in call sites
        that need to be agnostic about layered vs uniform mode."""
        return self.alpha if self.alpha_per_cell is None else self.alpha_per_cell

    @property
    def K_dr_field(self):
        """Per-cell K_dr array if layered, else scalar K_dr."""
        return self.K_dr if self.K_dr_per_cell is None else self.K_dr_per_cell

    @property
    def beta_FS_field(self):
        """Per-cell β_FS array if layered, else scalar β_FS."""
        pc = self.beta_FS_per_cell
        return self.beta_FS if pc is None else pc

    @classmethod
    def from_mech(cls, mp: MechParams, alpha: float = 0.8,
                  alpha_f: float = 1.0) -> "BiotParams":
        return cls(alpha=alpha, alpha_f=alpha_f, K_dr=mp.K_dr)

    @classmethod
    def from_layer_config(cls, layer_cfg, mesh,
                          alpha_f: float = 1.0) -> "BiotParams":
        """Build layered BiotParams from a LayerConfig and a Mesh.

        Scalar fields are set to per-layer means as fallback (used if a
        callsite still references bp.alpha / bp.K_dr instead of *_field).
        """
        z = mesh.cell_centers[:, 2]
        alpha_arr = layer_cfg.per_cell("alpha", z)
        K_dr_arr = layer_cfg.per_cell("K_dr_Pa", z)
        return cls(
            alpha=float(alpha_arr.mean()),
            alpha_f=alpha_f,
            K_dr=float(K_dr_arr.mean()),
            alpha_per_cell=alpha_arr,
            K_dr_per_cell=K_dr_arr,
        )


# ---------------------------------------------------------------------------
# B operator assembly  (N_cells × 3·N_nodes_mech)
# ---------------------------------------------------------------------------

def assemble_B_from(nodes: np.ndarray,
                     tet_to_node: np.ndarray,
                     n_nodes: int) -> sp.csr_matrix:
    """Volume-weighted divergence operator.

    B has 12 nonzeros per row (4 nodes × 3 dirs); CSR sums duplicates across
    tets that share a DOF.

    Returns
    -------
    B : (n_cells, 3·n_nodes) CSR
    """
    grad_N, V = get_grad_N_cached(nodes, tet_to_node)          # (Nt,4,3),(Nt,)
    n_tets = tet_to_node.shape[0]
    n_dof = 3 * n_nodes

    # Per tet: row K replicated 12 times, col = 3·node[a] + i
    rows = np.repeat(np.arange(n_tets, dtype=np.int64), 12)    # (12·Nt,)
    cols = (3 * tet_to_node[:, :, None] + np.arange(3)[None, None, :])
    cols = cols.reshape(-1).astype(np.int64)                   # (12·Nt,)
    vals = (V[:, None, None] * grad_N).reshape(-1)             # V_K · ∂N_a/∂x_i

    B = sp.csr_matrix((vals, (rows, cols)), shape=(n_tets, n_dof))
    return B


def assemble_B(mesh: Mesh, use_split: bool = True) -> sp.csr_matrix:
    """Wrapper: pick split (mech) or unsplit (orig) connectivity."""
    if use_split:
        return assemble_B_from(mesh.nodes_mech,
                                mesh.tet_to_node_mech,
                                mesh.n_nodes_mech)
    return assemble_B_from(mesh.nodes_orig,
                            mesh.tet_to_node_orig,
                            mesh.n_nodes_orig)


# ---------------------------------------------------------------------------
# Convenience helpers used by solver / geostatic
# ---------------------------------------------------------------------------

def biot_rhs_mech(B: sp.csr_matrix, p: np.ndarray, alpha) -> np.ndarray:
    """f_biot = Bᵀ · (α · p)   (length 3·N_nodes_mech).

    alpha may be a scalar (uniform Biot) or a (n_cells,) array (layered).
    The scalar branch keeps the original optimization (1 fewer elementwise
    multiply); arrays multiply per-cell before the matvec.
    """
    if np.ndim(alpha) == 0:
        return alpha * (B.T @ p)
    return B.T @ (alpha * p)


def biot_volstrain(B: sp.csr_matrix, u: np.ndarray,
                    cell_volumes: np.ndarray) -> np.ndarray:
    """ε_v per cell from u: (B u)_K = V_K · ε_v,K → divide by V_K."""
    return (B @ u) / cell_volumes
