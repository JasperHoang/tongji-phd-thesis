"""Shared jump/tangent operators and historical centroid contact helper.

This is a compression-only proppant/rough-interface penalty model, not an
exact hard-contact nonpenetration constraint. The active V6 entry uses
V5FractureContact in v5_fracture.py, which overrides this historical law.
Tension is positive. The same
jump operator, quadrature and trial traction define residual and tangent.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class ContactParams:
    K_n: float = 1e10
    K_s: float = 5e9
    friction: float = .5
    plasticity: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite([self.K_n, self.K_s, self.friction]).all():
            raise ValueError("Nonfinite contact parameters")
        if self.K_n <= 0 or self.K_s <= 0 or self.friction < 0:
            raise ValueError("Positive stiffness and nonnegative friction required")


@dataclass
class ContactTrial:
    traction: np.ndarray
    normal: np.ndarray
    shear: np.ndarray
    slip_delta: np.ndarray
    tangent: np.ndarray
    sliding: np.ndarray
    open: np.ndarray
    dissipation: np.ndarray


class FractureContact:
    def __init__(self, mesh, params: ContactParams):
        self.mesh = mesh
        self.params = params
        nt = mesh.n_tris
        rows = np.repeat(np.arange(nt), 6)
        cols = np.concatenate((mesh.tri_plus_mech_nodes, mesh.tri_minus_mech_nodes), axis=1).ravel()
        values = np.tile([1/3]*3+[-1/3]*3, nt)
        scalar_jump = sp.csr_matrix((values, (rows, cols)), shape=(nt, mesh.n_nodes_mech))
        self.J = sp.kron(scalar_jump, sp.eye(3), format="csr")
        project_normal = sp.csr_matrix((mesh.tri_normals.ravel(),
                             (np.repeat(np.arange(nt), 3), np.arange(nt*3))), shape=(nt, nt*3))
        self.G = sp.diags(mesh.tri_areas) @ project_normal @ self.J
        self.P = np.eye(3)[None] - np.einsum("ni,nj->nij", mesh.tri_normals, mesh.tri_normals)

    def trial(self, u: np.ndarray, committed_slip: np.ndarray) -> ContactTrial:
        p = self.params
        n = self.mesh.tri_normals
        jump = (self.J @ u).reshape(-1, 3)
        un = np.einsum("ni,ni->n", jump, n)
        ut = jump-un[:, None]*n
        tn = np.minimum(p.K_n*un, 0)
        is_open = un > 0
        tau_trial = p.K_s*np.einsum("nij,nj->ni", self.P, ut-committed_slip)
        norm = np.linalg.norm(tau_trial, axis=1)
        limit = -p.friction*tn
        sliding = (norm > limit+1e-9) & p.plasticity
        sliding |= is_open & (norm > 0)
        scale = np.ones_like(norm)
        scale[sliding] = limit[sliding]/np.maximum(norm[sliding], 1e-300)
        scale[is_open] = 0
        tau = tau_trial*scale[:, None]
        slip = (tau_trial-tau)/p.K_s
        normal_tangent = p.K_n*(~is_open)
        tangent = normal_tangent[:, None, None]*np.einsum("ni,nj->nij", n, n)
        tangent += p.K_s*self.P*(~(sliding | is_open))[:, None, None]
        sliding_closed = sliding & ~is_open
        direction = tau_trial/np.maximum(norm[:, None], 1e-300)
        dd = np.einsum("ni,nj->nij", direction, direction)
        slip_tangent = (p.K_s*limit/np.maximum(norm, 1e-300))[:, None, None]*(self.P-dd)
        slip_tangent -= (p.friction*normal_tangent)[:, None, None]*np.einsum("ni,nj->nij", direction, n)
        tangent += sliding_closed[:, None, None]*slip_tangent
        return ContactTrial(tn[:, None]*n+tau, tn, tau, slip, tangent,
                             sliding, is_open, np.einsum("ni,ni->n", tau, slip))

    def force(self, trial: ContactTrial) -> np.ndarray:
        return self.J.T @ (self.mesh.tri_areas[:, None]*trial.traction).ravel()

    def stiffness(self, trial: ContactTrial) -> sp.csr_matrix:
        nt = self.mesh.n_tris
        ids = np.arange(nt*3).reshape(-1, 3)
        rows = np.repeat(ids[:, :, None], 3, axis=2).ravel()
        cols = np.repeat(ids[:, None, :], 3, axis=1).ravel()
        values = (self.mesh.tri_areas[:, None, None]*trial.tangent).ravel()
        local = sp.csr_matrix((values, (rows, cols)), shape=(nt*3, nt*3))
        return (self.J.T @ local @ self.J).tocsr()
