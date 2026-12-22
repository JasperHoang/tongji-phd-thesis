"""V5 fracture springs, effective-stress aperture and whole-surface collectors.

The V5 P1 spring integration and constitutive equations are retained. Plastic
trial forces use the corrected, committed-history-consistent sign. There is
no independently prescribed fracture pressure or fracture pore inventory.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from fracture_contact import FractureContact, ContactParams, ContactTrial
from elasticity_fem import (MechParams, assemble_K_matrix, assemble_traction_rhs,
                            find_dirichlet_dofs, compute_stress_per_tet)
from biot_coupling import assemble_B
from numerics import StepRejected, solve_sparse


def fracture_permeability(aperture: np.ndarray) -> np.ndarray:
    b = np.asarray(aperture, dtype=float)
    if not np.isfinite(b).all() or (b <= 0).any():
        raise ValueError("Fracture aperture must be finite and positive")
    return b*b/12.


def update_aperture(initial, normal_jump, initial_jump, fracture_pressure,
                    initial_pressure, slip_distance, *, mode="effective_stress",
                    K_n=1e10, K_n_h=1e9, alpha_f=1., psi=0.,
                    minimum=5e-4, maximum=.05):
    """V5 solver.py:572-605, with tension-positive effective normal stress."""
    du = normal_jump-initial_jump
    if mode == "effective_stress":
        change = (K_n*du+alpha_f*(fracture_pressure-initial_pressure))/K_n_h
    elif mode == "geometric":
        change = du
    else:
        raise ValueError(f"Unknown V5 aperture mode: {mode}")
    return np.clip(initial+change+np.tan(psi)*slip_distance, minimum, maximum)


def p1_spring_matrix(mesh, params: ContactParams) -> sp.csr_matrix:
    """Exact V5 A/12 [[2,1,1],[1,2,1],[1,1,2]] triangle integration."""
    n = mesh.tri_normals
    nn = np.einsum('ni,nj->nij', n, n)
    stiffness = params.K_n*nn+params.K_s*(np.eye(3)[None]-nn)
    mass = mesh.tri_areas[:, None, None]*(np.ones((3, 3))+np.eye(3))[None]/12.
    sign = np.array([[1., -1.], [-1., 1.]])
    local = np.einsum('xy,tab,tij->txaiybj', sign, mass, stiffness).reshape(-1, 18, 18)
    nodes = np.c_[mesh.tri_plus_mech_nodes, mesh.tri_minus_mech_nodes]
    dofs = (nodes[:, :, None]*3+np.arange(3)).reshape(-1, 18)
    rows = np.broadcast_to(dofs[:, :, None], local.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], local.shape).ravel()
    return sp.csr_matrix((local.ravel(), (rows, cols)),
                         shape=(3*mesh.n_nodes_mech, 3*mesh.n_nodes_mech))


class V5FractureContact(FractureContact):
    def __init__(self, mesh, params, alpha_f=1.):
        super().__init__(mesh, params)
        self.alpha_f = float(alpha_f)
        self.un0 = np.zeros(mesh.n_tris)
        self.ut0 = np.zeros((mesh.n_tris, 3))
        self.sigma_n0 = np.zeros(mesh.n_tris)

    def jumps(self, u):
        jump = (self.J @ u).reshape(-1, 3)
        un = np.einsum('ni,ni->n', jump, self.mesh.tri_normals)
        return un, jump-un[:, None]*self.mesh.tri_normals

    def trial(self, u, committed_slip, fracture_pressure=None):
        p = self.params
        un, ut = self.jumps(u)
        pf = np.zeros_like(un) if fracture_pressure is None else fracture_pressure
        normal = self.sigma_n0+p.K_n*(un-self.un0)
        effective = normal+self.alpha_f*pf
        tau_trial = p.K_s*(ut-self.ut0-committed_slip)
        # Keep the explicit in-plane projection used in V5 return_mapping.
        tau_trial -= np.einsum('ni,ni->n', tau_trial, self.mesh.tri_normals)[:, None]*self.mesh.tri_normals
        norm = np.linalg.norm(tau_trial, axis=1)
        limit = p.friction*np.maximum(-effective, 0.)
        sliding = (norm > limit+1e-12) & p.plasticity
        scale = np.ones_like(norm)
        scale[sliding] = limit[sliding]/norm[sliding]
        tau = tau_trial*scale[:, None]
        slip = (tau_trial-tau)/p.K_s
        n = self.mesh.tri_normals
        tangent = p.K_n*np.einsum('ni,nj->nij', n, n)
        tangent += p.K_s*self.P*(~sliding)[:, None, None]
        direction = tau_trial/np.maximum(norm[:, None], 1e-300)
        projected = self.P-np.einsum('ni,nj->nij', direction, direction)
        ratio = np.divide(p.K_s*limit, norm, out=np.zeros_like(norm), where=sliding)
        derivative = ratio[:, None, None]*projected
        derivative -= (p.friction*p.K_n*(effective < 0))[:, None, None]*np.einsum('ni,nj->nij', direction, n)
        tangent += derivative*sliding[:, None, None]
        return ContactTrial(normal[:, None]*n+tau, normal, tau, slip, tangent,
                            sliding, effective >= 0, np.einsum('ni,ni->n', tau, slip))


@dataclass
class MechanicalSolution:
    u: np.ndarray
    contact: ContactTrial
    residual: float
    iterations: int


class V5Mechanics:
    """V5 linear normal/shear springs with conservative plastic return mapping."""
    def __init__(self, mesh, materials, cfg, contact_params, alpha_f=1.):
        self.mesh, self.materials = mesh, materials
        self.mp = MechParams(E_d=float(materials.E.mean()), nu_d=float(materials.nu.mean()))
        self.K_matrix = assemble_K_matrix(mesh, self.mp, use_split=True,
                                          lam_per_cell=materials.lame_lambda,
                                          mu_per_cell=materials.lame_mu)
        self.contact = V5FractureContact(mesh, contact_params, alpha_f)
        self.K_fracture = p1_spring_matrix(mesh, contact_params)
        self.K_total = (self.K_matrix+self.K_fracture).tocsr()
        self.B = assemble_B(mesh)
        self.traction = assemble_traction_rhs(mesh, self.mp, layer_cfg=cfg)
        self.free = np.ones(mesh.n_nodes_mech*3, dtype=bool)
        self.free[find_dirichlet_dofs(mesh, layer_cfg=cfg)] = False
        n = mesh.tri_normals
        elastic = contact_params.K_n*np.einsum('ni,nj->nij', n, n)+contact_params.K_s*self.contact.P
        empty = np.zeros((mesh.n_tris, 3))
        trial = ContactTrial(empty, np.zeros(mesh.n_tris), empty, empty, elastic,
                             np.zeros(mesh.n_tris, bool), np.zeros(mesh.n_tris, bool), np.zeros(mesh.n_tris))
        self.centroid_elastic = self.contact.stiffness(trial)

    def rhs(self, matrix_pressure, fracture_pressure=None):
        # V5 has a matrix Biot load. It does not add the former V6 G.T @ pf.
        return self.traction+self.B.T @ (self.materials.alpha*matrix_pressure)

    def initialize(self, p0, tol=1e-9):
        p = np.full(self.mesh.n_cells, p0)
        rhs = self.rhs(p)
        u = np.zeros(self.mesh.n_nodes_mech*3)
        u[self.free] = solve_sparse(self.K_total[self.free][:, self.free], rhs[self.free])
        un, ut = self.contact.jumps(u)
        self.contact.un0, self.contact.ut0 = un.copy(), ut.copy()
        stress = compute_stress_per_tet(self.mesh, u, self.mp, use_split=True,
                                        lam_per_cell=self.materials.lame_lambda,
                                        mu_per_cell=self.materials.lame_mu)
        stress[:, :3] -= (self.materials.alpha*p)[:, None]
        s = .5*(stress[self.mesh.tri_plus_cell]+stress[self.mesh.tri_minus_cell])
        nx, ny, nz = self.mesh.tri_normals.T
        self.contact.sigma_n0 = (s[:, 0]*nx*nx+s[:, 1]*ny*ny+s[:, 2]*nz*nz
                                 +2*s[:, 3]*nx*ny+2*s[:, 4]*ny*nz+2*s[:, 5]*nx*nz)
        _, trial, residual = self.residual(u, p, np.full(self.mesh.n_tris, p0), np.zeros_like(ut))
        if residual > tol:
            raise StepRejected(f"V5-reference initialization residual {residual:.3e}")
        return MechanicalSolution(u, trial, residual, 0)

    def residual(self, u, pressure, fracture_pressure, committed_slip):
        trial = self.contact.trial(u, committed_slip, fracture_pressure)
        plastic = self.contact.params.K_s*(committed_slip+trial.slip_delta)
        correction = self.contact.J.T @ (self.mesh.tri_areas[:, None]*plastic).ravel()
        rhs = self.rhs(pressure)
        r = self.K_total @ u-correction-rhs
        relative = float(np.linalg.norm(r[self.free])/max(np.linalg.norm(rhs[self.free]), 1.))
        return r, trial, relative

    def solve(self, pressure, fracture_pressure, committed_slip, initial_u,
              tol=1e-9, max_iter=40):
        u = initial_u.copy()
        u[~self.free] = 0.
        for iteration in range(max_iter+1):
            r, trial, relative = self.residual(u, pressure, fracture_pressure, committed_slip)
            if relative <= tol:
                if np.min(trial.dissipation, initial=0.) < -1e-9:
                    raise StepRejected("Negative V5 friction dissipation")
                return MechanicalSolution(u, trial, relative, iteration)
            if iteration == max_iter:
                break
            tangent = self.K_total
            if trial.sliding.any():
                tangent = tangent+self.contact.stiffness(trial)-self.centroid_elastic
            du = np.zeros_like(u)
            du[self.free] = solve_sparse(tangent[self.free][:, self.free], -r[self.free])
            for exponent in range(16):
                step = 2.**(-exponent)
                candidate = u+step*du
                next_relative = self.residual(candidate, pressure, fracture_pressure, committed_slip)[2]
                if next_relative < relative*(1-1e-4*step) or next_relative <= tol:
                    u = candidate
                    break
            else:
                raise StepRejected(f"V5 spring/friction line search failed: {relative:.3e}")
        raise StepRejected(f"V5 spring/friction iteration limit: {relative:.3e}")
