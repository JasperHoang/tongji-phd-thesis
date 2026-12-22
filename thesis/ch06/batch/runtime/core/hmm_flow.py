"""HMM background operator and historical full-surface-pressure helper.

For each cell N_f=area_f*n_f, D_f=x_f-x_K, R=I-D*N.T/V.
A=N*K*N.T/V + R.T*diag(area*n.K.n/d)*R, q=A*(p_K-p_faces).
N.T*D=V*I and R*D=0 give exact affine Darcy flux for constant SPD K.
Each intact internal face has one conserved flux. Fracture faces are
prescribed pressure surfaces only in the historical MixedDimGrid helper.
The active V6 solver uses V5FractureGrid from fracture_flow.py, overriding
fracture connections, pressure conditions, collectors and phase fluxes.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from phase_inventory import densities
from relperm import fw


def local_hmm_matrix(volume: np.ndarray, displacement: np.ndarray,
                     area: np.ndarray, normal: np.ndarray,
                     permeability: np.ndarray) -> np.ndarray:
    N = area[:, :, None]*normal
    d = np.einsum("nfi,nfi->nf", displacement, normal)
    if (d <= 0).any():
        raise ValueError("HMM cell centers must lie strictly inside their cells")
    consistency = np.einsum("nfi,nij,ngj->nfg", N, permeability, N)/volume[:, None, None]
    R = np.eye(4)[None] - np.einsum("nfi,ngi->nfg", displacement, N)/volume[:, None, None]
    kn = np.einsum("nfi,nij,nfj->nf", normal, permeability, normal)
    stabilization = np.einsum("nfg,nf,nfh->ngh", R, area*kn/d, R)
    return consistency + stabilization


@dataclass
class PhaseFluxes:
    matrix_water_out: np.ndarray
    matrix_oil_out: np.ndarray
    fracture_water_in: np.ndarray
    fracture_oil_in: np.ndarray
    outer_water_out: float
    outer_oil_out: float
    local_total_flux: np.ndarray


class MixedDimGrid:
    """Background HMM implementation with the historical V6 surface boundary.

    Its old fracture-pressure boundary remains for historical regression.
    Current run.py does not instantiate this class directly; V5FractureGrid
    replaces those conditions with the V5 cross-face law and distributed WI.
    """
    def __init__(self, mesh, materials, outer_boundary: str = "pressure"):
        if outer_boundary not in ("pressure", "sealed"):
            raise ValueError("outer_boundary must be pressure or sealed")
        self.outer_boundary = outer_boundary
        self.mesh = mesh
        n, nf = mesh.n_cells, mesh.n_faces
        self.size = n+nf
        cf = np.empty((n, 4), dtype=np.int64)
        counts = np.zeros(n, dtype=np.int64)
        self.face_slots = np.full((nf, 2), -1, dtype=np.int64)
        for side in range(2):
            valid = np.flatnonzero(mesh.face_to_cells[:, side] >= 0)
            for face in valid:
                c = mesh.face_to_cells[face, side]
                slot = counts[c]
                if slot >= 4:
                    raise ValueError("Non-tetrahedral face topology")
                cf[c, slot] = face
                self.face_slots[face, side] = slot
                counts[c] += 1
        if not (counts == 4).all():
            raise ValueError("Each tetrahedron must have four faces")
        self.cell_faces = cf
        signs = np.where(mesh.face_to_cells[cf, 0] == np.arange(n)[:, None], 1., -1.)
        normal = signs[:, :, None]*mesh.face_normals[cf]
        D = mesh.face_centers[cf]-mesh.cell_centers[:, None]
        self.local_A = local_hmm_matrix(mesh.cell_volumes, D, mesh.face_areas[cf],
                                         normal, materials.permeability_tensor)
        dofs = np.column_stack((np.arange(n), n+cf))
        self.rows = np.repeat(dofs[:, :, None], 5, axis=2).ravel()
        self.cols = np.repeat(dofs[:, None, :], 5, axis=1).ravel()
        self.base = np.empty((n, 5, 5))
        self.base[:, 1:, 1:] = self.local_A
        self.base[:, 0, 1:] = -self.local_A.sum(axis=1)
        self.base[:, 1:, 0] = -self.local_A.sum(axis=2)
        self.base[:, 0, 0] = self.local_A.sum(axis=(1, 2))
        self.outer = np.flatnonzero(mesh.face_to_cells[:, 1] < 0)
        self.internal = np.flatnonzero((mesh.face_to_cells[:, 1] >= 0) & ~mesh.face_is_fracture)
        self.dirichlet_faces = mesh.tri_to_face.copy()
        if outer_boundary == "pressure":
            self.dirichlet_faces = np.unique(np.r_[self.dirichlet_faces, self.outer])
        self.sealed_faces = self.outer if outer_boundary == "sealed" else np.empty(0, dtype=np.int64)
        self.free = np.ones(self.size, dtype=bool)
        self.free[n+self.dirichlet_faces] = False

    def set_pressure_boundaries(self, p_all: np.ndarray, outer_p: float,
                                fracture_p: np.ndarray) -> None:
        n = self.mesh.n_cells
        p_all[n+self.dirichlet_faces] = outer_p
        p_all[n+self.mesh.tri_to_face] = fracture_p

    def assemble(self, mobility: np.ndarray) -> sp.csr_matrix:
        values = (self.base*mobility[:, None, None]).ravel()
        return sp.csr_matrix((values, (self.rows, self.cols)), shape=(self.size, self.size))

    def local_flux(self, pressure: np.ndarray, mobility: np.ndarray,
                    *, enforce_conservation: bool = True) -> np.ndarray:
        m = self.mesh
        delta = pressure[:m.n_cells, None]-pressure[m.n_cells+self.cell_faces]
        q = mobility[:, None]*np.einsum("nij,nj->ni", self.local_A, delta)
        if enforce_conservation:
            f = self.internal
            c0, c1 = m.face_to_cells[f].T
            s0, s1 = self.face_slots[f].T
            single = .5*(q[c0, s0]-q[c1, s1])
            q[c0, s0] = single
            q[c1, s1] = -single
            f = self.sealed_faces
            q[m.face_to_cells[f, 0], self.face_slots[f, 0]] = 0.
        return q

    def balance_residual(self, pressure: np.ndarray, mobility: np.ndarray) -> np.ndarray:
        """Evaluate cell and hybrid-face balance using pressure differences.

        This avoids multiplying nearly cancelling large absolute pressures
        by Laplacian entries, notably in the zero-driving-force test.
        """
        q = self.local_flux(pressure, mobility, enforce_conservation=False)
        result = np.zeros(self.size)
        result[:self.mesh.n_cells] = q.sum(axis=1)
        np.add.at(result, self.mesh.n_cells+self.cell_faces.ravel(), -q.ravel())
        return result

    def phase_fluxes(self, pressure: np.ndarray, sw: np.ndarray, sw_frac: np.ndarray,
                     mobility: np.ndarray, p_ref: float, rp, boundary_sw: float) -> PhaseFluxes:
        m = self.mesh
        q = self.local_flux(pressure, mobility)
        rw, ro = densities(pressure[:m.n_cells], p_ref, rp)
        rwf, rof = densities(pressure[m.n_cells+m.tri_to_face], p_ref, rp)
        qw = np.zeros_like(q)
        qo = np.zeros_like(q)
        # A single donor and a single signed phase flux per intact connection.
        f = self.internal
        c0, c1 = m.face_to_cells[f].T
        s0, s1 = self.face_slots[f].T
        qt = q[c0, s0]
        donor = np.where(qt >= 0, c0, c1)
        frac = fw(sw[donor], rp)
        water = qt*frac*rw[donor]
        oil = qt*(1-frac)*ro[donor]
        qw[c0, s0], qw[c1, s1] = water, -water
        qo[c0, s0], qo[c1, s1] = oil, -oil
        # Boundary inflow takes the actual exterior saturation and density.
        f = self.outer
        c = m.face_to_cells[f, 0]
        s = self.face_slots[f, 0]
        qt = q[c, s]
        brw, bro = densities(pressure[m.n_cells+f], p_ref, rp)
        frac = fw(np.where(qt >= 0, sw[c], boundary_sw), rp)
        qw[c, s] = qt*frac*np.where(qt >= 0, rw[c], brw)
        qo[c, s] = qt*(1-frac)*np.where(qt >= 0, ro[c], bro)
        outer_w, outer_o = float(qw[c, s].sum()), float(qo[c, s].sum())
        incoming_w = np.zeros(m.n_tris)
        incoming_o = np.zeros(m.n_tris)
        f = m.tri_to_face
        for side in range(2):
            c = m.face_to_cells[f, side]
            s = self.face_slots[f, side]
            qt = q[c, s]
            frac = fw(np.where(qt >= 0, sw[c], sw_frac), rp)
            qw[c, s] = qt*frac*np.where(qt >= 0, rw[c], rwf)
            qo[c, s] = qt*(1-frac)*np.where(qt >= 0, ro[c], rof)
            incoming_w += qw[c, s]
            incoming_o += qo[c, s]
        return PhaseFluxes(qw.sum(axis=1), qo.sum(axis=1), incoming_w, incoming_o,
                           outer_w, outer_o, q)
