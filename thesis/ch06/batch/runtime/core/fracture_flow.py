"""V5 cross-fracture TPFA law and distributed WI sinks on the V6 HMM matrix.

Fracture half-faces are locally eliminated at zero HMM half-flux, then replaced
once by the V5 A/d * b^2/12 connection. An auxiliary flux unknown expresses
that same equation without losing small pressure differences at kf/km~1e12.
The auxiliary variable occupies the former fracture face-pressure slot.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from hmm_flow import MixedDimGrid, PhaseFluxes
from phase_inventory import densities
from relperm import fw
from v5_fracture import fracture_permeability


@dataclass
class V5PhaseFluxes(PhaseFluxes):
    well_water_out: np.ndarray
    well_oil_out: np.ndarray
    well_total_out: np.ndarray
    well_water_per_fracture: np.ndarray
    well_oil_per_fracture: np.ndarray
    well_volume_per_fracture: np.ndarray
    well_water_volume_per_fracture: np.ndarray
    well_oil_volume_per_fracture: np.ndarray


class V5FractureGrid(MixedDimGrid):
    fracture_storage = False

    def __init__(self, mesh, materials, outer_boundary="pressure", *, p_wf=1e7,
                 WI_per_fracture=1e-12):
        super().__init__(mesh, materials, outer_boundary)
        self.p_wf = float(p_wf)
        self.frac_faces = mesh.tri_to_face
        self.frac_cells = mesh.face_to_cells[self.frac_faces]
        if (self.frac_cells < 0).any():
            raise ValueError("V5 fracture faces require two matrix sides")
        self.internal = np.flatnonzero(mesh.face_to_cells[:, 1] >= 0)
        self.dirichlet_faces = self.outer if outer_boundary == "pressure" else np.empty(0, dtype=int)
        self.free[:] = True
        self.free[mesh.n_cells+self.dirichlet_faces] = False
        self.is_pressure = np.ones(self.size, dtype=bool)
        self.is_pressure[mesh.n_cells+self.frac_faces] = False
        if len(self.frac_faces):
            c0, c1 = self.frac_cells.T
            s0, s1 = self.face_slots[self.frac_faces].T
            self.flux_scale = np.sqrt(self.local_A[c0, s0, s0]*self.local_A[c1, s1, s1])*1e3
        else:
            self.flux_scale = np.empty(0)
        # Schur-complement elimination keeps the remaining local HMM form SPD.
        masks = mesh.face_is_fracture[self.cell_faces]
        codes = masks @ (2**np.arange(4))
        for code in np.unique(codes):
            if code == 0:
                continue
            cells = np.flatnonzero(codes == code)
            gone = np.flatnonzero((code & (2**np.arange(4))) != 0)
            keep = np.setdiff1d(np.arange(4), gone)
            old = self.local_A[cells].copy()
            self.local_A[cells] = 0.
            if len(keep):
                gg = old[:, gone[:, None], gone]
                gk = old[:, gone[:, None], keep]
                kg = old[:, keep[:, None], gone]
                kk = old[:, keep[:, None], keep]-kg @ np.linalg.solve(gg, gk)
                self.local_A[cells[:, None, None], keep[None, :, None], keep[None, None, :]] = .5*(kk+kk.transpose(0, 2, 1))
        self.base[:, 1:, 1:] = self.local_A
        self.base[:, 0, 1:] = -self.local_A.sum(axis=1)
        self.base[:, 1:, 0] = -self.local_A.sum(axis=2)
        self.base[:, 0, 0] = self.local_A.sum(axis=(1, 2))
        self.WI_per_fracture = np.broadcast_to(np.asarray(WI_per_fracture, dtype=float), (mesh.n_fractures,)).copy()
        if not np.isfinite(self.WI_per_fracture).all() or (self.WI_per_fracture < 0).any():
            raise ValueError("WI must be finite and nonnegative")
        self.well_cells = [np.unique(self.frac_cells[tris].ravel()) for tris in mesh.fracture_tris]
        self.wi = np.zeros(mesh.n_cells)
        for index, cells in enumerate(self.well_cells):
            if len(cells):
                self.wi[cells] += self.WI_per_fracture[index]/len(cells)
        self.set_aperture(mesh.tri_aperture)

    def set_aperture(self, aperture):
        kf = fracture_permeability(aperture)
        if kf.shape != (self.mesh.n_tris,):
            raise ValueError("One aperture per fracture triangle is required")
        c0, c1 = self.frac_cells.T
        distance = np.linalg.norm(self.mesh.cell_centers[c0]-self.mesh.cell_centers[c1], axis=1)
        if (distance <= 0).any():
            raise ValueError("Coincident fracture-adjacent cell centers")
        self.fracture_geometric_conductance = self.mesh.tri_areas*kf/distance

    def pack(self, p, p_face, fracture_flux):
        x = np.r_[p, p_face]
        x[self.mesh.n_cells+self.frac_faces] = fracture_flux/self.flux_scale
        return x

    def unpack(self, x):
        m = self.mesh
        pface = x[m.n_cells:].copy()
        pf = x[self.frac_cells].mean(axis=1)
        pface[self.frac_faces] = pf
        q = self.flux_scale*x[m.n_cells+self.frac_faces]
        return pface, pf, q

    def set_pressure_boundaries(self, p_all, outer_p, fracture_p=None):
        # Fracture slots are fluxes; the BHP acts through WI on matrix cells.
        p_all[self.mesh.n_cells+self.dirichlet_faces] = outer_p

    def conductance(self, pressure, mobility):
        c0, c1 = self.frac_cells.T
        donor = np.where(pressure[c0] >= pressure[c1], c0, c1)
        return self.fracture_geometric_conductance*mobility[donor]

    def assemble(self, mobility, pressure=None):
        m = self.mesh
        x = np.zeros(self.size) if pressure is None else pressure
        matrix = super().assemble(mobility)
        c0, c1 = self.frac_cells.T
        f = m.n_cells+self.frac_faces
        s = self.flux_scale
        t = self.conductance(x, mobility)
        if (t <= 0).any():
            raise ValueError("Positive total mobility is required at fractures")
        rows = np.r_[c0, c1, f, f, f, np.arange(m.n_cells)]
        cols = np.r_[f, f, c0, c1, f, np.arange(m.n_cells)]
        values = np.r_[s, -s, s, -s, -s*s/t, self.wi*mobility]
        return matrix+sp.csr_matrix((values, (rows, cols)), shape=matrix.shape)

    def local_flux(self, pressure, mobility, *, enforce_conservation=True):
        q = super().local_flux(pressure, mobility, enforce_conservation=enforce_conservation)
        f = self.frac_faces
        c0, c1 = self.frac_cells.T
        s0, s1 = self.face_slots[f].T
        cross = self.flux_scale*pressure[self.mesh.n_cells+f]
        q[c0, s0], q[c1, s1] = cross, -cross
        return q

    def well_total_flux(self, pressure, mobility):
        return self.wi*mobility*(pressure[:self.mesh.n_cells]-self.p_wf)

    def balance_residual(self, pressure, mobility):
        m = self.mesh
        q = self.local_flux(pressure, mobility, enforce_conservation=False)
        result = np.zeros(self.size)
        result[:m.n_cells] = q.sum(axis=1)+self.well_total_flux(pressure, mobility)
        np.add.at(result, m.n_cells+self.cell_faces.ravel(), -q.ravel())
        c0, c1 = self.frac_cells.T
        f = m.n_cells+self.frac_faces
        t = self.conductance(pressure, mobility)
        result[f] = self.flux_scale*(pressure[c0]-pressure[c1])-self.flux_scale**2/t*pressure[f]
        return result

    def phase_fluxes(self, pressure, sw, sw_frac, mobility, p_ref, rp, boundary_sw):
        m = self.mesh
        q = self.local_flux(pressure, mobility)
        rw, ro = densities(pressure[:m.n_cells], p_ref, rp)
        qw, qo = np.zeros_like(q), np.zeros_like(q)
        f = self.internal
        c0, c1 = m.face_to_cells[f].T
        s0, s1 = self.face_slots[f].T
        qt = q[c0, s0]
        donor = np.where(qt >= 0, c0, c1)
        fraction = fw(sw[donor], rp)
        qw[c0, s0], qw[c1, s1] = qt*fraction*rw[donor], -qt*fraction*rw[donor]
        qo[c0, s0], qo[c1, s1] = qt*(1-fraction)*ro[donor], -qt*(1-fraction)*ro[donor]
        f = self.outer
        c, slot = m.face_to_cells[f, 0], self.face_slots[f, 0]
        qt = q[c, slot]
        bw, bo = densities(pressure[m.n_cells+f], p_ref, rp)
        fraction = fw(np.where(qt >= 0, sw[c], boundary_sw), rp)
        qw[c, slot] = qt*fraction*np.where(qt >= 0, rw[c], bw)
        qo[c, slot] = qt*(1-fraction)*np.where(qt >= 0, ro[c], bo)
        outer_w, outer_o = float(qw[c, slot].sum()), float(qo[c, slot].sum())
        well_q = self.well_total_flux(pressure, mobility)
        bw, bo = densities(np.full(m.n_cells, self.p_wf), p_ref, rp)
        fraction = fw(np.where(well_q >= 0, sw, boundary_sw), rp)
        well_w = well_q*fraction*np.where(well_q >= 0, rw, bw)
        well_o = well_q*(1-fraction)*np.where(well_q >= 0, ro, bo)
        per_w, per_o, per_q, per_vw, per_vo = [], [], [], [], []
        for index, cells in enumerate(self.well_cells):
            share = self.WI_per_fracture[index]/len(cells)/self.wi[cells] if len(cells) and self.WI_per_fracture[index] else np.zeros(len(cells))
            per_w.append(float(np.dot(share, well_w[cells])))
            per_o.append(float(np.dot(share, well_o[cells])))
            per_q.append(float(np.dot(share, well_q[cells])))
            per_vw.append(float(np.dot(share, (well_q*fraction)[cells])))
            per_vo.append(float(np.dot(share, (well_q*(1-fraction))[cells])))
        return V5PhaseFluxes(qw.sum(axis=1)+well_w, qo.sum(axis=1)+well_o,
                             np.zeros(m.n_tris), np.zeros(m.n_tris), outer_w, outer_o, q,
                             well_w, well_o, well_q, np.array(per_w), np.array(per_o), np.array(per_q),
                             np.array(per_vw), np.array(per_vo))
