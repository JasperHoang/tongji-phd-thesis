"""Implicit upwind water inventory for frozen pressure, volume and total flux.

This solves the same backward-Euler phase equation used for acceptance. The
outer HM iteration still updates pressure and mobility.
No clipping of saturation or inventory is used to accept a state.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from phase_inventory import densities
from relperm import fw
from numerics import solve_sparse, StepRejected


def fractional_flow_derivative(sw, rp):
    s = np.clip(sw, rp.S_wc, rp.Sw_max)
    active = (sw > rp.S_wc) & (sw < rp.Sw_max)
    result = np.zeros_like(s)
    w, o = s[active]-rp.S_wc, rp.Sw_max-s[active]
    lw, lo = rp.a_w*w**rp.n_w/rp.mu_w, rp.a_o*o**rp.n_o/rp.mu_o
    dw = rp.a_w*rp.n_w*w**(rp.n_w-1)/rp.mu_w
    do = -rp.a_o*rp.n_o*o**(rp.n_o-1)/rp.mu_o
    total = lw+lo
    result[active] = np.divide(dw*lo-lw*do, total**2,
                               out=np.zeros_like(total), where=total>0)
    return result


def water_flux_operator(grid, pa, sw_frac, mobility, p_ref, rp, boundary_sw):
    """H @ fw(Sw) + inflow equals the conserved cell water mass outflux."""
    m = grid.mesh
    q = grid.local_flux(pa, mobility)
    rw, _ = densities(pa[:m.n_cells], p_ref, rp)
    diagonal = np.maximum(q, 0).sum(axis=1)*rw
    f = grid.internal
    c0, c1 = m.face_to_cells[f].T
    s0 = grid.face_slots[f, 0]
    qt = q[c0, s0]
    donor = np.where(qt >= 0, c0, c1)
    receiver = np.where(qt >= 0, c1, c0)
    H = sp.diags(diagonal, format='csr') + sp.csr_matrix(
        (-np.abs(qt)*rw[donor], (receiver, donor)), shape=(m.n_cells, m.n_cells))
    inflow = np.zeros(m.n_cells)
    f = grid.outer
    cells = m.face_to_cells[f, 0]
    qt = np.minimum(q[cells, grid.face_slots[f, 0]], 0)
    rwb, _ = densities(pa[m.n_cells+f], p_ref, rp)
    np.add.at(inflow, cells, qt*rwb*fw(np.full(len(f), boundary_sw), rp))
    if getattr(grid, 'fracture_storage', True):
        f = m.tri_to_face
        rwf, _ = densities(pa[m.n_cells+f], p_ref, rp)
        for side in (0, 1):
            cells = m.face_to_cells[f, side]
            qt = np.minimum(q[cells, grid.face_slots[f, side]], 0)
            np.add.at(inflow, cells, qt*rwf*fw(sw_frac, rp))
    else:
        well = grid.well_total_flux(pa, mobility)
        H = H+sp.diags(np.maximum(well, 0)*rw, format='csr')
        rww, _ = densities(np.full(m.n_cells, grid.p_wf), p_ref, rp)
        inflow += np.minimum(well, 0)*rww*fw(np.full(m.n_cells, boundary_sw), rp)
    return H, inflow, rw


def solve_water_inventory(grid, old, pa, pore_volume, initial_sw, sw_frac,
                          mobility, dt, p_ref, rp, boundary_sw, tol=1e-11):
    H, source, rw = water_flux_operator(grid, pa, sw_frac, mobility, p_ref, rp, boundary_sw)
    storage = rw*pore_volume
    if not np.isfinite(storage).all() or (storage <= 0).any():
        raise StepRejected('Invalid implicit transport pore inventory')
    sw = initial_sw.copy()
    if ((sw < 0) | (sw > 1)).any():
        raise StepRejected('Invalid initial saturation for transport')
    scale = np.maximum(old.water, 1e-12)
    def residual(s):
        return storage*s-old.water+dt*(H@fw(s, rp)+source)
    for _ in range(40):
        r = residual(sw)
        error = float(np.max(np.abs(r)/scale))
        if error <= tol:
            return sw
        jac = sp.diags(storage)+dt*H@sp.diags(fractional_flow_derivative(sw, rp))
        ds = solve_sparse(jac, -r)
        step = 1.
        pos, neg = ds > 0, ds < 0
        if pos.any():
            step = min(step, .999*float(np.min((1-sw[pos])/ds[pos])))
        if neg.any():
            step = min(step, .999*float(np.min(-sw[neg]/ds[neg])))
        if step <= 1e-12:
            raise StepRejected('Implicit water inventory has no admissible saturation iterate')
        for _ in range(20):
            candidate = sw+step*ds
            next_error = float(np.max(np.abs(residual(candidate))/scale))
            if next_error < (1-1e-4*step)*error or next_error <= tol:
                sw = candidate
                break
            step *= .5
        else:
            raise StepRejected('Implicit water inventory line search failed')
    raise StepRejected(f'Implicit water inventory iteration limit: {error:.3e}')
