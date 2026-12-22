"""Conservative V6 HM solver using V5 fracture springs, aperture and WI laws.

Permeability b^2/12 is fixed at the start of each step, as in V5. Every phase
uses rho*S*PV and only a fully accepted state is committed. Fracture pressure
and saturation are adjacent-cell mean diagnostics, with no extra inventory.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import scipy.sparse as sp
from fracture_flow import V5FractureGrid
from v5_fracture import V5Mechanics, update_aperture, fracture_permeability
from phase_inventory import PhaseInventory, densities, matrix_pore_volume
from relperm import lambda_t
from implicit_transport import solve_water_inventory
from numerics import StepRejected, solve_sparse


@dataclass(frozen=True)
class TimeParams:
    dt: float = 86400.
    max_iter: int = 100
    max_cutbacks: int = 12
    min_dt: float = 1e-3
    mass_tol: float = 1e-10
    nonlinear_tol: float = 1e-8
    mechanics_tol: float = 1e-9
    relaxation: float = .8
    anderson_depth: int = 0

    def __post_init__(self):
        values = [self.dt, self.min_dt, self.mass_tol, self.nonlinear_tol, self.mechanics_tol]
        if (not np.isfinite(values).all() or min(values) <= 0 or self.max_iter < 1
                or self.max_cutbacks < 0 or not 0 <= self.anderson_depth <= 8):
            raise ValueError("Invalid time stepping controls")
        if not 0 < self.relaxation <= 1:
            raise ValueError("Need 0 < relaxation <= 1")


@dataclass
class HMState:
    p: np.ndarray
    p_face: np.ndarray
    p_frac: np.ndarray
    Sw: np.ndarray
    Sw_frac: np.ndarray
    u: np.ndarray
    slip: np.ndarray
    slip_distance: np.ndarray
    aperture_hydraulic: np.ndarray
    aperture_used_for_flow: np.ndarray
    k_f: np.ndarray
    conductivity_mD_m: np.ndarray
    fracture_flux: np.ndarray
    pore_volume: np.ndarray
    cumulative_surface_mass: np.ndarray
    cumulative_boundary_mass: np.ndarray
    cumulative_well_volume: np.ndarray
    t: float = 0.
    step: int = 0

    def copy(self):
        return replace(self, **{name: value.copy() for name, value in vars(self).items()
                                if isinstance(value, np.ndarray)})


class HMSimulator:
    def __init__(self, mesh, materials, mechanics: V5Mechanics, rp,
                 p0: float, p_wf: float, sw0=.4, outer_boundary="pressure",
                 boundary_sw=None, time_params=None, hydraulic_stiffness=1e9,
                 aperture_min=5e-4, aperture_max=.05, *,
                 WI_per_fracture=1e-12, aperture_mode="effective_stress", psi=0.):
        self.mesh, self.materials, self.mechanics, self.rp = mesh, materials, mechanics, rp
        self.p0, self.p_wf = float(p0), float(p_wf)
        self.time = time_params or TimeParams()
        self.boundary_sw = sw0 if boundary_sw is None else boundary_sw
        self.hydraulic_stiffness = float(hydraulic_stiffness)
        self.a_min, self.a_max = aperture_min, aperture_max
        self.aperture_mode, self.psi = aperture_mode, float(psi)
        if not np.isfinite([p0, p_wf, hydraulic_stiffness, aperture_min, aperture_max, psi]).all():
            raise ValueError("Nonfinite model controls")
        if min(p0, p_wf, hydraulic_stiffness) <= 0 or not 0 < aperture_min <= aperture_max:
            raise ValueError("Invalid pressure/aperture controls")
        if aperture_mode not in ('effective_stress', 'geometric') or not 0 <= psi < np.pi/2:
            raise ValueError("Invalid V5 aperture mode or dilation angle")
        if not 0 <= sw0 <= 1 or not 0 <= self.boundary_sw <= 1:
            raise ValueError("Saturations must lie in [0,1]")
        self.grid = V5FractureGrid(mesh, materials, outer_boundary,
                                   p_wf=p_wf, WI_per_fracture=WI_per_fracture)
        self.a0 = np.clip(mesh.tri_aperture, aperture_min, aperture_max)
        self.grid.set_aperture(self.a0)
        geo = mechanics.initialize(p0, tol=self.time.mechanics_tol)
        self.u_ref = geo.u.copy()
        self.initial_geostatic_residual = geo.residual
        p, sw = np.full(mesh.n_cells, p0), np.full(mesh.n_cells, sw0)
        kf = fracture_permeability(self.a0)
        self.state = HMState(p, np.full(mesh.n_faces, p0), np.full(mesh.n_tris, p0),
                             sw, np.full(mesh.n_tris, sw0), geo.u,
                             np.zeros((mesh.n_tris, 3)), np.zeros(mesh.n_tris),
                             self.a0.copy(), self.a0.copy(), kf, self.a0*kf/9.869233e-16,
                             np.zeros(mesh.n_tris), materials.phi0*mesh.cell_volumes,
                             np.zeros(2), np.zeros(2), np.zeros(2))
        self.initial_mass = self.inventories(self.state)[0].total()

    def inventories(self, state):
        matrix = PhaseInventory.evaluate(state.p, state.Sw, state.pore_volume, self.p0, self.rp)
        return matrix, PhaseInventory(np.empty(0), np.empty(0))

    def pore_volume(self, p, u):
        return matrix_pore_volume(self.mesh, self.materials, self.mechanics.B,
                                   u, self.u_ref, p, self.p0)

    def trial_step(self, old, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        m, mat, mech, rp = self.mesh, self.materials, self.mechanics, self.rp
        self.grid.set_aperture(old.aperture_hydraulic)
        inv0 = self.inventories(old)[0]
        pa = self.grid.pack(old.p, old.p_face, old.fracture_flux)
        self.grid.set_pressure_boundaries(pa, self.p0)
        sw, u = old.Sw.copy(), old.u.copy()
        beta = mat.alpha**2/mat.K_dr*m.cell_volumes/dt
        from iteration_acceleration import Anderson
        acceleration = Anderson(self.time.anderson_depth) if self.time.anderson_depth else None
        mass_error = face_error = change_p = change_s = float('inf')
        for iteration in range(1, self.time.max_iter+1):
            mobility = lambda_t(sw, rp)
            L = self.grid.assemble(mobility, pa)
            rw, ro = densities(pa[:m.n_cells], self.p0, rp)
            pv = self.pore_volume(pa[:m.n_cells], u)
            flux = self.grid.phase_fluxes(pa, sw, np.empty(0), mobility, self.p0, rp, self.boundary_sw)
            residual = self.grid.balance_residual(pa, mobility)
            hybrid = residual[:m.n_cells]-flux.local_total_flux.sum(axis=1)-flux.well_total_out
            residual[:m.n_cells] = ((pv-inv0.water/rw-inv0.oil/ro)/dt
                                    +flux.matrix_water_out/rw+flux.matrix_oil_out/ro+hybrid)
            storage = (mat.pore_compressibility*m.cell_volumes
                        +rp.c_w*inv0.water/rw+rp.c_o*inv0.oil/ro)/dt
            jac = L+sp.diags(np.r_[storage+beta, np.zeros(m.n_faces)], format='csr')
            delta = np.zeros_like(pa)
            free = self.grid.free
            delta[free] = solve_sparse(jac[free][:, free], -residual[free])
            next_pa = pa+delta
            if not np.isfinite(next_pa).all() or (next_pa[self.grid.is_pressure] <= 0).any():
                raise StepRejected("Pressure became nonpositive or nonfinite")
            pface, pf, crossflow = self.grid.unpack(next_pa)
            mechanics = mech.solve(next_pa[:m.n_cells], pf, old.slip, u,
                                    tol=self.time.mechanics_tol)
            next_u = mechanics.u
            next_pv = self.pore_volume(next_pa[:m.n_cells], next_u)
            if (next_pv <= 0).any():
                raise StepRejected("Nonpositive matrix pore volume")
            next_sw = solve_water_inventory(self.grid, inv0, next_pa, next_pv, sw,
                                             np.empty(0), mobility, dt, self.p0, rp,
                                             self.boundary_sw, tol=.1*self.time.mass_tol)
            final_mobility = lambda_t(next_sw, rp)
            final_flux = self.grid.phase_fluxes(next_pa, next_sw, np.empty(0), final_mobility,
                                                self.p0, rp, self.boundary_sw)
            inv = PhaseInventory.evaluate(next_pa[:m.n_cells], next_sw, next_pv, self.p0, rp)
            res_w = inv.water-inv0.water+dt*final_flux.matrix_water_out
            res_o = inv.oil-inv0.oil+dt*final_flux.matrix_oil_out
            scale_w = np.maximum(inv0.water+dt*np.abs(final_flux.matrix_water_out), 1e-12)
            scale_o = np.maximum(inv0.oil+dt*np.abs(final_flux.matrix_oil_out), 1e-12)
            mass_error = max(float(np.max(np.abs(res_w)/scale_w)), float(np.max(np.abs(res_o)/scale_o)))
            change_p = float(np.max(np.abs(delta[self.grid.is_pressure])))/self.p0
            change_s = float(np.max(np.abs(next_sw-sw)))
            face_res = self.grid.balance_residual(next_pa, final_mobility)[m.n_cells:]
            face_scale = max(float(np.max(np.abs(final_flux.local_total_flux), initial=0)),
                              float(np.max(np.abs(final_flux.well_total_out), initial=0)), 1e-25)
            rows = np.asarray(abs(L).sum(axis=1)).ravel()[m.n_cells:]
            roundoff = 256*np.finfo(float).eps*rows*max(float(np.max(np.abs(next_pa))), 1.)
            ff = free[m.n_cells:]
            face_error = float(np.max(np.maximum(np.abs(face_res[ff])-roundoff[ff], 0), initial=0))/face_scale
            observer = getattr(self, 'iteration_observer', None)
            if observer:
                observer({'time_days': old.t/86400, 'dt_days': dt/86400,
                           'iteration': iteration, 'mass': mass_error, 'face': face_error,
                           'change_p': change_p, 'change_s': change_s,
                           'p_range_MPa': [float(next_pa[:m.n_cells].min()/1e6), float(next_pa[:m.n_cells].max()/1e6)]})
            if (mass_error <= self.time.mass_tol and face_error <= self.time.nonlinear_tol
                    and max(change_p, change_s) <= self.time.nonlinear_tol):
                slip = old.slip+mechanics.contact.slip_delta
                distance = old.slip_distance+np.linalg.norm(mechanics.contact.slip_delta, axis=1)
                un, _ = mech.contact.jumps(next_u)
                aperture = update_aperture(m.tri_aperture, un, mech.contact.un0, pf, self.p0,
                                           distance, mode=self.aperture_mode,
                                           K_n=mech.contact.params.K_n, K_n_h=self.hydraulic_stiffness,
                                           alpha_f=mech.contact.alpha_f, psi=self.psi,
                                           minimum=self.a_min, maximum=self.a_max)
                kf = fracture_permeability(aperture)
                rate = np.array([final_flux.well_water_out.sum(), final_flux.well_oil_out.sum()])
                volume_rate = np.array([final_flux.well_water_volume_per_fracture.sum(),
                                        final_flux.well_oil_volume_per_fracture.sum()])
                boundary = np.array([final_flux.outer_water_out, final_flux.outer_oil_out])
                new = HMState(next_pa[:m.n_cells].copy(), pface, pf, next_sw,
                               next_sw[self.grid.frac_cells].mean(axis=1), next_u, slip, distance,
                               aperture, old.aperture_hydraulic.copy(), kf, aperture*kf/9.869233e-16, crossflow, next_pv,
                               old.cumulative_surface_mass+dt*rate,
                               old.cumulative_boundary_mass+dt*boundary,
                               old.cumulative_well_volume+dt*volume_rate, old.t+dt, old.step+1)
                balance = inv.total()+new.cumulative_surface_mass+new.cumulative_boundary_mass-self.initial_mass
                return new, {'step': new.step, 'time_days': new.t/86400, 'dt_seconds': dt,
                              'iterations': iteration, 'local_mass_residual': mass_error,
                              'face_residual': face_error, 'mechanics_residual': mechanics.residual,
                              'surface_water_kg_s': float(rate[0]), 'surface_oil_kg_s': float(rate[1]),
                              'surface_water_kg_s_per_fracture': final_flux.well_water_per_fracture.tolist(),
                              'surface_oil_kg_s_per_fracture': final_flux.well_oil_per_fracture.tolist(),
                              'well_total_m3_s_per_fracture': final_flux.well_volume_per_fracture.tolist(),
                              'well_water_m3_s_per_fracture': final_flux.well_water_volume_per_fracture.tolist(),
                              'well_oil_m3_s_per_fracture': final_flux.well_oil_volume_per_fracture.tolist(),
                              'well_water_m3_day': float(volume_rate[0]*86400),
                              'well_oil_m3_day': float(volume_rate[1]*86400),
                              'global_water_balance_kg': float(balance[0]), 'global_oil_balance_kg': float(balance[1]),
                              'Sw_min': float(next_sw.min()), 'Sw_max': float(next_sw.max()),
                              'p_min_MPa': float(new.p.min()/1e6), 'p_max_MPa': float(new.p.max()/1e6),
                              'aperture_min_mm': float(aperture.min()*1000) if m.n_tris else None,
                              'aperture_max_mm': float(aperture.max()*1000) if m.n_tris else None,
                              'kf_min_m2': float(kf.min()) if m.n_tris else None,
                              'kf_max_m2': float(kf.max()) if m.n_tris else None,
                              'kf_used_min_m2': float(old.k_f.min()) if m.n_tris else None,
                              'kf_used_max_m2': float(old.k_f.max()) if m.n_tris else None,
                              'conductivity_min_mD_m': float(new.conductivity_mD_m.min()) if m.n_tris else None,
                              'conductivity_max_mD_m': float(new.conductivity_mD_m.max()) if m.n_tris else None,
                              'sliding_triangles': int(mechanics.contact.sliding.sum()),
                              'slip_dissipation_J': float(np.dot(m.tri_areas, mechanics.contact.dissipation))}
            candidate = (next_pa, next_u, (1-self.time.relaxation)*sw+self.time.relaxation*next_sw)
            if acceleration:
                accelerated = acceleration.update((pa, u, sw), candidate)
                if ((accelerated[0][self.grid.is_pressure] > 0).all()
                        and ((accelerated[2] >= 0) & (accelerated[2] <= 1)).all()
                        and (self.pore_volume(accelerated[0][:m.n_cells], accelerated[1]) > 0).all()):
                    candidate = accelerated
            pa, u, sw = candidate
        raise StepRejected(f"Coupled iteration limit: mass={mass_error:.3e}, face={face_error:.3e}, pressure={change_p:.3e}, saturation={change_s:.3e}")

    def advance(self, requested_dt=None):
        dt = self.time.dt if requested_dt is None else requested_dt
        failures = []
        for cut in range(self.time.max_cutbacks+1):
            try:
                new, diag = self.trial_step(self.state, dt)
            except StepRejected as exc:
                failures.append(str(exc))
                dt *= .5
                if dt < self.time.min_dt:
                    break
                continue
            self.state = new
            diag['cutbacks'], diag['rejected_trials'] = cut, failures
            return diag
        raise StepRejected(f"Step unchanged at t={self.state.t:g}s after cutbacks: {failures[-1]}")
