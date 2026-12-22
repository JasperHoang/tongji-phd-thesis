"""Read back accepted production states and independently verify figure physics."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import compute as driver
from solver import HMState
from relperm import lambda_t

HERE = Path(__file__).resolve().parent


def independent_stress(sim, state):
    """Recover affine displacement gradients by edge solves, independently of FEM B."""
    conn = sim.mesh.tet_to_node_mech
    vertices = sim.mesh.nodes_mech[conn]
    displacements = state.u.reshape(-1, 3)[conn]
    gradient = np.linalg.solve(vertices[:, 1:]-vertices[:, :1], displacements[:, 1:]-displacements[:, :1])
    strain = .5*(gradient+gradient.transpose(0, 2, 1))
    trace = np.trace(strain, axis1=1, axis2=2)
    stress = 2*sim.materials.lame_mu[:, None, None]*strain
    stress += ((sim.materials.lame_lambda*trace-sim.materials.alpha*state.p)[:, None, None]*np.eye(3))
    return -stress[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=HERE/'run_03')
    p.add_argument('--days', type=int, nargs='+', default=[0,30,90,180,365])
    p.add_argument('--partial', action='store_true')
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    settings = json.loads((args.run/'settings.json').read_text(encoding='utf-8'))
    config_path = Path(settings['config_source'])
    cfg = driver.LayerConfig.from_json(config_path)
    assert driver.fingerprint() == settings['source_sha256']
    assert hashlib.sha256(cfg.resolve_mesh_path().read_bytes()).hexdigest() == settings['mesh_sha256']
    assert json.loads(config_path.read_text(encoding='utf-8')) == settings['config']
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == settings['config_sha256']
    if not args.partial:
        summary = json.loads((args.run/'summary.json').read_text(encoding='utf-8'))
        assert summary['completed'] and summary['accepted_time_days'] == 365.
        assert args.days == [0,30,90,180,365]
    driver.configure_linear_solver('pardiso')
    sim = driver.build_model(cfg, driver.load_mesh(cfg.resolve_mesh_path()),driver.parse_args([]))
    with np.load(args.run/'reference.npz') as reference:
        for key in ('u_ref','a0','initial_mass'):
            np.testing.assert_allclose(getattr(sim,key),reference[key],rtol=1e-12,atol=1e-10)
            setattr(sim,key,reference[key].copy())
        for key in ('un0','ut0','sigma_n0'):
            np.testing.assert_allclose(getattr(sim.mechanics.contact,key),reference[key],rtol=1e-10,atol=1e-5)
            setattr(sim.mechanics.contact,key,reference[key].copy())
    result = dict(passed=True, partial=args.partial, checked_days=args.days,
                  frozen_inputs_unchanged=True, frozen_v6_core_sources_unchanged=True, states=[])
    for day in args.days:
        with np.load(args.run/f'state_day_{day:03d}.npz') as z:
            kwargs = {key:z[key].copy() for key in HMState.__dataclass_fields__}
            kwargs['t'],kwargs['step'] = float(kwargs['t']),int(kwargs['step'])
            state = HMState(**kwargs)
            saved_stress,saved_shmin = z['total_stress_compression_Pa'],z['Shmin_Pa']
            saved_shmax = z['SHmax_Pa']
            history = json.loads(str(z['history_json']))
        assert state.t == day*86400 and len(history) == state.step
        for value in vars(state).values():
            assert np.isfinite(value).all()
        assert state.p.min()>0 and state.Sw.min()>=0 and state.Sw.max()<=1
        assert (state.pore_volume>0).all()
        np.testing.assert_allclose(state.p_frac,state.p[sim.grid.frac_cells].mean(axis=1),rtol=0,atol=1e-8)
        np.testing.assert_allclose(state.Sw_frac,state.Sw[sim.grid.frac_cells].mean(axis=1),rtol=0,atol=1e-14)
        np.testing.assert_allclose(state.p_face[sim.grid.frac_faces],state.p_frac,rtol=0,atol=1e-8)
        np.testing.assert_allclose(state.k_f,state.aperture_hydraulic**2/12,rtol=2e-15,atol=0)
        np.testing.assert_allclose(state.conductivity_mD_m,state.aperture_hydraulic**3/12/9.869233e-16,rtol=3e-15,atol=0)
        jump = (sim.mechanics.contact.J@state.u).reshape(-1,3)
        un = np.einsum('ni,ni->n',jump,sim.mesh.tri_normals)
        expected_aperture = np.clip(sim.mesh.tri_aperture+
            (sim.mechanics.contact.params.K_n*(un-sim.mechanics.contact.un0)+
             sim.mechanics.contact.alpha_f*(state.p_frac-sim.p0))/sim.hydraulic_stiffness+
            np.tan(sim.psi)*state.slip_distance,sim.a_min,sim.a_max)
        np.testing.assert_allclose(state.aperture_hydraulic,expected_aperture,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(state.pore_volume,sim.pore_volume(state.p,state.u),rtol=1e-12,atol=1e-13)
        stress = independent_stress(sim,state)
        stress_error = float(np.max(np.abs(stress-saved_stress)))
        np.testing.assert_allclose(stress,saved_stress,rtol=1e-10,atol=1e-4)
        horizontal = stress[:,[0,3,3,1]].reshape(-1,2,2)
        eigenvalues = np.linalg.eigvalsh(horizontal)
        minimum = eigenvalues[:,0]
        np.testing.assert_allclose(eigenvalues[:,1],saved_shmax,rtol=1e-10,atol=1e-4)
        np.testing.assert_allclose(minimum,saved_shmin,rtol=1e-10,atol=1e-4)
        _,contact,mechanical = sim.mechanics.residual(state.u,state.p,state.p_frac,state.slip)
        assert mechanical <= sim.time.mechanics_tol*1.001
        inventory = sim.inventories(state)[0].total()
        mass_error = inventory+state.cumulative_surface_mass+state.cumulative_boundary_mass-sim.initial_mass
        assert (np.abs(mass_error)/sim.initial_mass < 1e-9).all()
        expected_mass = np.array([sum(h['dt_seconds']*h[k] for h in history)
                                 for k in ('surface_water_kg_s','surface_oil_kg_s')])
        expected_volume = np.array([sum(h['dt_seconds']/86400*h[k] for h in history)
                                   for k in ('well_water_m3_day','well_oil_m3_day')])
        np.testing.assert_allclose(state.cumulative_surface_mass,expected_mass,rtol=1e-13,atol=1e-9)
        np.testing.assert_allclose(state.cumulative_well_volume,expected_volume,rtol=1e-13,atol=1e-11)
        record = dict(day=day,accepted_steps=state.step,independent_stress_max_error_Pa=stress_error,
                      eigenvalue_max_error_Pa=float(np.max(np.abs(minimum-saved_shmin))),
                      mechanical_residual=mechanical,global_mass_error_kg_water_oil=mass_error.tolist(),
                      global_mass_relative_error_water_oil=(mass_error/sim.initial_mass).tolist())
        if day:
            previous_time = 0.
            for index,h in enumerate(history):
                assert h['step'] == index+1
                assert h['time_days']*86400 == previous_time+h['dt_seconds']
                previous_time = h['time_days']*86400
                assert h['local_mass_residual']<=sim.time.mass_tol
                assert h['face_residual']<=sim.time.nonlinear_tol
                assert h['mechanics_residual']<=sim.time.mechanics_tol
            assert previous_time == state.t
            sim.grid.set_aperture(state.aperture_used_for_flow)
            pressure = sim.grid.pack(state.p,state.p_face,state.fracture_flux)
            mobility = lambda_t(state.Sw,sim.rp)
            flux = sim.grid.phase_fluxes(pressure,state.Sw,np.empty(0),mobility,sim.p0,sim.rp,sim.boundary_sw)
            c0,c1 = sim.grid.frac_cells.T
            resistance_drop = state.fracture_flux/sim.grid.conductance(pressure,mobility)
            mismatch = state.p[c0]-state.p[c1]-resistance_drop
            # Pressure subtraction may lose ~eps*20MPa when kf/km is enormous.
            drop_tolerance = 512*np.finfo(float).eps*max(float(state.p.max()),1.)
            assert np.max(np.abs(mismatch)) < drop_tolerance
            internal = sim.grid.internal
            c0,c1 = sim.mesh.face_to_cells[internal].T
            s0,s1 = sim.grid.face_slots[internal].T
            cancellation = flux.local_total_flux[c0,s0]+flux.local_total_flux[c1,s1]
            assert np.max(np.abs(cancellation),initial=0) == 0.
            np.testing.assert_allclose([flux.well_water_out.sum(),flux.well_oil_out.sum()],
                [history[-1]['surface_water_kg_s'],history[-1]['surface_oil_kg_s']],rtol=1e-11,atol=1e-13)
            np.testing.assert_allclose(flux.well_water_per_fracture,history[-1]['surface_water_kg_s_per_fracture'],rtol=1e-11,atol=1e-13)
            np.testing.assert_allclose(flux.well_oil_per_fracture,history[-1]['surface_oil_kg_s_per_fracture'],rtol=1e-11,atol=1e-13)
            k_used = state.aperture_used_for_flow**2/12
            np.testing.assert_allclose([k_used.min(),k_used.max()],
                [history[-1]['kf_used_min_m2'],history[-1]['kf_used_max_m2']],rtol=1e-12,atol=0)
            record.update(fracture_pressure_drop_law_error_Pa=float(np.abs(mismatch).max()),
                          fracture_pressure_drop_roundoff_limit_Pa=drop_tolerance,
                          internal_flux_cancellation_max_m3_s=float(np.abs(cancellation).max()),
                          max_local_mass_residual=max(h['local_mass_residual'] for h in history),
                          cutbacks=sum(h['cutbacks'] for h in history))
            if day == 365 and not args.partial:
                with np.load(args.run/'predictor_previous.npz') as z:
                    previous_values = {key:z[key].copy() for key in HMState.__dataclass_fields__}
                previous_values['t'],previous_values['step'] = float(previous_values['t']),int(previous_values['step'])
                previous = HMState(**previous_values)
                dt = state.t-previous.t
                assert dt == history[-1]['dt_seconds'] and previous.step+1 == state.step
                np.testing.assert_array_equal(state.aperture_used_for_flow,previous.aperture_hydraulic)
                before = sim.inventories(previous)[0]
                after = sim.inventories(state)[0]
                local_error = max(float(np.max(np.abs(new-old+dt*q)/np.maximum(old+dt*np.abs(q),1e-12)))
                    for old,new,q in ((before.water,after.water,flux.matrix_water_out),
                                      (before.oil,after.oil,flux.matrix_oil_out)))
                assert local_error <= sim.time.mass_tol
                np.testing.assert_allclose(state.cumulative_surface_mass-previous.cumulative_surface_mass,
                    dt*np.array([flux.well_water_out.sum(),flux.well_oil_out.sum()]),rtol=1e-11,atol=1e-10)
                np.testing.assert_allclose(state.slip_distance,previous.slip_distance+
                    np.linalg.norm(state.slip-previous.slip,axis=1),rtol=1e-10,atol=1e-12)
                record.update(final_step_previous_day=previous.t/86400,
                              independently_recomputed_final_local_mass_residual=local_error,
                              start_of_step_aperture_identically_preserved=True)
        result['states'].append(record)
        print(json.dumps(record),flush=True)
    suffix = '_partial' if args.partial else ''
    driver.dump(args.report or args.run/f'readback_verification{suffix}.json',result)
    print('READBACK PASS',flush=True)


if __name__=='__main__':
    main()
