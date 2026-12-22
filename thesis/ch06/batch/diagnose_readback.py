"""Quantify verification roundoff before changing verification logic."""
import sys
from pathlib import Path
import json
import numpy as np

BATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BATCH/'runtime_aux_wi'))
import verify_run as verifier
driver = verifier.driver
driver.configure_linear_solver('pardiso')
records = []
for case in ('ds_m05_a015', 'ds_p00_a000'):
    run = BATCH/'diagnostics'/f'aux_wi_{case}_2d'
    settings = json.loads((run/'settings.json').read_text())
    cfg = driver.LayerConfig.from_json(Path(settings['config_source']))
    sim = driver.build_model(cfg, driver.load_mesh(cfg.resolve_mesh_path()), driver.parse_args([]))
    for day in (0, 2):
        with np.load(run/f'state_day_{day:03d}.npz') as z:
            fields = {k: z[k].copy() for k in verifier.HMState.__dataclass_fields__}
            fields['t'], fields['step'] = float(fields['t']), int(fields['step'])
            state = verifier.HMState(**fields)
            saved = z['total_stress_compression_Pa'].copy()
        stress = verifier.independent_stress(sim, state)
        vertices = sim.mesh.nodes_mech[sim.mesh.tet_to_node_mech]
        displacement = state.u.reshape(-1,3)[sim.mesh.tet_to_node_mech]
        edges = vertices[:,1:]-vertices[:,:1]
        inverse = np.linalg.inv(edges)
        gradient = np.linalg.solve(edges,displacement[:,1:]-displacement[:,:1])
        invnorm = np.linalg.norm(inverse,ord=np.inf,axis=(1,2))
        condition = invnorm*np.linalg.norm(edges,ord=np.inf,axis=(1,2))
        scale = invnorm*np.max(np.abs(displacement),axis=(1,2))+condition*np.linalg.norm(gradient,ord=np.inf,axis=(1,2))
        bound = 256*np.finfo(float).eps*(2*sim.materials.lame_mu+3*sim.materials.lame_lambda)*scale
        delta = np.abs(stress-saved)
        base = 1e-4+1e-10*np.abs(saved)
        i,j = np.unravel_index(np.argmax(delta),delta.shape)
        record = dict(case=case,day=day,stress_max_error_Pa=float(delta[i,j]),worst_cell=int(i),
                      stress_roundoff_bound_at_worst_Pa=float(bound[i]),max_roundoff_bound_Pa=float(bound.max()),
                      max_condition=float(condition.max()),
                      max_error_to_budget=float(np.max(delta/(base+bound[:,None]))))
        if day:
            sim.grid.set_aperture(state.aperture_used_for_flow)
            pa = sim.grid.pack(state.p,state.p_face,state.fracture_flux,state.well_flux)
            mobility = verifier.lambda_t(state.Sw,sim.rp)
            L=sim.grid.assemble(mobility,pa)
            flux=sim.grid.phase_fluxes(pa,state.Sw,np.empty(0),mobility,sim.p0,sim.rp,sim.boundary_sw)
            c,s,f=sim.grid.well_active,sim.grid.well_scale,sim.grid.well_slots
            wi_error = state.p[c]-sim.p_wf-state.well_flux[c]/(sim.grid.wi[c]*mobility[c])
            scale_f=max(float(np.abs(flux.local_total_flux).max()),float(np.abs(flux.well_total_out).max()),1e-25)
            rows=np.asarray(abs(L).sum(axis=1)).ravel()[f]
            roundoff=256*np.finfo(float).eps*rows*max(float(np.abs(pa).max()),1.)
            budget=(roundoff+sim.time.nonlinear_tol*scale_f)/s
            record.update(wi_max_pressure_error_Pa=float(np.abs(wi_error).max()),
                          wi_max_allowed_pressure_error_Pa=float(budget.max()),
                          wi_max_error_to_budget=float(np.max(np.abs(wi_error)/budget)),
                          wi_max_flux_error_m3_s=float(np.max(np.abs(wi_error)*sim.grid.wi[c]*mobility[c])))
        records.append(record)
        print(json.dumps(record),flush=True)
driver.dump(BATCH/'diagnostics'/'readback_roundoff_evidence.json',records)
