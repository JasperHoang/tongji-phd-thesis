"""Capture rejected pressure updates; never replace accepted production data."""
import os
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='4'
import sys
from pathlib import Path
import inspect
import textwrap
import types
import json
from dataclasses import replace
import numpy as np

BATCH=Path(__file__).resolve().parent
sys.path.insert(0,str(BATCH/'runtime_aux_wi'))
import compute as driver
import solver
from linear_acceleration import install,install_mixed_anderson
from predictive_guess import extrapolated_guess


class Captured(Exception):
    pass


def read_state(path):
    with np.load(path) as data:
        values={name:data[name].copy() for name in solver.HMState.__dataclass_fields__}
    values['t'],values['step']=float(values['t']),int(values['step'])
    return solver.HMState(**values)


def main():
    out=BATCH/'diagnostics/pressure_guard_ds_m05_a060'
    out.mkdir(exist_ok=False)
    cfg=driver.LayerConfig.from_json(BATCH/'inputs/ds_m05_a060/config/layers.json')
    driver.configure_linear_solver('pardiso')
    install()
    sim=driver.build_model(cfg,driver.load_mesh(cfg.resolve_mesh_path()),driver.parse_args([]))
    sim.time=replace(sim.time,anderson_depth=4)
    install_mixed_anderson(sim)
    records=[]
    label=''
    def capture(values):
        m=sim.mesh
        p=values['next_pa']
        bad=np.flatnonzero((p<=0)&sim.grid.is_pressure)
        cells=bad[bad<m.n_cells]
        faces=bad[(bad>=m.n_cells)&(bad<m.n_cells+m.n_faces)]-m.n_cells
        record=dict(label=label,time_seconds=values['old'].t,dt_seconds=values['dt'],
                    iteration=values['iteration'],nonfinite=int((~np.isfinite(p)).sum()),
                    bad_cells=cells.tolist(),bad_faces=faces.tolist(),
                    cell_pressure_range_MPa=[float(p[:m.n_cells].min()/1e6),float(p[:m.n_cells].max()/1e6)],
                    physical_pressure_min_MPa=float(p[sim.grid.is_pressure].min()/1e6),
                    negative_face_values_MPa=(p[m.n_cells+faces]/1e6).tolist(),
                    negative_face_adjacent_cells=m.face_to_cells[faces].tolist(),
                    negative_face_adjacent_pressure_MPa=(p[m.face_to_cells[faces]]/1e6).tolist(),
                    min_cell_volume_m3=float(m.cell_volumes.min()),diagnostic_only=True)
        records.append(record)
        print(json.dumps(record),flush=True)
        np.savez_compressed(out/f'{label}.npz',pressure_all=p,old_pressure_all=values['pa'],
                            delta=values['delta'],bad_cells=cells,bad_faces=faces)
        raise Captured()
    source=textwrap.dedent(inspect.getsource(solver.HMSimulator.trial_step))
    target='            raise StepRejected("Pressure became nonpositive or nonfinite")'
    assert source.count(target)==1
    source=source.replace(target,'            capture(locals())\n'+target)
    old_guess='''    pa = self.grid.pack(old.p, old.p_face, old.fracture_flux, old.well_flux)
    self.grid.set_pressure_boundaries(pa, self.p0)
    sw, u = old.Sw.copy(), old.u.copy()
'''
    for use_predictor in (False,True):
        current=source
        if use_predictor:
            assert current.count(old_guess)==1
            current=current.replace(old_guess,'    pa, sw, u = extrapolated_guess(self, old, dt)\n    self.grid.set_pressure_boundaries(pa, self.p0)\n')
        namespace=dict(vars(solver),capture=capture,extrapolated_guess=extrapolated_guess)
        exec(compile(current,str(__file__)+'::capture','exec'),namespace)
        sim.trial_step=types.MethodType(namespace['trial_step'],sim)
        case=BATCH/'cases/ds_m05_a060/attempt_02'
        with np.load(case/'reference.npz') as ref:
            for name in ('u_ref','a0','initial_mass'):
                setattr(sim,name,ref[name].copy())
            for name in ('un0','ut0','sigma_n0'):
                setattr(sim.mechanics.contact,name,ref[name].copy())
        initial=read_state(case/'state_day_000.npz')
        committed=read_state(case/'state_latest.npz')
        for state,dt in ((initial,172800.),(committed,172800.),(committed,42.1875),(committed,1.)):
            label=f't{state.t:g}_dt{dt:g}_predictor{int(use_predictor)}'
            sim.predictor_previous=initial if state.t else None
            try:
                result,diagnostic=sim.trial_step(state,dt)
                records.append(dict(label=label,accepted_trial_only=True,mass=diagnostic['local_mass_residual'],new_time=result.t))
                print(json.dumps(records[-1]),flush=True)
            except Captured:
                pass
            except Exception as exc:
                records.append(dict(label=label,error=str(exc)))
                print(json.dumps(records[-1]),flush=True)
            driver.dump(out/'evidence.json',records)


if __name__=='__main__':
    main()
