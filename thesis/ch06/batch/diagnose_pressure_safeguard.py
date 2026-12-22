"""Test positivity-preserving Newton damping under unchanged acceptance limits."""
import os
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='4'
import sys
from pathlib import Path
import inspect
import textwrap
import types
from dataclasses import replace
import numpy as np
import json

BATCH=Path(__file__).resolve().parent
sys.path.insert(0,str(BATCH/'runtime_aux_wi'))
import compute as driver
import solver
from linear_acceleration import install,install_mixed_anderson


def main():
    output=BATCH/'diagnostics/pressure_safeguard_ds_m05_a060'
    output.mkdir(exist_ok=False)
    cfg=driver.LayerConfig.from_json(BATCH/'inputs/ds_m05_a060/config/layers.json')
    driver.configure_linear_solver('pardiso')
    install()
    sim=driver.build_model(cfg,driver.load_mesh(cfg.resolve_mesh_path()),driver.parse_args([]))
    sim.time=replace(sim.time,anderson_depth=4)
    install_mixed_anderson(sim)
    trace=[]
    def safeguard(pa,delta,iteration):
        selected=sim.grid.is_pressure&(delta<0)
        factor=min(1.,.9*float(np.min(-pa[selected]/delta[selected],initial=np.inf)))
        if factor<1:
            trace.append(dict(iteration=iteration,factor=factor,
                              minimum_pressure_MPa=float(pa[sim.grid.is_pressure].min()/1e6)))
            print('DAMP '+json.dumps(trace[-1]),flush=True)
        return factor*delta
    source=textwrap.dedent(inspect.getsource(solver.HMSimulator.trial_step))
    target='        next_pa = pa+delta'
    assert source.count(target)==1
    source=source.replace(target,'        delta = safeguard(pa,delta,iteration)\n'+target)
    namespace=dict(vars(solver),safeguard=safeguard)
    exec(compile(source,str(__file__)+'::safeguarded_trial','exec'),namespace)
    sim.trial_step=types.MethodType(namespace['trial_step'],sim)
    sim.iteration_observer=lambda values: print('ITER '+json.dumps(values),flush=True)
    try:
        result,diag=sim.trial_step(sim.state,2*86400.)
        record=dict(passed=True,diagnostic_only=True,diagnostics=diag,
                    minimum_cell_pressure_MPa=float(result.p.min()/1e6),
                    minimum_face_pressure_MPa=float(result.p_face.min()/1e6),
                    safeguards=trace)
        with (output/'accepted_trial.npz').open('wb') as stream:
            np.savez_compressed(stream,**vars(result))
    except Exception as exc:
        record=dict(passed=False,error=str(exc),safeguards=trace,diagnostic_only=True)
    driver.dump(output/'evidence.json',record)
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
