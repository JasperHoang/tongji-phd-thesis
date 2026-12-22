"""Freeze a positivity-preserving iteration variant; physical equations unchanged."""
from pathlib import Path
import shutil
import json
import hashlib

BATCH=Path(__file__).resolve().parent
original=BATCH/'runtime_aux_wi'
runtime=BATCH/'runtime_pressure_guard'
runtime.mkdir(exist_ok=False)
(runtime/'core').mkdir()
for path in original.glob('*.py'):
    shutil.copy2(path,runtime/path.name)
for path in (original/'core').glob('*.py'):
    shutil.copy2(path,runtime/'core'/path.name)
guard='''"""Bound a Newton pressure decrement without changing its residual equation."""
import numpy as np


def positive_pressure_step(pressure,delta,is_pressure):
    """Keep at least 10 percent of current positive pressure per iteration.

    All entries share one step multiplier, including auxiliary fluxes. There is
    no clipping of pressure or alteration of the converged physical equations.
    The caller retains finite/positive-pressure and all residual acceptance tests.
    """
    selected=is_pressure & (delta<0)
    fraction=min(1.,.9*float(np.min(-pressure[selected]/delta[selected],initial=np.inf)))
    return (delta if fraction==1. else fraction*delta),fraction
'''
(runtime/'core/pressure_safeguard.py').write_text(guard,encoding='utf-8')
path=runtime/'core/solver.py'
source=path.read_text(encoding='utf-8')
replacements={
    'from numerics import StepRejected, solve_sparse':'from numerics import StepRejected, solve_sparse\nfrom pressure_safeguard import positive_pressure_step',
    "        mass_error = face_error = change_p = change_s = float('inf')":"        mass_error = face_error = change_p = change_s = float('inf')\n        limited_steps,minimum_step_fraction = 0,1.",
    '            next_pa = pa+delta':'''            delta,step_fraction = positive_pressure_step(pa,delta,self.grid.is_pressure)
            limited_steps += int(step_fraction < 1.)
            minimum_step_fraction = min(minimum_step_fraction,step_fraction)
            next_pa = pa+delta''',
    "'iterations': iteration, 'local_mass_residual': mass_error":"'iterations': iteration, 'local_mass_residual': mass_error,\n                              'pressure_step_limited_iterations': limited_steps,\n                              'minimum_pressure_step_fraction': minimum_step_fraction"
}
for before,after in replacements.items():
    assert source.count(before)==1,before
    source=source.replace(before,after)
compile(source,str(path),'exec')
path.write_text(source,encoding='utf-8')
path=runtime/'verify_run.py'
source=(original/'verify_saved_reference.py').read_text(encoding='utf-8')
old='        assert state.p.min()>0 and state.Sw.min()>=0 and state.Sw.max()<=1'
assert source.count(old)==1
source=source.replace(old,old+'\n        assert state.p_face.min()>0, "Saved physical face pressures must remain positive"')
path.write_text(source,encoding='utf-8')
path=runtime/'compute.py'
source=path.read_text(encoding='utf-8')
old="numerical_representation='Auxiliary WI flux unknowns; exact elimination recovers original V5 WI law; physical parameters and tolerances unchanged'"
assert source.count(old)==1
source=source.replace(old,"numerical_representation='Equivalent auxiliary WI law plus positivity-preserving Newton update; all physical equations and acceptance tolerances unchanged'")
path.write_text(source,encoding='utf-8')
proof=dict(status='candidate_not_yet_validated',physical_parameter_changes=False,mesh_changes=False,
           acceptance_tolerance_changes=False,purpose='Prevent a transient negative face-pressure Newton update; retain positive converged face pressures.',
           files_sha256={str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(runtime.rglob('*.py'))})
(runtime/'candidate_manifest.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
print('Pressure-step safeguard runtime frozen.')
