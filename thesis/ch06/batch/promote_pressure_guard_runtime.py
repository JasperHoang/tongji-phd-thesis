"""Register independent evidence and queue only the last unresolved case."""
from pathlib import Path
import json
import hashlib
import numpy as np
import psutil
from batch_manager import BATCH,read_json,dump,write_status,now
from batch_manager_resumable import archive_attempt,write_results

normal=BATCH/'diagnostics/pressure_guard_ds_p00_a000_2d'
problem=BATCH/'diagnostics/pressure_guard_ds_m05_a060_2d'
for run in (normal,problem):
    proof=read_json(run/'readback_verification_partial.json')
    assert proof['passed'] and proof['checked_days']==[0,2]
with np.load(normal/'state_day_002.npz') as new, np.load(BATCH/'cases/ds_p00_a000/attempt_01/state_day_002.npz') as original:
    fields=('p','u','Sw','aperture_hydraulic','cumulative_well_volume')
    differences={name:float(np.max(np.abs(new[name]-original[name]))) for name in fields}
    assert differences['p']<.2
    assert differences['u']<1e-8 and differences['Sw']<1e-8
    assert differences['aperture_hydraulic']<1e-8 and differences['cumulative_well_volume']<1e-6
    history=json.loads(str(new['history_json']))
    assert sum(h['pressure_step_limited_iterations'] for h in history)==0
with np.load(problem/'state_day_002.npz') as saved:
    history=json.loads(str(saved['history_json']))
    assert saved['p'].min()>0 and saved['p_face'].min()>0
    assert sum(h['pressure_step_limited_iterations'] for h in history)==1
    assert history[-1]['local_mass_residual']<=1e-10
dump(BATCH/'pressure_guard_actual_comparison.json',dict(passed=True,normal_case='ds_p00_a000',day=2,
                                                       maximum_absolute_differences=differences,
                                                       normal_case_safeguards_applied=0,
                                                       problem_case_safeguards_applied=1,
                                                       physical_inputs_changed=False))
runtime=BATCH/'runtime_pressure_guard'
proof=read_json(runtime/'candidate_manifest.json')
for relative,expected in proof['files_sha256'].items():
    assert hashlib.sha256((runtime/relative).read_bytes()).hexdigest()==expected
proof.update(status='validated_for_batch',validated_utc=now(),
             evidence=['pressure_safeguard_tests.log','pressure_guard_actual_comparison.json',
                       str(normal/'readback_verification_partial.json'),str(problem/'readback_verification_partial.json')])
dump(runtime/'candidate_manifest.json',proof)
state=read_json(BATCH/'batch_status.json')
assert not psutil.pid_exists(state['manager_pid'])
case=next(c for c in state['cases'] if c['case_id']=='ds_m05_a060')
assert case['status']=='failed'
archive_attempt(case)
case.update(runtime_name='runtime_pressure_guard',resume_from=str(problem),
            retry_reason='Positivity-preserving Newton step; actual2day and independent readback passed; physical equations and acceptance unchanged.')
state.update(status='ready_to_resume',end_day=365)
write_status(state)
write_results(state)
print(json.dumps(dict(runtime_validated=True,normal_case_comparison=differences,counts=state['counts'])))
