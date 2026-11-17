"""Full-field direct/shifted standard-fracture comparison in isolated processes."""
from pathlib import Path
import os,sys,json,hashlib,time
ROOT=Path(__file__).resolve().parent
job=json.loads(Path(sys.argv[1]).read_text('utf-8'))
os.environ.pop('DSS_RECYCLED_LINEAR',None)
os.environ.pop('DSS_SHIFTED_LINEAR',None)
if job['pilot_solver']=='shifted':os.environ['DSS_SHIFTED_LINEAR']='1'
import compute_job as worker
import numpy as np
native_step=worker.engine._step
elapsed=0.;fields={};dimensions={};times=[]

def capture(s,old,guess,dt,tol,nmax):
    global elapsed,dimensions
    result=native_step(s,old,guess,dt,tol,nmax)
    if result[0] is not None:
        elapsed+=dt;times.append(elapsed)
        dimensions={'matrix_cells':s.Nm,'fracture_cells':s.nf,'free_unknowns':int(s.free.size)}
        for day in [1.,3.,7.,15.,30.]:
            if abs(elapsed-day*86400)<1e-5:fields[day]=result[0].copy()
    return result

worker.engine._step=capture
start=time.perf_counter();worker.main(job)
assert sorted(fields)==[1.,3.,7.,15.,30.]
dest=ROOT/'outputs'/job['batch'];dest.mkdir(parents=True,exist_ok=True)
np.savez_compressed(dest/'full_pressure_reports.npz',D_Pa=np.array(list(fields.values())),days=np.array(list(fields)),accepted_times_s=times)
record={'pilot_solver':job['pilot_solver'],'job':job,'dimensions':dimensions,'wall_s':time.perf_counter()-start,
        'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'All matrix and fracture pressure unknowns at five report times; same standard-fracture configuration.'}
(dest/'comparison_provenance.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
