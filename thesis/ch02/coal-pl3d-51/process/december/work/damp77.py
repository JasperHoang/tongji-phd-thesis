"""Conservative numerical input control. Every physical state requires all original checks."""
import os,sys,traceback
from pathlib import Path
here=Path(__file__).resolve()
A=here.parents[1]/'solver/r3_1977'
name,start,cut,ref,relax=sys.argv[1:]
assert name.startswith('early') and name.isalnum()
assert .25<=float(relax)<=1
p=A/name
assert not p.exists()
sys.path[:0]=[str(A)]
os.environ.update(CASE_DT=str(cut),RESUME=start,WARM_MAPS='cold')
os.chdir(A)
import numpy as np
import ledger_restart as lf
from ledger_restart import *
fast=A.parent/'r3_1977speed'
use_speed=read(fast/'comparison.json')
assert use_speed['passed'] and use_speed['all_certificates_and_volumes_match_archive_exactly'] and use_speed['all_Carter_increments_identical']
def build_plan(output):
    plan=lf.build_plan(output)
    files=[here,fast/'equivalent.py',fast/'comparison.json']
    if ref!='-':
        files.extend(f for f in (A/ref).rglob('*') if f.is_file())
    for item in files:plan['protected_sha256'][str(item)]=sha(item)
    plan.update(initial_input='verified first map, convex input damping only, no physical data changed' if ref!='-' else 'cold start from accepted widths',
      first_map_input=ref,first_map_beta=float(relax),speed_reference=str(fast/'comparison.json'))
    return plan
def optimize(plan,ComponentOuter,output):
    cache=lf.optimize(plan,ComponentOuter,output)
    original=ComponentOuter.next_trial
    def next_trial(self,old,dt,Qin,anchor,requested):
        if self.calls!=0 or self.start_manifest!=old.component_authority.committed_manifest_sha256 or ref=='-':
            return original(self,old,dt,Qin,anchor,requested)
        x,y=convex.verified_frame(A/ref,self,old,dt,Qin)
        beta=float(relax)
        trial=x+beta*(y-x)
        assert np.all(np.isfinite(trial)) and np.min(trial)>=0 and np.all(trial>=np.minimum(x,y)) and np.all(trial<=np.maximum(x,y))
        self.previous_pair=(x.copy(),y.copy())
        write(self.output/'numerical_001.json',dict(min_beta=beta,max_beta=beta,no_extrapolation=True,actual_physical_steps=0,numerical_input_only=True,reference=str(A/ref)))
        return trial
    ComponentOuter.next_trial=next_trial
    return cache
def install_birth():
    lf.install_birth()
    sys.path.insert(0,str(fast))
    import equivalent
    equivalent.install()
if __name__=='__main__':
    sys.argv=['ledger_restart.py','--case','z1977','--output',str(p)]
    with (A/(name+'.log')).open('x',encoding='utf8',buffering=1) as log:
        sys.stdout=sys.stderr=log
        src=(A/'ledger_restart.py').read_text(encoding='utf-8-sig')
        src=src[src.index("if __name__=='__main__'"):]
        try:exec(compile(src,str(A/'ledger_restart.py')+'[main]', 'exec'),globals())
        except Exception:traceback.print_exc();raise SystemExit(1)

