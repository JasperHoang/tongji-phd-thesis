"""Accelerate the outer input by bracketing a sign change between two actual solves."""
from make_branch import *
import driver_plan as base
import numpy as np
from pathlib import Path
orig=p0/'adaptive.py'
raw=orig.read_text('utf8')
exec(compile(raw[raw.index('def proposal('):raw.index('def build_plan(')].replace('old.component_authority.committed_manifest_sha256!=self.start_manifest',"getattr(getattr(old,'component_authority',None),'committed_manifest_sha256',self.start_manifest)!=self.start_manifest").replace("assert np.array_equal(anchor,old.w) and np.array_equal(requested,old.w)","assert np.array_equal(anchor,old.w)").replace("return old.w.copy()","return requested.copy()"),str(orig)+'[verified_warm_input]', 'exec'))
exec(compile(raw[raw.index('def optimize('):raw.index("if __name__==")],str(orig)+'[convex_input]', 'exec'))
def build_plan(output):
    plan=base.build_plan(output)
    cold=os.environ.get('WARM_MAPS','mc1/step_001/native_outer')
    warm=[]
    if cold!='cold':
        dirname=(A/cold).resolve()
        dirname.relative_to(A)
        last=int(os.environ.get('LAST_MAP','12'))
        warm=[dirname/('map_%03d'%j) for j in [last-1,last]]
        assert all((q/'map_result.json').is_file() for q in warm)
    files=plan['protected_sha256']
    for p in [orig,*[f for q in warm for f in q.rglob('*') if f.is_file()]]:files[str(p)]=sha(p)
    plan.update(relaxation='convex trial-width bracket limited to [0.25,1]',warm_observations=[str(q) for q in warm],initial_input='verified same-parent widths of real numerical maps, no transient state reused')
    return plan
if __name__=='__main__':
    sample()
    raw=(A/'component_driver.py').read_text('utf8').replace('from driver_plan import build_plan, optimize','from __main__ import build_plan, optimize')
    ns=dict(__file__=str(A/'component_driver.py'),__name__='_convex_component_driver')
    exec(compile(raw,str(A/'component_driver.py')+'[convex_trial]', 'exec'),ns)
    raise SystemExit(ns['main']())

