"""Residual-based convex damping of numerical front input only. No extrapolation."""
from make_branch import A,R,O,read,write,sha,BASE
from pathlib import Path
import os,sys
import continue_tail as base
import numpy as np
def proposal(previous,x,y):
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.min(x)>=0 and np.min(y)>=0
    dr=y-x
    beta=np.ones_like(dr)
    if previous is not None:
        px,py=previous
        # Bracket an alternating component from its two actual residuals. The estimate
        # is limited to a convex interpolation of the input and the newly solved output.
        pr=py-px
        flip=(pr*dr<0) & ((x-px)*pr>0)
        beta[flip]=np.clip((x[flip]-px[flip])/(pr[flip]-dr[flip]),.25,1.)
    z=y.copy()
    damp=beta<1.
    z[damp]=x[damp]+beta[damp]*dr[damp]
    assert np.all(z>=np.minimum(x,y)) and np.all(z<=np.maximum(x,y))
    return z,beta
def verified_frame(d,outer,old,dt,Qin):
    from passive_supply_capture import replay_snapshot
    m=read(d/'map_result.json')
    p=Path(m['observed_snapshot'])
    assert p.parent==d/'supply_fields'
    snap=read(p);gs=p.parent/'component_geometry_history.json'
    assert snap['phase']=='certificate' and snap['actual_certificate']==m['original_supply_certificate'] and m['original_finite_result']
    assert sha(gs)==snap['source_geometry_history_sha256'] and read(gs)['source_sha256']==outer.source_sha256
    assert sha(p.with_suffix('.npz'))==snap['npz_sha256']
    assert snap['old_time_s']==old.time and snap['dt_s']==dt and snap['area_m2']==old.mesh.EltArea
    replay_snapshot(p)
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as f:
        assert np.isfinite(f['w']).all() and np.min(f['w'])>=0 and np.isfinite(f['p']).all() and np.min(f['p'])>=0
        width=np.zeros(old.mesh.NumberOfElts,dtype=f['w'].dtype);np.add.at(width,f['parent_ids'],f['w'])
        q=np.zeros(old.mesh.NumberOfElts,dtype=f['Q'].dtype);np.add.at(q,f['parent_ids'],f['Q'])
        assert np.array_equal(q,Qin)
    with np.load(d/'fresh_map_inputs.npz',allow_pickle=False) as f:trial=f['trial_input_width']
    assert float(outer.globalized.residual(trial,width,old.EltRibbon))==m['unrelaxed_ribbon_R']
    return trial,width
def next_trial(self,old,dt,Qin,anchor,requested):
    path=self.output/('numerical_%03d.json'%(self.calls+1))
    if self.calls==0:
        if not self.warm or old.component_authority.committed_manifest_sha256!=self.start_manifest:
            self.previous_pair=None
            assert np.array_equal(anchor,old.w) and np.array_equal(requested,old.w)
            write(path,dict(initial='cold_accepted_width',physical_steps=0))
            return old.w.copy()
        previous,current=[verified_frame(d,self,old,dt,Qin) for d in self.warm]
        assert np.array_equal(previous[1],current[0])
        self.previous_pair=previous
        anchor,requested=current
    trial,beta=proposal(self.previous_pair,anchor,requested)
    self.previous_pair=(anchor.copy(),requested.copy())
    write(path,dict(min_beta=float(np.min(beta)),max_beta=float(np.max(beta)),count_damped=int(np.sum(beta<1)),no_extrapolation=True,numerical_input_only=True,actual_physical_steps=0))
    return trial
def build_plan(output):
    plan=base.build_plan(output)
    restart=os.environ.get('P11_WARM_DIR','r3/step_001/native_outer')
    warm=[]
    if restart!='cold':
        d=(A/restart).resolve();d.relative_to(A)
        last=int(os.environ.get('P11_LAST_MAP','4'))
        warm=[d/('map_%03d'%i) for i in [last-1,last]]
    files=plan['protected_sha256']
    paths=[A/'adaptive.py',A/'algebra_case/report.json']
    assert read(paths[-1])['exact_reproduction']
    for d in warm:paths.extend(d.rglob('*'))
    for p in paths:
        if p.is_file():files[str(p)]=sha(p)
    plan.update(relaxation='adaptive scalar for each coordinate, convex in [0.25, 1]',warm_observations=list(map(str,warm)),initial_input='verified same-parent consecutive observed maps for first input only' if warm else 'cold committed width')
    return plan
def optimize(plan,ComponentOuter,output):
    from algebra import install,rewrite
    cache,src=install()
    assert src==read(A/'algebra_validation.json')['transformed_sources']
    ComponentOuter.start_manifest=plan['source_manifest_sha256']
    ComponentOuter.warm=[Path(p) for p in plan['warm_observations']]
    ComponentOuter.next_trial=next_trial
    ComponentOuter.extended,new=rewrite(ComponentOuter.extended,[("trial = np.asarray(anchor) + .5 * (requested - anchor)","trial = self.next_trial(old,dt,Qin,anchor,requested)")])
    write(output/'runtime_sources.json',dict(**src,iteration=new))
    return cache
def sample():
    for slope in [-.7335,-.12,-1.,-.02]:
        y=lambda x:1.+slope*(x-1.)
        a=np.array([.1,1.,1.25]);b=y(a);c=y(b)
        z,beta=proposal((a,b),b,c)
        assert np.allclose(z,1.,rtol=0,atol=5.e-15)
    print('Convex damping control passed',flush=True)
if __name__=='__main__':
    sample()
    raise SystemExit(base.main())
