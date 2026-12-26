from transition_restart import *
import transition_restart,convex
import numpy as np
def build_plan(output):
    plan=transition_restart.build_plan(output)
    d=(A/os.environ['OBSERVED']).resolve();d.relative_to(A)
    assert read(d/'map_result.json')['original_supply_certificate']
    for p in d.rglob('*'):
        if p.is_file():plan['protected_sha256'][str(p)]=sha(p)
    plan.update(single_observation=str(d),first_numerical_factor=float(os.environ['TRIAL_BLEND']),
                initial_input='Same-parent positive certified previous trial widths only. Convex re-evaluation under exact same step and unchanged state.')
    return plan
def optimize(plan,ComponentOuter,output):
    cache=convex.optimize(plan,ComponentOuter,output)
    standard=ComponentOuter.next_trial
    def warm(self,old,dt,Qin,anchor,requested):
        if self.calls!=0 or old.component_authority.committed_manifest_sha256!=self.start_manifest:
            return standard(self,old,dt,Qin,anchor,requested)
        one=P(plan['single_observation'])
        x,y=convex.verified_frame(one,self,old,dt,Qin)
        beta=plan['first_numerical_factor'];assert 0<beta<1
        trial=x+beta*(y-x)
        assert np.all(trial>=np.minimum(x,y)) and np.all(trial<=np.maximum(x,y))
        self.previous_pair=(x.copy(),y.copy())
        write(self.output/'numerical_001.json',dict(raw_map=str(one),numerical_only=True,beta=beta,no_extrapolation=True,
            same_starting_time_dt_and_physical_schedule=True,actual_physical_steps=0))
        return trial
    ComponentOuter.next_trial=warm
    return cache
if __name__=='__main__':
    text=(A/'transition_restart.py').read_text('utf-8-sig')
    exec(compile(text[text.index("if __name__=='__main__':"):],str(A/'transition_restart.py')+'[verified input only]','exec'))


