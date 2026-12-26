"""Bind the last observed same-parent numerical width as a new initial iterate only."""
from make_branch import sha,read,write,BASE,INPUT,O,R,A
from pathlib import Path
def build_plan(output):
    original=read(R/'candidate_plan.json')
    src=read(R/'actual_committed_step_001_review.json')
    assert src['passed'] and src['source']==str(BASE) and src['prefix_rows']==268 and src['manifest_sha256']=='13f036243002b82b90cda9923919aa85e9546896cdcf56e478cfac6412f2248a'
    files=dict(original['protected_sha256'])
    for p in [*BASE.iterdir(),*INPUT.rglob('*'),R/'actual_committed_step_001_review.json',R/'candidate_plan.json',A/'first_step.py',A/'start_input.py',A/'prepare_real_runtime.py',A/'make_branch.py']:
        if p.is_file():files[str(p)]=sha(p)
    return dict(source=str(BASE),source_manifest_sha256=src['manifest_sha256'],source_history_rows=268,tail_config=str(BASE/'config.json'),rate_m3_s=0.8,maximum_requested_dt_s=.1,maximum_predictor_contact_iterations=original['maximum_predictor_contact_iterations'],unsupported=original['unsupported'],protected_sha256=files,output=str(output),case_id='z1965',maximum_native_attempts=1,maximum_maps_per_attempt=12,maximum_accepted_steps=1,initial_input='observed same-parent full output width as an initial iterate only; no physical state or certificate carried forward',automatic_publication=False)
class Warm:
    def __init__(self,hashes,residual,out):
        self.hashes=hashes; self.residual=residual; self.out=out
    def initial(self,old,dt,Qin):
        import numpy as np
        from passive_supply_capture import replay_snapshot
        m=read(INPUT/'map_result.json')
        p=Path(m['observed_snapshot'])
        assert p.parent==INPUT/'supply_fields'
        snap=read(p)
        assert snap['phase']=='certificate' and snap['actual_certificate']==m['original_supply_certificate']
        gs=p.parent/'component_geometry_history.json'
        assert sha(gs)==snap['source_geometry_history_sha256'] and read(gs)['source_sha256']==self.hashes
        assert sha(p.with_suffix('.npz'))==snap['npz_sha256']
        assert snap['old_time_s']==old.time and snap['dt_s']==dt and snap['area_m2']==old.mesh.EltArea
        replay_snapshot(p)
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
            assert np.isfinite(z['w']).all() and np.min(z['w'])>=0
            assert np.isfinite(z['p']).all() and np.min(z['p'])>=0
            width=np.zeros(old.mesh.NumberOfElts,dtype=z['w'].dtype)
            np.add.at(width,z['parent_ids'],z['w'])
            assert abs(float(np.sum(z['Q']))-float(np.sum(Qin)))<=1.e-15
        with np.load(INPUT/'fresh_map_inputs.npz',allow_pickle=False) as z:
            R=float(self.residual(z['trial_input_width'],width,old.EltRibbon))
            assert R==m['unrelaxed_ribbon_R']==4.312694919609525
        write(self.out/'initial_input_check.json',dict(old_time_s=old.time,dt_s=dt,observation=str(p),reference_R=R,new_physical_steps=0,all_source_identities_verified=True))
        return width
