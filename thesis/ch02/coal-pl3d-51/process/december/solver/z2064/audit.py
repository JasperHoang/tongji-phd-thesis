"""Use the untouched historical independent nine-test method on each new full state."""
from seal import s,W,Path,sys
import math
def audit(label,tag):
    s.R=run=W/label/'run'
    snapshot=run.parent/tag
    state=s.snapshot(snapshot)
    rows=state['rows'][len(state['prefix']):]
    assert len(state['index'])==len(rows)>0
    records=[]
    parent=state['checkpoint']
    old=s.decode(Path(parent['path']))
    s.exact_certificate(old,state['certs'])
    certs=[]
    for row in rows:
        record,old,cert=s.audit_step(state,old,parent,row)
        assert record['old_time_s']==(records[-1]['time_s'] if records else state['manifest']['checkpoint_time_s'])
        parent=record['full_state']
        records.append(record)
        certs.append(cert)
    cfg=state['cfg']
    seed=state['summary']['seed_time_s']
    added=s.pumped(cfg,float(old.time),seed)
    assert abs(added-float(rows[-1]['pumped_since_seed_m3']))<1e-10
    assert abs(s.pumped(cfg,cfg['final_time_s'],seed)-3.6)<1.e-10
    result=dict(passed=True,original_checks_per_step=9,accepted=len(records),new_PDE_calls=0,
        audited_utc=s.now(),parent_rows=len(state['prefix']),last_time_s=float(old.time),
        last_postseed_s=float(old.time)-seed,last_added_volume_m3=added,remaining_m3=3.6-added,
        min_pressure_Pa=min(c['minimum_fluid_pressure_pa'] for c in certs),
        last_R=records[-1]['unrelaxed_R'],max_R=max(r['unrelaxed_R'] for r in records),
        max_step_mass_relative_error=max(r['step_mass_relative_error'] for r in records),
        max_cumulative_relative_error=max(r['cumulative_relative_error'] for r in records),
        last_state=parent,terminal_qualification_claimed=False)
    s.verify_hashes(state['static_sha256'])
    s.verify_snapshot_prefixes(state['snapshot_prefixes'])
    s.write(snapshot/'independent_audit.json',dict(**result,records=records))
    print(result,flush=True)
    return result
if __name__=='__main__':
    audit(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'audit')
