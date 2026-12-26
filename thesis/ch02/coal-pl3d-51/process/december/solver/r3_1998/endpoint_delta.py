"""Compare the new independent endpoint against the exact archived 1998 m frame, retaining both."""
from crosscheck import *

def derived(raw):
    grid=asgrid(raw,1998)
    f=grid['fill_fraction'].reshape(int(grid['ny']),int(grid['nx']))
    x,y=grid['front_segments_m'][:,[0,2]],grid['front_segments_m'][:,[1,3]]
    return dict(L_m=float(f.sum(axis=1).max()*grid['hx_m']),H_m=float(f.sum(axis=0).max()*grid['hy_m']),
            W_mm=float(np.max(raw.w)*1000),area_m2=float(f.sum()*raw.mesh.EltArea),
            volume_m3=float(raw.w.sum()*raw.mesh.EltArea),leakoff_m3=float(raw.LkOffTotal),
            front_span_m=float(np.ptp(x)),front_height_m=float(np.ptp(y)),
            front_top_depth_m=float(y.min()),front_bottom_depth_m=float(y.max()))

def main():
    q=read(A/'qualified.json')
    original=read(A/'source/resume.json')
    copied=A/'source/capture/checkpoint.npz'
    before=P(original['parent']);final=P(q['full_state']['path'])
    assert sha(copied)==sha(before)==original['parent_sha256']==q['source']['parent_sha256']
    assert sha(final)==q['full_state']['sha256'] and final!=before and q['passed'] and q['preserved_prefix']
    run=final.parents[2]
    assert run==A/'matched'
    v=read(run/'results/validation.json')
    independent=read(run/'independent_continuation_audit.json')
    assert independent['passed'] and independent['require_terminal'] and v['passed']
    j=read(A/'independent_integral.json')
    n=read(A/'neighbor_and_mass_check.json')
    w=read(A/'matched_warm_final.json')
    t=read(A/'matched_dt_final.json')
    assert w['terminal'] and t['terminal'] and all(r['passed'] for r in [j,n,w,t])
    assert len(n['steps'])==q['new_steps']==t['steps']==w['accepted_steps']==len(j['pressure_evidence'])
    assert j['verified_history_rows']==q['history_rows']==q['prefix_rows']+q['new_steps']
    assert read(run/'patch_evidence/ssd_spool.json')['sync_finished']
    old=decode(before);new=decode(final)
    assert old.time==original['t'] and new.time==q['raw_time_s']
    for k in ('CenterCoor','NeiElements'):assert np.array_equal(getattr(old.mesh,k),getattr(new.mesh,k))
    pre,post=derived(old),derived(new)
    for k,vv in q['metrics'].items():assert abs(post[k]-vv)<1.e-10
    for k,l in {'front_span_m':'length_m','front_height_m':'height_m','front_top_depth_m':'top_depth_m','front_bottom_depth_m':'bottom_depth_m'}.items():
        assert abs(post[k]-j['front_extents'][l])<1.e-10
    delta={k:post[k]-pre[k] for k in post}
    added=q['added_volume_m3']-original['added']
    assert abs(added-(new.time-old.time)*q['tail_m3_s'])<1e-10
    assert abs(added-delta['volume_m3']-delta['leakoff_m3'])<1e-9
    reports=['qualified.json','accepted.csv','independent_integral.json','neighbor_and_mass_check.json','matched_warm_final.json','matched_dt_final.json',
             'warm_tests.log','test_warm.py','dt_diagnosis.py','endpoint_delta.py','matched/independent_continuation_audit.json',
             'matched/results/validation.json','matched/results/history.csv','matched/execution.json','matched/continuation_manifest.json',
             'matched_launch.json','matched_driver.py.txt','matched_entry.py.txt','matched/effective_pressure.py','input_validation.json']
    obj=dict(passed=True,base_frame_preserved=True,base_frame=str(before),base_sha256=sha(before),
        terminal_frame=str(final),terminal_sha256=sha(final),source_added_m3=original['added'],terminal_added_m3=q['added_volume_m3'],
        continuation_s=new.time-old.time,continuation_m3=added,tail_rate_m3_s=q['tail_m3_s'],new_accepted_steps=q['new_steps'],
        source_metrics=pre,terminal_metrics=post,delta_terminal_minus_source=delta,
        notes=['L_m and H_m use maximum row and column sums of fractional occupancy, as in work/data.py.',
               'front_span_m and front_height_m are extrema across all front segment endpoints.',
               'The comparison uses the same inherited injection schedule. Added volume always excludes seed volume.'],
        report_sha256={f:sha(A/f) for f in reports})
    write(A/'endpoint_delta.json',obj)
    print(json.dumps({k:v for k,v in obj.items() if k not in ('report_sha256','notes')},indent=1,ensure_ascii=False))
if __name__=='__main__':main()

