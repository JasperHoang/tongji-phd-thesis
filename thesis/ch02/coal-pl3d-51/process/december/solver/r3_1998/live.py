"""Verify every accepted state against the exact native supply and live history. Create a restart only on request."""
from terminal import *
from crosscheck import audit
def stage(run,dest):
    info=read(P(read(run/'continuation_manifest.json')['source'])/'resume.json')
    last=read(A/(run.name+'_verified.json'))['steps'][-1]
    p=P(last['raw']); assert sha(p)==last['sha256']
    before=P(read(run/'continuation_manifest.json')['source'])
    assert dest.parent==A and not dest.exists()
    cpy(p,dest/'capture/checkpoint.npz')
    cpy(p.with_name(p.stem+'_schema.json'),dest/'capture/checkpoint_schema.json')
    cpy(run/'config.json',dest/'config.json')
    for f in (run/'results').iterdir():
        if f.name.startswith(('state_','seed_')) or f.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):
            cpy(f,dest/'results'/f.name)
    summary=read(before/'results/summary.json')
    summary.update(original_run=str(run),restored_prefix_raw_time_s=last['time_s'])
    write(dest/'results/summary.json',summary)
    name='accepted_supply_guard/accepted_supply.jsonl'
    journal=dest/'patch_evidence'/name
    journal.parent.mkdir(exist_ok=True,parents=True)
    certs={}
    for folder in [before/'patch_evidence',P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
        for row in lines(folder/name):
            if row['passed'] and row['time_s']<=last['time_s']+1e-10:certs[json.dumps(row,sort_keys=True)]=row
    journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf-8')
    hist=rows(dest)
    assert abs(float(hist[-1]['time_s'])-last['time_s'])<1.e-10
    info.update(dt=last['dt'],t=last['time_s'],parent=str(p),parent_sha256=sha(p),added=last['added_m3'],certs=len(certs),history_length=len(hist))
    write(dest/'resume.json',info)
if __name__=='__main__':
    run=A/sys.argv[1]
    assert run.parent==A
    chain=[]; node=run
    while True:
        assert node.parent==A
        verify(node)
        branch=read(A/(node.name+'_verified.json'))
        chain=branch['steps']+chain
        manifest=read(node/'continuation_manifest.json')
        src=P(manifest['source'])
        resume=read(src/'resume.json')
        assert sha(P(manifest['checkpoint']))==resume['parent_sha256']==sha(P(resume['parent']))
        if src==A/'source':break
        node=P(resume['parent']).parents[2]
    all_rows=rows(run); prefix=rows(A/'source')
    checked_count=len(prefix)+len(chain)
    assert all_rows[:len(prefix)]==prefix and len(all_rows)>=checked_count
    # A running solver may append newer committed rows during independent replay.
    # The accepted index read at the start of the replay defines its snapshot.
    hist=all_rows[:checked_count]
    assert len(rows(run))>=len(all_rows) and rows(run)[:len(all_rows)]==all_rows
    if len(sys.argv)>2:assert hist==all_rows
    assert all(abs(float(h['time_s'])-r['time_s'])<1.e-10 for h,r in zip(hist[len(prefix):],chain))
    q=dict(passed=True,depth_m=1998,source=read(A/'source/resume.json'),steps=chain,seed_volume_m3=read(A/'source/results/summary.json')['seed_volume_m3'])
    review=audit(q)
    review.update(history_rows=len(hist),prefix_rows=len(prefix),last=chain[-1],terminal_claimed=False,
                  observed_rows_after_replay=len(all_rows),scope='Committed full states present when this replay began')
    write(A/(run.name+'_live_checked.json'),review)
    print(json.dumps(review['last'],ensure_ascii=False,indent=2))
    if len(sys.argv)>2:stage(run,A/sys.argv[2])
