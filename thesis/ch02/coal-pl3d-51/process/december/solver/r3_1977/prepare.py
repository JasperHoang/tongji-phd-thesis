"""Re-create a hash-verified native checkpoint, preserving the original seed clock and rate history."""
from pathlib import Path as P
import sys,json
A=P(__file__).resolve().parent
D=int(A.name.split('_')[-1])
sys.path.insert(0,str(A.parents[1]/'work'))
from native import *
def lines(p): return [json.loads(x) for x in p.read_text('utf-8-sig').splitlines() if x.strip()]
def make(previous,run,dest,p,t,added):
    manifest=read(run/'continuation_manifest.json')
    script=next(P(path) for path in manifest['sources_sha256'] if path.endswith('high_rate_continue_full_state.py'))
    assert sha(script)==manifest['sources_sha256'][str(script)]
    cpy(p,dest/'capture/checkpoint.npz'); cpy(p.with_name(p.stem+'_schema.json'),dest/'capture/checkpoint_schema.json')
    cpy(run/'config.json',dest/'config.json'); cfg=read(run/'config.json')
    for f in (run/'results').iterdir():
        if f.name.startswith(('state_','seed_')) or f.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):cpy(f,dest/'results'/f.name)
    summary=read(previous/'results/summary.json')
    summary.update(original_run=str(run),restored_prefix_raw_time_s=t,derived_prefix_only=True,reached_final_time=False)
    write(dest/'results/summary.json',summary)
    name='accepted_supply_guard/accepted_supply.jsonl'
    journal=dest/'patch_evidence'/name;journal.parent.mkdir(exist_ok=True,parents=True);certs={}
    for folder in [previous/'patch_evidence',P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
        for row in lines(folder/name):
            if row['passed'] and row['time_s']<=t:certs[json.dumps(row,sort_keys=True)]=row
    journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf-8')
    hist=list(csv.DictReader((dest/'results/history.csv').open(encoding='utf-8-sig')))
    assert float(hist[-1]['time_s'])==t and abs(float(hist[-1]['pumped_since_seed_m3'])-added)<1.e-10
    dt=t-float(hist[-2]['time_s']); rate=cfg['injection_schedule'][-1]['rate_m3_s']*60
    assert abs(added+(cfg['final_time_s']-t)*rate/60-3.6)<1.e-9
    assert hist and dt>0
    info=dict(depth=D,dt=dt,t=t,parent=str(p),parent_sha256=sha(p),added=added,certs=len(certs),history_length=len(hist),entry=str(script),entry_sha256=sha(script),rate=rate,final_time=cfg['final_time_s'])
    write(dest/'resume.json',info)
    cpy(run/'continuation_manifest.json',dest/'ancestor_continuation_manifest.json')
    write(dest/'source_sha256.json',{str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file() and f.name!='source_sha256.json'})
    print(info)
if __name__=='__main__':
    if len(sys.argv)==1:
        row=next(r for r in read(V/'snapshot/comparison.json')['source_rows'] if r['depth_m']==D)
        run=P(row['source_run']);p=P(row['source'])
        idx=lines(run/'capture/accepted_full_index.jsonl')[-1]; t=idx['time_s']
        assert abs(t-row['seed_time_s']-row['elapsed_s'])<1.e-10
        assert sha(p)==idx['full_state']['sha256']==row['source_sha256'] and sha(p.with_name(p.stem+'_schema.json'))==row['source_schema_sha256']
        make(P(read(run/'continuation_manifest.json')['source']),run,A/'source',p,t,row['added_volume_m3'])
    else:
        run=A/sys.argv[1];last=read(A/(run.name+'_verified.json'))['steps'][-1]
        p=P(last['raw']);assert sha(p)==last['sha256']
        make(P(read(run/'continuation_manifest.json')['source']),run,A/sys.argv[2],p,last['time_s'],last['added_m3'])
