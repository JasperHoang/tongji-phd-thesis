from pathlib import Path as P
import sys, json
A=P(__file__).resolve().parent
sys.path.insert(0,str(A.parents[1]/'work'))
from native import *
root=W/'solver/z2019'
def lines(p):return [json.loads(x) for x in p.read_text('utf-8-sig').splitlines() if x.strip()]
def branch(previous,run,dest):
    info=read(previous/'resume.json'); last=read(run.parent/(run.name+'_verified.json'))['steps'][-1]
    p=P(last['raw'])
    if run==root/'native2':
        row=next(r for r in read(W/'work/native_only/source.json') if r['depth_m']==2019)
        assert p==P(row['raw_state']) and sha(p)==last['sha256']==row['raw_sha256']
    assert sha(p)==last['sha256']
    cpy(p,dest/'capture/checkpoint.npz'); cpy(p.with_name(p.stem+'_schema.json'),dest/'capture/checkpoint_schema.json');cpy(run/'config.json',dest/'config.json')
    for f in (run/'results').iterdir():
        if f.name.startswith(('state_','seed_')) or f.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):cpy(f,dest/'results'/f.name)
    summary=read(previous/'results/summary.json'); summary.update(original_run=str(run),restored_prefix_raw_time_s=last['time_s']);write(dest/'results/summary.json',summary)
    name='accepted_supply_guard/accepted_supply.jsonl'
    journal=dest/'patch_evidence'/name;journal.parent.mkdir(exist_ok=True,parents=True);certs={}
    for folder in [previous/'patch_evidence',P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
        for row in lines(folder/name):
            if row['passed'] and row['time_s']<=last['time_s']+1e-10:certs[json.dumps(row,sort_keys=True)]=row
    journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf-8')
    hist=list(csv.DictReader((dest/'results/history.csv').open(encoding='utf-8-sig')))
    assert abs(float(hist[-1]['time_s'])-last['time_s'])<1.e-10
    info.update(dt=last['dt'],t=last['time_s'],parent=str(p),parent_sha256=sha(p),added=last['added_m3'],certs=len(certs),history_length=len(hist))
    write(dest/'resume.json',info)
    print(info)
if __name__=='__main__':
    if len(sys.argv)==1:
        branch(root/'prefix',root/'native2',A/'source')
        cpy(W/'solver/z2064/anderson.py',A/'anderson.py')
        cpy(W/'solver/z2067/direct_front.py',A/'direct_front.py')
    else:
        r=A/sys.argv[1]; branch(P(read(r/'continuation_manifest.json')['source']),r,A/sys.argv[2])
