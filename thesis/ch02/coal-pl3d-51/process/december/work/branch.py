from native import *
from verify import verify,lines
d=2067
root=W/'solver/z2067'
s=root/'wide'
dest=root/'second'
verify(s)
info=read(root/'prefix/resume.json')
last=read(root/'wide_verified.json')['steps'][3]
p=P(last['raw'])
assert last['sha256']==sha(p)
cpy(p,dest/'capture/checkpoint.npz')
cpy(p.with_name(p.stem+'_schema.json'),dest/'capture/checkpoint_schema.json')
cpy(s/'config.json',dest/'config.json')
cpy(W/'solver/z2061/direct_front.py',root/'direct_front.py')
for f in (s/'results').iterdir():
    if f.name.startswith(('state_','seed_')) or f.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):cpy(f,dest/'results'/f.name)
summary=read(root/'prefix/results/summary.json');summary.update(original_run=str(s),restored_prefix_raw_time_s=last['time_s'])
write(dest/'results/summary.json',summary)
name='accepted_supply_guard/accepted_supply.jsonl'
journal=dest/'patch_evidence'/name;journal.parent.mkdir(exist_ok=True,parents=True)
certs={}
for folder in [root/'prefix/patch_evidence',P(read(s/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
    for row in lines(folder/name):
        if row['passed'] and row['time_s']<=last['time_s']+1e-10:certs[json.dumps(row,sort_keys=True)]=row
journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf-8')
script=S/'a232/code/continue_full_state.py'
info.update(entry=str(script),entry_sha256=sha(script),dt=last['dt'],t=last['time_s'],parent=str(p),parent_sha256=sha(p),added=last['added_m3'],certs=len(certs),history_length=info['history_length']+4)
write(dest/'resume.json',info)
batch('direct',[2067])

