from native import *
from verify import *
def init46():
 p=S/'a29/r/z2046_q48';src=P(read(p/'continuation_manifest.json')['source'])
 row=next(x for x in read(V/'snapshot/comparison.json')['source_rows'] if x['depth_m']==2046)
 base=W/'solver/r3_2046/s_original';base.mkdir(parents=True,exist_ok=True)
 r=P(row['source']);assert sha(r)==row['source_sha256'] and sha(r)==sha(p/'capture/last_accepted_full.npz')
 assert sha(r.with_name(r.stem+'_schema.json'))==row['source_schema_sha256']
 f=decode(r);t=f.time
 assert abs(t-row['seed_time_s']-row['elapsed_s'])<1.e-10
 cpy(r,base/'capture/checkpoint.npz');cpy(r.with_name(r.stem+'_schema.json'),base/'capture/checkpoint_schema.json')
 cpy(p/'config.json',base/'config.json')
 for v in (p/'results').iterdir():
    if v.name.startswith(('state_','seed_')) or v.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):cpy(v,base/'results'/v.name)
 summary=read(src/'results/summary.json');summary.update(original_run=str(p),restored_prefix_raw_time_s=t,derived_prefix_only=True,reached_final_time=False)
 write(base/'results/summary.json',summary)
 name='accepted_supply_guard/accepted_supply.jsonl';journal=base/'patch_evidence'/name;journal.parent.mkdir(exist_ok=True,parents=True)
 certs={}
 for folder in [src/'patch_evidence',P(read(p/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
    for item in lines(folder/name):
        if item['passed'] and item['time_s']<=t+1.e-10:certs[json.dumps(item,sort_keys=True)]=item
 journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf8')
 cfg=read(p/'config.json')
 rows=list(csv.DictReader((p/'results/history.csv').open(encoding='utf-8-sig')))
 assert abs(float(rows[-1]['time_s'])-t)<1.e-10
 for rec in rows:
    tm=float(rec['time_s']); inj=pumped(cfg,tm,row['seed_time_s'])
    assert abs(float(rec['pumped_since_seed_m3'])-inj)<1e-8
    assert abs(float(rec['volume_m3'])+float(rec['leakoff_m3'])-row['seed_volume_m3']-inj)/(inj+row['seed_volume_m3'])<1e-6
 info=dict(t=t,rate=48.,added=row['added_volume_m3'],parent=str(r),parent_sha256=sha(r),history_length=len(rows),certs=len(certs),dt=row['actual_dt_s'])
 write(base/'resume.json',info);print(info,flush=True)
if __name__=='__main__':
 if not (W/'solver/r3_2046/s_original/resume.json').exists():init46()
 source=(W/'work/retry.py').read_text('utf8').replace('r2_{d}','r3_{d}').replace('if d==2040 and','if d==2046 and').replace('tmp_pred1','tmp_main').replace("root=W/'solver'/f'z{d}'; prev=root/'prefix'","root=W/'solver'/f'r3_{d}'; prev=root/'s_original'").replace("root/'prefix/resume.json'","root/'s_original/resume.json'").replace('W/\'work/boost.py\'','W/\'work/gapboost.py\'')
 source=source.replace("import boost\n        boost.install", "import gapboost\n        gapboost.install")
 exec(compile(source,'retry.py','exec'))

