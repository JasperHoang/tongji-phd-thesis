"""Build byte-exact certified recovery inputs without changing original runs."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'equal_volume_20261030'
DEST = BASE/'recovery_v28'
sys.path.insert(0, str(ROOT/'code/equal_volume_recovery_v28'))
from audit_full_continuation import decode, array_sha
from geometry_check import inspect as geometry_inspect
from resume_schedule import retained_schedule
from volume_schedule import pumped
from recover_reboot_continuations import certificates
from continuation_publication import read, write, sha

FAILED = [1965,1968,1977,1992,1998,2007,2013,2016,2019,2025,2028,2031,
          2034,2040,2043,2046,2052,2055,2058,2061,2064,2067,2070,2073]


def prepare(cid, row):
    dest = DEST/'sources'/cid
    if dest.exists():
        a = read(dest/'prefix_recovery_audit.json')
        assert a['passed'] and all(sha(Path(p)) == h for p,h in a['original_source_sha256'].items())
        assert all(sha(dest/p) == h for p,h in a['derived_files_sha256'].items())
        return a['continuation_job']
    run = Path(row['source_run'])
    checkpoint = Path(row['source'])
    schema = checkpoint.with_name(checkpoint.stem+'_schema.json')
    assert sha(checkpoint) == row['source_sha256']
    fr = decode(checkpoint)
    cfg_path = BASE/'runs'/cid/'config.json'
    cfg = read(cfg_path)
    seed_time, seed_volume = row['seed_time_s'], row['seed_volume_m3']
    cfg, final = retained_schedule(cfg, seed_time, float(fr.time))
    assert abs(fr.time-seed_time-row['elapsed_s']) < 1.e-9
    protected = {str(p):sha(p) for p in (cfg_path,checkpoint,schema,run/'results/history.csv')}
    with (run/'results/history.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);columns=reader.fieldnames
        rows=[r for r in reader if float(r['time_s']) <= fr.time+1.e-9]
    assert len(rows)>1 and abs(float(rows[-1]['time_s'])-fr.time)<1.e-9
    assert abs(float(rows[0]['time_s'])-seed_time)<1.e-9
    assert all(float(a['time_s'])<float(b['time_s']) for a,b in zip(rows,rows[1:]))
    assert abs(float(rows[-1]['volume_m3'])-float(fr.w.sum()*fr.mesh.EltArea))<1.e-11
    assert abs(float(rows[-1]['leakoff_m3'])-float(np.sum(fr.LkOffTotal)))<1.e-11
    certs=certificates(run,float(fr.time),protected)
    by_time={}
    for c in certs:by_time.setdefault(round(c['time_s'],9),[]).append(c)
    for r in rows[1:]:
        cand=by_time.get(round(float(r['time_s']),9),[])
        assert any(c.get('passed') is True and c.get('minimum_fluid_pressure_pa',-1)>=0
                   and abs(c['actual_volume_m3']-float(r['volume_m3']))<1.e-10 for c in cand)
        total=seed_volume+pumped(cfg,float(r['time_s']),seed_time)
        assert abs(float(r['volume_m3'])+float(r['leakoff_m3'])-total)/total<=1.e-6
    matches=[c for c in by_time.get(round(float(fr.time),9),[]) if c.get('passed') is True
             and c.get('width_sha256')==array_sha(fr.w)
             and c.get('fluid_pressure_sha256')==array_sha(fr.pFluid)
             and c.get('front_sha256')==array_sha(fr.Ffront)
             and c.get('actual_leakoff_sha256')==array_sha(fr.LkOff)]
    assert len({json.dumps(c,sort_keys=True) for c in matches})==1
    geometry=geometry_inspect(fr,fr)
    assert geometry['passed']
    names=['seed_state.npz','seed_state_front.csv','seed_checks.json',
           'coordinate_metadata.json','geology_metadata.json']
    for p in (run/'results').glob('state_*.npz'):
        with np.load(p,allow_pickle=False) as z:
            if float(z['time_s'])<=fr.time+1.e-9:names.extend([p.name,p.stem+'_front.csv'])
    for name in names:protected[str(run/'results'/name)]=sha(run/'results'/name)
    (dest/'capture').mkdir(parents=True)
    (dest/'results').mkdir()
    (dest/'patch_evidence/accepted_supply_guard').mkdir(parents=True)
    shutil.copy2(cfg_path,dest/'config.json')
    shutil.copy2(checkpoint,dest/'capture/checkpoint.npz')
    shutil.copy2(schema,dest/'capture/checkpoint_schema.json')
    for name in names:shutil.copy2(run/'results'/name,dest/'results'/name)
    with (dest/'results/history.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    (dest/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl').write_text(
        ''.join(json.dumps(c)+'\n' for c in certs),encoding='utf-8')
    write(dest/'results/summary.json',dict(seed_time_s=seed_time,seed_volume_m3=seed_volume,
          config=cfg,reached_final_time=False,derived_prefix_only=True,original_run=str(run)))
    job=dict(case_id=cid,source=str(dest.resolve()),checkpoint='capture/checkpoint.npz',
             checkpoint_sha256=sha(dest/'capture/checkpoint.npz'),
             checkpoint_schema_sha256=sha(dest/'capture/checkpoint_schema.json'),
             checkpoint_elapsed_s=float(fr.time)-seed_time,
             original_checkpoint=str(checkpoint),original_run=str(run),
             switch_elapsed_s=cfg['switch_elapsed_s'],new_rate_m3_s=cfg['continuation_rate_m3_s'],
             expected_final_elapsed_s=final-seed_time,target_added_volume_m3=3.6,
             already_added_m3=pumped(cfg,fr.time,seed_time),max_dt_s=.5)
    assert all(sha(Path(p))==h for p,h in protected.items())
    write(dest/'prefix_recovery_audit.json',dict(passed=True,completion_claimed=False,
          original_files_modified=False,prefix_rows_checked=len(rows),
          exact_checkpoint_certificate=matches[0],independent_geometry=geometry,
          original_schedule_preserved=True,original_source_sha256=protected,
          continuation_job=job,source_publication_row=row,
          derived_files_sha256={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}))
    return job


if __name__=='__main__':
    rows={r['case_id']:r for r in read(BASE/'comparison.json')['source_rows']}
    jobs=[];errors=[]
    for depth in FAILED:
        cid=f'z{depth}'
        try:
            jobs.append(prepare(cid,rows[cid]))
            print(cid,'certified prefix retained',flush=True)
        except Exception as e:
            import traceback
            errors.append(dict(case_id=cid,error=repr(e),traceback=traceback.format_exc()))
            print(cid,repr(e),flush=True)
    DEST.mkdir(exist_ok=True)
    write(DEST/'prepared_jobs.json',dict(generated_utc=datetime.now(timezone.utc).isoformat(),jobs=jobs,errors=errors))
    print(json.dumps(dict(prepared=len(jobs),errors=errors),ensure_ascii=False))
