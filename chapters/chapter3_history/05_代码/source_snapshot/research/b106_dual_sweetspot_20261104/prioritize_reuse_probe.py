"""Schedule the first exact baseline reuse once both source calculations finish."""
from pathlib import Path
import json,time,datetime
ROOT=Path(__file__).resolve().parent

def main():
    sources=['G1_u041_actual','G1_u041_infinite']
    while not all((ROOT/'outputs/jobs'/s/'row.json').exists() for s in sources):time.sleep(20)
    p=ROOT/'job_manifest.json';jobs=json.loads(p.read_text('utf-8'));changed=[]
    for j in jobs:
        if j['kind']=='coupled' and j.get('case')=='u041' and 'lambda+1.0' in j['batch']:
            if not (ROOT/'outputs/jobs'/j['id']/'job.json').exists():
                changed.append({'job':j['id'],'old_priority':j['priority'],'new_priority':1.9})
                j['priority']=1.9
    tmp=p.with_suffix('.probe.tmp');tmp.write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
    record={'time':datetime.datetime.now().isoformat(),'changed':changed,'purpose':'Verify the exact-input baseline reuse path before the final contrast batch; physical settings unchanged.'}
    (ROOT/'evidence/reuse_probe_schedule.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()
