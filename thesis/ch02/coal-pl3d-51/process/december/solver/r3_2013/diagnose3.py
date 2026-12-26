"""Record native trial outcomes, including rejected probes. Never assign an output to a failed step."""
import csv,json,sys,math
from resume3 import P,ROOT as W,D,read,write,sha
def log(p):
    if not p.is_file():return []
    return [json.loads(l) for l in p.read_text('utf8').splitlines() if l]
def same(a,b):return abs(a-b)<1.e-10
def rows_for(branch):
    run=W/branch
    spool=P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])
    history=log(run/'capture/accepted_full_index.jsonl')
    certs=log(run/'coupled_acceptance.jsonl')
    support=log(spool/'pressure_supply/iterations.jsonl')
    raw=log(spool/'implicit_front/iterations.jsonl')
    rows=log(run/'row_checks.jsonl')
    mapped=log(spool/'globalized_front/trials.jsonl')
    seen={}
    for r in raw:seen.setdefault(r['attempt'],[]).append(r)
    for a,g in seen.items():
        t=g[0]['time_s'];dt=g[0]['dt_s']
        checks=[x for x in rows if same(x['time_s'],t) and same(x['dt_s'],dt)]
        vals=[x for x in support if same(x['old_time_s'],t) and same(x['dt_s'],dt)]
        trial=[x for x in mapped if x['attempt']==a]
        fail=sorted(set(int(i) for x in vals if x.get('accepted_EHL_return') is False for i in x.get('infeasible_storage_ids',[])))
        deficits=[(x['ids'][i],v) for x in checks for i,v in enumerate(x['required_leakoff_m3']) if v<0.]
        cert=[x for x in certs if same(x['old_time_s'],t) and same(x['time_s'],t+dt)]
        retained=[x for x in history if same(x['time_s'],t+dt)]
        full=retained[-1]['full_state'] if cert and retained else {}
        if full:assert sha(P(full['path']))==full['sha256']
        yield dict(depth_m=D,branch=branch,attempt=a,old_time_s=t,dt_s=dt,first_status=g[0]['status'],last_status=g[-1]['status'],
            observed_front_iterations=len(trial),last_trial_R=trial[-1]['unrelaxed_ribbon_width_scaled_residual'] if trial else None,
            geometric_rejections=' | '.join(sorted(set(x.get('rejection') or '' for x in g if x.get('rejection')))[:3]),
            any_failed_trial_storage_ids=' '.join(map(str,fail)),min_trial_required_leakoff_m3=min((v for i,v in deficits),default=None),
            capture_and_coupling_present=bool(full),raw_path=full.get('path'),raw_sha256=full.get('sha256'))
if __name__=='__main__':
    rows=[r for branch in sys.argv[1:] for r in rows_for(branch)]
    with (W/'trial_diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    print('Diagnostics',D,'attempts',len(rows),'logged complete states',sum(r['capture_and_coupling_present'] for r in rows))

