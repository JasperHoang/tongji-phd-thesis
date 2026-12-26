"""Read-only runtime identity and conditional recent-speed evidence."""
import json,os,sys,time,statistics
from pathlib import Path
from datetime import datetime,timezone
import psutil
from maintain_priority_capacity import actual_processes
from continuation_publication import read as strict_read,write
from sync_depth_figures import tail_records
from volume_schedule import pumped

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'equal_volume_20261030'

def read(path):return strict_read(path) if path.exists() else {}

def snapshot():
    now=time.time();live=actual_processes();launches=read(BASE/'launches.json');jobs=read(BASE/'prepared_jobs.json')['jobs']
    rows=[]
    for job in jobs:
        cid=job['case_id'];launch=next((r for r in launches if r['case_id']==cid),None)
        row={'case_id':cid,'rate_m3_min':job['new_rate_m3_s']*60,'switch_elapsed_s':job['switch_elapsed_s'],
             'final_elapsed_s':job['expected_final_elapsed_s'],'elapsed_s':job['switch_elapsed_s'],'started':bool(launch),'active':False}
        if launch:
            run=Path(launch['output']);key=os.path.normcase(str(run.resolve()));actual=live.get(key)
            if actual:
                proc=psutil.Process(actual['pid']);cmd=proc.cmdline()
                row.update(pid=proc.pid,created=proc.create_time(),cmdline=cmd,
                    active=proc.pid==launch['pid'] and abs(proc.create_time()-launch['created'])<.01 and cmd==launch['command'])
            progress=read(run/'progress.json')
            if progress:row.update(elapsed_s=progress['elapsed_from_seed_s'],last_accepted_utc=progress['updated_utc'])
            entries=tail_records(run/'capture/accepted_full_index.jsonl',2**20)
            chain=[]
            for entry in entries:
                p=Path(entry['full_state']['path'])
                if not p.exists():continue
                point=(p.stat().st_mtime,float(entry['time_s']))
                if chain and point[1]<=chain[-1][1]:chain=[]
                chain.append(point)
            chain=chain[-20:]
            row['recent_accepted_records']=len(chain)
            if len(chain)>=6 and chain[-1][0]-chain[0][0]>=300:
                steps=[(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(chain,chain[1:]) if b[0]>a[0] and b[1]>a[1]]
                slope=(chain[-1][1]-chain[0][1])/(chain[-1][0]-chain[0][0])
                gaps=[b[0]-a[0] for a,b in zip(chain,chain[1:])]
                recent=now-chain[-1][0]<=max(180,3*statistics.median(gaps))
                row.update(recent_speed_sim_s_per_wall_min=slope*60,recent_window_wall_min=(chain[-1][0]-chain[0][0])/60,
                    accepted_steps_in_window=len(steps),last_accepted_age_s=now-chain[-1][0])
                if row['active'] and recent and steps:
                    ordered=sorted(steps);low=ordered[int(.2*(len(ordered)-1))];high=ordered[int(.8*(len(ordered)-1))]
                    remaining=max(0,row['final_elapsed_s']-row['elapsed_s'])
                    row['conditional_remaining_hours_range']=[remaining/high/3600,remaining/low/3600]
                    row['eta_caveat']='Only this case if recent accepted-step speed persists; excludes future failures and validation.'
            execution=read(run/'execution.json');audit=read(run/'independent_continuation_audit.json')
            row.update(execution=execution or None,qualified=bool(execution.get('return_code')==0 and audit.get('passed')))
            row['failure']=read(run/'failure.json') or None
        row['added_volume_m3']=.03*job['switch_elapsed_s']+job['new_rate_m3_s']*(row['elapsed_s']-job['switch_elapsed_s'])
        rows.append(row)
    value={'captured_utc':datetime.now(timezone.utc).isoformat(),'qualified_count':19+sum(bool(r.get('qualified')) for r in rows),
        'actual_solver_count':len(live),'new_solver_identities_confirmed':sum(r['active'] for r in rows),'rows':rows,
        'overall_completion_eta_reliable':False}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');write(ROOT/'verification'/('equal_volume_progress_'+stamp+'.json'),value)
    write(ROOT/'verification/equal_volume_progress_latest.json',value)
    return value

if __name__=='__main__':
    report=snapshot()
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))
    for row in report['rows']:
        print(json.dumps({k:v for k,v in row.items() if k not in ('cmdline','failure','execution','created')},ensure_ascii=False))
