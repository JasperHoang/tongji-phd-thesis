"""Bounded distinct-case dispatch for the authorized 3.6 m3 variable-rate campaign."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import psutil
from continuation_publication import read, write, sha
from maintain_priority_capacity import actual_processes
from transition_equal_volume import checked_job

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'equal_volume_20261030'
VARIANT=ROOT/'code/equal_volume_v27'
STATE=ROOT/'verification/equal_volume_dispatcher.json'
RECEIPTS=BASE/'launches.json'
CAPACITY=22

def utc()->str:return datetime.now(timezone.utc).isoformat()

def approved_rates() -> set[float]:
    result=set()
    for path in (BASE/'preflight').glob('*/report.json'):
        if path.exists():
            report=read(path)
            if report.get('passed_one_step') and report.get('sources_unchanged') and all(report['checks'].values()):
                result.add(report['actual_continuation_rate_m3_s'])
    return result

def active_preflights() -> int:
    count=0
    for process in psutil.process_iter(['cmdline']):
        try:
            if str(VARIANT/'probe.py') in (process.info['cmdline'] or []):count+=1
        except psutil.Error:pass
    return count

def main()->None:
    lock=BASE/'dispatcher.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    jobs=read(BASE/'prepared_jobs.json')['jobs']
    # Difficult geometric failures enter after the healthier pending depths.
    jobs.sort(key=lambda j:(j['case_id'] in ('z1965','z1968','z1977','z1992','z2031'),
                            j['expected_final_elapsed_s']-j['switch_elapsed_s']))
    frozen={str(p):sha(p) for p in VARIANT.glob('*.py')}
    frozen[str(ROOT/'code/volume_schedule.py')]=sha(ROOT/'code/volume_schedule.py')
    records=read(RECEIPTS) if RECEIPTS.exists() else []
    env=os.environ.copy()
    for key in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):env[key]='1'
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',
               NUMBA_CACHE_DIR=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache'))
    children={};audit=None;audited=set();events=[]
    (BASE/'runs').mkdir(exist_ok=True)
    try:
        while True:
            if any(sha(Path(p))!=digest for p,digest in frozen.items()):
                raise RuntimeError('Versioned numerical code changed during dispatch')
            running=actual_processes()
            attempted={row['case_id'] for row in records}
            available=max(0,CAPACITY-len(running)-active_preflights())
            approved=approved_rates()
            eligible=[j for j in jobs if j['case_id'] not in attempted and j['new_rate_m3_s'] in approved
                      and not any(Path(r['output']).resolve()==Path(j['original_run']).resolve() for r in running.values())]
            for job in eligible[:available]:
                checked_job(job)
                # A verified source must no longer be owned by its old solver.
                if any(Path(r['output']).resolve()==Path(job['original_run']).resolve() for r in running.values()):
                    continue
                cid=job['case_id'];dest=BASE/'runs'/cid
                if dest.exists():raise RuntimeError('Unregistered existing output: '+str(dest))
                command=[sys.executable,'-B','-X','faulthandler','-u',str(VARIANT/'continue_full_state.py'),
                         '--source',job['source'],'--checkpoint',job['checkpoint'],
                         '--output',str(dest),'--max-dt',str(job['max_dt_s'])]
                with (dest.parent/(cid+'.stdout.log')).open('wb') as o,(dest.parent/(cid+'.stderr.log')).open('wb') as e:
                    child=subprocess.Popen(command,stdout=o,stderr=e,env=env,cwd=ROOT,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                children[child.pid]=child
                record={**job,'output':str(dest),'pid':child.pid,
                        'created':psutil.Process(child.pid).create_time(),'started_utc':utc(),'command':command}
                records.append(record);write(RECEIPTS,records)
                events.append({'utc':utc(),'case_id':cid,'action':'equal_volume_continuation_started','pid':child.pid})
            for pid,child in list(children.items()):
                if child.poll() is not None:del children[pid]
            if audit is not None and audit[1].poll() is not None:
                audited.add(audit[0]);audit=None
            if audit is None:
                for row in records:
                    cid=row['case_id'];dest=Path(row['output'])
                    if cid in audited or not (dest/'execution.json').exists():continue
                    if read(dest/'execution.json')['return_code']!=0:
                        audited.add(cid);continue
                    if (dest/'independent_continuation_audit.json').exists():
                        audited.add(cid);continue
                    with (dest/'audit.stdout.log').open('wb') as o,(dest/'audit.stderr.log').open('wb') as e:
                        child=subprocess.Popen([sys.executable,'-B',str(VARIANT/'audit_full_continuation.py'),
                                                '--run',str(dest),'--require-terminal'],
                                               stdout=o,stderr=e,env=env,cwd=ROOT,
                                               creationflags=subprocess.CREATE_NO_WINDOW)
                    audit=(cid,child);break
            running=actual_processes()
            qualified=[];failed=[]
            for row in records:
                dest=Path(row['output'])
                if (dest/'independent_continuation_audit.json').exists() and read(dest/'independent_continuation_audit.json').get('passed'):
                    qualified.append(row['case_id'])
                if (dest/'execution.json').exists() and read(dest/'execution.json').get('return_code')!=0:
                    failed.append(row['case_id'])
            state={'pid':os.getpid(),'updated_utc':utc(),'status':'running',
                   'target_added_volume_m3':3.6,'original_rate_m3_min':1.8,
                   'new_rate_options_m3_min':[2.4,3.6],'max_solver_processes':CAPACITY,
                   'actual_solver_count':len(running),'actual_solver_processes':list(running.values()),
                   'preflight_passed_rates_m3_s':sorted(approved),'active_preflight_count':active_preflights(),
                   'new_continuations_started':len(records),'remaining_not_started':len(jobs)-len(records),
                   'qualified_variable_cases':qualified,'failed_variable_cases':failed,
                   'auditing_case':audit[0] if audit else None,'recent_events':events[-40:]}
            if not running and len(records)==len(jobs) and audit is None:
                state['status']='attempts_finished';write(STATE,state);return
            write(STATE,state);time.sleep(10)
    except Exception as error:
        write(STATE,{'pid':os.getpid(),'updated_utc':utc(),'status':'error','error':repr(error),
                     'existing_solvers_left_running':True})
        raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
