"""Run remaining real continuations at bounded capacity, without duplicate retries.

All solver outputs remain candidates until the independent terminal audit.
This dispatcher neither stops existing solvers nor changes scientific arrays.
"""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from maintain_priority_capacity import actual_processes

ROOT=Path(__file__).resolve().parents[1]
VARIANT=ROOT/'code/cycle_wet_v26'
RUNS=ROOT/'runs_cycle_v26'
RECEIPTS=ROOT/'verification/cycle_v26_launches.json'
STATE=ROOT/'verification/cycle_v26_dispatcher.json'


def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def write(p,value):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),'utf-8')
    temp.replace(p)


def main():
    capacity=12
    lock=ROOT/'verification/cycle_v26_dispatcher.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    jobs=read(ROOT/'verification/all_remaining_prefixes_20261029.json')['jobs']
    jobs.sort(key=lambda j:-j['checkpoint_elapsed_s'])
    frozen={p:sha(p) for p in VARIANT.glob('*.py')}
    frozen.update({p:sha(p) for p in (ROOT/'code/wet_coupled_v24').glob('*.py')})
    env=os.environ.copy()
    for key in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        env[key]='1'
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',PYTHONFAULTHANDLER='1',
               NUMBA_CACHE_DIR=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache'))
    records=read(RECEIPTS) if RECEIPTS.exists() else []
    historic=read(ROOT/'verification/wet_v24_launches.json')
    children={};audit=None;audited=set();events=[]
    try:
        while True:
            if any(sha(p)!=h for p,h in frozen.items()):
                raise RuntimeError('Frozen numerical source changed; no more jobs dispatched')
            running=actual_processes()
            attempted={r['case_id'] for r in [*historic,*records]}
            candidates=[j for j in jobs if j['case_id'] not in attempted]
            for job in candidates[:max(0,capacity-len(running))]:
                case=job['case_id'];out=RUNS/(case+'_to120')
                if out.exists():
                    raise RuntimeError('Unregistered existing output: '+str(out))
                command=[sys.executable,'-B','-u',str(VARIANT/'continue_full_state.py'),
                         '--source',job['source'],'--checkpoint',job['checkpoint'],
                         '--output',str(out),'--max-dt','0.5']
                with (RUNS/(case+'.stdout.log')).open('wb') as stdout, (RUNS/(case+'.stderr.log')).open('wb') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=env,cwd=ROOT,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                children[case]=child
                row={**job,'output':str(out),'pid':child.pid,'max_dt_s':.5,
                     'target_elapsed_s':120.,'started_utc':utc(),'discretization':'wet_area_face_cycle_v26'}
                records.append(row);write(RECEIPTS,records)
                events.append({'case_id':case,'pid':child.pid,'action':'launched','utc':utc()})
            for case,child in list(children.items()):
                rc=child.poll()
                if rc is not None:
                    del children[case]
                    events.append({'case_id':case,'action':'solver_exit','return_code':rc,'utc':utc()})
            if audit is not None and audit[1].poll() is not None:
                audited.add(audit[0]);audit=None
            if audit is None:
                for r in [*historic,*records]:
                    case=r['case_id'];out=Path(r['output']);execution=out/'execution.json';key=str(out)
                    if key in audited or not execution.exists():continue
                    e=read(execution)
                    if e['return_code']!=0:
                        audited.add(key);continue
                    if (out/'independent_continuation_audit.json').exists():
                        audited.add(key);continue
                    mode=read(out/'continuation_manifest.json')['mode']
                    audit_variant=ROOT/'code'/({'wet_area_face_direct_continuation_v24':'wet_coupled_v24',
                                               'wet_area_face_cycle_continuation_v26':'cycle_wet_v26'}[mode])
                    with (out/'audit.stdout.log').open('wb') as stdout,(out/'audit.stderr.log').open('wb') as stderr:
                        child=subprocess.Popen([sys.executable,'-B',str(audit_variant/'audit_full_continuation.py'),
                            '--run',str(out),'--require-terminal'],stdout=stdout,stderr=stderr,
                            env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
                    audit=(key,child);break
            running=actual_processes()
            state={'pid':os.getpid(),'updated_utc':utc(),'requested_actual_solvers':capacity,
                   'actual_solver_processes':list(running.values()),'actual_solver_count':len(running),
                   'attempted':len({r['case_id'] for r in [*historic,*records]}),
                   'pending':len(jobs)-len({r['case_id'] for r in [*historic,*records]}),'automatic_retry_failed_case':False,
                   'stopped_existing_solver':False,'candidate_results_require_independent_audit':True,
                   'recent_events':events[-30:],'status':'running'}
            if state['pending']==0 and not running and audit is None:
                state['status']='all_attempts_finished';write(STATE,state);return
            write(STATE,state)
            time.sleep(10)
    except Exception as error:
        write(STATE,{'pid':os.getpid(),'updated_utc':utc(),'status':'dispatcher_error',
                     'error':repr(error),'existing_solvers_left_running':True})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
