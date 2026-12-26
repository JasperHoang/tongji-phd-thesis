"""Screen pending depths, then prioritize certified advancing continuations.

An inexpensive actual PDE step must pass pressure, volume, front and coupling
checks before a new depth enters the full continuation queue. Existing solvers
are never stopped. Windows priority is reduced only while saved progress has
not advanced for ten minutes, and restored when accepted progress returns.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from dispatch_cycle_v26 import ROOT, VARIANT, RUNS, RECEIPTS, read, sha, write, utc
from maintain_priority_capacity import actual_processes
from finalize_terminal_metadata import repairable

DIAG=ROOT/'diagnostics/healthy_priority_20261029'
PROBES=DIAG/'launches.json'
STATE=ROOT/'verification/healthy_first_dispatcher.json'
CAPACITY=22
SCREENING_DTS=(.5,.1,.02)
REQUIRED_CHECKS=frozenset((
    'actual_step_duration','nonnegative_finite_pressure','step_mass_balance',
    'cumulative_balance','exact_leakoff_certificate','original_Carter_cap',
    'pressure_complementarity','coupling_unrelaxed_residual',
    'independent_geometry_and_nonrecession'))


def screening_passed(record, job):
    path=Path(record['output'])/'report.json'
    if not path.exists():return False
    report=read(path)
    checks=report.get('checks',{})
    return (report.get('passed_one_step') is True and report.get('returned_status')==1
            and report.get('sources_unchanged') is True
            and REQUIRED_CHECKS.issubset(checks) and all(v is True for v in checks.values())
            and report.get('native_control') is False
            and report.get('wet_face_discretization') is True
            and Path(report['source']).resolve()==Path(job['source']).resolve()
            and Path(report['checkpoint']).resolve()==(Path(job['source'])/job['checkpoint']).resolve()
            and report.get('requested_dt_s') in SCREENING_DTS
            and abs(report.get('actual_dt_s',-1)-report['requested_dt_s'])<1.e-8
            and bool(report.get('source_sha256'))
            and all(Path(p).is_file() and sha(Path(p))==h for p,h in report['source_sha256'].items()))


def next_screening_dt(record):
    """Retry only at a new, bounded smaller step after a numerical rejection."""
    report_path=Path(record['output'])/'report.json'
    if not report_path.exists():return None
    report=read(report_path)
    if report.get('sources_unchanged') is not True:return None
    if report.get('returned_status') not in (3,5,15):return None
    dt=report.get('requested_dt_s')
    if dt not in SCREENING_DTS:return None
    index=SCREENING_DTS.index(dt)+1
    return SCREENING_DTS[index] if index<len(SCREENING_DTS) else None


def active_probe(record):
    try:
        process=psutil.Process(record['pid']);cmd=process.cmdline()
        return (any(Path(s).name=='probe.py' for s in cmd)
                and '--output' in cmd
                and Path(cmd[cmd.index('--output')+1]).resolve()==Path(record['output']).resolve())
    except (psutil.Error,ValueError):return False


def priorities(running):
    result=[]
    for row in running.values():
        try:
            process=psutil.Process(row['pid']);progress=Path(row['output'])/'progress.json'
            stamp=datetime.fromisoformat(read(progress)['updated_utc']).timestamp() if progress.exists() else row['created']
            stalled=time.time()-stamp>600.
            desired=psutil.BELOW_NORMAL_PRIORITY_CLASS if stalled else psutil.NORMAL_PRIORITY_CLASS
            if process.nice()!=desired:process.nice(desired)
            result.append({'pid':row['pid'],'case':Path(row['output']).name,
                           'priority':'below_normal' if stalled else 'normal',
                           'seconds_since_last_saved_progress':round(time.time()-stamp,1)})
        except (psutil.Error,OSError,ValueError,KeyError):continue
    return result


def main():
    lock=ROOT/'verification/healthy_first_dispatcher.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    jobs=read(ROOT/'verification/all_remaining_prefixes_20261029.json')['jobs']
    original_risk={x['case_id']:x for x in read(ROOT/'verification/healthy_priority_candidates_20261029.json')}
    jobs.sort(key=lambda j:(original_risk.get(j['case_id'],{}).get('last_status')==3,-j['checkpoint_elapsed_s']))
    historic=read(ROOT/'verification/wet_v24_launches.json')
    records=read(RECEIPTS);probes=read(PROBES)
    frozen={p:sha(p) for folder in (VARIANT,ROOT/'code/wet_coupled_v24') for p in folder.glob('*.py')}
    env=os.environ.copy()
    for key in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):env[key]='1'
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',PYTHONFAULTHANDLER='1',
               NUMBA_CACHE_DIR=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache'))
    children={};audit=None;audited=set();events=[]
    try:
        while True:
            if any(sha(p)!=h for p,h in frozen.items()):raise RuntimeError('Frozen numerical source changed')
            running=actual_processes();active_screens=[p for p in probes if active_probe(p)]
            capacity=max(0,CAPACITY-len(running)-len(active_screens))
            attempted={r['case_id'] for r in [*historic,*records]}
            by_case={p['case_id']:p for p in probes}
            ready=[j for j in jobs if j['case_id'] not in attempted and j['case_id'] in by_case
                   and not active_probe(by_case[j['case_id']]) and screening_passed(by_case[j['case_id']],j)]
            for j in ready[:capacity]:
                case=j['case_id'];out=RUNS/(case+'_to120')
                if out.exists():raise RuntimeError('Unregistered existing continuation: '+str(out))
                report=Path(by_case[case]['output'])/'report.json'
                checked_dt=read(report)['requested_dt_s']
                command=[sys.executable,'-B','-X','faulthandler','-u',str(VARIANT/'continue_full_state.py'),
                         '--source',j['source'],'--checkpoint',j['checkpoint'],'--output',str(out),
                         '--max-dt',str(checked_dt)]
                with (RUNS/(case+'.stdout.log')).open('wb') as stdout,(RUNS/(case+'.stderr.log')).open('wb') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=env,cwd=ROOT,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                children[str(out)]=child
                records.append({**j,'pid':child.pid,'output':str(out),'started_utc':utc(),
                                'max_dt_s':checked_dt,'target_elapsed_s':120.,'preflight_report':str(report),
                                'preflight_report_sha256':sha(report),'screened_priority':True})
                write(RECEIPTS,records);attempted.add(case);capacity-=1
                events.append({'utc':utc(),'case_id':case,'action':'started_after_checked_PDE_step','pid':child.pid})
            unscreened=[j for j in jobs if j['case_id'] not in attempted and j['case_id'] not in by_case]
            retryable=[(j,next_screening_dt(by_case[j['case_id']])) for j in jobs
                       if j['case_id'] not in attempted and j['case_id'] in by_case
                       and not active_probe(by_case[j['case_id']])
                       and not screening_passed(by_case[j['case_id']],j)]
            screen_queue=[(j,.5) for j in unscreened]+[(j,dt) for j,dt in retryable if dt is not None]
            for j,dt in screen_queue[:capacity]:
                case=j['case_id'];name=case if dt==.5 else case+f'_dt{dt:g}'
                out=DIAG/name
                if out.exists():raise RuntimeError('Unregistered existing preflight: '+str(out))
                command=[sys.executable,'-B','-X','faulthandler','-u',str(VARIANT/'probe.py'),
                         '--source',j['source'],'--checkpoint',j['checkpoint'],'--output',str(out),
                         '--dt',str(dt),'--wet','--front-iters','50','--backtracks','3']
                with (DIAG/(name+'.stdout.log')).open('wb') as stdout,(DIAG/(name+'.stderr.log')).open('wb') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=env,cwd=ROOT,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                children[str(out)]=child
                probes.append({'case_id':case,'pid':child.pid,'output':str(out),'started_utc':utc(),'dt_s':dt})
                write(PROBES,probes)
                events.append({'utc':utc(),'case_id':case,'action':'screening_step_started','pid':child.pid,'dt_s':dt})
            for key,child in list(children.items()):
                if child.poll() is not None:del children[key]
            if audit is not None and audit[1].poll() is not None:
                audited.add(audit[0]);audit=None
            if audit is None:
                for row in [*historic,*records]:
                    out=Path(row['output']);key=str(out);execution=out/'execution.json'
                    if key in audited:continue
                    if not execution.exists():
                        if any(Path(r['output']).resolve()==out.resolve() for r in running.values()):continue
                        if repairable(out):
                            with (out/'metadata_revalidation.stdout.log').open('wb') as stdout,(out/'metadata_revalidation.stderr.log').open('wb') as stderr:
                                child=subprocess.Popen([sys.executable,'-B',str(ROOT/'code/finalize_terminal_metadata.py'),
                                    '--run',str(out)],stdout=stdout,stderr=stderr,env=env,cwd=ROOT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
                            audit=(key,child)
                            events.append({'utc':utc(),'case_id':row['case_id'],
                                           'action':'terminal_metadata_revalidation_started','pid':child.pid})
                            break
                        continue
                    if read(execution)['return_code']!=0:audited.add(key);continue
                    if (out/'independent_continuation_audit.json').exists():audited.add(key);continue
                    mode=read(out/'continuation_manifest.json')['mode']
                    variant=ROOT/'code'/({'wet_area_face_direct_continuation_v24':'wet_coupled_v24',
                                         'wet_area_face_cycle_continuation_v26':'cycle_wet_v26'}[mode])
                    with (out/'audit.stdout.log').open('wb') as stdout,(out/'audit.stderr.log').open('wb') as stderr:
                        child=subprocess.Popen([sys.executable,'-B',str(variant/'audit_full_continuation.py'),
                            '--run',str(out),'--require-terminal'],stdout=stdout,stderr=stderr,
                            env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
                    audit=(key,child);break
            running=actual_processes();active_screens=[p for p in probes if active_probe(p)]
            by_case={p['case_id']:p for p in probes}
            deferred=[]
            retries_pending=[]
            for j in jobs:
                case=j['case_id']
                if case not in attempted and case in by_case and not active_probe(by_case[case]):
                    if not screening_passed(by_case[case],j):
                        next_dt=next_screening_dt(by_case[case])
                        if next_dt is None:deferred.append(case)
                        else:retries_pending.append({'case_id':case,'next_dt_s':next_dt})
            priority_records=priorities(running)
            state={'pid':os.getpid(),'updated_utc':utc(),'status':'running',
                   'max_combined_solver_and_screening_processes':CAPACITY,
                   'actual_solver_count':len(running),'actual_solver_processes':list(running.values()),
                   'active_screening_count':len(active_screens),'active_screening':active_screens,
                   'full_continuation_depths_started':len(attempted),'remaining_not_started':len(jobs)-len(attempted),
                   'screening_rejected_deferred_cases':deferred,'priority':priority_records,
                   'smaller_step_retries_pending':retries_pending,
                   'screening_dt_sequence_s':list(SCREENING_DTS),
                   'recent_events':events[-40:],'stopped_existing_solvers':False,
                   'single_step_screen_is_not_a_120s_completion':True}
            unstarted=[j for j in jobs if j['case_id'] not in attempted and j['case_id'] not in deferred]
            if not running and not active_screens and not unstarted and audit is None:
                state['status']='attempts_finished_with_unresolved_cases';write(STATE,state);return
            write(STATE,state);time.sleep(10)
    except Exception as error:
        write(STATE,{'pid':os.getpid(),'updated_utc':utc(),'status':'dispatcher_error',
                     'error':repr(error),'existing_solvers_left_running':True})
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
