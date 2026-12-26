"""Bounded high-rate preflights, automatic fallback, certified continuation.

The highest declared rate is tested first. Failed rates are never accepted;
completed and existing live cases are not duplicated. Every child is identified
by PID, creation time and full argument list. This manager does not modify PDEs.
"""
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

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'equal_volume_20261030/accelerated_v29'
VARIANT=ROOT/'code/accelerated_volume_v29'
SHORT=ROOT/'a29'
STATUS=ROOT/'verification/accelerated_volume_dispatcher.json'
CAPACITY=22
RATES=[48.,24.,12.,6.]


def utc():return datetime.now(timezone.utc).isoformat()


def alive(record):
    try:
        p=psutil.Process(record['pid'])
        return abs(p.create_time()-record['created'])<.001 and p.cmdline()==record['command'] and p.is_running()
    except psutil.Error:return False


def main():
    lock=BASE/'dispatcher.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    frozen=read(BASE/'numerical_sources_sha256.json')
    pre=read(BASE/'preflight_launches.json');runs=read(BASE/'launches.json')
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    children={};audits={};events=[];probe_limit_s=900.

    def launch(job,rate,kind,dt=.02,proof=None,variant='accelerated_volume_v29'):
        cid=job['case_id'];stem=f'{cid}_q{rate:g}'
        if kind=='probe':stem+=f'_d{dt:g}'.replace('.', 'p')
        variant_dir=ROOT/'code'/variant
        short=ROOT/('a'+variant.rsplit('v',1)[-1])
        dest=short/('p' if kind=='probe' else 'r')/stem
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():raise RuntimeError('Unregistered destination already exists: '+str(dest))
        command=[sys.executable,'-B','-X','faulthandler','-u',str(variant_dir/('probe.py' if kind=='probe' else 'continue_full_state.py')),
                 '--source',job['source'],'--checkpoint',job['checkpoint'],'--output',str(dest),'--tail-rate',str(rate)]
        if kind=='probe':command+=['--dt',str(dt),'--wet','--front-iters','50']
        else:
            command+=['--max-dt','0.25']
            if variant.endswith(('v32','v33')):command+=['--initial-dt',str(read(proof)['actual_dt_s'])]
        with dest.parent.joinpath(dest.name+'.stdout.log').open('wb') as o,dest.parent.joinpath(dest.name+'.stderr.log').open('wb') as e:
            child=subprocess.Popen(command,stdout=o,stderr=e,env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        children[child.pid]=child
        rec=dict(**job,kind=kind,rate_m3_min=rate,dt_s=dt,pid=child.pid,
                 created=psutil.Process(child.pid).create_time(),command=command,
                 output=str(dest),started_utc=utc(),variant=variant)
        if proof:rec['preflight_report']=str(proof)
        if kind=='probe':pre.append(rec);write(BASE/'preflight_launches.json',pre)
        else:runs.append(rec);write(BASE/'launches.json',runs)
        events.append(dict(utc=utc(),case_id=cid,action='started_'+kind,rate_m3_min=rate,pid=child.pid))

    try:
        while True:
            if any(sha(Path(p))!=h for p,h in frozen.items()):raise RuntimeError('Frozen numerical code changed')
            jobs=read(BASE/'prepared_jobs.json')['jobs']
            running=actual_processes()
            live_pre=[x for x in pre if alive(x)]
            for x in live_pre:
                if time.time()-x['created']>probe_limit_s:
                    # Only our diagnostic child, never a formal continuation.
                    if alive(x):psutil.Process(x['pid']).terminate()
                    write(Path(x['output'])/'timeout.json',dict(utc=utc(),wall_limit_s=probe_limit_s,
                          passed_one_step=False,accepted_result_created=False))
                    events.append(dict(utc=utc(),case_id=x['case_id'],action='preflight_timeout',rate_m3_min=x['rate_m3_min']))
            live_pre=[x for x in pre if alive(x)]
            slots=max(0,CAPACITY-len(running)-len(live_pre))
            qualified=[];blocked=[];failed=[];eligible=[]
            for job in jobs:
                cid=job['case_id'];existing=[x for x in runs if x['case_id']==cid]
                if existing:
                    last=existing[-1];dest=Path(last['output'])
                    audit=dest/'independent_continuation_audit.json'
                    if audit.exists() and read(audit).get('passed'):qualified.append(cid)
                    elif not alive(last) and (dest/'execution.json').exists() and read(dest/'execution.json').get('return_code')!=0:
                        failed.append(dict(case_id=cid,output=str(dest),reason=read(dest/'failure.json') if (dest/'failure.json').exists() else 'incomplete'))
                    # Any future recovery must use the latest accepted prefix,
                    # not repeat this branch from its earlier source.
                    continue
                if any(x['case_id']==cid for x in live_pre):continue
                if any(Path(x['output']).name==cid or Path(x['output']).name.startswith(cid+'_') for x in running.values()):continue
                previous=[x for x in pre if x['case_id']==cid]
                successful=[]
                for x in previous:
                    p=Path(x['output'])/'report.json'
                    if not p.exists():continue
                    a=read(p)
                    if a.get('passed_one_step') and a.get('sources_unchanged') and all(a.get('checks',{}).values()):
                        successful.append((x['rate_m3_min'],p,x.get('variant','accelerated_volume_v29'),x.get('dt_s',.02)))
                if successful:
                    rate,proof,variant,dt=max(successful,key=lambda a:a[0])
                    if variant=='accelerated_volume_v29':variant='accelerated_volume_v32'
                    elif variant=='accelerated_volume_v31':variant='accelerated_volume_v33'
                    eligible.append((0,job,rate,'formal',dt,proof,variant));continue
                # Long-path cleanup failures occurred before report serialization.
                # They are infrastructure failures, not evidence that a rate failed.
                usable=[x for x in previous if (Path(x['output'])/'report.json').exists()
                        or (Path(x['output'])/'timeout.json').exists()
                        or not (Path(x['output'])/'patch_evidence/ssd_cleanup_errors.json').exists()]
                attempted={(x.get('variant','accelerated_volume_v29'),x['rate_m3_min'],x.get('dt_s',.02)) for x in usable}
                plan=[('accelerated_volume_v29',q,.02) for q in RATES]
                if cid in ('z2016','z2031'):
                    plan += [('accelerated_volume_v30',48.,.002),('accelerated_volume_v30',24.,.002)]
                plan += [('accelerated_volume_v29',q,dt) for dt in (.002,.0002) for q in RATES]
                plan += [('accelerated_volume_v31',q,.002) for q in RATES]
                remaining=[a for a in plan if a not in attempted]
                if remaining:
                    variant,q,dt=remaining[0]
                    eligible.append((1 if not previous else 2,job,q,'probe',dt,None,variant))
                else:blocked.append(cid)
            eligible.sort(key=lambda item:(item[0],3.6-item[1]['already_added_m3']))
            for _,job,q,kind,dt,proof,variant in eligible[:slots]:launch(job,q,kind,dt,proof,variant)
            for cid,child in list(audits.items()):
                if child.poll() is not None:del audits[cid]
            for x in runs:
                cid=x['case_id'];dest=Path(x['output'])
                if cid in audits or len(audits)>=1 or not (dest/'execution.json').exists():continue
                if read(dest/'execution.json').get('return_code')!=0 or (dest/'independent_continuation_audit.json').exists():continue
                if (dest/'audit.stderr.log').exists():continue
                with (dest/'audit.stdout.log').open('wb') as o,(dest/'audit.stderr.log').open('wb') as e:
                    audits[cid]=subprocess.Popen([sys.executable,'-B',str(ROOT/'code'/x.get('variant','accelerated_volume_v29')/'audit_full_continuation.py'),
                        '--run',str(dest),'--require-terminal'],stdout=o,stderr=e,env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
            for pid,child in list(children.items()):
                if child.poll() is not None:del children[pid]
            write(STATUS,dict(pid=os.getpid(),updated_utc=utc(),status='running',
                policy='highest_tested_rate_then_lower_on_failure',rate_options_m3_min=RATES,
                target_added_volume_m3=3.6,max_total_pde_processes=CAPACITY,
                actual_formal_processes=list(actual_processes().values()),
                actual_preflight_processes=[x for x in pre if alive(x)],
                qualified_accelerated_cases=qualified,failed_formal_cases=failed,
                rates_exhausted_cases=blocked,started_formal_count=len(runs),
                pending_cases=[j['case_id'] for _,j,_,_,_,_,_ in eligible],recent_events=events[-40:]))
            time.sleep(8)
    except BaseException as error:
        write(STATUS,dict(pid=os.getpid(),updated_utc=utc(),status='error',error=repr(error),existing_solvers_left_running=True))
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
