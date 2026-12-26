"""Identity-bound transition after verified restart data are durably retained."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import psutil
from continuation_publication import read, write, sha
from maintain_priority_capacity import actual_processes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'equal_volume_20261030'

def checked_job(job: dict) -> None:
    source=Path(job['source']).resolve()
    source.relative_to(BASE)
    assert sha(source/'capture/checkpoint.npz')==job['checkpoint_sha256']
    assert sha(source/'capture/checkpoint_schema.json')==job['checkpoint_schema_sha256']
    record=read(source/'prefix_recovery_audit.json')
    assert record['passed'] and record['original_files_modified'] is False
    assert all(sha(source/p)==digest for p,digest in record['derived_files_sha256'].items())

def identity(process: psutil.Process) -> dict:
    return {'pid':process.pid,'created':process.create_time(),'cmdline':process.cmdline()}

def stop(item: dict) -> dict:
    try:
        process=psutil.Process(item['pid'])
        assert abs(process.create_time()-item['created'])<.01
        assert process.cmdline()==item['cmdline']
        process.terminate()
        process.wait(timeout=15)
        return {**item,'stopped_utc':datetime.now(timezone.utc).isoformat(),
                'reason':'Explicit user-authorized replacement with retained checkpoint and equal-volume rate schedule'}
    except psutil.NoSuchProcess:
        return {**item,'already_exited':True}

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--cases',nargs='*')
    parser.add_argument('--dispatcher',action='store_true')
    parser.add_argument('--publisher',action='store_true')
    args=parser.parse_args()
    jobs=read(BASE/'prepared_jobs.json')['jobs']
    selected={j['case_id']:j for j in jobs if args.cases is None or j['case_id'] in args.cases}
    for job in selected.values():checked_job(job)
    running=actual_processes();targets=[]
    for row in running.values():
        matches=[j for j in selected.values() if Path(j['original_run']).resolve()==Path(row['output']).resolve()]
        if not matches:continue
        job=matches[0];process=psutil.Process(row['pid'])
        assert job['original_pid']==process.pid
        record=identity(process)
        assert any(Path(token).name=='continue_full_state.py' for token in record['cmdline'])
        record.update(case_id=job['case_id'],retained_restart_input=job['source'])
        targets.append(record)
    for name,enabled in (('dispatch_healthy_first.py',args.dispatcher),('sync_depth_figures.py',args.publisher)):
        if not enabled:continue
        expected=ROOT/'code'/name
        for process in psutil.process_iter(['pid','cmdline','create_time']):
            try:
                if str(expected) in (process.info['cmdline'] or []):
                    targets.insert(0,{**identity(process),'role':name})
            except psutil.Error:continue
    report={'generated_utc':datetime.now(timezone.utc).isoformat(),'apply':args.apply,
            'verified_restart_cases':list(selected),'targets':targets,
            'original_files_deleted':False,'results_relabelled':False}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    write(BASE/('transition_'+stamp+('_applied' if args.apply else '_preview')+'.json'),report)
    if args.apply:
        report['results']=[stop(item) for item in targets]
        write(BASE/('transition_'+stamp+'_applied.json'),report)
    print(json.dumps({'apply':args.apply,'restart_cases':len(selected),
                      'affected':[{'pid':p['pid'],'case':p.get('case_id',p.get('role'))} for p in targets]},ensure_ascii=False))

if __name__=='__main__':main()
