"""Attach to existing batch jobs, preserve attempts, and finish all 24 cases."""
from __future__ import annotations
import argparse
import csv
import hashlib
import os
from pathlib import Path
import time
import psutil
from batch_manager import BATCH, now, read_json, dump, spawn, write_status


class AttachedProcess:
    """Attach only to a checked process; a reused PID is never treated as ours."""
    def __init__(self, pid, output):
        self.pid = pid
        self.process = None
        try:
            process = psutil.Process(pid)
            command = process.cmdline()
            paths = [Path(arg).resolve() for arg in command if str(output).lower() == arg.lower()]
            if not paths or not any(str(BATCH).lower() in arg.lower() for arg in command):
                raise RuntimeError(f'PID {pid} is not the recorded case process')
            self.process = process
        except psutil.NoSuchProcess:
            pass

    def poll(self):
        if self.process is not None:
            try:
                if self.process.is_running() and self.process.status() != psutil.STATUS_ZOMBIE:
                    return None
            except psutil.NoSuchProcess:
                pass
        # For a previously detached child the exit code may be unavailable.
        # Success still requires its complete summary AND independent readback.
        return 0


def runtime_for(case):
    return BATCH/case.get('runtime_name','runtime')


def archive_attempt(case):
    previous = {key:value for key,value in case.items() if key != 'attempts'}
    case.setdefault('attempts',[]).append(previous)
    for key in ('output_directory','pid','command','error','exit_code','last_step',
                'production_summary','verification_file','completed_utc','working_set_GiB'):
        case.pop(key,None)
    case.update(status='queued',accepted_day=0.,accepted_steps=0,elapsed_seconds=0.)


def verify_command(interpreter,case):
    return [interpreter,'-B','-u',str(runtime_for(case)/'verify_run.py'),
            '--run',case['output_directory']]


def start_case(interpreter,case):
    number=len(case.get('attempts',[]))+1
    output=BATCH/'cases'/case['case_id']/f'attempt_{number:02d}'
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing results: {output}')
    config=Path(case['frozen_directory'])/'config/layers.json'
    command=[interpreter,'-B','-u',str(runtime_for(case)/'compute_predicted.py'),
             '--config',str(config),'--out',str(output),'--end-day','365',
             '--reuse-correction','--masked-anderson','--anderson-depth','4']
    if case.get('resume_from'):
        source=Path(case['resume_from'])
        command += ['--resume',str(source),'--predictor-seed',str(source/'predictor_previous.npz')]
    log=output.parent/f'production_attempt_{number:02d}.log'
    process=spawn(command,log)
    case.update(status='running',output_directory=str(output),pid=process.pid,
                command=command,production_log=str(log),started_utc=now(),
                runtime_name=runtime_for(case).name)
    print(f"START {case['case_id']} attempt={number} runtime={case['runtime_name']} PID={process.pid}",flush=True)
    return process


def write_results(state):
    """Publish only independently verified production values; others stay blank."""
    keys=['case_id','contrast_MPa','angle_deg','status','accepted_day','runtime_name',
          'accepted_steps','cumulative_water_m3','cumulative_oil_m3',
          'cumulative_water_kg','cumulative_oil_kg','maximum_local_mass_residual',
          'cutbacks','output_directory','verification_file']
    temporary=BATCH/'results_summary.csv.tmp'
    with temporary.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for case in sorted(state['cases'],key=lambda c:(c['contrast_MPa'],c['angle_deg'])):
            row={k:case.get(k,'') for k in keys}
            if case['status']=='verified':
                summary=case['production_summary']
                volume=summary['cumulative_produced_local_volume_m3_water_oil']
                mass=summary['cumulative_produced_mass_kg_water_oil']
                row.update(cumulative_water_m3=volume[0],cumulative_oil_m3=volume[1],
                           cumulative_water_kg=mass[0],cumulative_oil_kg=mass[1],
                           maximum_local_mass_residual=summary['maximum_local_mass_residual'],
                           cutbacks=summary['cutbacks'])
            writer.writerow(row)
    temporary.replace(BATCH/'results_summary.csv')


def publish(state):
    """An open report must not interrupt long-running calculations on Windows."""
    for label,writer in (('status',write_status),('results',write_results)):
        try:
            writer(state)
            state.pop(f'{label}_publish_error',None)
        except PermissionError as exc:
            key=f'{label}_publish_error'
            message=f'Report is temporarily locked; calculation continues: {exc}'
            if state.get(key)!=message:
                print(message,flush=True)
            state[key]=message


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-workers',type=int,default=6)
    parser.add_argument('--retry-case')
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--check',action='store_true')
    opts=parser.parse_args()
    if not 1<=opts.max_workers<=6:
        raise ValueError('Use at most six processes, four math threads each.')
    manifest=read_json(BATCH/'batch_manifest.json')
    state=read_json(BATCH/'batch_status.json')
    assert len(state['cases'])==24 and state['pilot_verification']=='passed'
    proof=read_json(BATCH/'runtime_aux_wi/candidate_manifest.json')
    assert proof['status']=='validated_for_batch'
    for relative,expected in proof['files_sha256'].items():
        assert hashlib.sha256((BATCH/'runtime_aux_wi'/relative).read_bytes()).hexdigest()==expected,relative
    assert opts.retry_case is None or sum(c['case_id']==opts.retry_case for c in state['cases'])==1
    if opts.resume_from:
        assert opts.retry_case and read_json(opts.resume_from/'readback_verification_partial.json').get('passed')
        assert read_json(opts.resume_from/'summary.json').get('accepted_time_days')==2
    if opts.check:
        print('Controller preflight passed; no processes or status changed.')
        return 0
    old_pid=state.get('manager_pid')
    if old_pid != os.getpid() and psutil.pid_exists(old_pid):
        raise RuntimeError(f'Previous controller PID {old_pid} still exists; stop only that verified controller first.')
    dump(BATCH/f'manager_handoff_{old_pid}.json',state)
    state.setdefault('manager_history',[]).append(dict(previous_pid=old_pid,new_pid=os.getpid(),utc=now()))
    state.update(manager_pid=os.getpid(),max_workers=opts.max_workers,status='running',
                 manager_source=str(Path(__file__).resolve()),numerical_note='numerical_precision_note.md')
    active={}
    for case in state['cases']:
        if case['status'] in ('running','verifying'):
            active[case['case_id']]=AttachedProcess(case['pid'],Path(case['output_directory']))
            case.setdefault('runtime_name','runtime')
        if case['case_id']==opts.retry_case:
            assert case['status'] in ('failed','paused','verification_failed')
            archive_attempt(case)
            case.update(runtime_name='runtime_aux_wi',retry_reason='Validated equivalent WI flux representation for sub-ULP tiny-cell balance.')
            if opts.resume_from:
                case['resume_from']=str(opts.resume_from.resolve())
    # Intersections with sub-microlitre tetrahedra receive the verified equivalent
    # representation before production. All physical inputs remain frozen.
    for case in state['cases']:
        if case['status']=='queued' and case['case_id'] in ('ds_m05_a015','ds_p00_a045','ds_p10_a060','ds_p10_a075'):
            case['runtime_name']='runtime_aux_wi'
    interpreter=manifest['python']
    stopped=False
    write_status(state)
    print(f'Controller PID {os.getpid()} attached to {len(active)} jobs; maximum {opts.max_workers}',flush=True)
    while True:
        stopped=stopped or (BATCH/'STOP').exists()
        for case in state['cases']:
            ident=case['case_id']
            if ident not in active:
                continue
            output=Path(case['output_directory'])
            progress=read_json(output/'progress.json')
            if progress:
                case.update(accepted_day=progress['day'],accepted_steps=progress['steps'],
                            elapsed_seconds=progress['elapsed_seconds'],last_step=progress['last_step'])
            try:
                case['working_set_GiB']=psutil.Process(active[ident].pid).memory_info().rss/1024**3
            except psutil.Error:
                pass
            if stopped and case['status']=='running' and output.exists():
                (output/'STOP').touch()
            code=active[ident].poll()
            if code is None:
                continue
            del active[ident]
            if case['status']=='running':
                summary=read_json(output/'summary.json')
                if code==0 and summary.get('completed') and summary.get('accepted_time_days')==365:
                    case.update(status='verifying',production_summary=summary,accepted_day=365.,
                                accepted_steps=summary['accepted_steps'],elapsed_seconds=summary['elapsed_seconds'])
                    active[ident]=spawn(verify_command(interpreter,case),output/'verification.log')
                    case['pid']=active[ident].pid
                    print(f'PRODUCTION COMPLETE {ident}; independent verification started',flush=True)
                else:
                    failure=read_json(output/'failure.json')
                    error=failure.get('error',f'Production exit {code}; complete summary missing.')
                    case.update(status='paused' if stopped else 'failed',exit_code=code,error=error)
                    print(f"{case['status'].upper()} {ident}: {error}",flush=True)
                    if (not stopped and case.get('runtime_name','runtime')=='runtime' and
                        any(token in error for token in ('cutbacks','Coupled iteration','Implicit water inventory'))):
                        archive_attempt(case)
                        case.update(runtime_name='runtime_aux_wi',retry_reason=error)
                        print(f'REQUEUED {ident} with validated equivalent WI equations; previous attempt preserved',flush=True)
            else:
                proof=read_json(output/'readback_verification.json')
                if code==0 and proof.get('passed') and not proof.get('partial') and proof.get('checked_days')==[0,30,90,180,365]:
                    case.update(status='verified',completed_utc=now(),verification_file=str(output/'readback_verification.json'))
                    print(f'VERIFIED {ident}',flush=True)
                else:
                    case.update(status='verification_failed',exit_code=code,error='Saved-state verification failed; see verification.log')
                    print(f'VERIFICATION FAILED {ident}',flush=True)
        while not stopped and len(active)<opts.max_workers:
            queued=next((c for c in state['cases'] if c['status']=='queued'),None)
            if queued is None:
                break
            if active and psutil.virtual_memory().available/1024**3<22:
                state['resource_note']='Waiting for at least 22 GiB available before starting another case.'
                break
            active[queued['case_id']]=start_case(interpreter,queued)
        if stopped:
            state['status']='stopping' if active else 'paused'
        elif not active and not any(c['status']=='queued' for c in state['cases']):
            state['status']='completed' if all(c['status']=='verified' for c in state['cases']) else 'completed_with_failures'
        publish(state)
        if state['status'] in ('paused','completed','completed_with_failures'):
            print(f"BATCH {state['status'].upper()}: {state['counts']}",flush=True)
            dump(BATCH/'batch_completion.json',dict(status=state['status'],finished_utc=now(),counts=state['counts'],
                                                   results_summary=str(BATCH/'results_summary.csv')))
            return 0 if state['status']=='completed' else 2
        time.sleep(15)


if __name__=='__main__':
    raise SystemExit(main())
