"""Add SSD recovery solves without stopping or replacing the existing manager.

Only depths whose current recovery attempt has already ended are eligible.
At most two SSD solves run concurrently. Launch requires at most six observed
occupied slots, leaving room for this launch and one concurrent old-manager
launch within eight total. Case selection changes only after full120 auditing.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import psutil
import run_accelerated120_pipeline as a

ROOT=a.ROOT
STATUS=ROOT/'verification/SSD_parallel_status.json'


def versions():
    return {**a.software_versions(ROOT),'code/ssd_parallel_assistant.py':a.base.digest(Path(__file__))}


def running_depths(processes):
    depths=set()
    for name in processes.slot_runs():
        config=a.duration.read(Path(name)/'original_config.json') or a.duration.read(Path(name)/'config.json')
        if config.get('injection_depth_m') is not None:
            depths.add(float(config['injection_depth_m']))
    return depths


def old_owner_running():
    state=a.duration.read(ROOT/'verification/recovery120_status.json')
    try:
        p=psutil.Process(state['pid'])
        return p.is_running() and abs(p.create_time()-state['process_created'])<.01
    except (KeyError,psutil.NoSuchProcess):
        return False


def eligible(case,row,old_state,depths):
    return (not row['completed'] and not row['active_pids']
        and float(case['injection_depth_m']) not in depths
        and bool(old_state.get('owned_attempts',{}).get(case['case_id']))
        and row.get('original_return_code') is not None
        and row['state'] not in {'waiting_for_stable_files','uncertain_process_identity'})


class Assistant:
    def __init__(self):
        self.state=a.duration.read(STATUS)
        observed=versions()
        if self.state and self.state.get('software_versions')!=observed:
            raise RuntimeError('SSD assistant changed: explicit new-version handoff required')
        self.guard=a.Guard(ROOT,self.state.get('frozen_scope'))
        self.children={}
        self.checked={}
        self.inspector=a.Pipeline(ROOT,8)
        self.state.update(pid=os.getpid(),process_created=psutil.Process().create_time(),
            software_versions=observed,frozen_scope=self.guard.frozen,
            existing_controller_stopped=False,existing_PDE_restarted=False,
            max_concurrent_SSD_solves=2,launch_total_occupied_slot_ceiling=6,
            full120_required_per_case=True,physical_validation_claimed=False)
        self.state.setdefault('attempts',{})
        self.state.setdefault('events',[])
        self.save('watching_existing_recovery')

    def save(self,status=None,**kwargs):
        if status:self.state['status']=status
        self.state.update(kwargs,updated_utc=a.base.utc())
        a.base.atomic(STATUS,self.state)

    def select_completed(self,case,run,config,report):
        # The legacy controller never retries this already attempted position.
        # Keep all other entries from the newest atomic campaign document.
        self.guard.check()
        path=ROOT/'campaign.json';before=a.base.digest(path);doc=a.duration.read(path)
        index=next(i for i,c in enumerate(doc['cases']) if c['case_id']==case['case_id'])
        current=doc['cases'][index]
        if current!=case:return False
        identity=a.duration.read(ROOT/run/'coal_adapter_identity.json')
        replacement=deepcopy(current)
        replacement.update(run_directory=run,config=config,source_run_config=run+'/config.json',
            solver_adapter_effective=identity['adapter'],numerical_variant=identity['numerical_variant'],
            declared_retry_settings={'maxReattempts':24,'reAttemptFactor':.8},
            physical_parameters_changed=True,layer_Carter_coefficients_changed=False,
            selected_by=Path(__file__).name,selection_is_completion_claim=True,
            independent_supply120_audit=report)
        replacement['previous_duration_runs']=[*current.get('previous_duration_runs',[]),
            {'run_directory':current['run_directory'],'target_config':current['config'],
             'changed_utc':a.base.utc(),'reason':'genuine independently audited SSD/supply120 result'}]
        for key in ('terminal_snapshot_audit','completion_basis','completion_qualification','prefix_rechecked_after_source_stop'):
            replacement.pop(key,None)
        a.normalize(ROOT,current['case_id'],a.duration.read(ROOT/config))
        doc['cases'][index]=replacement
        doc['metadata'].update(pipeline_selection_updated_utc=a.base.utc(),
            numerical_recovery='Original qualified variants plus independently audited supply/FMM/SSD recovery')
        if a.base.digest(path)!=before:return False
        a.base.atomic(path,doc)
        self.guard.check()
        return True

    def launch(self,case):
        case_id=case['case_id']
        config=('diagnostics/recovery_20261028/domain_control/extended120.json' if case_id=='z1989'
                else f'configs_heterogeneous_q030_t120/{case_id}.json')
        a.normalize(ROOT,case_id,a.duration.read(ROOT/config))
        run=f'runs_ssd_assistant/{case_id}_{uuid.uuid4().hex[:8]}'
        plan={'run_directory':run,'config':config,'case_id':case_id,
              'fresh_seed':True,'NPZ_restart':False,'adapter':a.ADAPTER,
              'config_sha256':a.base.digest(ROOT/config),'planned_utc':a.base.utc(),'phase':'reserved'}
        self.state['attempts'][case_id]=plan
        self.save()
        log=ROOT/'verification/pipeline_logs'/(Path(run).name+'.SSD.log')
        log.parent.mkdir(parents=True,exist_ok=True)
        handle=log.open('x',encoding='utf-8')
        cmd=[sys.executable,'-B',str(ROOT/a.ADAPTER),'--config',str(ROOT/config),
             '--output',str(ROOT/run),'--timeout','7200']
        p=subprocess.Popen(cmd,cwd=ROOT,env=a.base.environment(),stdout=handle,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.children[case_id]=(p,handle)
        plan.update(phase='launched',pid=p.pid,created=psutil.Process(p.pid).create_time(),launched_utc=a.base.utc())
        self.state['events'].append({'event':'SSD_full120_launched','case_id':case_id,'run':run,'utc':a.base.utc()})
        self.save()

    def audit_finished(self,run):
        path=ROOT/run
        execution=a.duration.read(path/'execution.json')
        if execution.get('return_code')!=0:return None
        key=(str(path),(path/'execution.json').stat().st_mtime_ns)
        if key not in self.checked:
            mode=a.duration.read(path/'coal_adapter_identity.json').get('mode')
            if mode not in a.NEW_AUDITORS:return None
            result=a.NEW_AUDITORS[mode].inspect(path,True)
            report='verification/SSD_case_audits/'+Path(run).name+'.json'
            a.base.atomic(ROOT/report,result)
            self.checked[key]=(result,report)
        result,report=self.checked[key]
        return report if result.get('passed') and result.get('completed') else None

    def tick(self):
        if versions()!=self.state['software_versions']:
            raise RuntimeError('Software changed while SSD assistant was active')
        campaign=self.guard.check();processes=a.Processes(ROOT)
        if not processes.host_visibility:raise RuntimeError('Host process visibility required')
        for case_id,(process,handle) in list(self.children.items()):
            code=process.poll()
            if code is not None:
                handle.close();del self.children[case_id]
                self.state['attempts'][case_id].update(phase='adapter_exited',adapter_return_code=code)
        rows=[self.inspector.inspect(c,processes) for c in campaign['cases']]
        old=a.duration.read(ROOT/'verification/recovery120_status.json')
        live=a.duration.read(ROOT/'verification/live_updates_status.json')
        self.save('running_parallel_SSD_recovery',actual_occupied_slots=len(processes.slot_runs()),
                  completed_selected_native=sum(r['completed'] for r in rows),
                  webpage_counts=live.get('counts'),existing_controller_running=old_owner_running())
        # Select only fully finished and independently audited new results.
        for case,row in zip(campaign['cases'],rows):
            if row['completed']:
                continue
            sources=[]
            attempt=self.state['attempts'].get(case['case_id'])
            if attempt:sources.append((attempt['run_directory'],attempt['config']))
            for folder in ('diagnostics/recovery_20261028/ordered_pilots','diagnostics/recovery_20261028/supply_pilots'):
                run=f"{folder}/{case['case_id']}"
                if (ROOT/run/'execution.json').exists():sources.append((run,case['config']))
            for run,config in sources:
                report=self.audit_finished(run)
                if report and self.select_completed(case,run,config,report):
                    self.state['events'].append({'event':'qualified120_selected','case_id':case['case_id'],'run':run,'utc':a.base.utc()})
                    self.save();return False
        if all(r['completed'] for r in rows):
            if old_owner_running():
                self.save('waiting_for_existing_controller_to_finish_its_final_checks')
                return False
            # No running old manager or PDE needs to be interrupted for finalization.
            with a.duration.Lock(ROOT):
                finalizer=a.Pipeline(ROOT,8)
                finalizer.finalize()
            self.save('completed',final_delivery_accepted=True)
            return True
        depths=running_depths(processes)
        active_SSD=sum(bool(processes.for_run(ROOT/p['run_directory']))
                       for p in self.state['attempts'].values())
        # One launch per tick and two spare slots protect the existing controller.
        count=len(processes.slot_runs())
        legacy_count=len(a.duration.Processes(ROOT).slot_runs())
        spare=(count<=6 or (count<=7 and legacy_count>=int(old.get('max_actual_PDE',8))))
        if spare and active_SSD<2:
            for case,row in zip(campaign['cases'],rows):
                if case['case_id'] not in self.state['attempts'] and eligible(case,row,old,depths):
                    # An IO-only variant cannot cure a failed identical FMM
                    # numerical model. Preserve such failures for diagnosis.
                    prior=ROOT/f"diagnostics/recovery_20261028/ordered_pilots/{case['case_id']}"
                    failure=a.duration.read(prior/'execution.json')
                    if failure.get('return_code') not in (None,0) and not failure.get('timed_out'):
                        continue
                    self.launch(case);return False
        return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    passed,reports=a.pilot_gate(ROOT)
    if not passed:raise RuntimeError('SSD numerical/software preflight has not passed')
    receipt=a.duration.read(ROOT/'verification/acceleration_controller_self_test.json')
    if receipt.get('passed') is not True or receipt.get('software_versions')!=a.software_versions(ROOT):
        raise RuntimeError('Current acceleration self-tests required')
    if args.dry_run:
        a.Guard(ROOT)
        print(json.dumps({'preflight_passed':True,'old_controller_stopped':False,
                          'new_PDE_launched':False,'campaign_modified':False}))
        return 0
    lock=a.base.ExclusiveLock(ROOT)
    lock.path=ROOT/'verification/SSD_parallel_assistant.lock'
    with lock:
        assistant=Assistant()
        try:
            while not assistant.tick():time.sleep(10.)
            return 0
        except BaseException as error:
            assistant.save('failed',error_type=type(error).__name__,error=str(error),
                           existing_raw_retained=True,existing_controller_stopped=False)
            raise


if __name__=='__main__':
    raise SystemExit(main())
