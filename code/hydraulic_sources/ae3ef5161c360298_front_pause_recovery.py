"""Practical approximation: if extended EHL fails, re-solve on the old footprint."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np

def state_key(fr):
    return [round(float(fr.time),9),hashlib.sha256(np.asarray(fr.w).tobytes()).hexdigest(),hashlib.sha256(np.asarray(fr.pFluid).tobytes()).hexdigest()]

class FrontPauseRecovery:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.dispatch=importlib.import_module('pyfrac.time_step.ts_solution')
        self.original=None;self.installed=None;self.events=[]
    def record(self,row):
        self.events.append(row)
        with (self.output/'calls.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def install(self):
        original=self.dispatch.injection_extended_footprint
        def extended(*args,**kwargs):
            result=original(*args,**kwargs)
            if result[0]!=5 or result[1] is not None:return result
            if len(args)<10:
                self.record(dict(recovery_attempted=False,reason='Unsupported native positional signature',original_status=int(result[0])))
                return result
            old=args[1]
            row=dict(recovery_attempted=True,original_status=5,old_time_s=float(old.time),dt_s=float(args[4]),
                     method='Native same-footprint EHL re-solve; practical front-pause approximation',accepted_state=False)
            try:
                perf=args[10] if len(args)>10 else kwargs.get('perfNode')
                candidate_args=(deepcopy(old),)+tuple(args[2:10])
                recovered=self.dispatch.injection_same_footprint(*candidate_args,perfNode=perf)
                row['recovery_status']=int(recovered[0])
                if recovered[0]==1 and recovered[1] is not None:
                    fr=recovered[1];active=np.asarray(fr.EltCrack,dtype=int)
                    finite=bool(np.isfinite(fr.w).all() and np.isfinite(fr.pFluid[active]).all())
                    valid=finite and bool(np.min(fr.w)>=-1e-10 and np.min(fr.pFluid[active])>=0)
                    row.update(finite_and_nonnegative=valid,state_key=state_key(fr),
                               actual_returned_time_s=float(fr.time),front_unchanged=bool(np.array_equal(fr.Ffront,old.Ffront)))
                    if valid:
                        row['returned_to_original_outer']=True;self.record(row)
                        return recovered
                row['returned_to_original_outer']=False;self.record(row)
                return result
            except Exception as error:
                row.update(recovery_exception=dict(type=type(error).__name__,message=str(error)),returned_to_original_outer=False)
                self.record(row)
                return result
        self.original=original;self.installed=extended
        self.dispatch.injection_extended_footprint=extended
        return self
    def uninstall(self):
        if self.original is None:return
        if self.dispatch.injection_extended_footprint is not self.installed:raise RuntimeError('Foreign front-pause alias')
        self.dispatch.injection_extended_footprint=self.original
        (self.output/'uninstall.json').write_text(json.dumps(dict(alias_restored=True,calls=len(self.events)),indent=2),'utf-8')
        self.original=None

def accepted_recovery_summary(output):
    output=Path(output)
    try:steps=json.loads((output/'accepted_history/index.json').read_text('utf-8'))['steps']
    except (OSError,ValueError,KeyError):steps=[]
    try:events=[json.loads(x) for x in (output/'front_pause_recovery/calls.jsonl').read_text('utf-8').splitlines()]
    except (OSError,ValueError):events=[]
    candidate_keys={tuple(row['state_key']) for row in events if row.get('returned_to_original_outer')}
    accepted=[row for row in steps if tuple(row['state_key']) in candidate_keys]
    tail=[row for row in steps if float(row['time_s'])>10.+1e-9]
    tail_time=sum(float(row.get('dt_s',0.)) for row in tail)
    recovery_time=sum(float(row.get('dt_s',0.)) for row in accepted)
    report=dict(recovery_call_count=len(events),recovered_internal_candidate_count=sum(bool(row.get('returned_to_original_outer')) for row in events),
                accepted_recovery_steps=len(accepted),accepted_recovery_time_s=recovery_time,
                accepted_tail_time_s=tail_time,recovery_fraction_of_accepted_tail_time=(recovery_time/tail_time if tail_time>0 else None),
                accepted_state_keys=[row['state_key'] for row in accepted],
                approximation='Front temporarily held only when original extended solve returns status5; native same-footprint equations re-solved. Not original propagation convergence.',
                calls_are_not_accepted_step_counts=True,pressure_clipped=False,outer_guards_and_supply_certificate_retained=True)
    (output/'front_pause_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    return report
