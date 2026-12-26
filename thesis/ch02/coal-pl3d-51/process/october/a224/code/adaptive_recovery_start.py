"""Argument-only trial schedule: eight verified full-cap successes before 1.25 growth.

All PDE calls, returned states, physical parameters and acceptance gates remain original.
A new actual failed-larger receipt resets growth; scheduled short steps do not train it.
"""
from functools import wraps
import importlib,json,math
from pathlib import Path

class AdaptiveStart:
    def __init__(self,initial,maximum,output,*,attempt_limit,scheduler):
        if not 0<initial<=maximum or not math.isfinite(maximum):
            raise ValueError('Invalid verified starting time step')
        self.initial=float(initial);self.maximum=float(maximum);self.next_cap=self.initial
        self.last_time=None;self.output=Path(output)
        self.full_cap_successes=0;self.hold_successes=8;self.growth=1.25
        if not isinstance(attempt_limit.events,list):raise ValueError('Need actual attempt event list')
        self.attempt_limit=attempt_limit
        self.scheduler=scheduler;self.targets=scheduler.targets
        if self.targets.flags.writeable:raise ValueError('Original scheduler targets must be read-only')
    def record(self,row):
        with self.output.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    def wrap(self,original):
        owner=self
        @wraps(original)
        def advance(controller,Frac,C,timeStep,perfNode=None):
            if owner.last_time is not None and Frac.time < owner.last_time:
                owner.next_cap=owner.initial
                owner.full_cap_successes=0
            cap=min(owner.next_cap,owner.maximum,controller.sim_prop.finalTime-Frac.time)
            forwarded=min(float(timeStep),cap)
            owner.record({'event':'start','old_time_s':float(Frac.time),'native_proposed_dt_s':float(timeStep),'forwarded_dt_s':forwarded})
            event_start=len(owner.attempt_limit.events)
            if owner.scheduler.targets is not owner.targets or owner.targets.flags.writeable:raise RuntimeError('Original scheduler targets changed')
            result=original(controller,Frac,C,forwarded,perfNode)
            status,candidate=result
            if status==1:
                dt=float(candidate.time-Frac.time)
                if not 0<dt<=forwarded+1.e-9:raise RuntimeError('Accepted step exceeds forwarded cap')
                # The current native advance really failed a larger attempt and then
                # accepted a shorter one. A schedule-only cap is not a failure.
                current_events=owner.attempt_limit.events[event_start:]
                future=[float(t) for t in owner.targets if t>float(Frac.time)]
                if not future:raise RuntimeError('No original scheduled target remains')
                remaining=min(future)-float(Frac.time)
                # Outer forwarded_dt precedes original BalancedTimeSteps and
                # ScheduledTimeSteps. Only count cases proven unchanged by both.
                # Otherwise conservatively keep original growth, not a cooldown.
                uncertain=[e for e in current_events if e.get('old_time_s')==float(Frac.time)
                    and e.get('returned_status') is not None and e['returned_status']!=1
                    and not (e['forwarded_dt_s']<=remaining/2 or e['forwarded_dt_s']==remaining)]
                failed_larger=[e for e in current_events
                    if e.get('old_time_s')==float(Frac.time)
                    and e.get('returned_status') is not None and e['returned_status']!=1
                    and (e['forwarded_dt_s']<=remaining/2 or e['forwarded_dt_s']==remaining)
                    and float(Frac.time+e['forwarded_dt_s']-Frac.time)>dt]
                accepted_events=[e for e in current_events
                    if e.get('old_time_s')==float(Frac.time) and e.get('returned_status')==1
                    and e.get('actual_returned_duration_s')==dt]
                if not accepted_events:raise RuntimeError('Accepted advance has no current actual attempt receipt')
                owner.last_time=float(candidate.time)
                previous_cap=owner.next_cap
                # Exact representable duration, avoiding sub-ULP time comparisons.
                full_cap=(cap==previous_cap and forwarded==previous_cap
                          and dt==float(Frac.time+forwarded-Frac.time))
                if failed_larger:
                    owner.next_cap=min(owner.maximum,dt)
                    owner.full_cap_successes=0
                    decision='actual_failure_reset'
                elif full_cap:
                    owner.full_cap_successes+=1
                    if owner.full_cap_successes>=owner.hold_successes:
                        owner.next_cap=min(owner.maximum,owner.growth*dt)
                        owner.full_cap_successes=0
                        decision='guarded_growth_trial'
                    else:
                        decision='verified_full_cap_hold'
                else:
                    # A shorter output-time/controller step is not a failed cap.
                    # Keep its physical result, without shrinking the learned cap.
                    decision='scheduled_or_native_short_step_no_learning'
                owner.record({'event':'cooldown_decision','time_s':float(candidate.time),
                    'decision':decision,'full_cap_step':full_cap,'previous_cap_s':previous_cap,
                    'consecutive_full_cap_successes':owner.full_cap_successes,
                    'required_successes_before_growth':owner.hold_successes,'growth_factor':owner.growth,
                    'current_failed_larger_count':len(failed_larger),'current_attempt_receipts':current_events,
                    'uncertain_inner_schedule_failures_skipped':len(uncertain),'original_next_target_s':min(future),
                    'next_cap_s':owner.next_cap,'actual_failure_reset':bool(failed_larger)})
                owner.record({'event':'successful_return','time_s':float(candidate.time),'dt_s':dt,'next_cap_s':owner.next_cap})
            else:
                owner.full_cap_successes=0
                owner.record({'event':'failure','status':int(status),'old_time_s':float(Frac.time),
                              'consecutive_full_cap_successes':0})
            return result
        return advance
    def install(self):
        self.owner=importlib.import_module('pyfrac.controller').Controller
        self.original=self.owner.advance_time_step;self.installed=self.wrap(self.original)
        self.owner.advance_time_step=self.installed;return self
    def uninstall(self):
        if self.owner.advance_time_step is not self.installed:raise RuntimeError('Foreign adaptive time-step hook')
        self.owner.advance_time_step=self.original
