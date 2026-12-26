"""Start at a proven step and grow only after successful accepted solves."""
from functools import wraps
import importlib,json,math
from pathlib import Path

class AdaptiveStart:
    def __init__(self,initial,maximum,output):
        if not 0<initial<=maximum or not math.isfinite(maximum):
            raise ValueError('Invalid verified starting time step')
        self.initial=float(initial);self.maximum=float(maximum);self.next_cap=self.initial
        self.last_time=None;self.output=Path(output)
    def record(self,row):
        with self.output.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    def wrap(self,original):
        owner=self
        @wraps(original)
        def advance(controller,Frac,C,timeStep,perfNode=None):
            if owner.last_time is not None and Frac.time < owner.last_time-1.e-10:
                owner.next_cap=owner.initial
            cap=min(owner.next_cap,owner.maximum,controller.sim_prop.finalTime-Frac.time)
            forwarded=min(float(timeStep),cap)
            owner.record({'event':'start','old_time_s':float(Frac.time),'native_proposed_dt_s':float(timeStep),'forwarded_dt_s':forwarded})
            result=original(controller,Frac,C,forwarded,perfNode)
            status,candidate=result
            if status==1:
                dt=float(candidate.time-Frac.time)
                if not 0<dt<=forwarded+1.e-9:raise RuntimeError('Accepted step exceeds forwarded cap')
                owner.last_time=float(candidate.time);owner.next_cap=min(owner.maximum,2.*dt)
                owner.record({'event':'successful_return','time_s':float(candidate.time),'dt_s':dt,'next_cap_s':owner.next_cap})
            else:owner.record({'event':'failure','status':int(status),'old_time_s':float(Frac.time)})
            return result
        return advance
    def install(self):
        self.owner=importlib.import_module('pyfrac.controller').Controller
        self.original=self.owner.advance_time_step;self.installed=self.wrap(self.original)
        self.owner.advance_time_step=self.installed;return self
    def uninstall(self):
        if self.owner.advance_time_step is not self.installed:raise RuntimeError('Foreign adaptive time-step hook')
        self.owner.advance_time_step=self.original
