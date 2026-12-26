"""Read-only certificates for actual native outer-step returns."""
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np


def sha(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


class CouplingCertificate:
    def __init__(self, coupling, output):
        self.coupling=coupling
        self.output=Path(output)
        self.records=[]

    def inspect(self, old, candidate):
        from geometry_check import inspect as inspect_geometry
        geometry=inspect_geometry(old,candidate)
        if not geometry['passed']:
            raise RuntimeError('Independent actual-front geometry check failed: '+str(geometry))
        attempt=self.coupling.geometry.attempt
        same_attempt=self.coupling.key is not None and self.coupling.key[0]==attempt['attempt']
        if same_attempt:
            if not self.coupling.ready() or not np.array_equal(candidate.w,self.coupling.last_output):
                raise RuntimeError('Returned state is not the converged native front map output')
            ids=np.asarray(old.EltRibbon,dtype=int)
            row={'kind':'converged_extended_front','ribbon_ids':ids.tolist(),
                 'trial_ribbon_width_m':self.coupling.last_input[ids].tolist(),
                 'unrelaxed_width_residual':self.coupling.last_residual,
                 'width_rtol':1.e-3,'width_atol_m':1.e-10}
        else:
            if not np.array_equal(old.Ffront,candidate.Ffront):
                raise RuntimeError('No extended-front iteration certificate for changed front')
            row={'kind':'native_stagnant_same_footprint','front_unchanged':True}
        row.update(time_s=float(candidate.time),old_time_s=float(old.time),
                   actual_dt_s=float(candidate.time-old.time),attempt=attempt['attempt'],
                   width_sha256=sha(candidate.w),pressure_sha256=sha(candidate.pFluid),
                   front_sha256=sha(candidate.Ffront),leakoff_sha256=sha(candidate.LkOff),
                   original_candidate_arrays_modified=False)
        row['independent_geometry']=geometry
        return row

    def install(self):
        self.module=importlib.import_module('pyfrac.controller')
        self.original=self.module.attempt_time_step
        @wraps(self.original)
        def checked(*args,**kwargs):
            old=args[0] if args else kwargs['Frac']
            result=self.original(*args,**kwargs)
            if result[0]==1:
                row=self.inspect(old,result[1])
                with self.output.open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                self.records.append(row)
            return result
        self.installed=checked
        self.module.attempt_time_step=checked
        return self

    def uninstall(self):
        if self.module.attempt_time_step is not self.installed:
            raise RuntimeError('Foreign certificate hook')
        self.module.attempt_time_step=self.original
