"""Read-only checks and certificates at actual native accepted-output calls."""
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def array_sha(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def state_key(time, width, pressure):
    return (round(float(time), 9), array_sha(width), array_sha(pressure))


class AcceptedSupplyGuard:
    def __init__(self, supply, output):
        self.supply, self.output = supply, Path(output)
        self.output.mkdir(parents=True, exist_ok=False)

    def install(self):
        modules = [m for m in tuple(sys.modules.values())
                   if getattr(m, '__file__', None)
                   and Path(m.__file__).name == 'run.py'
                   and Path(m.__file__).parent.name == 'single_fracture'
                   and hasattr(m, 'ExportController')]
        if len(modules) != 1:
            raise RuntimeError('Cannot identify the pinned native output controller')
        self.owner = modules[0].ExportController
        original = self.owner.output
        observer = self

        @wraps(original)
        def checked(controller, fr):
            key = state_key(fr.time, fr.w, fr.pFluid)
            seed = abs(float(fr.time)-controller.initial_time) < 1.e-10
            if seed:
                certificate = {'seed': True, 'time_s': float(fr.time), 'passed': True}
            else:
                certificate = dict(observer.supply.certificates.get(key, {}))
                if not certificate:
                    raise RuntimeError('Accepted output has no exact pressure/supply EHL certificate')
                if array_sha(fr.LkOff) != certificate['actual_leakoff_sha256']:
                    raise RuntimeError('Accepted leakoff array differs from the certified mass solve')
                pf = np.asarray(fr.pFluid)[fr.EltCrack]
                if not np.all(np.isfinite(pf)) or np.any(pf < 0):
                    raise RuntimeError('Accepted pressure is not finite and nonnegative')
                actual = float(np.sum(fr.w)*fr.mesh.EltArea)
                error = abs(actual-certificate['expected_volume_m3'])
                relative = error/max(abs(certificate['expected_volume_m3']), 1.e-12)
                if relative > 1.e-6:
                    raise RuntimeError('Accepted pressure/supply result violates volume conservation')
                if certificate['maximum_leakoff_bound_excess_m3'] > 1.e-13:
                    raise RuntimeError('Accepted leakoff violates its layer-dependent Carter cap')
                if certificate['maximum_limited_pressure_error_pa'] > .01:
                    raise RuntimeError('Limited Carter sink does not satisfy its pressure condition')
                certificate.update(seed=False, passed=True, actual_volume_m3=actual,
                                   independently_recomputed_mass_relative_error=relative,
                                   minimum_fluid_pressure_pa=float(pf.min()))
            certificate['front_sha256'] = array_sha(fr.Ffront)
            certificate['width_sha256'] = key[1]
            certificate['fluid_pressure_sha256'] = key[2]
            with (observer.output/'accepted_supply.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(certificate, allow_nan=False)+'\n')
            return original(controller, fr)

        self.original, self.installed = original, checked
        self.owner.output = checked
        return self

    def uninstall(self):
        if self.owner.output is not self.installed:
            raise RuntimeError('Foreign output-controller hook')
        self.owner.output = self.original
