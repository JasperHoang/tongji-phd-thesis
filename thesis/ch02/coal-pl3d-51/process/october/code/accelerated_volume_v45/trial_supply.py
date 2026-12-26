"""Allow a finite unconstrained EHL iterate to inform the *outer* front map.

This is a diagnostic hypothesis, not an acceptance rule. The original supply
solver is always tried first. Failed pressure-constrained extended-front trials
may provide a full-Carter native EHL iterate to the outer nonlinear iteration.
No certificate is issued for that provisional state. The unchanged final-step
pressure guard and exact accepted-output certificate remain mandatory.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


class TrialSupply:
    def __init__(self, supply, geometry, output: Path):
        self.supply, self.geometry, self.output = supply, geometry, Path(output)
        self.original = supply.solve
        self.events = []

    def solve(self, function, args, kwargs, bound):
        result = self.original(function, args, kwargs, bound)
        if np.ndim(result[0]) == 1 and np.all(np.isfinite(result[0])):
            return result
        if self.geometry.active is None or self.geometry.active.get('phase') != 'extended':
            return result
        owner = self.supply
        leakoff = bound['LkOff']
        potential = np.array(leakoff, copy=True)
        owner.context = {'limited': np.empty(0, dtype=int), 'last': None}
        try:
            trial = function(*args, **kwargs)
            valid_shape = (np.ndim(trial[0]) == 1 and np.ndim(trial[1]) == 1
                           and np.all(np.isfinite(trial[0])) and np.all(np.isfinite(trial[1])))
            ids = np.asarray(bound['EltCrack'], dtype=int)
            negative = bool(valid_shape and np.any(trial[1][ids] < 0.))
            if not np.array_equal(leakoff, potential):
                raise RuntimeError('Provisional native solve changed the full Carter sink')
            row = {'attempt': self.geometry.attempt['attempt'],
                   'old_time_s': float(bound['Fr_lstTmStp'].time),
                   'temporary_negative_pressure_iterate_used': negative,
                   'minimum_trial_fluid_pressure_pa': float(trial[1][ids].min()) if valid_shape else None,
                   'accepted_physical_state': False, 'supply_certificate_created': False,
                   'returned_arrays_modified': False}
            self.events.append(row)
            with self.output.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            return trial if negative else result
        finally:
            owner.context = None
            leakoff[:] = potential

    def install(self):
        self.installed = self.solve
        self.supply.solve = self.installed
        return self

    def uninstall(self):
        if self.supply.solve is not self.installed:
            raise RuntimeError('Foreign provisional-supply hook')
        self.supply.solve = self.original
