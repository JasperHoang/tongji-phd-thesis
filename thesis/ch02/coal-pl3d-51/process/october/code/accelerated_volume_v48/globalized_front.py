"""Isolated numerical hypothesis: feasible trial-width backtracking.

Only the input to the native implicit front map is relaxed. Accepted fields,
tip asymptotes, Carter coefficients, contact/supply equations and all installed
guards are retained. An additional *unrelaxed* ribbon-width residual prevents
small relaxation steps from being mistaken for a converged coupled solution.
This does not add support for multi-chord front cells.
"""
from __future__ import annotations

import ast
import copy
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path
from types import CodeType
import numpy as np

PINNED_DISPATCH_SHA = '40dcb6fe30ea349089855a52d78d56a039a0e2545378ee7466abb604ec260e47'


def residual(input_width, output_width, ribbon, rtol=1.e-3, atol=1.e-10):
    a, b = np.asarray(input_width)[ribbon], np.asarray(output_width)[ribbon]
    if not a.size or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return float('inf')
    scale = atol + rtol * np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.e-8)
    return float(np.max(np.abs(b-a) / scale))


def transform(source):
    module = ast.parse(source)
    fn = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'attempt_time_step')
    original = copy.deepcopy(fn)
    count = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.While) and ast.unparse(node.test) == '(norm > sim_properties.tolFractFront or force_1loop) and (not force_convergence)':
            # Add a requirement; keep the complete original stopping test.
            node.test = ast.BoolOp(op=ast.Or(), values=[node.test, ast.UnaryOp(op=ast.Not(), operand=ast.Call(
                func=ast.Name(id='_coal_v18_coupling_ready', ctx=ast.Load()), args=[], keywords=[]))])
            count += 1
    if count != 1:
        raise RuntimeError('Pinned native front stopping expression changed')
    calls = lambda f: [ast.dump(n, include_attributes=False) for n in ast.walk(f)
                       if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name)
                       and n.func.id == '_coal_v18_coupling_ready')]
    if sorted(calls(original)) != sorted(calls(fn)):
        raise RuntimeError('Native calls changed during additive stopping transformation')
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


class GlobalizedFront:
    def __init__(self, geometry, output, *, relaxation=1., backtracks=10, decrease=False):
        if not 0 < relaxation <= 1 or not 0 <= backtracks <= 16:
            raise ValueError('Invalid bounded trial controls')
        self.geometry, self.output = geometry, Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.relaxation, self.backtracks, self.decrease = relaxation, backtracks, decrease
        self.key = None
        self.last_input = self.last_output = None
        self.last_residual = float('inf')
        self.events = []
        self.installed = False

    def ready(self):
        return bool(self.last_residual <= 1.)

    def record(self, row):
        self.events.append(row)
        with (self.output/'trials.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')

    def solve(self, original, args, kwargs):
        requested = np.array(args[0] if args else kwargs['w_k'], copy=True)
        old = args[1] if len(args)>1 else kwargs['Fr_lstTmStp']
        sim = args[9] if len(args)>9 else kwargs['sim_properties']
        inj = args[8] if len(args)>8 else kwargs['inj_properties']
        if sim.frontAdvancing != 'implicit' or sim.get_volumeControl() or inj.modelInjLine:
            raise ValueError('Only the declared implicit, incompressible, no-injection-line case is supported')
        attempt = self.geometry.attempt
        key = (attempt['attempt'], attempt['accepted_identity'], attempt['dt_s'])
        if key != self.key:
            self.key = key
            self.last_input = self.last_output = None
            self.last_residual = float('inf')
        if self.last_output is not None and not np.array_equal(requested, self.last_output):
            raise RuntimeError('Native outer iteration changed the previous solved width')
        anchor = np.array(old.w if self.last_input is None else self.last_input, copy=True)
        prior = self.last_residual
        result = (6, None)
        for index in range(self.backtracks+1):
            alpha = self.relaxation * .5**index
            trial = requested.copy() if alpha == 1. else anchor + alpha*(requested-anchor)
            before = trial.copy()
            changed, named = list(args), dict(kwargs)
            if changed:
                changed[0] = trial
            else:
                named['w_k'] = trial
            result = original(*changed, **named)
            if not np.array_equal(trial, before):
                raise RuntimeError('Native front map mutated its trial-width argument')
            status, candidate = result
            value = residual(trial, candidate.w, np.asarray(old.EltRibbon)) if status == 1 else float('inf')
            acceptable = status == 1 and np.isfinite(value) and (
                not self.decrease or not np.isfinite(prior) or value <= 1. or value < (1.-1.e-4*alpha)*prior)
            self.record({'attempt': key[0], 'old_time_s': float(old.time), 'dt_s': key[2],
                         'backtrack': index, 'alpha': alpha, 'native_status': int(status),
                         'unrelaxed_ribbon_width_scaled_residual': value if np.isfinite(value) else None,
                         'input_candidate_used_for_next_iteration': bool(acceptable),
                         'coupled_convergence': bool(acceptable and value <= 1.),
                         'returned_arrays_modified': False})
            if acceptable:
                self.last_input, self.last_output = trial.copy(), np.array(candidate.w, copy=True)
                self.last_residual = value
                return result
        self.last_residual = float('inf')
        # The previous accepted opening is not necessarily a feasible initial
        # *iteration guess* for the next front map (its survey ribbon changed).
        # Search below that guess too, without editing any physical result.
        if self.last_input is None:
            for scale in (.99, .95, .9, .8, .5, .25, .1):
                trial = np.array(old.w, copy=True) * scale
                before = trial.copy()
                changed, named = list(args), dict(kwargs)
                if changed:
                    changed[0] = trial
                else:
                    named['w_k'] = trial
                result = original(*changed, **named)
                if not np.array_equal(trial, before):
                    raise RuntimeError('Native front map mutated its initial trial')
                status, candidate = result
                value = residual(trial, candidate.w, np.asarray(old.EltRibbon)) if status == 1 else float('inf')
                self.record({'attempt': key[0], 'old_time_s': float(old.time), 'dt_s': key[2],
                             'initial_guess_scale': scale, 'native_status': int(status),
                             'unrelaxed_ribbon_width_scaled_residual': value if np.isfinite(value) else None,
                             'input_candidate_used_for_next_iteration': bool(status == 1 and np.isfinite(value)),
                             'coupled_convergence': bool(status == 1 and value <= 1.),
                             'returned_arrays_modified': False})
                if status == 1 and np.isfinite(value):
                    self.last_input, self.last_output = trial.copy(), np.array(candidate.w, copy=True)
                    self.last_residual = value
                    return result
        # A physically admissible trial with a non-decreasing residual is not
        # a converged solution. Return failure, never that unaccepted candidate.
        return (int(result[0]), None) if result[0] != 1 else (6, None)

    def install(self):
        self.dispatch = importlib.import_module('pyfrac.time_step.ts_solution')
        path = Path(self.dispatch.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != PINNED_DISPATCH_SHA:
            raise RuntimeError('Pinned dispatcher source mismatch')
        if hasattr(self.dispatch, '_coal_v18_coupling_ready'):
            raise RuntimeError('Occupied numerical hypothesis helper')
        self.function = self.dispatch.attempt_time_step
        if self.function.__globals__ is not self.dispatch.__dict__ or self.function.__closure__:
            raise RuntimeError('Unexpected dispatcher function identity')
        self.original_code = self.function.__code__
        tree = transform(path.read_text(encoding='utf-8'))
        effective_path = self.output/'effective_dispatch.py'
        effective_path.write_text(ast.unparse(tree)+'\n', encoding='utf-8')
        compiled = compile(tree, str(effective_path), 'exec', dont_inherit=True)
        self.effective_code = next(c for c in compiled.co_consts if isinstance(c, CodeType) and c.co_name == 'attempt_time_step')
        self.original_extended = self.dispatch.injection_extended_footprint
        if self.original_extended is not self.geometry.extended_wrapped:
            raise RuntimeError('Expected installed frozen front adapter')
        @wraps(self.original_extended)
        def wrapped(*args, **kwargs):
            return self.solve(self.original_extended, args, kwargs)
        self.wrapper = wrapped
        self.dispatch._coal_v18_coupling_ready = self.ready
        self.function.__code__ = self.effective_code
        self.dispatch.injection_extended_footprint = wrapped
        self.installed = True
        (self.output/'installation.json').write_text(json.dumps({
            'mode': 'globalized_front_trial_v18', 'validated_production_fix': False,
            'native_outer_stopping_retained': True, 'additional_unrelaxed_width_residual': True,
            'width_rtol': 1.e-3, 'width_atol_m': 1.e-10,
            'relaxation': self.relaxation, 'backtracks': self.backtracks,
            'residual_decrease_line_search': self.decrease,
            'controller_alias_and_all_existing_guards_retained': True,
            'physical_inputs_and_native_equations_changed': False,
            'accepted_width_pressure_geometry_edited': False,
            'dispatch_source_sha256': PINNED_DISPATCH_SHA,
            'adapter_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }, indent=2), encoding='utf-8')
        return self

    def uninstall(self):
        if not self.installed:
            return
        if self.function.__code__ is not self.effective_code or self.dispatch.injection_extended_footprint is not self.wrapper:
            raise RuntimeError('Foreign changes to isolated numerical hooks')
        self.dispatch.injection_extended_footprint = self.original_extended
        self.function.__code__ = self.original_code
        del self.dispatch._coal_v18_coupling_ready
        self.installed = False
        (self.output/'restoration.json').write_text(json.dumps({'all_hooks_restored': True,
            'trial_count': len(self.events), 'production_completion_claimed': False}), encoding='utf-8')
