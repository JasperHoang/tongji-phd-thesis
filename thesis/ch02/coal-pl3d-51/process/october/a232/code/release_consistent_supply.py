"""Review-only pressure active-set ordering correction; no PDE launched here.

An imposed-storage infeasibility at an inconsistent active set is provisional
when another constrained row exceeds its Carter cap and must be released.
Perform that original release/re-solve first. All original final bounds,
certificates, cycle rejection and the 48-iteration budget remain unchanged.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import inspect
import textwrap
from types import MethodType
from functools import wraps

PINNED_NATIVE_SHA256 = '9b823ccd738b66e0117cc5d33a3e9fced8f0a1d3dd3f6b15378e300073c26fed'


def transform(source):
    tree = ast.parse(textwrap.dedent(source))
    before = copy.deepcopy(tree)
    found = [n for n in ast.walk(tree) if isinstance(n, ast.If)
             and ast.unparse(n.test) == 'len(infeasible)']
    if len(found) != 1:
        raise RuntimeError('Pinned supply infeasibility branch changed')
    original_test = found[0].test
    found[0].test = ast.parse('len(infeasible) and not len(release)', mode='eval').body
    updated = copy.deepcopy(tree)
    found[0].test = original_test
    if ast.dump(tree, include_attributes=False) != ast.dump(before, include_attributes=False):
        raise RuntimeError('Unexpected supply equation modification')
    return ast.unparse(ast.fix_missing_locations(updated)) + '\n'


class ReleaseConsistentSupply:
    """Install before TrialSupply; restore after TrialSupply is removed."""
    def __init__(self, supply):
        self.supply = supply
        self.original = self.installed = None
        self.original_record = self.record_wrapper = None

    def install(self):
        if self.installed is not None:
            raise RuntimeError('Supply ordering hook already installed')
        original = self.supply.solve
        function = getattr(original, '__func__', None)
        if function is None or function.__name__ != 'solve':
            raise RuntimeError('Expected unwrapped native PressureSupply.solve')
        module = inspect.getmodule(function)
        if module is None or not getattr(module, '__file__', None):
            raise RuntimeError('Missing native module provenance')
        from pathlib import Path
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != PINNED_NATIVE_SHA256:
            raise RuntimeError('Unexpected native supply source')
        self.source = inspect.getsource(function)
        self.effective_source = transform(self.source)
        namespace = dict(function.__globals__)
        exec(compile(self.effective_source, '<reviewed-release-consistent-supply>', 'exec'), namespace)
        self.original = original
        self.installed = MethodType(namespace['solve'], self.supply)
        self.original_record = self.supply.record
        original_record = self.original_record

        @wraps(original_record)
        def record(row):
            # Provenance only: do not edit the native row or any solver field.
            deferred = bool(row.get('infeasible_storage_ids') and row.get('release_ids')
                            and 'accepted_EHL_return' not in row and not row.get('failure'))
            if deferred:
                emitted = dict(row, infeasibility_deferred_for_cap_release=True,
                               accepted_physical_state=False,
                               reason='Active set changes by native Carter-cap release; recompute before feasibility decision')
            else:
                emitted = row
            return original_record(emitted)

        self.record_wrapper = record
        self.supply.record = record
        self.supply.solve = self.installed
        return self

    def uninstall(self):
        if self.installed is None:
            return
        if self.supply.solve is not self.installed:
            raise RuntimeError('Foreign supply hook; uninstall in reverse order')
        if self.supply.record is not self.record_wrapper:
            raise RuntimeError('Foreign supply record hook; uninstall in reverse order')
        self.supply.solve = self.original
        self.supply.record = self.original_record
        self.installed = None
