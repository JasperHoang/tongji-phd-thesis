"""Isolated, pinned corrections; no imports of the solver at module import time.

contact_ids fixes only reopening-history identity and retains the pressure
threshold and once-per-cell policy. stock_distance_split additionally installs
the experimental separation of actual geometry from inverted prediction
distances around the original FMM and reconstruction. Every original production
guard remains active.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import CodeType, FunctionType

IMPLEMENTED_MODES = ("none", "contact_ids", "stock_distance_split", "contact_traction")
SOURCE_DEPENDENCIES = ("pressure_observer.py", "front_adapter.py", "stable_area.py", "balanced_time_steps.py", "contact_traction.py")
PINNED_SOURCE_SHA256 = "1995d58db8a6178196c7925dcae719e3c7321e479ea49b400253475b84bba0d9"

ORIGINAL_BLOCK = """
to_open = np.where(pf_k[neg] > mat_properties.SigmaO[neg])[0]
to_open = np.setdiff1d(to_open, to_open_cumm)
to_open_cumm = np.concatenate((to_open_cumm, to_open))
"""
REPLACEMENT_BLOCK = """
to_open_ids = np.setdiff1d(neg[pf_k[neg] > mat_properties.SigmaO[neg]], to_open_cumm)
to_open = np.flatnonzero(np.isin(neg, to_open_ids))
to_open_cumm = np.concatenate((to_open_cumm, to_open_ids))
"""


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def code_signature(code):
    """Compare executable semantics, excluding paths and debug line tables."""
    constants = tuple(code_signature(c) if isinstance(c, CodeType) else c for c in code.co_consts)
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_flags, code.co_code, code.co_exceptiontable,
            code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars, constants)


def corrected_tree(tree, traction=False):
    """Replace one exact block; refuse changed or already-patched sources."""
    expected = [ast.dump(n, include_attributes=False) for n in ast.parse(ORIGINAL_BLOCK).body]

    class Correct(ast.NodeTransformer):
        matches = 0

        def generic_visit(self, node):
            for _, values in ast.iter_fields(node):
                if not isinstance(values, list):
                    continue
                for i in range(max(0, len(values)-2)):
                    segment = values[i:i+3]
                    if all(isinstance(n, ast.AST) for n in segment) and [ast.dump(n, include_attributes=False) for n in segment] == expected:
                        replacement = ast.parse(REPLACEMENT_BLOCK if not traction else '''
to_open_ids = _b106_traction_reopen(C, w, EltCrack, to_solve_k, neg, pf_k, mat_properties, Boundary, Fr_lstTmStp.time, timeStep, b106_contact_iteration)
to_open = np.flatnonzero(np.isin(neg, to_open_ids))
to_open_cumm = np.concatenate((to_open_cumm, to_open_ids))
''').body
                        for new, old in zip(replacement, segment):
                            ast.copy_location(new, old)
                        values[i:i+3] = replacement
                        self.matches += 1
            return super().generic_visit(node)

    correct = Correct()
    correct.visit(tree)
    if correct.matches != 1:
        raise RuntimeError(f"Expected one reopening-history block, found {correct.matches}")
    if traction:
        loops = [n for n in ast.walk(tree) if isinstance(n, ast.While) and ast.unparse(n.test) == 'active_contraint']
        if len(loops) != 1:
            raise RuntimeError('Expected one contact active-set loop')
        function = tree.body[0]
        parents = [values for node in ast.walk(function) for _, values in ast.iter_fields(node) if isinstance(values, list) and loops[0] in values]
        if len(parents) != 1:
            raise RuntimeError("Expected one direct parent of contact loop")
        parent = parents[0]
        position = parent.index(loops[0])
        parent[position:position] = ast.parse('b106_contact_iteration = 0').body
        loops[0].body[:0] = ast.parse('''
b106_contact_iteration += 1
if b106_contact_iteration > 100:
    log.warning("Contact traction active set did not converge in 100 iterations")
    return np.nan, np.nan, (np.nan, np.nan)
''').body
    return ast.fix_missing_locations(tree)


def _source_function(source, namespace, path, corrected=False, traction=False):
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sol_sys_EHL"]
    if len(functions) != 1:
        raise RuntimeError("Expected one sol_sys_EHL function")
    tree = ast.Module(body=functions, type_ignores=[])
    if corrected:
        tree = corrected_tree(tree, traction=traction)
    # Save precisely the effective function source for inspect and provenance.
    path.write_text(ast.unparse(tree)+"\n", encoding="utf-8")
    compiled = compile(path.read_text(encoding="utf-8"), str(path), "exec", dont_inherit=True)
    codes = [c for c in compiled.co_consts if isinstance(c, CodeType) and c.co_name == "sol_sys_EHL"]
    if len(codes) != 1:
        raise RuntimeError("Cannot identify compiled EHL function")
    original = namespace["sol_sys_EHL"]
    function = FunctionType(codes[0], namespace, original.__name__, original.__defaults__, original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__
    return function


class RepairAdapter:
    def __init__(self, mode, output_dir):
        self.mode = mode
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.modules = None
        self.observer = None
        self.front_adapter = None
        self.area_adapter = None
        self.balanced_adapter = None
        self.original = None
        self.traction_helper = None
        self.installed = None
        self.evidence = {"mode": mode, "numerical_changes": [], "installed": False}

    def install(self):
        module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
        dispatcher = importlib.import_module("pyfrac.systems.sol_sys_dispatcher")
        cache = importlib.import_module("active_index_cache")
        actual_sha = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual_sha != PINNED_SOURCE_SHA256:
            raise RuntimeError("Pinned EHL source changed")
        original = module.sol_sys_EHL
        helper = module.__dict__.get(cache._HELPER_NAME)
        if dispatcher.sol_sys_EHL is not original or original.__globals__ is not module.__dict__ or not isinstance(helper, cache.ActiveNeighborIndexCache):
            raise RuntimeError("Install repair after the production active-index cache")
        stock = _source_function(Path(module.__file__).read_text(encoding="utf-8"), module.__dict__, self.output_dir/"stock_function.py")
        reference, _ = cache._replacement_function(stock)
        if code_signature(reference.__code__) != code_signature(original.__code__):
            raise RuntimeError("Installed EHL is not precisely the pinned active-index transformed function")
        self.modules = (module, dispatcher, cache, helper)
        self.original = original
        self.installed = original
        if self.mode in ("contact_ids", "stock_distance_split", "contact_traction"):
            if self.mode == "contact_traction":
                if '_b106_traction_reopen' in module.__dict__:
                    raise RuntimeError('Contact traction helper is already installed')
                traction_spec = importlib.util.spec_from_file_location('b106_contact_traction', Path(__file__).with_name('contact_traction.py'))
                traction_module = importlib.util.module_from_spec(traction_spec)
                traction_spec.loader.exec_module(traction_module)
                self.traction_helper = traction_module.make_reopening_observer(self.output_dir/'contact_traction')
                module.__dict__['_b106_traction_reopen'] = self.traction_helper
            corrected = _source_function(Path(module.__file__).read_text(encoding="utf-8"), module.__dict__, self.output_dir/"contact_ids_function.py", corrected=True, traction=self.mode == 'contact_traction')
            installed, count = cache._replacement_function(corrected)
            if count != 1 or cache._HELPER_NAME not in installed.__code__.co_names:
                raise RuntimeError("Active-index optimization was not preserved")
            self.installed = installed
            module.sol_sys_EHL = installed
            dispatcher.sol_sys_EHL = installed
            self.evidence["numerical_changes"] = ["Reopening history tracks global cell IDs, with deletion positions recomputed for the current active array."]
        self.evidence.update(source_sha256=actual_sha, active_index_semantics_verified=True,
            existing_neighbor_helper_preserved=module.__dict__[cache._HELPER_NAME] is helper,
            pressure_criterion="pFluid > total elastic traction + arithmetic roundoff" if self.mode == 'contact_traction' else "pFluid[cell] > SigmaO[cell]",
            release_policy="Repeat active-set reassembly; 100-iteration failure cap" if self.mode == 'contact_traction' else "A physical cell can be removed once within one EHL solve.",
            installed=True,
            effective_function_sha256=hashlib.sha256((self.output_dir/("contact_ids_function.py" if self.mode != "none" else "stock_function.py")).read_bytes()).hexdigest())
        try:
            if self.mode == 'contact_traction':
                self.evidence['numerical_changes'].append('Use nonlocal elastic contact reaction, retaining existing width bounds; remove once-only opening and re-solve changed contact sets. Reject nonconvergence rather than accept negative contact reaction.')
            # v10 composes its native implicit geometry/area/scheduler separately.
            if self.mode == "stock_distance_split":
                front_spec = importlib.util.spec_from_file_location("b106_constrained_front_adapter", Path(__file__).with_name("front_adapter.py"))
                front_module = importlib.util.module_from_spec(front_spec)
                sys.modules[front_spec.name] = front_module
                front_spec.loader.exec_module(front_module)
                self.front_adapter = front_module.install_front_adapter(self.output_dir/"front_adapter")
                self.evidence["numerical_changes"].append("Use true Ffront geometry distances before original FMM and before EHL; preserve original reconstruction and keep its inversion prediction separate. No node predictor, constrained fit or geometric time-step limiter.")
                area_spec = importlib.util.spec_from_file_location("b106_stable_area_adapter", Path(__file__).with_name("stable_area.py"))
                area_module = importlib.util.module_from_spec(area_spec)
                sys.modules[area_spec.name] = area_module
                area_spec.loader.exec_module(area_module)
                self.area_adapter = area_module.install_stable_area(self.output_dir/"stable_area")
                self.evidence["numerical_changes"].append("Evaluate the same rectangular area integral using a stable piecewise CDF; no near-axis angular approximation and no change to K/M/U width integrals.")
                step_spec = importlib.util.spec_from_file_location("b106_balanced_time_steps", Path(__file__).with_name("balanced_time_steps.py"))
                step_module = importlib.util.module_from_spec(step_spec)
                sys.modules[step_spec.name] = step_module
                step_spec.loader.exec_module(step_module)
                self.balanced_adapter = step_module.install_balanced_time_steps(self.output_dir/"balanced_time_steps")
                self.evidence["numerical_changes"].append("When the scheduled remaining time lies strictly between one and two proposed steps, pass half the remainder as the actual step. No step enlargement, state/time editing, or altered guard; this does not correct stock zero-step reconstruction drift.")
            name = "b106_repair_pressure_observer"
            spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("pressure_observer.py"))
            observer_module = importlib.util.module_from_spec(spec)
            sys.modules[name] = observer_module
            spec.loader.exec_module(observer_module)
            self.observer = observer_module.install_pressure_observer(self.output_dir/"pressure_observer")
            _write(self.output_dir/"repair_installation.json", self.evidence)
        except BaseException as original_error:
            try:
                self.uninstall()
            except BaseException as cleanup_error:
                original_error.add_note(f"Repair cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")
            raise
        return self

    def uninstall(self):
        if self.observer is not None:
            self.observer.uninstall()
            self.observer = None
        if self.balanced_adapter is not None:
            self.balanced_adapter.uninstall()
            self.balanced_adapter = None
        if self.area_adapter is not None:
            self.area_adapter.uninstall()
            self.area_adapter = None
        if self.front_adapter is not None:
            self.front_adapter.uninstall()
            self.front_adapter = None
        if self.modules is None:
            return
        module, dispatcher, cache, helper = self.modules
        if (module.sol_sys_EHL is not self.installed or dispatcher.sol_sys_EHL is not self.installed
                or module.__dict__.get(cache._HELPER_NAME) is not helper):
            raise RuntimeError("Repair hook changed unexpectedly; refusing to overwrite another adapter")
        module.sol_sys_EHL = self.original
        dispatcher.sol_sys_EHL = self.original
        if self.traction_helper is not None:
            if module.__dict__.get('_b106_traction_reopen') is not self.traction_helper:
                raise RuntimeError('Foreign contact helper')
            del module.__dict__['_b106_traction_reopen']
            self.traction_helper = None
        self.modules = None
        self.evidence.update(installed=False, original_cached_function_restored=True,
                             existing_neighbor_helper_preserved=True)
        _write(self.output_dir/"repair_final.json", self.evidence)


def install_repair(mode: str, output_dir: Path):
    if mode not in IMPLEMENTED_MODES:
        raise ValueError(f"Unimplemented repair mode: {mode}")
    adapter = RepairAdapter(mode, output_dir)
    try:
        return adapter.install()
    except BaseException as original_error:
        try:
            adapter.uninstall()
        except BaseException as cleanup_error:
            original_error.add_note(f"Repair cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")
        raise
