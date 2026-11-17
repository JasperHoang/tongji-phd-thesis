"""Keep the prescribed Carter source in the mass equation when contact changes.

The pinned code zeroes this source only for active contact rows. This adapter
removes that algebraic switch; it never changes Carter coefficients or their
preintegrated volumes. A full coupled run and pressure audit remain required.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
from pathlib import Path
import textwrap
from types import FunctionType


def transform(source: str) -> tuple[str, int]:
    tree = ast.parse(textwrap.dedent(source))
    count = 0

    class PreserveLeakoff(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            nonlocal count
            if (isinstance(node.op, ast.Mult) and isinstance(node.left, ast.Constant)
                and node.left.value == 0.0 and ast.unparse(node.right) == "LeakOff[active]"):
                count += 1
                return ast.copy_location(node.right, node)
            return self.generic_visit(node)

    tree = PreserveLeakoff().visit(tree)
    if count != 1:
        raise RuntimeError(f"Expected one pinned active-row leakoff switch, found {count}")
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n", count


class AssemblyConsistency:
    def __init__(self, output: Path):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.bindings = []

    def install(self) -> "AssemblyConsistency":
        module = importlib.import_module("pyfrac.systems.make_sys_back_subst_EHL")
        targets = [
            (module, "MakeEquationSystem_ViscousFluid_pressure_substituted_deltaP_sparse"),
            (module, "make_local_elast_sys"),
            (module.EHL_sys_obj, "_update_sys"),
        ]
        for owner, name in targets:
            original = getattr(owner, name)
            source, _ = transform(inspect.getsource(original))
            file = self.output / (name + ".py")
            file.write_text(source, encoding="utf-8")
            namespace = dict(original.__globals__)
            exec(compile(source, str(file), "exec"), namespace)
            code = namespace[name].__code__
            replacement = FunctionType(code, original.__globals__, original.__name__, original.__defaults__)
            replacement.__kwdefaults__ = original.__kwdefaults__
            # The EHL module also imports the dense/sparse entry directly.
            candidates = [(owner, name)]
            ehl = importlib.import_module("pyfrac.systems.sol_sys_EHL")
            if getattr(ehl, name, None) is original:
                candidates.append((ehl, name))
            for target, attribute in candidates:
                setattr(target, attribute, replacement)
                self.bindings.append((target, attribute, original, replacement))
        return self

    def uninstall(self) -> None:
        for owner, name, original, installed in reversed(self.bindings):
            if getattr(owner, name) is not installed:
                raise RuntimeError("Foreign assembly binding; refusing overwrite")
            setattr(owner, name, original)
        self.bindings.clear()
