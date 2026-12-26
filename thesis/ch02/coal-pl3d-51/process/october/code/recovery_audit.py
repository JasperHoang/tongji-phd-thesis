"""Independent checks for the declared v12 repair; imports no solver code."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import inspect as std_inspect
import json
from pathlib import Path

import numpy as np

MODE = "implicit_incremental_contact_consistent_carter_v12"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def expected_assembly(original: ast.FunctionDef) -> tuple[str, str]:
    """Independently describe the only allowed change to three native functions."""
    count = 0

    class Preserve(ast.NodeTransformer):
        def visit_BinOp(self, node):
            nonlocal count
            if (isinstance(node.op, ast.Mult) and isinstance(node.left, ast.Constant)
                and node.left.value == 0. and ast.dump(node.right) == ast.dump(
                    ast.parse("LeakOff[active]", mode="eval").body)):
                count += 1
                return node.right
            return self.generic_visit(node)

    changed = Preserve().visit(original)
    if count != 1:
        raise ValueError(f"Unexpected active Carter expression count: {count}")
    return canonical_function(changed)


def canonical_function(function):
    # inspect.getsource + dedent changes indentation inside a method docstring.
    # Compare its cleaned text and every executable AST node independently.
    doc = ast.get_docstring(function)
    if (function.body and isinstance(function.body[0], ast.Expr)
        and isinstance(function.body[0].value, ast.Constant)
        and isinstance(function.body[0].value.value, str)):
        function.body = function.body[1:]
    return (std_inspect.cleandoc(doc or ""), ast.dump(function, include_attributes=False))


def identity(run: Path, audit, scope: str) -> dict:
    """Check actual frozen files and generated assembly, beyond a mode label."""
    manifest = read(run / "launch_manifest.json")
    declared = read(run / "coal_adapter_identity.json")
    composition = read(run / "patch_evidence/deep_retry_composition.json")
    audit.check(manifest.get("mode") == declared.get("mode") == MODE,
                scope, "recovery:mode_matches_manifest")
    audit.check(declared.get("physical_parameters_changed") is False
                and declared.get("source_project_mutated") is False,
                scope, "recovery:physical_source_unchanged_declaration")
    expected = {
        "mode": MODE, "front_scheme": "implicit", "maxReattempts": 24,
        "reAttemptFactor": .8, "upstream_v11_dependency_files_byte_identical": True,
        "active_contact_Carter_mass_source_retained": True,
        "FMM_interpolation_support_added_center_rings": 1,
        "negative_absolute_pressure_candidates_rejected": True,
        "native_advance_time_step_body_changed": False,
        "PDE_and_contact_tolerances_changed": False,
        "stock_rollback_counter_changed": False, "physics_changed": False,
    }
    for key, value in expected.items():
        audit.check(composition.get(key) == value, scope, "recovery:composition:" + key)
    sources = manifest.get("sources", [])
    patches = [r for r in sources if "recovery_v12" in Path(r.get("path", "")).parts]
    audit.check(len(patches) == 15, scope, "recovery:all_15_frozen_patch_dependencies", str(len(patches)))
    matched = 0
    for row in patches:
        path, snapshot = Path(row["path"]), Path(row["snapshot"])
        audit.check(snapshot.is_file() and sha(snapshot) == row["sha256"],
                    scope, "recovery:snapshot_hash:" + snapshot.name)
        audit.check(path.is_file() and sha(path) == row["sha256"],
                    scope, "recovery:source_still_frozen:" + path.name)
        if path.parent.name == "upstream_v11":
            baseline = ROOT / "code/deep_retry/upstream_v11" / path.name
            audit.check(baseline.is_file() and sha(baseline) == row["sha256"],
                        scope, "recovery:unchanged_v11:" + path.name)
            matched += 1
    audit.check(matched == 11, scope, "recovery:eleven_original_v11_dependency_files", str(matched))
    native = [r for r in sources if Path(r.get("path", "")).name == "make_sys_back_subst_EHL.py"]
    if audit.check(len(native) == 1, scope, "recovery:native_assembly_source_found"):
        tree = ast.parse(Path(native[0]["snapshot"]).read_text(encoding="utf-8-sig"))
        for cls, name in ((None, "MakeEquationSystem_ViscousFluid_pressure_substituted_deltaP_sparse"),
                          (None, "make_local_elast_sys"), ("EHL_sys_obj", "_update_sys")):
            body = tree.body if cls is None else next(x.body for x in tree.body
                if isinstance(x, ast.ClassDef) and x.name == cls)
            function = next(x for x in body if isinstance(x, ast.FunctionDef) and x.name == name)
            generated = run / "patch_evidence/consistent_carter" / (name + ".py")
            if audit.check(generated.is_file(), scope, "recovery:effective_assembly_present:" + name):
                actual = ast.parse(generated.read_text(encoding="utf-8")).body[0]
                audit.check(canonical_function(actual) == expected_assembly(function),
                            scope, "recovery:only_active_Carter_source_expression_changed:" + name)
    return {"mode": MODE, "frozen_patch_files": len(patches), "original_dependencies": matched,
            "observer_local_contact_mass_residual_is_legacy": True,
            "independent_history_and_pressure_checks_required": True}


def accepted_pressure(run: Path, audit, scope: str) -> dict:
    path = run / "capture/accepted_pressure_front.jsonl"
    minimum, bad, count = np.inf, 0, 0
    if audit.check(path.is_file(), scope, "recovery:all_accepted_pressure_journal_present"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            values = row["state"]["fields_on_crack"]["pFluid"]
            count += 1
            minimum = min(minimum, values["min"])
            bad += values["nonfinite_count"] > 0 or values["min"] < 0.
        audit.check(count > 0 and bad == 0, scope, "recovery:all_output_accepted_pressures_finite_nonnegative", str(bad))
    return {"accepted_output_records": count, "invalid_pressure_records": int(bad),
            "minimum_accepted_fluid_pressure_pa": float(minimum) if np.isfinite(minimum) else None}


def inspect(run: Path, require_terminal: bool) -> dict:
    from verify_delivery import Audit, independent_front_geometry, load_state
    audit = Audit()
    result = identity(run, audit, run.name)
    result.update(accepted_pressure(run, audit, run.name))
    cfg = read(run / "config.json")
    execution = read(run / "execution.json")
    results = run / "results"
    history = list(csv.DictReader((results / "history.csv").open(encoding="utf-8")))
    mass = [float(r["mass_relative_error"]) for r in history]
    audit.check(bool(mass) and max(mass) <= 1e-6, run.name, "recovery:every_history_mass_balance", str(max(mass, default=None)))
    states = sorted(results.glob("state_*.npz"))
    target = [p for p in states if abs(float(load_state(p)["time_s"]) - cfg["final_time_s"]) < 1e-7]
    finished = (execution.get("return_code") == 0 and execution.get("timed_out") is False
                and execution.get("sources_and_inputs_unchanged") is True)
    validation = read(results / "validation.json")
    duration = float(history[-1]["elapsed_from_seed_s"]) if history else None
    completed = (finished and validation.get("passed") is True and len(target) == 1
                 and abs(cfg.get("final_time_s", 0.) - 120.34448833020528) < 1e-8
                 and duration is not None and abs(duration - 120.) < 1e-8)
    if require_terminal:
        audit.check(completed, run.name, "recovery:genuine_finished_120s_with_native_validation")
    if target:
        state = load_state(target[0])
        _, geometry = independent_front_geometry(state)
        audit.check(geometry["passed"], run.name, "recovery:terminal_geometry_matches_FillF", str(geometry))
        pf = state["fluid_pressure_pa"][state["active"].astype(bool)]
        audit.check(np.all(np.isfinite(pf)) and np.all(pf >= 0.), run.name, "recovery:terminal_pressure_admissible")
    result.update(passed=not audit.errors, completed=completed, check_count=audit.check_count,
                  errors=audit.errors, maximum_mass_relative_error=max(mass, default=None),
                  actual_injection_s=float(history[-1]["elapsed_from_seed_s"]) if history else None,
                  source_run=str(run), physical_validation_claimed=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--require-terminal", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inspect(args.run, args.require_terminal)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
