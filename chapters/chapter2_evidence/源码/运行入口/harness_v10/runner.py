"""Isolated native implicit/PyFrac experiment; preserve production run_case.

Default prepares and probes only. --launch is required to start one PDE child.
Each named experiment is immutable after preparation and cannot be launched twice.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = HERE.parents[2]
PRODUCTION = ROOT/"single_fracture"
VENDOR = PRODUCTION/"vendor/PyFrac-1d405d09cf41c59bb652df7f35ec2f5d276bc9c5"
OBSERVER = ROOT/"research/b106_scan_20261008/u013_guard_repro/observer.py"
HARNESS_FILES = ("runner.py", "probe.py", "capture.py", "phase_observer.py")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_repair(patch_module: Path):
    """Load only an explicitly selected, existing module; invent no candidate modes."""
    patch_module = Path(patch_module).resolve()
    if not patch_module.is_file() or patch_module.suffix != ".py":
        raise ValueError(f"Explicit existing Python patch module required: {patch_module}")
    name = "b106_repair_v10_" + sha(patch_module)[:16]
    spec = importlib.util.spec_from_file_location(name, patch_module)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot construct patch import spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(name) is module:
            del sys.modules[name]
        raise
    if not callable(getattr(module, "install_repair", None)):
        raise ValueError("Missing install_repair(mode, output_dir) interface")
    modes = getattr(module, "IMPLEMENTED_MODES", ())
    if (not isinstance(modes, (list, tuple)) or not modes
            or any(not isinstance(mode, str) or not mode for mode in modes)
            or len(set(modes)) != len(modes)):
        raise ValueError("Patch module must declare unique nonempty IMPLEMENTED_MODES")
    return module


def patch_sources(mode: str, patch_module: Path):
    patch_module = Path(patch_module).resolve()
    module = load_repair(patch_module)
    implemented = tuple(module.IMPLEMENTED_MODES)
    if mode not in implemented:
        raise ValueError(f"Unimplemented mode {mode}; declared {implemented}")
    dependencies = [patch_module]
    for name in getattr(module, "SOURCE_DEPENDENCIES", ()):
        path = (patch_module.parent/name).resolve()
        if not path.is_relative_to(patch_module.parent) or path.suffix != ".py" or not path.is_file():
            raise ValueError(f"Invalid patch dependency {name}")
        dependencies.append(path)
    return sorted(set(dependencies))


def assert_loaded_patch_sources(manifest):
    frozen = {Path(row["path"]).resolve() for row in manifest["sources"]}
    patch_root = Path(manifest["patch_module"]["path"]).resolve().parent
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename is None: continue
        path = Path(filename).resolve()
        if path.is_relative_to(patch_root) and path not in frozen:
            raise RuntimeError(f"Loaded patch dependency not frozen: {path}")


def effective_config(original, target):
    config = read(original)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Positive finite target required")
    for key in ("front_state_guard", "enforce_scheduled_times", "strict_final_time", "active_index_optimization"):
        if config.get(key) is not True:
            raise ValueError(f"Original {key}=true required")
    if config.get("compute_backend") != "cpu_cached":
        raise ValueError("This numerical repair comparison requires the original cpu_cached backend")
    prefactor = config.get("time_step_prefactor")
    if isinstance(prefactor, bool) or not isinstance(prefactor, (float, int)) or not math.isfinite(prefactor) or prefactor <= 0:
        raise ValueError("Explicit positive time_step_prefactor required in source config")
    config["final_time_s"] = float(target)
    config["snapshot_times_s"] = sorted(set([float(t) for t in config["snapshot_times_s"] if float(t) <= target]+[float(target)]))
    if target == 90.0 and config["snapshot_times_s"] != [3., 30., 60., 90.]:
        raise ValueError("90 s experiment requires 3/30/60/90 snapshots")
    # Relocation is necessary when the new config lives in its isolated directory;
    # every file remains the exact original file, verified against archive hashes.
    for key, value in config.get("geology", {}).items():
        if isinstance(value, str) and (key.endswith("_file") or key in ("data_dir", "source_config")):
            path = Path(value)
            if not path.is_absolute():
                config["geology"][key] = str((Path(original).parent/path).resolve())
    return config


def native_source(source):
    """Validate the existing implicit assignment without rewriting one byte."""
    tree = ast.parse(source)
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                           and target.value.id == "sim" and target.attr == "frontAdvancing"
                           for target in node.targets)]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Constant) or assignments[0].value.value != "implicit":
        raise ValueError("Exactly one native implicit front scheme assignment required")
    return source


def assert_native_run(run, directory, manifest):
    """Actual child uses the imported production function, never a recompiled copy."""
    original = PRODUCTION / "run.py"
    snapshot = directory / "native_run_source.py"
    checks = {"manifest_implicit": manifest["scheme"] == "implicit",
              "source_snapshot_byte_identical": sha(original) == sha(snapshot),
              "production_module_loaded": Path(run.__file__).resolve() == original.resolve(),
              "production_function_code_origin": Path(run._run_case.__code__.co_filename).resolve() == original.resolve(),
              "production_function_globals": run._run_case.__globals__ is run.__dict__}
    if not all(checks.values()):
        raise RuntimeError(f"Native run identity failed: {checks}")
    return checks


def function_node(path):
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "_run_case"]
    if len(nodes) != 1:
        raise ValueError("Expected one _run_case")
    return nodes[0]


def source_entry(path, snapshot=None, **metadata):
    row = {"path": str(path), "sha256": sha(path), **metadata}
    if snapshot is not None:
        shutil.copy2(path, snapshot)
        row["snapshot"] = str(snapshot)
        if sha(snapshot) != row["sha256"]:
            raise RuntimeError("Source changed while copying")
    return row


def unchanged(manifest):
    rows = manifest["sources"]+manifest["inputs"]+[manifest[k] for k in ("config_source", "config_effective", "effective_run_case_source")]
    return all(sha(row["path"]) == row["sha256"] and ("snapshot" not in row or sha(row["snapshot"]) == row["sha256"]) for row in rows)


def environment():
    env = os.environ.copy()
    for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    env["PATH"] = str(Path(sys.executable).parent/"Library/bin")+os.pathsep+env["PATH"]
    cache = Path(os.environ.get("TEMP", "C:/Windows/Temp"))/"b106_front_20261008_cache"
    cache.mkdir(exist_ok=True)
    env["NUMBA_CACHE_DIR"] = str(cache)
    return env


def prepare(directory, original, mode, target, timeout, patch_module):
    config = effective_config(original, target)
    patch_module = Path(patch_module).resolve()
    dependencies = patch_sources(mode, patch_module)
    directory.mkdir(parents=True, exist_ok=False)
    write(directory/"config.json", config)
    native_source((PRODUCTION/"run.py").read_text(encoding="utf-8"))
    variant = directory/"native_run_source.py"
    shutil.copy2(PRODUCTION/"run.py", variant)
    if sha(variant) != sha(PRODUCTION/"run.py"):
        raise RuntimeError("Production source changed while copying")
    paths = sorted(PRODUCTION.glob("*.py"))+sorted(VENDOR.rglob("*.py"))+[HERE/n for n in HARNESS_FILES]+dependencies+[OBSERVER]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate provenance source")
    (directory/"sources").mkdir()
    sources = [source_entry(p, directory/"sources"/f"{i:04d}_{p.name}",
                            role="vendor" if p.is_relative_to(VENDOR) else "production" if p.parent == PRODUCTION else "harness_patch_observer") for i, p in enumerate(paths)]
    inputs = []
    for key, value in config.get("geology", {}).items():
        if not (key.endswith("_file") and isinstance(value, str)): continue
        path = Path(value)
        expected = config["geology"].get(key.removesuffix("_file")+"_sha256")
        if expected is not None and sha(path) != expected:
            raise ValueError(f"Frozen geology input differs: {key}")
        inputs.append(source_entry(path, directory/f"input_{key}{path.suffix}", key=key))
    manifest = {"recorded_utc": datetime.now(timezone.utc).isoformat(), "mode": mode,
                "scheme": "implicit", "backend": "cpu_cached", "target_s": target, "timeout_s": timeout,
                "prefactor": config["time_step_prefactor"], "sources": sources, "inputs": inputs,
                "patch_module": source_entry(patch_module),
                "before_solver_import": True, "production_statistics_eligible": False,
                "config_source": source_entry(original, directory/"original_config.json"),
                "config_effective": source_entry(directory/"config.json"),
                "effective_run_case_source": source_entry(variant, change="Byte-identical production run.py; original native implicit _run_case is imported and called without AST replacement"),
                "allowed_config_changes": ["final_time_s", "snapshot_times_s", "relative geology paths resolved to same files"],
                "source_counts": {"production": sum(p.parent == PRODUCTION for p in paths), "vendor": sum(p.is_relative_to(VENDOR) for p in paths)}}
    write(directory/"launch_manifest.json", manifest)
    result = subprocess.run([sys.executable, "-B", str(HERE/"probe.py"), "--directory", str(directory)], env=environment(),
        capture_output=True, text=True, encoding="utf-8", timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    (directory/"setup_probe.log").write_text(result.stdout+result.stderr, encoding="utf-8")
    if result.returncode != 0 or not read(directory/"setup_probe.json").get("passed") or not unchanged(manifest):
        raise RuntimeError("Real constructor probe failed; no PDE launched")
    return manifest


def assert_setup(sim, config, manifest):
    checks = {"implicit": sim.frontAdvancing == "implicit" and manifest["scheme"] == "implicit", "continuous_front": sim.projMethod == "LS_continousfront",
              "prefactor": sim.tmStpPrefactor == config["time_step_prefactor"] == manifest["prefactor"],
              "target": sim.finalTime == config["final_time_s"] == manifest["target_s"],
              "guard": config.get("front_state_guard") is True, "scheduler": config.get("enforce_scheduled_times") is True,
              "active_index": config.get("active_index_optimization") is True,
              "strict_final": config.get("strict_final_time") is True, "remeshing_disabled": sim.enableRemeshing is False,
              "elastic_kernel_r0": sim.elasticKernel == "R0",
              "default_adaptive_refinement":getattr(sim.adaptive_time_refinement,"__func__",None) is type(sim).default_adaptive_time_refinement}
    if not all(checks.values()):
        raise ValueError(f"Actual setup differs: {checks}")
    return {"checks": checks, "front_advancing": sim.frontAdvancing, "projection": sim.projMethod,
            "prefactor": sim.tmStpPrefactor, "target_s": sim.finalTime}


def child(directory):
    sys.dont_write_bytecode = True
    manifest = read(directory/"launch_manifest.json")
    probe = read(directory/"setup_probe.json")
    if not probe.get("passed") or probe.get("pde_launched") or probe["manifest_sha256"] != sha(directory/"launch_manifest.json") or not unchanged(manifest):
        raise RuntimeError("Matching successful preflight and unchanged sources required")
    sys.path[:0] = [str(PRODUCTION), str(ROOT), str(HERE)]
    import run
    import front_state_consistency
    import numba
    from threadpoolctl import threadpool_info
    from capture import RecoveryCapture
    from phase_observer import ImplicitPhaseObserver, snapshot_aliases
    repair_module = load_repair(Path(manifest["patch_module"]["path"]))
    if manifest["mode"] not in repair_module.IMPLEMENTED_MODES:
        raise ValueError("Repair mode unavailable in launched module")
    native_checks = assert_native_run(run, directory, manifest)
    original_function = run._run_case
    original_init = run.ExportController.__init__
    original_run = run.ExportController.run
    original_output = run.ExportController.output
    controller_ref = []
    report = {"mode": manifest["mode"], "scheme": "implicit", "validation": None,
              "native_run_identity": native_checks, "cleanup_errors": []}
    capture = RecoveryCapture(front_state_consistency, directory/"capture")

    def checked_init(self, *args, **kwargs):
        report["actual_setup"] = assert_setup(args[4], kwargs["config"], manifest)
        write(directory/"actual_solver_setup.json", report["actual_setup"])
        value = original_init(self, *args, **kwargs)
        controller_ref.append(self)
        return value

    def observed_output(self, fr):
        before = self.output_history.journal_count
        value = original_output(self, fr)
        capture.safely("accepted_output", lambda: capture.accepted_output(self, fr, before))
        return value

    def repaired_run(self, *args, **kwargs):
        if not hasattr(self, "front_state_guard") or not hasattr(self, "scheduled_time_steps"):
            raise RuntimeError("Original guard and scheduler must be installed before repair")
        alias_evidence = {"before_patch": snapshot_aliases()}
        patch = repair_module.install_repair(manifest["mode"], directory/"patch_evidence")
        report["repair_installed_at_controller_run"] = True
        primary_failure = None
        phases = None
        try:
            alias_evidence["after_patch"] = snapshot_aliases()
            phases = ImplicitPhaseObserver(directory/"implicit_phase_evidence")
            phases.install()
            alias_evidence["after_observer"] = snapshot_aliases()
            write(directory/"implicit_alias_evidence.json", alias_evidence)
            assert_loaded_patch_sources(manifest)
            return original_run(self, *args, **kwargs)
        except BaseException as error:
            primary_failure = error
            raise
        finally:
            # Last installed is first uninstalled; production finally restores its
            # own cache/scheduler/guard only after this method returns or raises.
            cleanup_failures = []
            if phases is not None:
                try:
                    phases.uninstall()
                except BaseException as error:
                    cleanup_failures.append(error)
                    report["cleanup_errors"].append({"stage": "phase_observer_uninstall", "type": type(error).__name__, "message": str(error)})
                report["implicit_phases"] = phases.report()
            try:
                patch.uninstall()
                report["repair_uninstalled_before_production_cleanup"] = True
            except BaseException as error:
                cleanup_failures.append(error)
                report["cleanup_errors"].append({"stage": "repair_uninstall", "type": type(error).__name__, "message": str(error)})
            try:
                alias_evidence["after_cleanup"] = snapshot_aliases()
                write(directory/"implicit_alias_evidence.json", alias_evidence)
            except BaseException as error:
                cleanup_failures.append(error)
                report["cleanup_errors"].append({"stage": "alias_evidence", "type": type(error).__name__, "message": str(error)})
            if cleanup_failures:
                first = primary_failure if primary_failure is not None else cleanup_failures[0]
                for error in cleanup_failures:
                    if error is not first:
                        first.add_note(f"Implicit experiment cleanup also failed: {type(error).__name__}: {error}")
                if primary_failure is None:
                    raise first

    run.ExportController.__init__ = checked_init
    run.ExportController.run = repaired_run
    run.ExportController.output = observed_output
    start = time.perf_counter()
    status = 1
    try:
        run.run_case(directory/"config.json", directory/"results", backend="cpu_cached")
        status = 0
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        report["exception"] = {"type": type(error).__name__, "message": str(error)}
        traceback.print_exc()
    finally:
        report["solver_wrapper_wall_s"] = time.perf_counter()-start
        if controller_ref:
            capture.safely("final_controller", lambda: capture.final_controller(controller_ref[-1]))
        try: capture.uninstall()
        except BaseException as error: report["cleanup_errors"].append({"type": type(error).__name__, "message": str(error)})
        report["capture"] = capture.report()
        write(directory/"capture_report.json", capture.report())
        run.ExportController.output = original_output
        run.ExportController.run = original_run
        run.ExportController.__init__ = original_init
        report["native_run_function_identity_unchanged"] = run._run_case is original_function
        report["numba_threads"] = numba.get_num_threads()
        report["threadpools"] = threadpool_info()
        if list((directory/"results").glob("state_*.npz")):
            try:
                from validate_results import validate
                validation = validate(directory/"results")
                report["validation"] = {"passed": validation["passed"], "check_count": len(validation["checks"]),
                                        "failed_checks": [key for key, passed in validation["checks"].items() if not passed]}
            except Exception as error:
                report["validation_error"] = {"type": type(error).__name__, "message": str(error)}
        report["sources_and_inputs_unchanged"] = unchanged(manifest)
        report["solver_return_code"] = status
        report["passed"] = bool(status == 0 and report["validation"] and report["validation"]["passed"] and
            report["sources_and_inputs_unchanged"] and not capture.errors and not report["cleanup_errors"] and
            report.get("repair_uninstalled_before_production_cleanup") and report["native_run_function_identity_unchanged"] and
            report.get("implicit_phases", {}).get("original_aliases_restored") and
            report.get("implicit_phases", {}).get("counts", {}).get("injection_same_footprint", 0) > 0 and
            report["implicit_phases"]["records_written"] == sum(report["implicit_phases"]["counts"].values()) and report["numba_threads"] == 1 and
            all(pool["num_threads"] == 1 for pool in report["threadpools"]))
        write(directory/"child_execution.json", report)
    return 0 if report["passed"] else 1


def launch(directory, manifest):
    if (directory/"execution.json").exists():
        raise FileExistsError("This named experiment has already launched; do not duplicate")
    if not unchanged(manifest):
        raise RuntimeError("Sources changed after prepare")
    # O_EXCL gives one launch owner even if two consoles race before execution.json.
    with (directory/"launch.lock").open("x", encoding="utf-8") as lock:
        lock.write(json.dumps({"parent_pid": os.getpid(), "manifest_sha256": sha(directory/"launch_manifest.json")}))
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "timeout_s": manifest["timeout_s"],
              "manifest_sha256": sha(directory/"launch_manifest.json"), "probe_sha256": sha(directory/"setup_probe.json"),
              "child_process_launches": 0, "timed_out": False}
    write(directory/"execution.json", report)
    start = time.perf_counter()
    with (directory/"solver.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-B", str(HERE/"runner.py"), "--child-directory", str(directory)],
            env=environment(), stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report["pid"] = process.pid
        report["child_process_launches"] = 1
        write(directory/"execution.json", report)
        try:
            report["return_code"] = process.wait(timeout=manifest["timeout_s"])
        except subprocess.TimeoutExpired:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=10)
            report.update(timed_out=True, return_code=process.returncode)
    report.update(finished_utc=datetime.now(timezone.utc).isoformat(), process_wall_s=time.perf_counter()-start,
                  sources_and_inputs_unchanged=unchanged(manifest))
    write(directory/"execution.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["return_code"] == 0 and report["sources_and_inputs_unchanged"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name")
    parser.add_argument("--mode", help="Must be explicitly declared by the selected patch module")
    parser.add_argument("--patch-module", type=Path, help="Explicit existing repairs.py; no default candidate")
    parser.add_argument("--list-modes", action="store_true", help="Read declared modes without constructing or running PDE")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--target", type=float, default=90.)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--launch-prepared", action="store_true")
    parser.add_argument("--child-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.list_modes:
        if args.patch_module is None:
            raise ValueError("--list-modes requires --patch-module")
        print(json.dumps({"patch_module": str(args.patch_module.resolve()), "implemented_modes": list(load_repair(args.patch_module).IMPLEMENTED_MODES), "pde_launched": False}))
        return 0
    if args.child_directory is not None:
        return child(args.child_directory.resolve())
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in args.name):
        raise ValueError("Use a nonempty lowercase experiment name")
    if not 1 <= args.timeout <= 10800:
        raise ValueError("Timeout must be in 1..10800 s")
    directory = HERE/"runs"/args.name
    if args.launch_prepared:
        if args.config is not None or args.mode is not None or args.patch_module is not None or args.launch:
            raise ValueError("Prepared launch uses only frozen manifest; do not provide override flags")
        return launch(directory, read(directory/"launch_manifest.json"))
    if args.config is None or args.mode is None or args.patch_module is None:
        raise ValueError("Explicit --config, --mode and --patch-module required")
    manifest = prepare(directory, args.config.resolve(), args.mode, args.target, args.timeout, args.patch_module)
    if args.launch: return launch(directory, manifest)
    print(json.dumps({"prepared": str(directory), "pde_launched": False, "setup_probe_passed": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
