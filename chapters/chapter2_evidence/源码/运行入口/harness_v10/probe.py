"""Use real production constructors and seed; stop before Controller/time stepping."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys

from runner import PRODUCTION, ROOT, assert_native_run, assert_setup, function_node, patch_sources, read, sha, unchanged, write


class SetupComplete(BaseException):
    pass


def probe(directory):
    manifest = read(directory/"launch_manifest.json")
    if not unchanged(manifest):
        raise RuntimeError("Preflight sources changed")
    patch_sources(manifest["mode"], Path(manifest["patch_module"]["path"]))
    sys.path[:0] = [str(PRODUCTION), str(ROOT)]
    import run
    native_checks = assert_native_run(run, directory, manifest)
    full = function_node(directory/"native_run_source.py")
    stop = next(i for i, node in enumerate(full.body) if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "ExportController")
    full.body = full.body[:stop]+ast.parse("_probe_callback(sim, config, material_adapter, seed)\nraise _ProbeStop()\n").body
    report = {"passed": False, "pde_launched": False, "repair_installed": False,
              "stopped_before": "ExportController/transient_time_stepping",
              "real_seed_constructed": True,
              "native_run_identity_before_probe": native_checks,
              "probe_only_ast_truncation": "Stop before Controller; preserve original implicit assignment and all constructors",
              "manifest_sha256": sha(directory/"launch_manifest.json")}
    adapters = []

    def callback(sim, config, material_adapter, seed):
        if material_adapter is not None: adapters.append(material_adapter)
        report.update(assert_setup(sim, config, manifest))
        report["seed_time_s"] = float(seed.time)
        report["seed_precedes_all_targets"] = bool(seed.time < min(config["snapshot_times_s"]) <= sim.finalTime)
        report["passed"] = report["seed_precedes_all_targets"]

    namespace = dict(run.__dict__)
    namespace.update(_probe_callback=callback, _ProbeStop=SetupComplete)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[full], type_ignores=[])), str(directory/"native_run_source.py")+":probe", "exec"), namespace)
    original = run._run_case
    run._run_case = namespace["_run_case"]
    try:
        run.run_case(directory/"config.json", directory/"setup_probe_outputs", backend="cpu_cached")
    except SetupComplete:
        pass
    finally:
        for adapter in reversed(adapters): adapter.uninstall()
        run._run_case = original
    report["sources_unchanged"] = unchanged(manifest)
    report["passed"] = report["passed"] and report["sources_unchanged"]
    write(directory/"setup_probe.json", report)
    if not report["passed"]: raise RuntimeError("Probe did not reach real constructors")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    probe(parser.parse_args().directory.resolve())
