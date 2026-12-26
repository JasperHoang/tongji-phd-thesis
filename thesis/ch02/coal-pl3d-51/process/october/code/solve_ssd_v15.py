"""Run one coal case with the pinned native implicit PL3D v11 solver with declared deeper retries and unchanged safeguards.

This wrapper reuses the original experiment harness. The source project remains
read-only; configuration, frozen sources, diagnostics and true saved states are
written to a fresh caller-selected directory. It never invents a final state or
clips a pressure. Each call launches a separate independent fracture simulation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import ModuleType


SOURCE_PROJECT = Path(r"G:\thesis_code\Fortran转Python_sr311")


class ExistingOutputConflict(RuntimeError):
    """An existing case belongs to another launch; never write into it."""


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def skip_existing_case(config: Path, output: Path, *, wait_s: float = 0.) -> bool:
    """A matching existing launch is a skip, never a completion claim."""
    deadline = time.monotonic() + wait_s
    expected = file_hash(config)
    while True:
        try:
            manifest = json.loads((output / "launch_manifest.json").read_text(encoding="utf-8-sig"))
            if manifest["config_source"]["sha256"] != expected:
                return False
            print(json.dumps({
                "status": "existing_case_skipped", "message": "已有同一算例，未重复启动",
                "output": str(output), "config_sha256": expected,
                "pde_launched_by_this_call": False, "simulation_completion_claimed": False,
            }, ensure_ascii=False), flush=True)
            return True
        except (OSError, ValueError, KeyError):
            if time.monotonic() >= deadline:
                return False
            time.sleep(.05)


def load_harness(project: Path) -> ModuleType:
    source = project / "research/b106_pressure_front_20261009/harness_v10/runner.py"
    spec = importlib.util.spec_from_file_location("coal_original_v11_harness", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original harness: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def solve_case(
    config: Path,
    output: Path,
    *,
    project: Path = SOURCE_PROJECT,
    timeout_s: int = 7200,
    prepare_only: bool = False,
    launch_prepared: bool = False,
) -> int:
    """Preserve the original implicit solve, v11 repair, probe and validation."""
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    config, output, project = config.resolve(), output.resolve(), project.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    if not 1 <= timeout_s <= 10800:
        raise ValueError("timeout_s must be in 1..10800 seconds")
    if prepare_only and launch_prepared:
        raise ValueError("prepare-only and launch-prepared are mutually exclusive")
    if output.exists() and (not launch_prepared or (output / "execution.json").exists()):
        if skip_existing_case(config, output, wait_s=15.):
            return 0
        raise ExistingOutputConflict("Existing output does not have a matching frozen configuration; it was left unchanged")
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    if settings.get("geology", {}).get("provider") != "tabulated_layered":
        raise ValueError("This coal campaign requires the declared frozen tabulated_layered geology")
    harness = load_harness(project)
    patch = Path(__file__).resolve().parent / "ssd_v15/repairs.py"
    if launch_prepared:
        manifest = harness.read(output / "launch_manifest.json")
        if manifest["config_source"]["sha256"] != file_hash(config):
            raise ExistingOutputConflict("Prepared configuration differs; use a fresh output directory")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            manifest = harness.prepare(
                output, config, "implicit_incremental_contact_supply_ordered_ssd_v15", float(settings["final_time_s"]),
                timeout_s, patch,
            )
        except FileExistsError as error:
            # Another launcher may have won mkdir while this call loaded the
            # harness. Its manifest is written before its actual seed probe.
            if skip_existing_case(config, output, wait_s=15.):
                return 0
            raise ExistingOutputConflict("Concurrent output has no matching frozen configuration; it was left unchanged") from error
    identity = {
        "adapter": str(Path(__file__).resolve()),
        "adapter_sha256": file_hash(Path(__file__)),
        "source_project": str(project),
        "mode": "implicit_incremental_contact_supply_ordered_ssd_v15",
        "front_scheme": "implicit",
        "target_time_s": float(settings["final_time_s"]),
        "original_harness": str(harness.HERE / "runner.py"),
        "original_patch": str(patch),
        "numerical_changes_beyond_declared_v11": True,
        "numerical_variant": "implicit_supply_ordered_ssd_v15",
        "declared_retry_controls": {"maxReattempts": 24, "reAttemptFactor": 0.8},
        "physical_parameters_changed": True,
        "layer_Carter_coefficients_changed": False,
        "user_authorized_supply_and_pressure_constraints": True,
        "source_project_mutated": False,
        "note": "User-authorized pressure/supply-constrained Carter coupling: original layer coefficients and potential Carter volumes retained, actual leakoff solved with a pressure-floor complementarity condition. Infeasible imposed-tip storage is rejected, never funded by negative leakoff or clipped pressure. Causal domain-local FMM and keyed priority queue replace the numerical distance extension; fixed ribbon seeds and front occupancy reconstruction remain unchanged. Full transient validation is required.",
    }
    write_json(output / "coal_adapter_identity.json", identity)
    status = {
        "status": "prepared", "pde_launched": False,
        "target_time_s": float(settings["final_time_s"]),
        "injection_depth_m": float(settings["injection_depth_m"]),
        "injection_rate_m3_s": float(settings["injection_rate_m3_s"]),
        "results_directory": "results",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "adapter_status.json", status)
    if prepare_only:
        print(json.dumps({"prepared": str(output), "pde_launched": False}))
        return 0
    status.update(status="running", pde_launched=True,
                  updated_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "adapter_status.json", status)
    return_code = int(harness.launch(output, manifest))
    status.update(status="completed" if return_code == 0 else "failed_or_partial",
                  return_code=return_code,
                  updated_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "adapter_status.json", status)
    return return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-project", type=Path, default=SOURCE_PROJECT)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--launch-prepared", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    output_existed_before_call = args.output.exists()
    try:
        return solve_case(
            args.config, args.output, project=args.source_project,
            timeout_s=args.timeout, prepare_only=args.prepare_only,
            launch_prepared=args.launch_prepared,
        )
    except Exception as error:
        traceback.print_exc()
        if (args.output.exists() and not output_existed_before_call
                and not isinstance(error, (ExistingOutputConflict, FileExistsError))):
            report = {
                "type": type(error).__name__, "message": str(error),
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "adapter_wall_s": time.perf_counter() - start,
                "traceback": traceback.format_exc(),
            }
            write_json(args.output / "coal_adapter_error.json", report)
            write_json(args.output / "adapter_status.json", {
                "status": "failed_or_partial", "return_code": 1,
                "exception_type": report["type"], "failure_reason": report["message"],
                "updated_utc": report["recorded_utc"],
            })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
