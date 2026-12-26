"""Run one coal case with the pinned PL3D v9 solver and unchanged safeguards.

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


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_harness(project: Path) -> ModuleType:
    source = project / "research/b106_pressure_front_20261009/harness_v8/runner.py"
    spec = importlib.util.spec_from_file_location("coal_original_v9_harness", source)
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
    """Preserve the original explicit variant, v9 repair, probe and validation."""
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    config, output, project = config.resolve(), output.resolve(), project.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    if not 1 <= timeout_s <= 10800:
        raise ValueError("timeout_s must be in 1..10800 seconds")
    if prepare_only and launch_prepared:
        raise ValueError("prepare-only and launch-prepared are mutually exclusive")
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    if settings.get("geology", {}).get("mode") != "layered":
        raise ValueError("This coal campaign requires the declared layered geology")
    harness = load_harness(project)
    patch = project / "research/b106_pressure_front_20261009/patch_v9/repairs.py"
    if launch_prepared:
        manifest = harness.read(output / "launch_manifest.json")
        if manifest["config_source"]["sha256"] != file_hash(config):
            raise ValueError("Prepared configuration differs; use a fresh output directory")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest = harness.prepare(
            output, config, "incremental_contact", float(settings["final_time_s"]),
            timeout_s, patch,
        )
    identity = {
        "adapter": str(Path(__file__).resolve()),
        "adapter_sha256": file_hash(Path(__file__)),
        "source_project": str(project),
        "mode": "incremental_contact",
        "front_scheme": "explicit",
        "target_time_s": float(settings["final_time_s"]),
        "original_harness": str(harness.HERE / "runner.py"),
        "original_patch": str(patch),
        "numerical_changes_beyond_declared_v9": False,
        "source_project_mutated": False,
        "note": "Full original constructor probe, source identity checks, guard, scheduler, capture and validation are retained.",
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
    try:
        return solve_case(
            args.config, args.output, project=args.source_project,
            timeout_s=args.timeout, prepare_only=args.prepare_only,
            launch_prepared=args.launch_prepared,
        )
    except Exception as error:
        traceback.print_exc()
        if args.output.exists():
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
