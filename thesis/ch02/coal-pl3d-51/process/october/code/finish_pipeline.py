"""Persistently finish the frozen Q=.03 campaign, with bounded fresh-seed retries.

Run --self-test, then --dry-run before starting the watcher. Neither launches PDE.
The watcher owns only its lock/status/logs, fresh retry configs/runs, selected
campaign pointers, and the expressly requested final derived delivery products.
Existing raw files, capture streams and frozen configurations are never edited.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
FIELD_SHA = "02a18b9d966028a3a119c47feefd41b2f021d669a5c4101db5f95d152b3af38f"
MODEL_SHA = "59257b4288afce81c43d6a6dbed4e546e7bdc0df88afc85a44ed945fcb79ca84"
SEED_TIME = .344488330205279
TARGET = SEED_TIME + 180.
TIMEOUT = 7200
MAX_ATTEMPTS = 3
DEEP_ADAPTER = "code/solve_heterogeneous_deep_retry.py"
STATUS = "verification/pipeline_status.json"
DIAGNOSTICS = {"z2022": "diagnostics/deep_retry_z2022/run180"}


class ScopeChanged(RuntimeError):
    """The authorized frozen task changed; leave the new task alone."""


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path, default: object = None) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return deepcopy(default)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def canonical(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def inside(root: Path, value: str | Path) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ScopeChanged(f"Path escapes this delivery: {value}")
    return resolved


def close(actual: object, expected: float, tolerance: float = 1.e-7) -> bool:
    try:
        return math.isfinite(float(actual)) and abs(float(actual) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def physical(config: dict) -> dict:
    # This is deliberately an allowlist of ONE numerical change. Unknown keys,
    # safeguards, scheduling, layers, source coordinates and all inputs stay fixed.
    return {key: value for key, value in config.items() if key != "time_step_prefactor"}


def host_process_visibility() -> bool:
    """A Windows AppContainer cannot see the already running host batch PIDs."""
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes
    kernel, advapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                          wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    token, value, size = wintypes.HANDLE(), wintypes.DWORD(), wintypes.DWORD()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)):
        return False
    try:
        if not advapi.GetTokenInformation(token, 29, ctypes.byref(value), ctypes.sizeof(value), ctypes.byref(size)):
            return False
        return not bool(value.value)
    finally:
        kernel.CloseHandle(token)


class ScopeGuard:
    def __init__(self, root: Path, frozen: dict | None = None, *,
                 field_sha: str = FIELD_SHA, model_sha: str = MODEL_SHA):
        self.root = root.resolve()
        self.field_sha, self.model_sha = field_sha, model_sha
        self.hash_cache: dict = {}
        observed = self.capture()
        self.frozen = frozen or observed
        if observed != self.frozen:
            raise ScopeChanged("The campaign physical scope differs from the saved pipeline scope")

    def hash(self, path: Path) -> str:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self.hash_cache:
            self.hash_cache = {**self.hash_cache, key: digest(path)}
        return self.hash_cache[key]

    def capture(self) -> dict:
        doc = read(self.root / "campaign.json")
        if not isinstance(doc, dict):
            raise ScopeChanged("Missing campaign.json")
        meta, cases = doc["metadata"], doc["cases"]
        expected_depths = list(range(1950, 2101, 3))
        if len(cases) != 51 or sorted(c["injection_depth_m"] for c in cases) != expected_depths:
            raise ScopeChanged("Expected exactly 51 unique depths, 1950..2100 by 3 m")
        if len({c["case_id"] for c in cases}) != 51:
            raise ScopeChanged("Duplicate case identity")
        for key, value in (("injection_rate_m3_s", .03), ("target_time_s", 180.),
                           ("target_injection_duration_s", 180.), ("nominal_injected_volume_m3", 5.4),
                           ("seed_time_s", SEED_TIME), ("solver_target_time_s", TARGET),
                           ("depth_start_m", 1950.), ("depth_end_m", 2100.),
                           ("scan_step_m", 3.), ("case_count", 51.)):
            if not close(meta.get(key), value):
                raise ScopeChanged(f"Campaign changed {key}")
        if (meta.get("stress_field_sha256") != self.field_sha or
                meta.get("source_sha256") != self.model_sha or
                meta.get("time_display_mode") != "elapsed_from_seed"):
            raise ScopeChanged("Campaign field, source or time definition changed")
        field, model = inside(self.root, meta["stress_field"]), inside(self.root, meta["source_model"])
        if self.hash(field) != self.field_sha or self.hash(model) != self.model_sha:
            raise ScopeChanged("Frozen stress field or source-model bytes changed")
        configs = {}
        for case in cases:
            config = read(inside(self.root, case["config"]))
            geology, scan = config.get("geology", {}), config.get("scan_metadata", {})
            if (not close(config.get("injection_rate_m3_s"), .03) or
                    not close(config.get("final_time_s"), TARGET) or
                    not close(config.get("injection_depth_m"), case["injection_depth_m"]) or
                    geology.get("provider") != "tabulated_layered" or geology.get("mode") != "stress_2d" or
                    geology.get("field_sha256") != self.field_sha or
                    self.hash(inside(self.root, geology["field_file"])) != self.field_sha or
                    scan.get("stress_field_sha256") != self.field_sha or
                    not close(scan.get("planned_seed_time_s"), SEED_TIME) or
                    not close(scan.get("target_injection_duration_s"), 180.) or
                    config.get("strict_final_time") is not True or
                    config.get("front_state_guard") is not True or
                    config.get("enforce_scheduled_times") is not True or
                    config.get("time_step_prefactor") not in (.5, .25)):
                raise ScopeChanged(f"Changed physical input or safeguards: {case['case_id']}")
            for key, value in (("target_time_s", 180.), ("solver_target_time_s", TARGET),
                               ("injection_rate_m3_s", .03), ("seed_time_s", SEED_TIME)):
                if not close(case.get(key), value):
                    raise ScopeChanged(f"Changed case scope: {case['case_id']}/{key}")
            if (case.get("stress_field_sha256") != self.field_sha or
                    case.get("heterogeneous_stress") is not True):
                raise ScopeChanged(f"Changed case field: {case['case_id']}")
            inside(self.root, case["run_directory"])
            configs[case["case_id"]] = {"depth_m": case["injection_depth_m"],
                                       "physical_config_sha256": canonical(physical(config))}
        return {"rate_m3_s": .03, "duration_s": 180., "seed_time_s": SEED_TIME,
                "field_sha256": self.field_sha, "model_sha256": self.model_sha,
                "cases": configs}

    def check(self) -> dict:
        if self.capture() != self.frozen:
            raise ScopeChanged("Physical parameters changed while the pipeline was active")
        return read(self.root / "campaign.json")


class Processes:
    """One bounded process snapshot per poll; command identity prevents PID reuse."""
    def __init__(self, root: Path):
        self.root = os.path.normcase(str(root.resolve()))
        self.host_visibility = host_process_visibility()
        self.rows = []
        self.unknown = set()
        for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
            try:
                info = proc.info
                if "python" not in (info["name"] or "").lower():
                    continue
                cmd = info["cmdline"] or []
                if not cmd:
                    self.unknown.add(info["pid"])
                    continue
                try:
                    cwd = os.path.normcase(str(Path(proc.cwd()).resolve()))
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    cwd = ""
                relative_scripts = [os.path.normcase(os.path.abspath(os.path.join(cwd, x)))
                                    for x in cmd if cwd and x.lower().endswith(".py")]
                info["in_root"] = (cwd == self.root or any(self.root in os.path.normcase(x) for x in cmd)
                                   or any(x.startswith(self.root + os.sep) for x in relative_scripts))
                self.rows.append(info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    def for_run(self, run: Path) -> list[int]:
        target = os.path.normcase(str(run.resolve()))
        return [r["pid"] for r in self.rows if any(os.path.normcase(os.path.abspath(x)) == target
                for x in r["cmdline"] if x and not x.startswith("-"))]

    def scripts(self, name: str) -> list[int]:
        return [r["pid"] for r in self.rows if r["in_root"] and any(Path(x).name == name for x in r["cmdline"])]


def scalar(path: Path, key: str = "time_s") -> float:
    with np.load(path, allow_pickle=False) as data:
        return float(data[key])


def inspect_run(root: Path, case: dict, processes: Processes | None) -> dict:
    run = inside(root, case["run_directory"])
    result = {"case_id": case["case_id"], "run_directory": case["run_directory"],
              "config": case["config"], "state": "pending_external", "completed": False,
              "injection_duration_s": None, "reasons": []}
    if not run.exists():
        return result
    execution = read(run / "execution.json", {})
    adapter = read(run / "adapter_status.json", {})
    manifest = read(run / "launch_manifest.json", {})
    pids = processes.for_run(run) if processes else []
    result.update(active_pids=pids, execution_return_code=execution.get("return_code"),
                  timed_out=execution.get("timed_out", False), actual_mode=manifest.get("mode"))
    if manifest and manifest.get("config_source", {}).get("sha256") != digest(inside(root, case["config"])):
        raise ScopeChanged(f"Manifest config does not match selected config: {case['case_id']}")
    child = read(run / "child_execution.json", {})
    validation = read(run / "results/validation.json", {})
    summary = read(run / "results/summary.json", {})
    files = list((run / "results").glob("state_*.npz"))
    seed = run / "results/seed_state.npz"
    terminal = None
    if seed.is_file() and files:
        seed_time = scalar(seed)
        latest = max(files, key=lambda p: scalar(p))
        last_time = scalar(latest)
        result.update(seed_time_s=seed_time, solver_time_s=last_time,
                      injection_duration_s=last_time - seed_time,
                      raw_npz=latest.relative_to(root).as_posix())
        terminal = latest if close(last_time - seed_time, 180.) and close(seed_time, SEED_TIME) else None
    real_exit = (execution.get("return_code") == 0 and bool(execution.get("finished_utc"))
                 and execution.get("timed_out") is False and execution.get("child_process_launches") == 1
                 and execution.get("sources_and_inputs_unchanged") is True and child.get("passed") is True)
    actual_final = bool(summary.get("reached_final_time") is True and
                        close(summary.get("final", {}).get("time_s"), TARGET))
    validated_final = bool(terminal and validation.get("passed") is True and any(
        s.get("file") == terminal.name and close(s.get("time_s"), TARGET)
        for s in validation.get("states", [])))
    if real_exit and terminal and actual_final and validated_final:
        last = run / "results/last_accepted_state.npz"
        if not last.is_file() or not close(scalar(last), TARGET):
            result["reasons"].append("Missing actual final accepted state")
        else:
            with np.load(terminal, allow_pickle=False) as data:
                for key, expected in (("source_requested_x_m", 0.), ("source_actual_x_m", 0.),
                                      ("source_requested_depth_m", case["injection_depth_m"]),
                                      ("source_actual_depth_m", case["injection_depth_m"])):
                    if key not in data or not close(float(data[key]), expected):
                        result["reasons"].append("Actual NPZ source mismatch: " + key)
                active = np.asarray(data.get("active", []), dtype=bool)
                if active.any():
                    fluid = np.asarray(data["fluid_pressure_pa"])[active]
                    net = np.asarray(data["net_pressure_pa"])[active]
                    result["pressure_diagnostics"] = {
                        "active_fluid_min_mpa": float(np.min(fluid)) / 1e6,
                        "active_fluid_max_mpa": float(np.max(fluid)) / 1e6,
                        "active_net_min_mpa": float(np.min(net)) / 1e6,
                        "active_net_max_mpa": float(np.max(net)) / 1e6,
                        "negative_absolute_fluid_pressure_cells": int(np.count_nonzero(fluid < 0)),
                        "abs_net_pressure_gt100mpa_cells": int(np.count_nonzero(np.abs(net) > 1e8)),
                        "physical_validation_claimed": False,
                        "note": "Original negative absolute fluid pressure is a physical risk; original numerical-validator success does not remove it. No clipping applied."}
            if not result["reasons"]:
                result.update(state="completed", completed=True, raw_sha256=digest(terminal),
                              validation_sha256=digest(run / "results/validation.json"))
                return result
    if pids:
        result["state"] = "running"
    elif processes and not processes.host_visibility and execution and "return_code" not in execution:
        result["state"] = "uncertain_process_identity"
    elif (execution.get("pid") in (processes.unknown if processes else set())):
        result["state"] = "uncertain_process_identity"
    elif "return_code" in execution or adapter.get("status") in {"failed_or_partial", "completed"}:
        result["state"] = "failed_or_partial"
    elif (run / "coal_adapter_error.json").is_file():
        result["state"] = "failed_or_partial"
    else:
        # Allow the prepare/probe/exit write transaction to settle before calling
        # a dead launch interrupted. A stale launcher skip is never a completion.
        stamp = max((p.stat().st_mtime for p in run.iterdir() if p.is_file()), default=run.stat().st_mtime)
        result["state"] = "preparing_or_settling" if time.time() - stamp < 90 else "interrupted"
    if not real_exit:
        result["reasons"].append("No successful finished PDE execution and original child audit")
    if not terminal:
        result["reasons"].append("No real raw state at seed + 180 s")
    if not validated_final:
        result["reasons"].append("Original validator has not accepted the real target state")
    return result


def prior_paths(case: dict) -> list[str]:
    return list(dict.fromkeys([*(x if isinstance(x, str) else x["run_directory"]
                                for x in case.get("previous_runs", [])), case["run_directory"]]))


def deep_evidence(root: Path, case: dict) -> bool:
    run = inside(root, case["run_directory"])
    identity = read(run / "coal_adapter_identity.json", {})
    actual = read(run / "actual_retry_settings.json", {})
    return (identity.get("mode") == "implicit_incremental_contact_deep_retry24" and
            identity.get("physical_parameters_changed") is False and
            identity.get("source_project_mutated") is False and
            actual.get("actual_child_controls_observed") is True and
            actual.get("original_method_called_unchanged") is True and
            all(actual.get(key) is False for key in ("PDE_function_changed", "guard_changed", "scheduler_changed",
                                                    "pressure_or_width_tolerance_changed")) and
            all(actual.get(k, {}).get("actual_maxReattempts") == 24 and
                close(actual.get(k, {}).get("actual_reAttemptFactor"), .8)
                for k in ("first_call", "last_call")))


def adoption(root: Path, case: dict, processes: Processes) -> tuple[dict | None, dict | None]:
    path = DIAGNOSTICS.get(case["case_id"])
    if not path or path in prior_paths(case) or not (root / path).is_dir():
        return None, None
    proposed = {**case, "run_directory": path}
    manifest = read(root / path / "launch_manifest.json", {})
    cfg_sha = digest(inside(root, case["config"]))
    if (manifest.get("config_source", {}).get("sha256") != cfg_sha or
            manifest.get("config_effective", {}).get("sha256") != cfg_sha or
            not close(manifest.get("target_s"), TARGET) or not deep_evidence(root, proposed) or
            not any(i.get("key") == "field_file" and i.get("sha256") == FIELD_SHA
                    for i in manifest.get("inputs", []))):
        return None, {"run_directory": path, "eligible": False, "reason": "Diagnostic provenance mismatch"}
    config = read(root / path / "config.json")
    if digest(root / path / "config.json") != cfg_sha or physical(config) != physical(read(inside(root, case["config"]))):
        raise ScopeChanged("Existing diagnostic physical parameters differ")
    state = inspect_run(root, proposed, processes)
    if state["state"] in {"running", "completed", "preparing_or_settling"}:
        return proposed, {**state, "eligible": True, "config_sha256": cfg_sha}
    return None, {**state, "eligible": False, "reason": "Existing diagnostic also failed"}


def environment() -> dict:
    env = os.environ.copy()
    for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
    return env


class Pipeline:
    def __init__(self, root: Path, *, workers: int = 2, poll: float = 20., progress: bool = False):
        self.root, self.workers, self.poll, self.progress = root.resolve(), workers, poll, progress
        self.state_path = self.root / STATUS
        saved = read(self.state_path, {})
        if saved.get("mode") != "watch" and not (saved.get("mode") == "self_test" and saved.get("passed") is True
                and saved.get("pipeline_script_sha256") == digest(Path(__file__))):
            raise RuntimeError("Run this exact program with --self-test before starting live orchestration")
        self.state = saved if saved.get("mode") == "watch" else {}
        self.guard = ScopeGuard(self.root, self.state.get("frozen_scope"))
        self.state.update(mode="watch", pipeline_version=1, root=str(self.root),
                          pid=os.getpid(), process_created=psutil.Process().create_time(),
                          pipeline_script_sha256=digest(Path(__file__)), frozen_scope=self.guard.frozen,
                          max_attempts_per_position=MAX_ATTEMPTS, max_owned_concurrent_retries=workers,
                          pde_timeout_s=TIMEOUT, final_delivery_accepted=False)
        self.state.setdefault("started_utc", utc())
        self.state.setdefault("owned_attempts", {})
        self.state.setdefault("events", [])
        self.children: dict[str, tuple[subprocess.Popen, object]] = {}

    def save(self, status: str | None = None, **values: object) -> None:
        if status:
            self.state["status"] = status
        self.state.update(values, updated_utc=utc())
        atomic(self.state_path, self.state)

    def event(self, kind: str, **values: object) -> None:
        self.state["events"].append({"utc": utc(), "event": kind, **values})
        self.save()

    def update_case(self, expected: dict, replacement: dict) -> None:
        self.guard.check()
        path = self.root / "campaign.json"
        before = digest(path)
        doc = read(path)
        index = next(i for i, c in enumerate(doc["cases"]) if c["case_id"] == expected["case_id"])
        if doc["cases"][index] != expected:
            raise ScopeChanged("Concurrent case selection changed; no campaign write was made")
        if physical(read(inside(self.root, expected["config"]))) != physical(read(inside(self.root, replacement["config"]))):
            raise ScopeChanged("Retry physical fields differ; no campaign write was made")
        doc["cases"][index] = replacement
        doc["metadata"]["pipeline_selection_updated_utc"] = utc()
        if digest(path) != before:
            raise ScopeChanged("Campaign changed during selection; no campaign write was made")
        atomic(path, doc)
        self.guard.check()

    def replacement(self, case: dict, state: dict, run: str, config: str, variant: str) -> dict:
        old = {"run_directory": case["run_directory"], "config": case["config"],
               "config_sha256": digest(inside(self.root, case["config"])),
               "numerical_variant": case.get("numerical_variant"), "selection_ended_utc": utc(),
               "actual_state_at_selection": state}
        return {**case, "run_directory": run, "config": config,
                "previous_runs": [*case.get("previous_runs", []), old],
                "numerical_variant": variant, "declared_retry_settings": {"maxReattempts": 24, "reAttemptFactor": .8},
                "solver_adapter_effective": DEEP_ADAPTER, "selected_by": "finish_pipeline.py",
                "physical_parameters_changed": False, "selection_is_completion_claim": False}

    def try_adopt(self, case: dict, state: dict, processes: Processes) -> bool:
        proposed, evidence = adoption(self.root, case, processes)
        if not evidence:
            return False
        if proposed:
            replacement = self.replacement(case, state, proposed["run_directory"], case["config"],
                                           "native_implicit_v11_deep_retry24_factor08")
            replacement.update(adopted_existing_diagnostic=True, diagnostic_adoption_evidence=evidence)
            self.update_case(case, replacement)
            self.event("adopt_existing_diagnostic", case_id=case["case_id"], evidence=evidence)
            return True
        self.state.setdefault("diagnostic_checks", {})[case["case_id"]] = evidence
        return False

    def attempt_count(self, case: dict) -> int:
        paths = set(prior_paths(case))
        diag = self.state.get("diagnostic_checks", {}).get(case["case_id"], {})
        # Count actual independent diagnostic solves even if they failed before
        # selection, plus persisted reservations after an interrupted watcher.
        if diag.get("run_directory") and (self.root / diag["run_directory"] / "execution.json").is_file():
            paths.add(diag["run_directory"])
        for row in self.state["owned_attempts"].get(case["case_id"], []):
            paths.add(row["run_directory"])
        return sum((self.root / p).exists() or any(a["run_directory"] == p for a in
                   self.state["owned_attempts"].get(case["case_id"], [])) for p in paths)

    def make_retry(self, case: dict, current: dict) -> dict:
        self.guard.check()
        count = self.attempt_count(case)
        if count >= MAX_ATTEMPTS:
            raise RuntimeError("Attempt budget exhausted")
        existing = self.state["owned_attempts"].setdefault(case["case_id"], [])
        prior_deep = ("deep_retry24" in str(current.get("actual_mode")) or deep_evidence(self.root, case) or
                      bool(self.state.get("diagnostic_checks", {}).get(case["case_id"])))
        config = read(inside(self.root, case["config"]))
        slow = prior_deep or close(config.get("time_step_prefactor"), .25)
        tag = "deep24_dt025" if slow else "deep24_dt050"
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
        run = f"runs_pipeline_retries/{case['case_id']}_a{count + 1}_{tag}_{suffix}"
        config_rel = case["config"]
        if slow:
            changed = deepcopy(config)
            changed["time_step_prefactor"] = .25
            if physical(changed) != physical(config):
                raise ScopeChanged("Numerical retry unexpectedly changed physics")
            config_rel = f"configs_pipeline_retries/{case['case_id']}_a{count + 1}_{suffix}.json"
            target = inside(self.root, config_rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as handle:
                json.dump(changed, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
        if inside(self.root, run).exists():
            raise FileExistsError("Fresh retry directory already exists")
        replacement = self.replacement(case, current, run, config_rel,
                          "native_implicit_v11_deep_retry24_factor08" + ("_dt_prefactor025" if slow else ""))
        plan = {"case_id": case["case_id"], "run_directory": run, "config": config_rel,
                "config_sha256": digest(inside(self.root, config_rel)), "adapter": DEEP_ADAPTER,
                "adapter_sha256": digest(self.root / DEEP_ADAPTER), "attempt_number": count + 1,
                "planned_utc": utc(), "phase": "reserved", "physical_config_sha256": canonical(physical(config)),
                "restart_from_capture": False, "fresh_seed": True, "previous_selected_run": case["run_directory"],
                "replacement_case": replacement}
        existing.append(plan)
        # Persist before the campaign pointer or process changes. A restart can
        # recover this reservation without launching another independent solve.
        self.save("monitoring")
        self.update_case(case, replacement)
        plan["phase"] = "selected"
        self.event("retry_selected", case_id=case["case_id"], run_directory=run, attempt=count + 1, tag=tag)
        return plan

    def launch(self, plan: dict, processes: Processes) -> None:
        self.guard.check()
        run = inside(self.root, plan["run_directory"])
        if run.exists() or processes.for_run(run):
            # The adapter itself also uses an exclusive launch lock. Existing
            # raw output is never passed back as a restart or launch-prepared.
            return
        if (digest(inside(self.root, plan["config"])) != plan["config_sha256"] or
                digest(self.root / plan["adapter"]) != plan["adapter_sha256"]):
            raise ScopeChanged("A reserved retry configuration or adapter changed")
        log = self.root / "verification/pipeline_logs" / (Path(plan["run_directory"]).name + ".adapter.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("x", encoding="utf-8") if not log.exists() else log.open("a", encoding="utf-8")
        cmd = [sys.executable, "-B", str(self.root / plan["adapter"]), "--config",
               str(inside(self.root, plan["config"])), "--output", str(run), "--timeout", str(TIMEOUT)]
        try:
            process = subprocess.Popen(cmd, cwd=self.root, env=environment(), stdout=handle, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            handle.close()
            raise
        self.children[plan["run_directory"]] = (process, handle)
        plan.update(phase="launched", pid=process.pid, launched_utc=utc(),
                    process_created=psutil.Process(process.pid).create_time(),
                    adapter_log=log.relative_to(self.root).as_posix())
        self.event("retry_launched", case_id=plan["case_id"], run_directory=plan["run_directory"], pid=process.pid)

    def reap(self) -> None:
        for run, (process, handle) in list(self.children.items()):
            code = process.poll()
            if code is not None:
                handle.close()
                for rows in self.state["owned_attempts"].values():
                    for row in rows:
                        if row["run_directory"] == run:
                            row.update(phase="adapter_exited", adapter_return_code=code, adapter_finished_utc=utc())
                del self.children[run]
                self.event("retry_adapter_exited", run_directory=run, return_code=code,
                           completion_claimed=False)

    def active_owned(self, processes: Processes) -> int:
        count = 0
        for rows in self.state["owned_attempts"].values():
            for row in rows:
                run = inside(self.root, row["run_directory"])
                state = inspect_run(self.root, {**row["replacement_case"]}, processes)
                if row["run_directory"] in self.children or state["state"] in {
                        "running", "preparing_or_settling", "uncertain_process_identity"}:
                    count += 1
        return count

    def tick(self) -> bool:
        campaign = self.guard.check()
        processes = Processes(self.root)
        self.reap()
        # Recover selected or reserved plans after a watcher crash. If another
        # user-selected run replaced the pointer, stop rather than overwrite it.
        for case in campaign["cases"]:
            for plan in self.state["owned_attempts"].get(case["case_id"], []):
                if plan["phase"] == "reserved":
                    if case["run_directory"] == plan["previous_selected_run"]:
                        self.update_case(case, plan["replacement_case"])
                        self.save()
                        return False
                    if case["run_directory"] != plan["run_directory"]:
                        raise ScopeChanged("Reserved retry conflicts with a new selected run")
                    plan["phase"] = "selected"
                if (plan["phase"] == "launched" and not (self.root / plan["run_directory"]).exists()
                        and not processes.for_run(self.root / plan["run_directory"])
                        and plan.get("pid") not in processes.unknown):
                    elapsed = time.time() - datetime.fromisoformat(plan["launched_utc"]).timestamp()
                    if elapsed > 90:
                        # A crashed watcher can leave a child, so check actual
                        # process command identity before reusing a reservation.
                        plan["phase"] = "selected"
                if plan["phase"] == "selected" and not (self.root / plan["run_directory"]).exists():
                    if self.active_owned(processes) < self.workers:
                        self.launch(plan, processes)
                        self.save()
                        return False
        rows = [inspect_run(self.root, c, processes) for c in campaign["cases"]]
        for case, row in zip(campaign["cases"], rows):
            if row["state"] == "pending_external":
                owned = [p for p in self.state["owned_attempts"].get(case["case_id"], [])
                         if p["run_directory"] == case["run_directory"]]
                if owned and owned[-1]["phase"] == "adapter_exited":
                    row.update(state="failed_or_partial", reasons=["Owned adapter exited without producing a case"])
        self.save("monitoring", cases=rows, completed_count=sum(r["completed"] for r in rows),
                  active_owned_retry_count=self.active_owned(processes),
                  completed_positions_with_pressure_risk=[r["case_id"] for r in rows
                      if r.get("pressure_diagnostics", {}).get("negative_absolute_fluid_pressure_cells", 0) > 0],
                  physical_validation_claimed=False,
                  observed_external_batch_pids=processes.scripts("run_batch.py"))
        if all(row["completed"] for row in rows):
            self.finalize()
            return True
        eligible, exhausted = [], []
        for case, state in zip(campaign["cases"], rows):
            if state["completed"] or state["state"] in {"running", "preparing_or_settling", "uncertain_process_identity"}:
                continue
            if state["state"] == "pending_external" and processes.scripts("run_batch.py"):
                continue
            if self.try_adopt(case, state, processes):
                return False
            count = self.attempt_count(case)
            state["independent_attempt_count"] = count
            if count >= MAX_ATTEMPTS:
                exhausted.append(state)
            else:
                eligible.append((case, state))
        if eligible and self.active_owned(processes) < self.workers:
            case, state = eligible[0]
            plan = self.make_retry(case, state)
            self.launch(plan, processes)
            return False
        if exhausted and not eligible and not any(r["state"] in {
                "running", "pending_external", "preparing_or_settling", "uncertain_process_identity"} for r in rows):
            self.save("incomplete_attempt_budget_exhausted", unresolved_cases=[r for r in rows if not r["completed"]],
                      exhausted_cases=exhausted, formal_gif_generated=False, formal_composite_generated=False,
                      final_delivery_accepted=False, finished_utc=utc())
            if self.progress:
                self.run_step("incomplete_progress_only", ["build_composite_figure.py", "--root", str(self.root),
                    "--campaign", "campaign.json", "--output", "composite_figure/progress_incomplete", "--allow-incomplete"])
            return True
        return False

    def pause_live(self) -> None:
        self.guard.check()
        pause = self.root / "live_update.pause"
        if not pause.exists():
            with pause.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps({"owner": "finish_pipeline.py", "pid": os.getpid(), "utc": utc()}))
        requested_epoch = time.time()
        self.save("waiting_for_live_pause")
        deadline = time.monotonic() + 1800
        while True:
            self.guard.check()
            status = read(self.root / "verification/live_updates_status.json", {})
            pids = Processes(self.root).scripts("live_update.py")
            try:
                ack_epoch = datetime.fromisoformat(status.get("updated_utc", "")).timestamp()
            except ValueError:
                ack_epoch = 0.
            if (status.get("status") == "paused" and pids and ack_epoch >= requested_epoch) or not pids:
                self.event("live_updater_quiescent", helper_status=status.get("status"), live_pids=pids)
                return
            if time.monotonic() > deadline:
                raise TimeoutError("Live updater did not acknowledge pause after its current generation")
            time.sleep(2.)

    def run_step(self, name: str, arguments: list[str]) -> None:
        self.guard.check()
        started = time.time()
        log = self.root / "verification/pipeline_logs" / (name + "_" + uuid.uuid4().hex[:8] + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", str(self.root / "code" / arguments[0]), *arguments[1:]]
        record = {"name": name, "command": cmd, "started_utc": utc(),
                  "log": log.relative_to(self.root).as_posix(), "started_epoch": started}
        self.state.setdefault("final_steps", []).append(record)
        self.save("finalizing_" + name)
        with log.open("x", encoding="utf-8") as handle:
            process = subprocess.Popen(cmd, cwd=self.root, env=environment(), stdout=handle, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            record["pid"] = process.pid
            record["process_created"] = psutil.Process(process.pid).create_time()
            self.save()
            while process.poll() is None:
                try:
                    self.guard.check()
                    if time.time() - started > 14400:
                        raise TimeoutError(f"Final step {name} exceeded 4 hours")
                except Exception:
                    # Only this pipeline's derived-product process tree. PDE
                    # jobs in existing sessions are never killed here.
                    try:
                        children = psutil.Process(process.pid).children(recursive=True)
                        for child in reversed(children):
                            child.terminate()
                        process.terminate()
                        process.wait(timeout=15)
                    except (psutil.NoSuchProcess, subprocess.TimeoutExpired):
                        pass
                    raise
                time.sleep(2.)
        record.update(return_code=process.returncode, finished_utc=utc())
        self.save()
        if process.returncode != 0:
            raise RuntimeError(f"Final step {name} failed with code {process.returncode}; see {record['log']}")
        self.guard.check()

    def require_files(self, paths: list[str]) -> None:
        for relative in paths:
            path = inside(self.root, relative)
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Required real product missing or empty: {relative}")

    def finalize(self) -> None:
        self.pause_live()
        # A stale watcher lock does not imply its separately launched renderer
        # has exited. Wait for recorded derived writers before starting a new
        # full generation; never run two writers against the delivery together.
        for step in self.state.get("final_steps", []):
            if "return_code" in step or not step.get("pid"):
                continue
            while psutil.pid_exists(step["pid"]):
                self.guard.check()
                try:
                    proc = psutil.Process(step["pid"])
                    if (abs(proc.create_time() - step.get("process_created", 0.)) > .01 or
                            proc.cmdline() != step["command"]):
                        break
                except psutil.NoSuchProcess:
                    break
                self.save("waiting_for_previous_derived_writer", previous_step=step["name"])
                time.sleep(2.)
            step["previous_writer_exited_before_restart"] = True
        before = self.guard.check()
        selected = canonical([(c["case_id"], c["run_directory"], c["config"]) for c in before["cases"]])
        self.run_step("render_all_actual_history", ["render_results.py", "--root", str(self.root),
                                                   "--campaign", str(self.root / "campaign.json")])
        self.require_files(["summary.json", "summary.csv", *[
            f"figures/{name}.{ext}" for name in ("overview", "geology", "pressure_diagnostics")
            for ext in ("png", "pdf", "svg")]])
        summary = read(self.root / "summary.json")
        if (len(summary["cases"]) != 51 or any(c.get("status") != "completed" for c in summary["cases"]) or
                any(not close(c.get("injection_duration_s"), 180.) for c in summary["cases"])):
            raise RuntimeError("Full renderer did not produce 51 actual validated 180 s rows")
        self.run_step("strict_51_depth_gif", ["build_depth_animation.py", "--root", str(self.root)])
        self.require_files(["depth_sweep/Coal_150m_3m_180s_Layered_Depth.gif", "depth_sweep/verification.json"])
        gif = read(self.root / "depth_sweep/verification.json")
        if (gif.get("passed") is not True or gif.get("is_preview") is not False or
                gif.get("frame_count") != 51 or gif.get("stress_field_sha256") != FIELD_SHA):
            raise RuntimeError("GIF is not the strict 51-position final product")
        self.run_step("full_composite", ["build_composite_figure.py", "--root", str(self.root),
                                         "--campaign", "campaign.json"])
        composite_dir = "composite_figure/outputs"
        self.require_files([f"{composite_dir}/render_metadata.json", *[
            f"{composite_dir}/煤层51位置_非均质应力_缝长缝高综合图.{ext}" for ext in ("png", "pdf", "svg")]])
        comp = read(self.root / composite_dir / "render_metadata.json")
        if (comp.get("passed") is not True or comp.get("all_required_positions_completed") is not True or
                comp.get("smoke_test") is not False or comp.get("completed_case_count") != 51):
            raise RuntimeError("Composite is incomplete or a smoke test")
        now = self.guard.check()
        if canonical([(c["case_id"], c["run_directory"], c["config"]) for c in now["cases"]]) != selected:
            raise ScopeChanged("Selected results changed during final rendering")
        # The browser revision is published LAST. At this point every final
        # scientific figure exists; first freeze metadata and embed it in HTML,
        # then independently verify everything, then signal one final refresh.
        summary = read(self.root / "summary.json")
        revision = canonical({"summary": summary, "campaign": digest(self.root / "campaign.json"), "utc": utc()})[:20]
        summary["metadata"].update(live_revision=revision, live_updates_active=False,
            live_poll_seconds=10, live_updated_utc=utc(), pipeline_final_products_written=True,
            live_note="Final revision: all 51 positions completed real 180 s injection; independent verification follows.")
        atomic(self.root / "summary.json", summary)
        self.run_step("build_final_offline_site", ["build_site.py", "--root", str(self.root)])
        self.require_files(["index.html", "site_build_verification.json"])
        if read(self.root / "site_build_verification.json").get("missing_referenced_files"):
            raise RuntimeError("Final site has missing local links")
        self.run_step("independent_full_verification", ["verify_delivery.py", "--root", str(self.root), "--stage", "full"])
        self.require_files(["verification/final_data_verification.json"])
        check = read(self.root / "verification/final_data_verification.json")
        if check.get("passed") is not True:
            raise RuntimeError("Independent final verification did not pass")
        self.guard.check()
        payload = {"revision": revision, "active": False, "updated_utc": utc(),
                   "counts": summary["metadata"].get("counts", {})}
        path = self.root / "live_revision.js"
        tmp = path.with_name("live_revision.js." + uuid.uuid4().hex + ".tmp")
        tmp.write_text("window.__coalLiveRevision && window.__coalLiveRevision(" +
                       json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ");\n", encoding="utf-8")
        os.replace(tmp, path)
        self.save("completed", completed_count=51, finished_utc=utc(), final_delivery_accepted=True,
                  final_revision=revision, live_updater_left_paused=True,
                  final_verification_sha256=digest(self.root / "verification/final_data_verification.json"))


class ExclusiveLock:
    def __init__(self, root: Path):
        self.path = root / "verification/finish_pipeline.lock"
        self.token = uuid.uuid4().hex

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            owner = read(self.path, {})
            try:
                proc = psutil.Process(owner["pid"])
                if abs(proc.create_time() - float(owner["created"])) < .01:
                    raise RuntimeError(f"A pipeline already owns this delivery (PID {owner['pid']})")
            except (psutil.NoSuchProcess, KeyError, ValueError):
                pass
            self.path.unlink()
        with self.path.open("x", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "created": psutil.Process().create_time(), "token": self.token}, handle)
        return self

    def __exit__(self, *_):
        if read(self.path, {}).get("token") == self.token:
            self.path.unlink(missing_ok=True)


def dry_run(root: Path) -> dict:
    guard = ScopeGuard(root)
    processes = Processes(root)
    rows = [inspect_run(root, c, processes) for c in guard.check()["cases"]]
    return {"mode": "dry_run", "mutations": False, "pde_launched": False,
            "host_process_visibility": processes.host_visibility,
            "observed_external_batch_pids": processes.scripts("run_batch.py"),
            "observed_live_updater_pids": processes.scripts("live_update.py"),
            "formal_delivery_accepted": False, "scope_fingerprint": canonical(guard.frozen),
            "completed_count": sum(r["completed"] for r in rows), "case_count": len(rows), "cases": rows,
            "final_commands": ["render_results.py (all real history snapshots)", "build_depth_animation.py (strict51)",
                               "build_composite_figure.py --campaign campaign.json", "build_site.py", "verify_delivery.py --stage full"]}


def self_test(root: Path) -> dict:
    """Isolated orchestration fixtures; never call an adapter or render a result."""
    checks: dict[str, bool] = {}
    source = read(root / "campaign.json")
    qa_parent = root / "verification"
    qa_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="coal_pipeline_qa_", dir=qa_parent) as temporary:
        fixture = Path(temporary).resolve()
        if not fixture.is_relative_to(qa_parent.resolve()):
            raise RuntimeError("Isolated self-test directory left the intended workspace")
        (fixture / "inputs").mkdir()
        field, model = fixture / "inputs/field.npz", fixture / "inputs/layers.csv"
        field.write_bytes(b"isolated process-control fixture, not a simulation field")
        model.write_bytes(b"isolated fixture, not a geological model")
        fsha, msha = digest(field), digest(model)
        campaign = deepcopy(source)
        campaign["metadata"].update(stress_field="inputs/field.npz", stress_field_sha256=fsha,
                                    source_model="inputs/layers.csv", source_sha256=msha)
        for case in campaign["cases"]:
            config = read(root / case["config"])
            config["geology"].update(field_file=str(field), field_sha256=fsha)
            config["scan_metadata"]["stress_field_sha256"] = fsha
            config["scan_metadata"]["input_model_sha256"] = msha
            case.update(config=f"configs/{case['case_id']}.json", run_directory=f"runs/{case['case_id']}",
                        stress_field_sha256=fsha)
            atomic(fixture / case["config"], config)
        atomic(fixture / "campaign.json", campaign)
        guard = ScopeGuard(fixture, field_sha=fsha, model_sha=msha)
        checks["isolated_51_scope_accepted"] = bool(guard.check())
        case = campaign["cases"][0]
        cfgpath = fixture / case["config"]
        original = read(cfgpath)
        slower = deepcopy(original)
        slower["time_step_prefactor"] = .25
        atomic(cfgpath, slower)
        checks["only_dt_prefactor_change_is_physical_identity"] = bool(guard.check())
        bad = deepcopy(slower)
        bad["layers"][0]["carter_m_sqrt_s"] *= 2
        atomic(cfgpath, bad)
        try:
            guard.check()
            checks["changed_layer_leakoff_stops_scope"] = False
        except ScopeChanged:
            checks["changed_layer_leakoff_stops_scope"] = True
        atomic(cfgpath, original)
        wrong = deepcopy(campaign)
        wrong["metadata"]["injection_rate_m3_s"] = .01
        atomic(fixture / "campaign.json", wrong)
        try:
            guard.check()
            checks["old_or_changed_Q_stops_scope"] = False
        except ScopeChanged:
            checks["old_or_changed_Q_stops_scope"] = True
        atomic(fixture / "campaign.json", campaign)
        run = fixture / case["run_directory"]
        results = run / "results"
        results.mkdir(parents=True)
        atomic(run / "adapter_status.json", {"status": "completed", "return_code": 0})
        row = inspect_run(fixture, case, None)
        checks["launcher_exit_or_skip_never_completes"] = not row["completed"]
        atomic(run / "launch_manifest.json", {"config_source": {"sha256": digest(cfgpath)}})
        np.savez(results / "seed_state.npz", time_s=SEED_TIME)
        fields = {"source_requested_x_m": 0., "source_actual_x_m": 0.,
                  "source_requested_depth_m": case["injection_depth_m"], "source_actual_depth_m": case["injection_depth_m"]}
        statepath = results / "state_final.npz"
        np.savez(statepath, time_s=SEED_TIME + 179., **fields)
        np.savez(results / "last_accepted_state.npz", time_s=TARGET)
        atomic(run / "execution.json", {"return_code": 0, "finished_utc": utc(), "timed_out": False,
            "child_process_launches": 1, "sources_and_inputs_unchanged": True})
        atomic(run / "child_execution.json", {"passed": True})
        atomic(results / "validation.json", {"passed": True, "states": [{"file": statepath.name, "time_s": TARGET}]})
        atomic(results / "summary.json", {"reached_final_time": True, "final": {"time_s": TARGET}})
        checks["partial179_even_with_success_metadata_rejected"] = not inspect_run(fixture, case, None)["completed"]
        np.savez(statepath, time_s=TARGET, **fields)
        checks["real180_plus_exit_and_original_validator_required"] = inspect_run(fixture, case, None)["completed"]
        atomic(results / "validation.json", {"passed": False})
        checks["raw180_with_failed_validator_rejected"] = not inspect_run(fixture, case, None)["completed"]
        atomic(results / "validation.json", {"passed": True, "states": [{"file": statepath.name, "time_s": TARGET}]})
        execution = read(run / "execution.json")
        atomic(run / "execution.json", {**execution, "timed_out": True})
        checks["raw180_after_timeout_not_accepted"] = not inspect_run(fixture, case, None)["completed"]
        prior = {**case, "previous_runs": [{"run_directory": "runs/a"}, {"run_directory": "runs/a"}, "runs/b"]}
        checks["attempt_paths_are_unique"] = len(prior_paths(prior)) == 3
        # Exercise actual retry reservation/atomic-selection code in isolation.
        # The fake adapter is NEVER executed; all source/raw fixture hashes stay
        # unchanged while only fresh config paths/selected pointers are written.
        (fixture / "code").mkdir()
        (fixture / DEEP_ADAPTER).write_text("# Isolated fixture: never execute\n", encoding="utf-8")
        watcher = Pipeline.__new__(Pipeline)
        watcher.root, watcher.guard = fixture, guard
        watcher.workers, watcher.poll, watcher.progress = 2, 20., False
        watcher.state_path = fixture / STATUS
        watcher.state = {"mode": "watch", "owned_attempts": {}, "events": []}
        watcher.children = {}
        raw_before, config_before = digest(statepath), digest(cfgpath)
        first = watcher.make_retry(case, {"actual_mode": "implicit_incremental_contact"})
        checks["baseline_retry_uses_original_unchanged_config_and_fresh_seed"] = (
            first["config"] == case["config"] and first["fresh_seed"] and not first["restart_from_capture"]
            and first["attempt_number"] == 2 and not (fixture / first["run_directory"]).exists())
        first_case = read(fixture / "campaign.json")["cases"][0]
        second = watcher.make_retry(first_case, {"actual_mode": "implicit_incremental_contact_deep_retry24"})
        second_config = read(fixture / second["config"])
        checks["deep_retry_failure_only_halves_dt_prefactor_in_new_config"] = (
            second["attempt_number"] == 3 and second["config"] != case["config"]
            and second_config["time_step_prefactor"] == .25 and physical(second_config) == physical(original))
        checks["retry_selection_preserves_old_raw_and_original_config_bytes"] = (
            digest(statepath) == raw_before and digest(cfgpath) == config_before)
        try:
            watcher.make_retry(read(fixture / "campaign.json")["cases"][0], {"actual_mode": "implicit_incremental_contact_deep_retry24"})
            checks["fourth_independent_attempt_refused"] = False
        except RuntimeError:
            checks["fourth_independent_attempt_refused"] = True
        persisted = read(fixture / STATUS)
        checks["reservations_persist_before_launch_and_keep_previous_runs"] = (
            len(persisted["owned_attempts"][case["case_id"]]) == 2
            and len(read(fixture / "campaign.json")["cases"][0]["previous_runs"]) >= 2)
        with ExclusiveLock(fixture):
            try:
                with ExclusiveLock(fixture):
                    pass
                checks["second_pipeline_refused"] = False
            except RuntimeError:
                checks["second_pipeline_refused"] = True
        checks["lock_released_by_owner"] = not (fixture / "verification/finish_pipeline.lock").exists()
        try:
            inside(fixture, "../escape")
            checks["write_path_escape_rejected"] = False
        except ScopeChanged:
            checks["write_path_escape_rejected"] = True
    result = {"mode": "self_test", "status": "self_test_passed" if all(checks.values()) else "self_test_failed",
              "passed": all(checks.values()), "check_count": len(checks), "checks": checks,
              "updated_utc": utc(), "pde_launched": False, "original_raw_modified": False,
              "campaign_modified": False, "final_delivery_accepted": False,
              "pipeline_script_sha256": digest(Path(__file__))}
    # Do not replace a live/persistent watcher state merely to rerun a self-test.
    if read(root / STATUS, {}).get("mode") != "watch":
        atomic(root / STATUS, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--poll-seconds", type=float, default=20.)
    parser.add_argument("--allow-incomplete-progress", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not 5 <= args.poll_seconds <= 60:
        parser.error("poll-seconds must be in 5..60")
    if args.self_test:
        result = self_test(root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    if args.dry_run:
        print(json.dumps(dry_run(root), ensure_ascii=False, indent=2))
        return 0
    if root != ROOT:
        parser.error("Live orchestration must use this script's delivery root")
    if not host_process_visibility():
        parser.error("Live orchestration requires host process visibility; an AppContainer hides the running batch. Use host execution, then --dry-run first.")
    with ExclusiveLock(root):
        pipeline = None
        try:
            pipeline = Pipeline(root, workers=args.retry_workers, poll=args.poll_seconds,
                                progress=args.allow_incomplete_progress)
            if pipeline.state.get("status") == "completed":
                print("Pipeline was already completed; no work or publication repeated.")
                return 0
            pipeline.save("monitoring")
            while not pipeline.tick():
                time.sleep(args.poll_seconds)
            return 0 if pipeline.state.get("final_delivery_accepted") else 2
        except (Exception, KeyboardInterrupt) as error:
            status = "stopped_scope_changed" if isinstance(error, ScopeChanged) else "pipeline_failed"
            if pipeline:
                pipeline.save(status, error_type=type(error).__name__, error=str(error),
                              traceback=traceback.format_exc(), final_delivery_accepted=False,
                              note="Existing raw results retained; no completion claim. Running independent solver jobs are left intact.")
            else:
                existing = read(root / STATUS, {})
                atomic(root / STATUS, {**existing, "status": status, "updated_utc": utc(),
                                     "error_type": type(error).__name__, "error": str(error),
                                     "final_delivery_accepted": False})
            traceback.print_exc()
            return 3 if isinstance(error, ScopeChanged) else 1


if __name__ == "__main__":
    raise SystemExit(main())
