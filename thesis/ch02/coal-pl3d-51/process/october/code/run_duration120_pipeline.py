"""Finish the user-revised 120 s campaign; reuse audited real prefixes safely.

The 180 s pipeline/source/raw evidence remains untouched. --self-test and
--dry-run never launch PDE or change campaign selections. Live operation needs
host process visibility, and owns at most two fresh 120 s solves per position.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np
import psutil

import finish_pipeline as base
import verify_delivery as verifier

ROOT = Path(__file__).resolve().parents[1]
DURATION = 120.
SEED = base.SEED_TIME
TARGET = SEED + DURATION
STATUS = "verification/pipeline120_status.json"
MAX_PDE = 12
MAX_NEW_ATTEMPTS = 2
RETRY_ADAPTER = "code/solve_heterogeneous_deep_retry.py"


class StableCorruption(RuntimeError):
    pass


def stable(path: Path, decoder, *, missing=None):
    if not path.exists():
        return deepcopy(missing)
    error = None
    for attempt in range(5):
        try:
            before = path.stat()
            data = path.read_bytes()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError("File is being written")
            return decoder(data)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            error = exc
            if attempt < 4:
                time.sleep(.25)
    raise StableCorruption(f"Stable/read-in-progress corruption, not accepted: {path}: {error}") from error


def read(path: Path) -> dict:
    return stable(path, lambda b: json.loads(b.decode("utf-8-sig")), missing={})


def raw_time(path: Path) -> float:
    def decode(data):
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return float(archive["time_s"])
    value = stable(path, decode)
    if value is None or not np.isfinite(value):
        raise StableCorruption(f"No actual finite time: {path}")
    return value


def physical(config: dict) -> dict:
    return {k:v for k,v in config.items() if k not in {"final_time_s", "snapshot_times_s", "time_step_prefactor"}}


def option(cmd: list[str], flag: str) -> str | None:
    try:
        return cmd[cmd.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def same_path(a: str | Path | None, b: Path) -> bool:
    return bool(a) and os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(str(b.resolve()))


class Processes(base.Processes):
    def for_run(self, run: Path) -> list[int]:
        return [r["pid"] for r in self.rows if same_path(option(r["cmdline"], "--child-directory"), run)
                or (any(Path(x).name.startswith("solve_") and x.endswith(".py") for x in r["cmdline"])
                    and same_path(option(r["cmdline"], "--output"), run))]

    def slot_runs(self) -> set[str]:
        paths = set()
        for row in self.rows:
            cmd = row["cmdline"]
            value = option(cmd, "--child-directory")
            if value is None and any(Path(x).name.startswith("solve_") and x.endswith(".py") for x in cmd):
                value = option(cmd, "--output")
            if value:
                path = Path(value).resolve()
                if path.is_relative_to(Path(self.root)):
                    paths.add(os.path.normcase(str(path)))
        return paths

    def audit_for_run(self, run: Path) -> list[int]:
        return [r["pid"] for r in self.rows if any(Path(x).name == "audit_terminal_snapshot.py" for x in r["cmdline"])
                and same_path(option(r["cmdline"], "--source-run"), run)]


class ScopeGuard:
    def __init__(self, root: Path, frozen: dict | None = None, *, field_sha=base.FIELD_SHA, model_sha=base.MODEL_SHA):
        self.root, self.field_sha, self.model_sha = root, field_sha, model_sha
        self.hash_cache = {}
        observed = self.capture()
        self.frozen = frozen or observed
        if self.frozen != observed:
            raise base.ScopeChanged("The saved 120 s physical scope changed")

    def hash(self, path: Path) -> str:
        s = path.stat()
        key = (str(path), s.st_size, s.st_mtime_ns)
        if key not in self.hash_cache:
            self.hash_cache[key] = base.digest(path)
        return self.hash_cache[key]

    def capture(self) -> dict:
        doc = read(self.root / "campaign.json")
        meta, cases = doc["metadata"], doc["cases"]
        for key, expected in (("target_time_s", DURATION), ("target_injection_duration_s", DURATION),
            ("injection_rate_m3_s", .03), ("nominal_injected_volume_m3", 3.6), ("solver_target_time_s", TARGET),
            ("seed_time_s", SEED), ("depth_start_m", 1950), ("depth_end_m", 2100), ("scan_step_m", 3)):
            if not base.close(meta.get(key), expected):
                raise base.ScopeChanged("Changed 120 s scope: " + key)
        if (len(cases) != 51 or len({c["case_id"] for c in cases}) != 51
                or sorted(c["injection_depth_m"] for c in cases) != list(range(1950, 2101, 3))
                or meta.get("stress_field_sha256") != self.field_sha or meta.get("source_sha256") != self.model_sha
                or self.hash(base.inside(self.root, meta["stress_field"])) != self.field_sha
                or self.hash(base.inside(self.root, meta["source_model"])) != self.model_sha):
            raise base.ScopeChanged("Changed depths/source/frozen 2D field")
        identities = {}
        for case in cases:
            cfg = read(base.inside(self.root, case["config"]))
            geo = cfg["geology"]
            if (not base.close(cfg.get("final_time_s"), TARGET) or not base.close(cfg.get("injection_rate_m3_s"), .03)
                or not base.close(cfg.get("injection_depth_m"), case["injection_depth_m"])
                or cfg.get("time_step_prefactor") not in (.5, .25)
                or geo.get("provider") != "tabulated_layered" or geo.get("mode") != "stress_2d"
                or geo.get("field_sha256") != self.field_sha
                or self.hash(base.inside(self.root, geo["field_file"])) != self.field_sha
                or not all(cfg.get(k) is True for k in ("strict_final_time", "front_state_guard", "enforce_scheduled_times"))
                or not base.close(case.get("target_time_s"), DURATION)
                or not base.close(case.get("solver_target_time_s"), TARGET)
                or any(t > TARGET + 1e-7 for t in cfg["snapshot_times_s"])):
                raise base.ScopeChanged("Changed physical/safety/target configuration: " + case["case_id"])
            base.inside(self.root, case["run_directory"])
            identities[case["case_id"]] = base.canonical({k:v for k,v in cfg.items() if k != "time_step_prefactor"})
        return {"duration_s": DURATION, "Q_m3s": .03, "field_sha256": self.field_sha, "model_sha256": self.model_sha,
                "physical_target_configs": identities}

    def check(self):
        if self.capture() != self.frozen:
            raise base.ScopeChanged("User changed the active task; stopped old 120 s orchestration")
        return read(self.root / "campaign.json")


def inspect(root: Path, case: dict, processes: Processes) -> dict:
    run = base.inside(root, case["run_directory"])
    row = {"case_id": case["case_id"], "run_directory": case["run_directory"], "state": "pending",
           "completed": False, "real_target_snapshot": None, "injection_duration_s": None, "active_pids": processes.for_run(run)}
    if not run.exists():
        return row
    try:
        cfg = read(run / "config.json")
        target_cfg = read(root / case["config"])
        if cfg and physical(cfg) != physical(target_cfg):
            raise base.ScopeChanged("Selected source physical configuration differs: " + case["case_id"])
        execution = read(run / "execution.json")
        child = read(run / "child_execution.json")
        validation = read(run / "results/validation.json")
        summary = read(run / "results/summary.json")
        row.update(original_return_code=execution.get("return_code"), original_timed_out=execution.get("timed_out"),
                   source_final_time_s=cfg.get("final_time_s"), original_validation_passed=validation.get("passed"))
        seed_path = run / "results/seed_state.npz"
        if seed_path.is_file():
            seed = raw_time(seed_path)
            if not base.close(seed, SEED):
                raise base.ScopeChanged("Seed clock changed")
            frames = [(raw_time(p), p) for p in (run / "results").glob("state_*.npz")]
            capped = [(t,p) for t,p in frames if t <= TARGET + 1e-7]
            if capped:
                last_t, last_p = max(capped, key=lambda x:x[0])
                row.update(injection_duration_s=last_t-seed, raw_npz=last_p.relative_to(root).as_posix())
            exact = [(t,p) for t,p in frames if abs(t-TARGET) < 1e-7]
            if exact:
                row["real_target_snapshot"] = exact[-1][1].relative_to(root).as_posix()
            native = (bool(exact) and base.close(cfg.get("final_time_s"), TARGET)
                      and execution.get("return_code") == 0 and execution.get("timed_out") is False
                      and bool(execution.get("finished_utc")) and execution.get("sources_and_inputs_unchanged") is True
                      and child.get("passed") is True and validation.get("passed") is True
                      and summary.get("reached_final_time") is True and not summary.get("failure"))
            if native:
                row.update(completed=True, state="completed", completion_qualification="original_child_execution_and_validation")
                return row
        row["state"] = "running" if row["active_pids"] else "failed_or_exited" if execution.get("return_code") is not None else "interrupted_or_preparing"
        if not processes.host_visibility and execution and not row["active_pids"] and execution.get("return_code") is None:
            row["state"] = "uncertain_process_identity"
    except StableCorruption as exc:
        row.update(state="waiting_for_stable_files" if row["active_pids"] else "stable_corruption", read_error=str(exc))
    return row


def dispatch_order(eligible: list[tuple[dict, dict]], attempts: dict) -> list[tuple[dict, dict]]:
    """Untried new-120 positions first, then retry2; depth stable within group.

    Eligibility is decided separately, so a running/waiting first attempt does
    not create a global barrier that would idle an available retry slot.
    """
    return sorted((item for item in eligible if len(attempts.get(item[0]["case_id"], [])) < MAX_NEW_ATTEMPTS),
                  key=lambda item: (len(attempts.get(item[0]["case_id"], [])), float(item[0]["injection_depth_m"]), item[0]["case_id"]))


class Pipeline(base.Pipeline):
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.state_path = self.root / STATUS
        saved = read(self.state_path)
        if saved.get("mode") != "watch120" and not (saved.get("mode") == "self_test120" and saved.get("passed") is True
                and saved.get("script_sha256") == base.digest(Path(__file__))):
            raise RuntimeError("Run this exact program's --self-test before starting")
        self.state = saved if saved.get("mode") == "watch120" else {}
        self.guard = ScopeGuard(self.root, self.state.get("frozen_scope"))
        self.state.update(mode="watch120", frozen_scope=self.guard.frozen, script_sha256=base.digest(Path(__file__)),
                          pid=os.getpid(), process_created=psutil.Process().create_time(),
                          started_or_resumed_utc=base.utc(), max_actual_PDE=MAX_PDE,
                          dispatch_policy="untried_new120_then_retry2_stable_depth; actual_saved_state_audits_first",
                          max_new_120s_attempts_per_position=MAX_NEW_ATTEMPTS, pde_timeout_s=7200,
                          final_delivery_accepted=False, physical_validation_claimed=False)
        self.state.setdefault("owned_attempts", {})
        self.state.setdefault("events", [])
        self.state.setdefault("audit_jobs", [])
        self.children = {}
        self.audit_children = {}
        self.qual_cache = {}

    def qualified(self, case: dict, *, refresh=False) -> dict:
        path = self.root / case.get("terminal_snapshot_audit", "__missing__")
        if not path.is_file():
            return {"qualified": False}
        run = self.root / case["run_directory"]
        paths = [path, run / "results/history.csv", self.root / case["config"]]
        key = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
        if refresh or key not in self.qual_cache:
            audit = verifier.Audit()
            result = verifier.audit_terminal_qualification(self.root, case, self.root / case["config"], audit, case["case_id"])
            self.qual_cache[key] = {"qualified": result["qualified"], "audit_sha256": result.get("audit_sha256"),
                "check_count": audit.check_count, "errors": audit.errors, "warnings": audit.warnings,
                "physical_pressure_risk_observed_in_prefix": result.get("pressure_risk", {}).get("physical_pressure_risk_observed_in_prefix", False)}
        return self.qual_cache[key]

    def select(self, case: dict, replacement: dict):
        # Base CAS helper permits only the dt numerical change and atomically
        # updates main campaign.json. Its 180 s scope guard is never used here.
        self.update_case(case, replacement)

    def stop_long_run(self, case: dict, processes: Processes):
        run = self.root / case["run_directory"]
        pids = processes.for_run(run)
        if not pids:
            return
        source = read(run / "config.json")
        if not float(source.get("final_time_s", TARGET)) > TARGET + 1e-7:
            return  # Native 120 s child must finish its original cleanup/audit.
        record = {"case_id": case["case_id"], "run_directory": case["run_directory"], "pids": pids,
                  "reason": "User changed injection duration from 180 s to 120 s; real target prefix audited",
                  "requested_utc": base.utc(), "original_execution_edited_by_pipeline": False}
        self.state.setdefault("target_change_stops", []).append(record)
        self.save("stopping_audited_legacy_run")
        selected = []
        for pid in pids:
            try:
                proc = psutil.Process(pid)
                cmd = proc.cmdline()
                if (same_path(option(cmd, "--child-directory"), run) or
                        (any(Path(x).name.startswith("solve_") for x in cmd) and same_path(option(cmd, "--output"), run))):
                    selected.append(proc)
            except psutil.NoSuchProcess:
                continue
        # Terminate adapter owners and their exact native child only. No batch,
        # live updater, unrelated run, capture file or original execution edit.
        for proc in selected:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(selected, timeout=10)
        for proc in alive:
            proc.kill()
        psutil.wait_procs(alive, timeout=10)
        record["remaining_matching_pids"] = Processes(self.root).for_run(run)
        record["stopped_utc"] = base.utc()
        self.save()
        if record["remaining_matching_pids"]:
            raise RuntimeError("Could not stop the precisely selected legacy run")

    def accept_audit(self, case: dict, processes: Processes) -> bool:
        evidence = self.qualified(case, refresh=True)
        if not evidence["qualified"]:
            return False
        self.stop_long_run(case, processes)
        # Critical branch-race guard: audit -> stop -> fresh prefix/hash audit ->
        # publication. An invalidated 120 s state is never adopted after rollback.
        evidence = self.qualified(case, refresh=True)
        if not evidence["qualified"]:
            self.event("audit_rejected_after_stop", case_id=case["case_id"], evidence=evidence)
            return False
        if case.get("completion_basis") != "actual_saved_terminal_snapshot_prefix_numeric_audit":
            replacement = {**case, "completion_basis": "actual_saved_terminal_snapshot_prefix_numeric_audit",
                           "completion_qualification": "independent_saved_snapshot_prefix_audit",
                           "physical_validation_claimed": False, "prefix_rechecked_after_source_stop": True}
            self.select(case, replacement)
        self.event("real_120_prefix_qualified", case_id=case["case_id"], evidence=evidence)
        return True

    def start_audit(self, case: dict, processes: Processes):
        run = self.root / case["run_directory"]
        if processes.audit_for_run(run):
            return
        same = [j for j in self.state["audit_jobs"] if j["source_run"] == case["run_directory"]]
        if len(same) >= 3 or any(j["phase"] in {"running", "finished_pending_recheck"} for j in same):
            return
        if sum(j["phase"] == "running" for j in self.state["audit_jobs"]) >= 1:
            return
        output = f"terminal_snapshot_audits/{case['case_id']}/pipeline_{uuid.uuid4().hex[:12]}"
        log = self.root / "verification/pipeline120_logs" / (Path(output).name + ".audit.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", str(self.root / "code/audit_terminal_snapshot.py"), "--source-run", str(run),
               "--target-config", str(self.root / case["config"]), "--output", str(self.root / output), "--target-duration", "120"]
        job = {"case_id": case["case_id"], "source_run": case["run_directory"], "target_config": case["config"],
               "output": output, "phase": "reserved", "command": cmd, "log": log.relative_to(self.root).as_posix()}
        self.state["audit_jobs"].append(job)
        self.save()
        handle = log.open("x", encoding="utf-8")
        process = subprocess.Popen(cmd, cwd=self.root, env=base.environment(), stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.audit_children[output] = (process, handle)
        job.update(phase="running", pid=process.pid, started_utc=base.utc())
        self.event("prefix_audit_started", case_id=case["case_id"], output=output)

    def audit_results(self, campaign: dict, processes: Processes) -> bool:
        for job in self.state["audit_jobs"]:
            if job["phase"] not in {"running", "finished_pending_recheck"}:
                continue
            pair = self.audit_children.get(job["output"])
            if pair and pair[0].poll() is None:
                continue
            if not pair and processes.audit_for_run(self.root / job["source_run"]):
                continue
            if pair:
                job["return_code"] = pair[0].returncode
                pair[1].close()
                del self.audit_children[job["output"]]
            try:
                report_path = self.root / job["output"] / "audit.json"
                report = read(report_path)
                job.update(passed=report.get("passed") is True, finished_utc=base.utc())
                case = next(c for c in campaign["cases"] if c["case_id"] == job["case_id"])
                if report.get("passed") and case["run_directory"] == job["source_run"] and case["config"] == job["target_config"]:
                    proposed = {**case, "terminal_snapshot_audit": report_path.relative_to(self.root).as_posix()}
                    if self.qualified(proposed, refresh=True)["qualified"]:
                        self.stop_long_run(proposed, processes)
                        if self.qualified(proposed, refresh=True)["qualified"]:
                            self.select(case, {**proposed, "completion_basis": "actual_saved_terminal_snapshot_prefix_numeric_audit",
                                "completion_qualification": "independent_saved_snapshot_prefix_audit", "prefix_rechecked_after_source_stop": True,
                                "physical_validation_claimed": False})
                            job["phase"] = "finished"
                            self.event("prefix_audit_selected_after_stop_and_recheck", case_id=case["case_id"])
                            return True
                job["phase"] = "finished"
                self.save()
            except base.ScopeChanged:
                raise
            except (RuntimeError, OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
                # A finished audit process does not make its still-live source
                # files atomic. Recheck next poll; never promote unreadable or
                # stably corrupt evidence to a completed qualification.
                job.update(phase="finished_pending_recheck", passed=False,
                           recheck_count=job.get("recheck_count", 0) + 1,
                           evidence_error_type=type(error).__name__, evidence_error=str(error),
                           qualification_accepted=False, last_recheck_utc=base.utc())
                self.save("monitoring")
        return False

    def plan_new(self, case: dict, row: dict) -> dict | None:
        attempts = self.state["owned_attempts"].setdefault(case["case_id"], [])
        if len(attempts) >= MAX_NEW_ATTEMPTS:
            return None
        number = len(attempts) + 1
        output = case.get("preferred_120_run_directory", f"runs_heterogeneous_q030_t120/{case['case_id']}") if number == 1 else f"runs_heterogeneous_q030_t120_retry2/{case['case_id']}_{uuid.uuid4().hex[:10]}"
        if (self.root / output).exists():
            raise RuntimeError("Refusing to duplicate or overwrite an existing 120 s output: " + output)
        config_path = case["config"]
        config = read(self.root / config_path)
        if number == 2:
            new = deepcopy(config)
            new["time_step_prefactor"] = .25
            config_path = f"configs_heterogeneous_q030_t120_retry2/{case['case_id']}_{uuid.uuid4().hex[:10]}.json"
            destination = self.root / config_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as handle:
                json.dump(new, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
        previous = {"run_directory": case["run_directory"], "target_config": case["config"],
                    "source_run_config": case.get("source_run_config"), "real_state": row, "changed_utc": base.utc()}
        replacement = {k:v for k,v in case.items() if k not in {"terminal_snapshot_audit", "completion_basis", "completion_qualification",
                                                              "prefix_rechecked_after_source_stop"}}
        replacement.update(run_directory=output, config=config_path, source_run_config=f"{output}/config.json",
            previous_duration_runs=[*case.get("previous_duration_runs", []), previous],
            numerical_variant="native_implicit_v11_deep_retry24_factor08" + ("_dt_prefactor025" if number == 2 else ""),
            declared_retry_settings={"maxReattempts": 24, "reAttemptFactor": .8},
            solver_adapter_effective=RETRY_ADAPTER, selected_by="run_duration120_pipeline.py",
            new_120_attempt_number=number, physical_parameters_changed=False)
        plan = {"case_id": case["case_id"], "run_directory": output, "config": config_path,
                "config_sha256": base.digest(self.root / config_path), "adapter": RETRY_ADAPTER,
                "adapter_sha256": base.digest(self.root / RETRY_ADAPTER), "attempt_number": number,
                "phase": "reserved", "planned_utc": base.utc(), "previous_selected_run": case["run_directory"],
                "replacement_case": replacement, "fresh_seed": True, "restart_from_capture": False}
        attempts.append(plan)
        self.save()
        self.select(case, replacement)
        plan["phase"] = "selected"
        self.save()
        return plan

    def tick(self) -> bool:
        campaign = self.guard.check()
        processes = Processes(self.root)
        self.reap()
        if self.audit_results(campaign, processes):
            return False
        # Recover durable reservations without treating an adapter skip as a
        # successful PDE. No legacy source is ever passed as restart input.
        for case in campaign["cases"]:
            for plan in self.state["owned_attempts"].get(case["case_id"], []):
                if plan["phase"] == "reserved":
                    if case["run_directory"] == plan["previous_selected_run"]:
                        self.select(case, plan["replacement_case"])
                        return False
                    if case["run_directory"] != plan["run_directory"]:
                        raise base.ScopeChanged("Reserved 120 s run conflicts with new task selection")
                    plan["phase"] = "selected"
                if plan["phase"] == "selected" and not (self.root / plan["run_directory"]).exists():
                    if len(processes.slot_runs()) < MAX_PDE:
                        self.launch(plan, processes)
                        return False
        rows = []
        for case in campaign["cases"]:
            row = inspect(self.root, case, processes)
            if case.get("terminal_snapshot_audit"):
                try:
                    qualification = self.qualified(case)
                    row["prefix_audit"] = qualification
                    if qualification["qualified"]:
                        if row["active_pids"] and row.get("source_final_time_s", TARGET) > TARGET:
                            self.accept_audit(case, processes)
                            return False
                        row.update(completed=True, state="completed", completion_qualification="independent_saved_snapshot_prefix_audit")
                except (RuntimeError, OSError, ValueError) as exc:
                    row["prefix_audit_error"] = str(exc)
            rows.append(row)
        self.save("monitoring", cases=rows, completed_count=sum(r["completed"] for r in rows),
                  actual_PDE_and_preparing_run_count=len(processes.slot_runs()), actual_run_paths=sorted(processes.slot_runs()))
        if all(r["completed"] for r in rows):
            self.finalize()
            return True
        eligible = []
        # Finish/audit actual saved target states before selecting any fresh PDE.
        for case, row in zip(campaign["cases"], rows):
            if row["completed"]:
                continue
            run = self.root / case["run_directory"]
            if row.get("real_target_snapshot"):
                # Exact-target children can finish their normal validator first.
                if row["active_pids"] and base.close(row.get("source_final_time_s"), TARGET):
                    continue
                self.start_audit(case, processes)
                jobs = [j for j in self.state["audit_jobs"] if j["source_run"] == case["run_directory"]]
                if processes.audit_for_run(run) or any(j["phase"] in {"running", "finished_pending_recheck"} for j in jobs) or len(jobs) < 3:
                    continue
            if row["active_pids"] or row["state"] in {"waiting_for_stable_files", "uncertain_process_identity"}:
                continue
            # An existing preparing directory may have just won mkdir before its
            # PID/config was visible. Let its preparation settle, never overwrite.
            if row["state"] == "interrupted_or_preparing" and run.exists() and time.time() - run.stat().st_mtime < 120:
                continue
            eligible.append((case, row))
        for case, row in dispatch_order(eligible, self.state["owned_attempts"]):
            if len(processes.slot_runs()) < MAX_PDE:
                plan = self.plan_new(case, row)
                if plan:
                    self.launch(plan, processes)
                    return False
        unresolved = [r for r in rows if not r["completed"]]
        if (unresolved and not any(r["active_pids"] or r["state"] in {"waiting_for_stable_files", "uncertain_process_identity"} for r in unresolved)
            and not any(j["phase"] in {"running", "finished_pending_recheck"} for j in self.state["audit_jobs"])
            and all(len(self.state["owned_attempts"].get(r["case_id"], [])) >= 2 for r in unresolved)):
            self.save("incomplete_new120_attempt_budget_exhausted", unresolved_cases=unresolved,
                      final_delivery_accepted=False, formal_GIF_generated=False, finished_utc=base.utc())
            return True
        return False

    def finalize(self):
        self.pause_live()
        self.run_step("render_all_120_actual_history", ["render_results.py", "--root", str(self.root), "--campaign", str(self.root / "campaign.json")])
        summary = read(self.root / "summary.json")
        if len(summary["cases"]) != 51 or any(r.get("status") != "completed" or not base.close(r.get("injection_duration_s"), DURATION) for r in summary["cases"]):
            raise RuntimeError("Renderer did not retain 51 genuine qualified 120 s states")
        self.run_step("strict_120_depth_GIF", ["build_depth_animation.py", "--root", str(self.root)])
        self.run_step("full_120_composite", ["build_composite_figure.py", "--root", str(self.root), "--campaign", "campaign.json"])
        self.require_files(["depth_sweep/Coal_150m_3m_120s_Layered_Depth.gif", "depth_sweep/verification.json",
            "composite_figure/outputs/render_metadata.json", *[f"composite_figure/outputs/煤层51位置_非均质应力_缝长缝高综合图.{s}" for s in ("png", "pdf", "svg")]])
        gif, composite = read(self.root / "depth_sweep/verification.json"), read(self.root / "composite_figure/outputs/render_metadata.json")
        if not (gif.get("passed") is True and gif.get("frame_count") == 51 and gif.get("is_preview") is False
                and composite.get("passed") is True and composite.get("completed_case_count") == 51
                and composite.get("all_required_positions_completed") is True and composite.get("smoke_test") is False):
            raise RuntimeError("Final 120 s media eligibility failed")
        revision = base.canonical({"summary": summary, "utc": base.utc()})[:20]
        summary["metadata"].update(live_revision=revision, live_updates_active=False, live_updated_utc=base.utc(),
                                   physical_validation_claimed=False, pipeline_final_products_written=True)
        base.atomic(self.root / "summary.json", summary)
        self.run_step("build_120_final_site", ["build_site.py", "--root", str(self.root)])
        if read(self.root / "site_build_verification.json").get("missing_referenced_files"):
            raise RuntimeError("Final offline site has missing links")
        self.run_step("independent_120_full_verification", ["verify_delivery.py", "--root", str(self.root), "--stage", "full"])
        check = read(self.root / "verification/final_data_verification.json")
        if check.get("passed") is not True or check.get("completed_positions") != 51:
            raise RuntimeError("Independent 120 s data/media verification failed")
        self.guard.check()
        payload = {"revision": revision, "active": False, "updated_utc": base.utc(), "counts": summary["metadata"].get("counts", {})}
        temporary = self.root / ("live_revision." + uuid.uuid4().hex + ".tmp")
        temporary.write_text("window.__coalLiveRevision && window.__coalLiveRevision(" + json.dumps(payload, ensure_ascii=False) + ");\n", encoding="utf-8")
        os.replace(temporary, self.root / "live_revision.js")
        self.save("completed", completed_count=51, final_delivery_accepted=True, physical_validation_claimed=False,
                  final_verification_sha256=base.digest(self.root / "verification/final_data_verification.json"),
                  pressure_risk_positions=check.get("negative_absolute_fluid_pressure_positions", []), finished_utc=base.utc())


class Lock(base.ExclusiveLock):
    def __init__(self, root: Path, handoff_file: Path | None = None):
        super().__init__(root)
        self.path = root / "verification/duration120_pipeline.lock"
        self.root, self.handoff_file, self.receipt = root, handoff_file, None
        self.ready = False

    def __enter__(self):
        if self.handoff_file is None:
            return super().__enter__()
        from manager_handoff import claim_handoff
        self.receipt = claim_handoff(self.root, self.handoff_file, MAX_PDE, self.token)
        return self

    def mark_ready(self):
        if self.handoff_file:
            from manager_handoff import commit_receiver
            self.receipt.update(commit_receiver(self.root, self.handoff_file, self.token))
        self.ready = True

    def __exit__(self, kind, error, tb):
        if self.handoff_file and self.receipt and not self.ready:
            from manager_handoff import rollback_receiver
            rollback_receiver(self.root, self.handoff_file, self.token,
                              "Receiver initialization failed before first tick: " + str(error))
            return False
        return super().__exit__(kind, error, tb)


def dry_run(root: Path) -> dict:
    guard = ScopeGuard(root)
    processes = Processes(root)
    rows = [inspect(root, c, processes) for c in guard.check()["cases"]]
    return {"mode": "dry_run120", "PDE_launched": False, "campaign_modified": False,
            "configured_max_actual_PDE": MAX_PDE,
            "dispatch_policy": "untried_new120_then_retry2_stable_depth; actual_saved_state_audits_first",
            "host_process_visibility": processes.host_visibility, "actual_PDE_and_preparing_run_count": len(processes.slot_runs()),
            "completed_count_original_exit": sum(r["completed"] for r in rows), "case_count": len(rows), "cases": rows,
            "final_delivery_accepted": False}


def self_test(root: Path) -> dict:
    checks = {}
    parent = root / "verification"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="duration120_qa_", dir=parent) as temporary:
        fixture = Path(temporary).resolve()
        if not fixture.is_relative_to(parent.resolve()):
            raise RuntimeError("QA cleanup target escaped workspace")
        path = fixture / "writing.npz"
        path.write_bytes(b"not a finished ZIP")
        try:
            raw_time(path)
            checks["stable_corrupt_NPZ_never_accepted"] = False
        except StableCorruption:
            checks["stable_corrupt_NPZ_never_accepted"] = True
        np.savez(path, time_s=TARGET)
        checks["actual_120_clock_read"] = base.close(raw_time(path), TARGET)
        source = read(root / "campaign.json")
        (fixture / "inputs").mkdir()
        field, model = fixture / "inputs/field", fixture / "inputs/model"
        field.write_bytes(b"isolated field identity fixture")
        model.write_bytes(b"isolated model identity fixture")
        fsha, msha = base.digest(field), base.digest(model)
        doc = deepcopy(source)
        doc["metadata"].update(stress_field="inputs/field", stress_field_sha256=fsha, source_model="inputs/model", source_sha256=msha)
        for case in doc["cases"]:
            cfg = read(root / case["config"])
            cfg["geology"].update(field_file=str(field), field_sha256=fsha)
            case.update(config=f"configs/{case['case_id']}.json", run_directory=f"legacy/{case['case_id']}",
                        preferred_120_run_directory=f"new120/{case['case_id']}")
            base.atomic(fixture / case["config"], cfg)
        base.atomic(fixture / "campaign.json", doc)
        guard = ScopeGuard(fixture, field_sha=fsha, model_sha=msha)
        checks["frozen_51_120_scope"] = bool(guard.check())
        case = doc["cases"][0]
        original = read(fixture / case["config"])
        bad = deepcopy(original); bad["layers"][0]["carter_m_sqrt_s"] *= 2
        base.atomic(fixture / case["config"], bad)
        try:
            guard.check(); checks["changed_CL_stops"] = False
        except base.ScopeChanged:
            checks["changed_CL_stops"] = True
        base.atomic(fixture / case["config"], original)
        (fixture / "code").mkdir()
        (fixture / RETRY_ADAPTER).write_text("# Never executed fixture", encoding="utf-8")
        p = Pipeline.__new__(Pipeline)
        p.root, p.guard, p.state_path = fixture, guard, fixture / STATUS
        p.state, p.children = {"owned_attempts": {}, "events": []}, {}
        sha_before = base.digest(fixture / case["config"])
        first = p.plan_new(case, {"state": "legacy_failed"})
        checks["first_fresh120_uses_frozen_config"] = first["config"] == case["config"] and first["fresh_seed"]
        current = read(fixture / "campaign.json")["cases"][0]
        second = p.plan_new(current, {"state": "new120_failed"})
        checks["second120_only_dt025_new_config"] = (read(fixture / second["config"])["time_step_prefactor"] == .25
            and physical(read(fixture / second["config"])) == physical(original))
        checks["third_new120_refused"] = p.plan_new(read(fixture / "campaign.json")["cases"][0], {}) is None
        checks["original120_config_byte_unchanged"] = base.digest(fixture / case["config"]) == sha_before
        fake = Processes.__new__(Processes)
        fake.root, fake.rows = os.path.normcase(str(fixture)), [
            {"pid": 1, "cmdline": ["python", "runner.py", "--child-directory", str(fixture / "a")]},
            {"pid": 2, "cmdline": ["python", "solve_x.py", "--output", str(fixture / "a")]},
            {"pid": 3, "cmdline": ["python", "audit_terminal_snapshot.py", "--source-run", str(fixture / "a"), "--output", str(fixture / "audit")]}]
        checks["PDE_plus_adapter_one_slot_audit_zero_slots"] = len(fake.slot_runs()) == 1 and fake.for_run(fixture / "a") == [1,2]
        # Pure queue regression: no reservation, case or budget is changed.
        items = [({"case_id": "retry", "injection_depth_m": 1950.}, {}),
                 ({"case_id": "new_deep", "injection_depth_m": 2022.}, {}),
                 ({"case_id": "new_shallow", "injection_depth_m": 1986.}, {}),
                 ({"case_id": "exhausted", "injection_depth_m": 1965.}, {})]
        ledger = {"retry": [{}], "exhausted": [{}, {}]}
        before_ledger = deepcopy(ledger)
        queue = dispatch_order(items, ledger)
        checks["untried_positions_precede_retry_in_stable_depth_order"] = [c["case_id"] for c,_ in queue] == ["new_shallow", "new_deep", "retry"]
        checks["retry_allowed_when_no_untried_eligible_position"] = dispatch_order([items[0]], ledger)[0][0]["case_id"] == "retry"
        checks["exhausted_two_attempts_not_dispatched"] = not dispatch_order([items[3]], ledger)
        checks["priority_order_never_mutates_attempt_budget"] = ledger == before_ledger
        # Regression for a finished helper whose live-source qualification is
        # momentarily unreadable. No helper or PDE process is started here.
        output = "audit_fixture"
        base.atomic(fixture / output / "audit.json", {"passed": True})
        job = {"case_id": "fixture", "source_run": "legacy", "target_config": "cfg.json",
               "output": output, "phase": "running"}
        p.state["audit_jobs"], p.audit_children = [job], {}
        fake.rows = []
        attempts = [0]
        def transient_qualification(*args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise RuntimeError("Unreadable after stable-read retries: fixture history")
            return {"qualified": False}
        p.qualified = transient_qualification
        fake_campaign = {"cases": [{"case_id": "fixture", "run_directory": "legacy", "config": "cfg.json"}]}
        p.audit_results(fake_campaign, fake)
        checks["audit_refresh_read_race_keeps_pending_without_crash"] = job["phase"] == "finished_pending_recheck" and job["passed"] is False
        p.audit_results(fake_campaign, fake)
        checks["next_poll_rechecks_pending_audit"] = attempts[0] == 2 and job["phase"] == "finished"
        checks["unqualified_or_corrupt_evidence_never_completed"] = not job.get("qualification_accepted", False)
        with Lock(fixture):
            try:
                with Lock(fixture): pass
                checks["second120_controller_refused"] = False
            except RuntimeError:
                checks["second120_controller_refused"] = True
    record = {"mode": "self_test120", "passed": all(checks.values()), "checks": checks, "check_count": len(checks),
              "configured_max_actual_PDE": MAX_PDE,
              "PDE_launched": False, "campaign_modified": False, "final_delivery_accepted": False,
              "script_sha256": base.digest(Path(__file__)), "updated_utc": base.utc()}
    if read(root / STATUS).get("mode") != "watch120":
        base.atomic(root / STATUS, record)
    return record


def main() -> int:
    global MAX_PDE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=20.)
    parser.add_argument("--max-pde", type=int, choices=range(12, 21), default=12,
                        help="Maximum unique native/preparing runs; physical inputs are unchanged")
    parser.add_argument("--handoff-file", type=Path,
                        help="Explicit prepared handoff from a verified suspended old controller")
    args = parser.parse_args()
    MAX_PDE = args.max_pde
    root = args.root.resolve()
    if not 5 <= args.poll_seconds <= 60:
        parser.error("poll-seconds must be 5..60")
    if args.self_test:
        result = self_test(root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    if args.dry_run:
        print(json.dumps(dry_run(root), ensure_ascii=False, indent=2))
        return 0
    if root != ROOT or not base.host_process_visibility():
        parser.error("Live 120 s operation requires this delivery's host process visibility")
    handoff_file = base.inside(root, args.handoff_file) if args.handoff_file else None
    with Lock(root, handoff_file) as owner:
        pipeline = None
        try:
            pipeline = Pipeline(root)
            if owner.receipt:
                if base.canonical(pipeline.state["owned_attempts"]) != owner.receipt["owned_attempts_sha256"]:
                    raise base.ScopeChanged("Handoff owned attempts changed before initialization")
                pipeline.state["handoff"] = owner.receipt
                pipeline.save("receiver_initializing")
            owner.mark_ready()
            if owner.receipt:
                pipeline.event("suspended_controller_handoff_received", source_pid=owner.receipt["source_pid"],
                    source_state_sha256=owner.receipt["source_state_sha256"], max_actual_PDE=MAX_PDE,
                    old_controller_left_suspended=True, PDE_stop_requested=False)
            pipeline.save("monitoring")
            while not pipeline.tick():
                time.sleep(args.poll_seconds)
            return 0 if pipeline.state.get("final_delivery_accepted") else 2
        except (Exception, KeyboardInterrupt) as error:
            if pipeline:
                pipeline.save("stopped_scope_changed" if isinstance(error, base.ScopeChanged) else "pipeline_failed",
                              error_type=type(error).__name__, error=str(error), final_delivery_accepted=False,
                              existing_raw_retained=True, physical_validation_claimed=False)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
