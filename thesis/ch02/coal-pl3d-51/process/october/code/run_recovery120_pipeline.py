"""Controlled, source-frozen recovery after diagnosis; no blind repeat attempts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import psutil

import finish_pipeline as base
import run_duration120_pipeline as duration
import recovery_audit

ROOT = Path(__file__).resolve().parents[1]
STATUS = "verification/recovery120_status.json"
ADAPTER = "code/solve_recovery_v12.py"
PILOTS = "diagnostics/recovery_20261028/pilots_b"
MODE = recovery_audit.MODE
QUALIFICATION_PILOTS = ("z1950", "z1956")


def software_versions(root):
    files = [root / "code" / name for name in (
        "run_recovery120_pipeline.py", "run_duration120_pipeline.py", "finish_pipeline.py",
        "verify_delivery.py", "recovery_audit.py", "solve_recovery_v12.py")]
    files.extend((root / "code/recovery_v12").rglob("*.py"))
    return {p.relative_to(root).as_posix():base.digest(p) for p in files}


def normalize(root, case_id, config):
    baseline = duration.read(root / "configs_heterogeneous_q030_t120" / (case_id + ".json"))
    actual = deepcopy({k:v for k,v in config.items() if k != "time_step_prefactor"})
    expected = {k:v for k,v in baseline.items() if k != "time_step_prefactor"}
    if actual.get("mesh") != expected.get("mesh"):
        permitted = deepcopy(expected["mesh"])
        permitted.update(y_bounds_m=[-55., 55.], ny=221)
        control = duration.read(root / "diagnostics/recovery_20261028/domain_control/comparison.json")
        if case_id != "z1989" or actual["mesh"] != permitted or control.get("passed") is not True:
            raise base.ScopeChanged("Unvalidated computational-domain change: " + case_id)
        actual["mesh"] = deepcopy(expected["mesh"])
    if actual != expected:
        raise base.ScopeChanged("Physical input changed: " + case_id)
    return actual


class Guard(duration.ScopeGuard):
    def capture(self):
        result = super().capture()
        campaign = duration.read(self.root / "campaign.json")
        for case in campaign["cases"]:
            config = duration.read(self.root / case["config"])
            result["physical_target_configs"][case["case_id"]] = base.canonical(
                normalize(self.root, case["case_id"], config))
        return result


class Pipeline(duration.Pipeline):
    def __init__(self, root, max_pde):
        self.root, self.max_pde = root.resolve(), max_pde
        self.state_path = root / STATUS
        self.state = duration.read(self.state_path)
        if self.state and self.state.get("script_sha256") != base.digest(Path(__file__)):
            raise base.ScopeChanged("Recovery controller changed; explicit diagnosed handoff required")
        self.guard = Guard(root, self.state.get("frozen_scope"))
        versions = software_versions(root)
        if self.state.get("frozen_software") not in (None, versions):
            raise base.ScopeChanged("Recovery software changed since the previous run")
        self.children, self.audit_children, self.qual_cache, self.recovery_cache = {}, {}, {}, {}
        self.state.update(mode="watch_recovery120", script_sha256=base.digest(Path(__file__)),
            pid=os.getpid(), process_created=psutil.Process().create_time(), max_actual_PDE=max_pde,
            started_or_resumed_utc=base.utc(), frozen_scope=self.guard.frozen,
            max_new_attempts_per_numerical_variant=1, final_delivery_accepted=False,
            physics_changed=False, physical_validation_claimed=False, frozen_software=versions)
        for key, value in (("owned_attempts", {}), ("audit_jobs", []), ("events", [])):
            self.state.setdefault(key, value)

    def update_case(self, expected, replacement):
        self.guard.check()
        path = self.root / "campaign.json"
        before = base.digest(path)
        document = duration.read(path)
        i = next(i for i,c in enumerate(document["cases"]) if c["case_id"] == expected["case_id"])
        if document["cases"][i] != expected:
            raise base.ScopeChanged("Concurrent campaign selection; refusing overwrite")
        for entry in (expected, replacement):
            normalize(self.root, entry["case_id"], duration.read(self.root / entry["config"]))
        document["cases"][i] = replacement
        document["metadata"].update(pipeline_selection_updated_utc=base.utc(),
            numerical_recovery="Declared consistent Carter v12; original completed variants remain identified")
        if base.digest(path) != before:
            raise base.ScopeChanged("Concurrent campaign mutation")
        base.atomic(path, document)
        self.guard.check()

    def selected(self, case, run, config, row):
        old = {"run_directory": case["run_directory"], "target_config": case["config"],
               "real_state": row, "changed_utc": base.utc()}
        new = {k:v for k,v in case.items() if k not in {
            "terminal_snapshot_audit", "completion_basis", "completion_qualification",
            "prefix_rechecked_after_source_stop"}}
        new.update(run_directory=run, config=config, source_run_config=run + "/config.json",
            numerical_variant="implicit_consistent_carter_v12",
            declared_retry_settings={"maxReattempts":24, "reAttemptFactor":.8},
            previous_duration_runs=[*case.get("previous_duration_runs", []), old],
            solver_adapter_effective=ADAPTER, selected_by=Path(__file__).name,
            physical_parameters_changed=False, selection_is_completion_claim=False)
        if duration.read(self.root / config)["mesh"]["ny"] == 221:
            new["declared_computational_domain_extension"] = "y±55m, dy0.5m; frozen field and all layer coefficients unchanged"
        return new

    def plan(self, case, row):
        attempts = self.state["owned_attempts"].setdefault(case["case_id"], [])
        if attempts:
            return None
        pilot = f"{PILOTS}/{case['case_id']}"
        # Existing independent pilots are adopted with their original inputs;
        # an existing directory is never passed as a transient restart.
        if (self.root / pilot / "launch_manifest.json").is_file():
            run, config = pilot, f"configs_heterogeneous_q030_t120/{case['case_id']}.json"
            if case["case_id"] == "z1989":
                config = "diagnostics/recovery_20261028/domain_control/extended120.json"
            manifest = duration.read(self.root / pilot / "launch_manifest.json")
            if (manifest.get("config_source",{}).get("sha256") != base.digest(self.root / config)
                or manifest.get("mode") != MODE):
                raise base.ScopeChanged("Pilot provenance differs from recovery selection")
            phase = "adopt_existing"
        else:
            run = f"runs_recovery_v12/{case['case_id']}_{uuid.uuid4().hex[:8]}"
            config = ("diagnostics/recovery_20261028/domain_control/extended120.json"
                      if case["case_id"] == "z1989" else f"configs_heterogeneous_q030_t120/{case['case_id']}.json")
            if (self.root / run).exists():
                raise FileExistsError(run)
            phase = "reserved"
        normalize(self.root, case["case_id"], duration.read(self.root / config))
        replacement = self.selected(case, run, config, row)
        plan = {"case_id":case["case_id"], "run_directory":run, "config":config,
                "config_sha256":base.digest(self.root / config), "adapter":ADAPTER,
                "adapter_sha256":base.digest(self.root / ADAPTER), "attempt_number":1,
                "phase":phase, "planned_utc":base.utc(), "previous_selected_run":case["run_directory"],
                "replacement_case":replacement, "fresh_seed":True, "restart_from_capture":False}
        attempts.append(plan)
        self.save()
        self.update_case(case, replacement)
        plan["phase"] = "adopted" if phase == "adopt_existing" else "selected"
        self.save()
        return plan

    def inspect(self, case, processes):
        row = duration.inspect(self.root, case, processes)
        if case.get("terminal_snapshot_audit") and self.qualified(case).get("qualified"):
            row.update(completed=True, state="completed")
        if row["completed"] and "consistent_carter_v12" in case.get("numerical_variant", ""):
            run = self.root / case["run_directory"]
            signature = tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in
                (run / "execution.json", run / "results/validation.json", run / "capture/accepted_pressure_front.jsonl"))
            if signature not in self.recovery_cache:
                result = recovery_audit.inspect(run, True)
                target = self.root / "verification/recovery_case_audits" / (case["case_id"] + ".json")
                base.atomic(target, result)
                self.recovery_cache[signature] = result
            result = self.recovery_cache[signature]
            row["recovery_audit_passed"] = result["passed"] and result["completed"]
            if not row["recovery_audit_passed"]:
                row.update(completed=False, state="failed_independent_recovery_audit", errors=result["errors"])
        return row

    def launch(self, plan, processes):
        if plan["phase"] != "selected":
            return
        # Preserve original launch transaction and single-thread environment.
        # Its fixed timeout is 7200s; no repeated identical recovery is allowed.
        super().launch(plan, processes)

    def tick(self):
        if software_versions(self.root) != self.state["frozen_software"]:
            raise base.ScopeChanged("Recovery code changed while running")
        campaign, processes = self.guard.check(), duration.Processes(self.root)
        if not processes.host_visibility:
            raise RuntimeError("Host process visibility required")
        self.reap()
        for case in campaign["cases"]:
            for plan in self.state["owned_attempts"].get(case["case_id"], []):
                if plan["phase"] in {"reserved", "adopt_existing"}:
                    if case["run_directory"] == plan["previous_selected_run"]:
                        self.update_case(case, plan["replacement_case"])
                        return False
                    if case["run_directory"] != plan["run_directory"]:
                        raise base.ScopeChanged("Durable recovery reservation conflicts with campaign")
                    plan["phase"] = "adopted" if plan["phase"] == "adopt_existing" else "selected"
                if plan["phase"] == "selected" and len(processes.slot_runs()) < self.max_pde:
                    existing = self.root / plan["run_directory"]
                    if existing.exists():
                        manifest = duration.read(existing / "launch_manifest.json")
                        if (manifest.get("config_source",{}).get("sha256") != plan["config_sha256"]
                            or manifest.get("mode") != MODE):
                            raise base.ScopeChanged("Existing reserved run provenance differs")
                        plan["phase"] = "adopted_existing_selected"
                        self.save()
                        return False
                    self.launch(plan, processes)
                    return False
        rows = [self.inspect(case, processes) for case in campaign["cases"]]
        self.save("monitoring", cases=rows, completed_count=sum(x["completed"] for x in rows),
                  actual_PDE_and_preparing_run_count=len(processes.slot_runs()))
        if all(x["completed"] for x in rows):
            self.finalize()
            return True
        for case, row in zip(campaign["cases"], rows):
            if row["completed"] or row["active_pids"] or row["state"] in {
                "waiting_for_stable_files", "uncertain_process_identity"}:
                continue
            if self.state["owned_attempts"].get(case["case_id"]):
                continue
            # Adoption consumes no extra PDE slot.
            has_pilot = (self.root / PILOTS / case["case_id"] / "launch_manifest.json").is_file()
            if has_pilot or len(processes.slot_runs()) < self.max_pde:
                plan = self.plan(case, row)
                if plan:
                    self.launch(plan, processes)
                    return False
        unresolved = [r for r in rows if not r["completed"]]
        if (unresolved and not processes.slot_runs() and not any(r["state"] in {
            "waiting_for_stable_files", "uncertain_process_identity"} for r in unresolved) and all(
            self.state["owned_attempts"].get(r["case_id"]) for r in unresolved)):
            self.save("incomplete_repair_requires_further_diagnosis", unresolved_cases=unresolved,
                      final_delivery_accepted=False, finished_utc=base.utc())
            return True
        return False


def pilot_gate(root):
    # This authorizes one controlled attempt per remaining depth. It never
    # claims that contact/front starvation has been resolved in all regimes;
    # every case still needs its own full pressure, geometry and mass audit.
    reports = [recovery_audit.inspect(root / PILOTS / case, True) for case in QUALIFICATION_PILOTS]
    return all(r["passed"] and r["completed"] for r in reports), reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pde", type=int, default=8, choices=range(2,13))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--wait-for-pilots", action="store_true")
    args = parser.parse_args()
    receipt_path = ROOT / "verification/recovery_controller_self_test.json"
    if args.self_test:
        reports = []
        for script in ("test_recovery_pipeline.py", "test_recovery_audit.py"):
            result = subprocess.run([sys.executable,"-B",str(ROOT / "code" / script)],
                cwd=ROOT,env=base.environment(),capture_output=True,text=True,encoding="utf-8")
            reports.append({"script":script,"return_code":result.returncode,"output":result.stdout+result.stderr})
        passed = all(r["return_code"] == 0 for r in reports)
        receipt = {"passed":passed,"software_versions":software_versions(ROOT),"reports":reports,
                   "PDE_launched":False,"campaign_changed":False,"created_utc":base.utc()}
        base.atomic(receipt_path,receipt)
        print(json.dumps(receipt,ensure_ascii=False,indent=2))
        return 0 if passed else 1
    if args.dry_run:
        guard = Guard(ROOT)
        print(json.dumps({"physical_scope_verified":True, "frozen_scope_sha256":base.canonical(guard.frozen),
                          "PDE_launched":False, "selection_changed":False}, ensure_ascii=False))
        return 0
    if not base.host_process_visibility():
        raise RuntimeError("Host visibility required for live recovery")
    receipt = duration.read(receipt_path)
    if receipt.get("passed") is not True or receipt.get("software_versions") != software_versions(ROOT):
        raise RuntimeError("Run the current recovery controller with --self-test before live operation")
    with duration.Lock(ROOT):
        while True:
            passed, reports = pilot_gate(ROOT)
            base.atomic(ROOT / "verification/recovery_wait_status.json",{
                "status":"pilots_passed" if passed else "waiting_for_genuine_120s_pilots",
                "pid":os.getpid(),"updated_utc":base.utc(),"reports":reports,"new_batch_launched":False})
            if passed:
                break
            finished = [duration.read(ROOT / PILOTS / case / "execution.json").get("return_code") is not None
                        for case in QUALIFICATION_PILOTS]
            if not args.wait_for_pilots or all(finished):
                base.atomic(ROOT / "verification/recovery_pilot_gate.json", {"passed":False,"reports":reports})
                raise RuntimeError("Two genuine full 120s repair pilots have not passed; no new batch was launched")
            time.sleep(15.)
        base.atomic(ROOT / "verification/recovery_pilot_gate.json", {"passed":True,"reports":reports})
        pipeline = Pipeline(ROOT, args.max_pde)
        try:
            while not pipeline.tick():
                time.sleep(15.)
            return 0 if pipeline.state.get("final_delivery_accepted") else 2
        except BaseException as error:
            pipeline.save("recovery_controller_failed", error_type=type(error).__name__,error=str(error),
                          existing_raw_retained=True, final_delivery_accepted=False)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
