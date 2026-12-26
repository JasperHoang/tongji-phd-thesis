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
import ssd_audit
import ordered_audit
import supply_audit

ROOT = Path(__file__).resolve().parents[1]
STATUS = "verification/accelerated120_status.json"
ADAPTER = "code/solve_ssd_v15.py"
PILOTS = "diagnostics/recovery_20261028/ssd_pilots"
MODE = ssd_audit.MODE
NEW_AUDITORS = {ssd_audit.MODE:ssd_audit, ordered_audit.MODE:ordered_audit, supply_audit.MODE:supply_audit}
QUALIFICATION_PILOTS = ("z1950", "z1956")


class Processes(duration.Processes):
    def slot_runs(self):
        paths=set()
        for row in self.rows:
            cmd=row['cmdline']
            value=duration.option(cmd,'--child-directory')
            if value is None and any(Path(x).name.startswith('solve_') and x.endswith('.py') for x in cmd):
                value=duration.option(cmd,'--output')
            if value:
                path=Path(value)
                if not path.is_absolute():
                    try:
                        path=Path(psutil.Process(row['pid']).cwd())/path
                    except (psutil.NoSuchProcess,psutil.AccessDenied):
                        continue
                path=path.resolve()
                if path.is_relative_to(Path(self.root)):
                    paths.add(os.path.normcase(str(path)))
        return paths


def candidate_pilot(root,case_id):
    for folder in (PILOTS,'diagnostics/recovery_20261028/ordered_pilots',
                   'diagnostics/recovery_20261028/supply_pilots'):
        run=f'{folder}/{case_id}'
        manifest=duration.read(root/run/'launch_manifest.json')
        execution=duration.read(root/run/'execution.json')
        if manifest.get('mode') in NEW_AUDITORS and execution.get('return_code') in (None,0):
            return run
    return None


def software_versions(root):
    files = [root / "code" / name for name in (
        "run_accelerated120_pipeline.py", "run_duration120_pipeline.py", "finish_pipeline.py",
        "verify_delivery.py", "verify_supply_delivery.py", "recovery_audit.py", "solve_ssd_v15.py",
        "ssd_audit.py", "ordered_audit.py", "supply_audit.py")]
    files.extend((root / "code/ssd_v15").rglob("*.py"))
    for folder in ('recovery_v12','ordered_fmm_v14','supply_v13'):
        files.extend((root/'code'/folder).rglob('*.py'))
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
        self.state.update(mode="watch_accelerated120", script_sha256=base.digest(Path(__file__)),
            pid=os.getpid(), process_created=psutil.Process().create_time(), max_actual_PDE=max_pde,
            started_or_resumed_utc=base.utc(), frozen_scope=self.guard.frozen,
            max_new_attempts_per_numerical_variant=1, final_delivery_accepted=False,
            physics_changed=True, physical_validation_claimed=False, full120_validation_required_for_every_case=True, frozen_software=versions)
        for key, value in (("owned_attempts", {}), ("audit_jobs", []), ("events", [])):
            self.state.setdefault(key, value)
        self.state.setdefault('requires_further_diagnosis',{})
        sidecar=duration.read(root/'verification/SSD_parallel_status.json')
        current={c['case_id']:c for c in self.guard.check()['cases']}
        for case_id,attempt in sidecar.get('attempts',{}).items():
            run=attempt['run_directory']
            manifest=duration.read(root/run/'launch_manifest.json')
            records=self.state['owned_attempts'].setdefault(case_id,[])
            if manifest.get('mode')==MODE and not any(p['run_directory']==run for p in records):
                case=current[case_id];config=attempt['config']
                replacement=self.selected(case,run,config,{'completed':False})
                records.append({**attempt,'mode':MODE,'phase':'adopt_existing',
                    'previous_selected_run':case['run_directory'],'replacement_case':replacement,
                    'fresh_seed':True,'restart_from_capture':False})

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
            numerical_recovery="Supply-constrained Carter and causal FMM; SSD diagnostics; original qualified variants remain identified")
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
            numerical_variant="implicit_supply_ordered_ssd_v15",
            declared_retry_settings={"maxReattempts":24, "reAttemptFactor":.8},
            previous_duration_runs=[*case.get("previous_duration_runs", []), old],
            solver_adapter_effective=ADAPTER, selected_by=Path(__file__).name,
            physical_parameters_changed=True, layer_Carter_coefficients_changed=False, selection_is_completion_claim=False)
        if duration.read(self.root / config)["mesh"]["ny"] == 221:
            new["declared_computational_domain_extension"] = "y±55m, dy0.5m; frozen field and all layer coefficients unchanged"
        mode=duration.read(self.root/run/'launch_manifest.json').get('mode',MODE)
        if mode!=MODE:
            identity=duration.read(self.root/run/'coal_adapter_identity.json')
            new.update(numerical_variant=identity['numerical_variant'],
                       solver_adapter_effective=identity['adapter'])
        return new

    def plan(self, case, row):
        attempts = self.state["owned_attempts"].setdefault(case["case_id"], [])
        if any(a.get('mode')==MODE for a in attempts):
            return None
        pilot = candidate_pilot(self.root,case['case_id']) or f"{PILOTS}/{case['case_id']}"
        if any(a['run_directory']==pilot for a in attempts):
            pilot='__no_untried_pilot__'
        # Existing independent pilots are adopted with their original inputs;
        # an existing directory is never passed as a transient restart.
        if (self.root / pilot / "launch_manifest.json").is_file():
            run, config = pilot, f"configs_heterogeneous_q030_t120/{case['case_id']}.json"
            if case["case_id"] == "z1989":
                config = "diagnostics/recovery_20261028/domain_control/extended120.json"
            manifest = duration.read(self.root / pilot / "launch_manifest.json")
            if (manifest.get("config_source",{}).get("sha256") != base.digest(self.root / config)
                or manifest.get("mode") not in NEW_AUDITORS):
                raise base.ScopeChanged("Pilot provenance differs from recovery selection")
            phase = "adopt_existing"
        else:
            run = f"runs_accelerated_v15/{case['case_id']}_{uuid.uuid4().hex[:8]}"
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
        plan['mode']=duration.read(self.root/run/'launch_manifest.json').get('mode',MODE)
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
                target = self.root / "verification/acceleration_case_audits" / (case["case_id"] + ".json")
                base.atomic(target, result)
                self.recovery_cache[signature] = result
            result = self.recovery_cache[signature]
            row["recovery_audit_passed"] = result["passed"] and result["completed"]
            if not row["recovery_audit_passed"]:
                row.update(completed=False, state="failed_independent_recovery_audit", errors=result["errors"])
        if row['completed'] and 'supply_' in case.get('numerical_variant',''):
            run=self.root/case['run_directory']
            mode=duration.read(run/'coal_adapter_identity.json').get('mode')
            if mode not in NEW_AUDITORS:
                raise base.ScopeChanged('Unknown supply variant')
            signature=(str(run),mode,(run/'execution.json').stat().st_mtime_ns)
            if signature not in self.recovery_cache:
                self.recovery_cache[signature]=NEW_AUDITORS[mode].inspect(run,True)
                base.atomic(self.root/'verification/acceleration_case_audits'/(case['case_id']+'.json'),self.recovery_cache[signature])
            result=self.recovery_cache[signature]
            row['supply_audit_passed']=result['passed'] and result['completed']
            if not row['supply_audit_passed']:
                row.update(completed=False,state='failed_independent_supply_audit',errors=result['errors'])
        return row

    def run_step(self,label,args):
        if args and args[0]=='verify_delivery.py':
            args=['verify_supply_delivery.py',*args[1:]]
        return super().run_step(label,args)

    def launch(self, plan, processes):
        if plan["phase"] != "selected":
            return
        # Preserve original launch transaction and single-thread environment.
        # Its fixed timeout is 7200s; no repeated identical recovery is allowed.
        super().launch(plan, processes)

    def tick(self):
        if software_versions(self.root) != self.state["frozen_software"]:
            raise base.ScopeChanged("Recovery code changed while running")
        campaign, processes = self.guard.check(), Processes(self.root)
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
        running_depths=set()
        for name in processes.slot_runs():
            config=duration.read(Path(name)/'original_config.json') or duration.read(Path(name)/'config.json')
            if 'injection_depth_m' in config:
                running_depths.add(float(config['injection_depth_m']))
        self.save("monitoring", cases=rows, completed_count=sum(x["completed"] for x in rows),
                  actual_PDE_and_preparing_run_count=len(processes.slot_runs()))
        if all(x["completed"] for x in rows):
            self.finalize()
            return True
        for case, row in zip(campaign["cases"], rows):
            if row["completed"] or row["active_pids"] or row["state"] in {
                "waiting_for_stable_files", "uncertain_process_identity"}:
                continue
            if float(case['injection_depth_m']) in running_depths:
                continue
            prior=self.root/f"diagnostics/recovery_20261028/ordered_pilots/{case['case_id']}"
            failure=duration.read(prior/'execution.json')
            if failure.get('return_code') not in (None,0) and not failure.get('timed_out'):
                self.state['requires_further_diagnosis'][case['case_id']]={
                    'run':prior.relative_to(self.root).as_posix(),
                    'reason':'Identical ordered-FMM/supply numerical model already failed; changing IO alone is not a numerical repair.'}
                continue
            if any(a.get('mode')==MODE for a in self.state["owned_attempts"].get(case["case_id"],[])):
                continue
            # Adoption consumes no extra PDE slot.
            has_pilot = candidate_pilot(self.root,case['case_id']) is not None
            if has_pilot or len(processes.slot_runs()) < self.max_pde:
                plan = self.plan(case, row)
                if plan:
                    self.launch(plan, processes)
                    return False
        unresolved = [r for r in rows if not r["completed"]]
        if (unresolved and not processes.slot_runs() and not any(r["state"] in {
            "waiting_for_stable_files", "uncertain_process_identity"} for r in unresolved) and all(
            self.state["owned_attempts"].get(r["case_id"]) or
            r['case_id'] in self.state['requires_further_diagnosis'] for r in unresolved)):
            self.save("incomplete_repair_requires_further_diagnosis", unresolved_cases=unresolved,
                      final_delivery_accepted=False, finished_utc=base.utc())
            return True
        return False


def pilot_gate(root):
    # This is a numerical/software validation gate, never a claim that all
    # contact regimes have a validated full120 solution. Every new run is an
    # independent full120 validation and needs its own strict terminal audit.
    import numpy as np
    run=root/'diagnostics/recovery_20261028/ssd_ctl_c/z1956'
    execution=duration.read(run/'execution.json')
    if execution.get('return_code') is None:
        return False,[{'status':'waiting_for_SSD_control'}]
    report=ssd_audit.inspect(run,False)
    other=root/'diagnostics/recovery_20261028/ordered_controls/z1956_run'
    arrays_equal=False
    if report['passed']:
        paths=list((run/'results').glob('state_00003.*.npz'))
        controls=list((other/'results').glob('state_00003.*.npz'))
        if len(paths)==len(controls)==1:
            with np.load(paths[0],allow_pickle=False) as a,np.load(controls[0],allow_pickle=False) as b:
                arrays_equal=set(a.files)==set(b.files) and all(
                    np.array_equal(a[k],b[k],equal_nan=True) if a[k].dtype.kind in 'fi'
                    else np.array_equal(a[k],b[k]) for k in a.files)
    geometry=duration.read(root/'diagnostics/recovery_20261028/fmm_order.json')
    frozen=[r for r in geometry.get('cases',[]) if 'tests' in r]
    monotone=len(frozen)==3 and all(t['ordered']['positive_increments_gt_1e_12']==0
                                  for r in frozen for t in r['tests'])
    passed=(report['passed'] and execution.get('return_code')==0
            and execution.get('sources_and_inputs_unchanged') is True
            and duration.read(run/'results/validation.json').get('passed') is True
            and abs(report.get('actual_injection_s',0.)-3.)<1e-8 and arrays_equal and monotone)
    return passed,[report,{'all_33_SSD_control_fields_identical':arrays_equal,
                          'frozen_FMM_monotonicity_passed':monotone,
                          'full120_completion_claimed_by_gate':False}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pde", type=int, default=8, choices=range(2,13))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--wait-for-pilots", action="store_true")
    args = parser.parse_args()
    receipt_path = ROOT / "verification/acceleration_controller_self_test.json"
    if args.self_test:
        reports = []
        for script in ("test_accelerated_pipeline.py", "test_pressure_supply.py", "test_supply_audit.py", "test_ordered_fmm.py", "test_evidence_spool.py"):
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
            base.atomic(ROOT / "verification/acceleration_wait_status.json",{
                "status":"SSD_control_passed" if passed else "waiting_for_validated_SSD_control",
                "pid":os.getpid(),"updated_utc":base.utc(),"reports":reports,"new_batch_launched":False})
            if passed:
                break
            finished = [duration.read(ROOT/'diagnostics/recovery_20261028/ssd_ctl_c/z1956/execution.json').get('return_code') is not None]
            if not args.wait_for_pilots or all(finished):
                base.atomic(ROOT / "verification/acceleration_preflight_gate.json", {"passed":False,"reports":reports})
                raise RuntimeError("SSD software/control validation failed; no new batch launched. Full120 validation remains required per case.")
            time.sleep(15.)
        base.atomic(ROOT / "verification/acceleration_preflight_gate.json", {"passed":True,"reports":reports})
        pipeline = Pipeline(ROOT, args.max_pde)
        try:
            while not pipeline.tick():
                time.sleep(15.)
            return 0 if pipeline.state.get("final_delivery_accepted") else 2
        except BaseException as error:
            pipeline.save("acceleration_controller_failed", error_type=type(error).__name__,error=str(error),
                          existing_raw_retained=True, final_delivery_accepted=False)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
