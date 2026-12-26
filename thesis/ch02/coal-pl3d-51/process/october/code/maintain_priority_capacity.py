"""Keep a requested number of distinct real continuation solves, nearest targets first.

Never stop an existing solver, change frozen code, or repeat a failed depth in
the same refined-time variant. A successful process is independently audited;
native exit alone never declares a completed simulation or publishes a result.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "verification/priority12_continuation_manager.json"
RECEIPTS = ROOT / "verification/priority12_continuation_launches.json"
SCRIPT = ROOT / "code/continue_full_state_r16b.py"


def read(path: Path):
    return json.loads(path.read_text("utf-8-sig")) if path.exists() else {}


def write(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    tmp.replace(path)


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_output(cmd: list[str]) -> Path | None:
    """Recognize actual Python solver entry points, not shells or monitors."""
    native = {"continue_full_state.py", "continue_full_state_r16b.py"}
    if any(Path(token).name in native for token in cmd):
        flag = "--output"
    elif any(Path(token).name == "runner.py" for token in cmd) and "--child-directory" in cmd:
        flag = "--child-directory"
    else:
        return None
    if flag not in cmd:
        return None
    path = Path(cmd[cmd.index(flag) + 1])
    if not path.is_absolute():
        # Continuations started here always use absolute destinations.
        return None
    path = path.resolve()
    return path if path.is_relative_to(ROOT) else None


def actual_processes():
    found = {}
    for process in psutil.process_iter(["pid", "cmdline", "name", "create_time"]):
        try:
            if "python" not in (process.info["name"] or "").lower():
                continue
            path = native_output(process.info["cmdline"] or [])
            if path is not None:
                key = os.path.normcase(str(path))
                if key in found:
                    raise RuntimeError("Two actual solver processes are writing to the same destination")
                found[key] = {"pid": process.pid, "created": process.info["create_time"], "output": str(path)}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-pde', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.max_pde <= 24:
        raise ValueError('Actual PDE capacity must be within 1..24 physical cores')
    capacity = args.max_pde
    lock = ROOT / "verification/priority12_continuation_manager.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode("ascii"))
    os.close(descriptor)
    frozen_script = digest(SCRIPT)
    frozen_v15 = {str(p): digest(p) for p in (ROOT / "code/ssd_v15").rglob("*.py")}
    env = os.environ.copy()
    for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
        NUMBA_CACHE_DIR=str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache"))
    launch_history = read(RECEIPTS)
    attempted = {row.get("case_id", "z2082") for row in launch_history}
    plan = read(ROOT / "verification/priority12_continuation_plan.json")
    events, audit_children, audit_attempted = [], {}, set()
    owned_children = {}
    try:
        while True:
            if digest(SCRIPT) != frozen_script or any(digest(Path(p)) != value for p, value in frozen_v15.items()):
                raise RuntimeError("Frozen continuation or solver source changed; no new job will be dispatched")
            running = actual_processes()
            if len(running) > capacity:
                raise RuntimeError("Actual solver count exceeds requested capacity; no solver was stopped")
            for output, child in list(owned_children.items()):
                if child.poll() is not None:
                    del owned_children[output]
            # Audit only a genuinely ended native run reporting actual target.
            for row in launch_history:
                output = Path(row["output"])
                if os.path.normcase(str(output)) in running or str(output) in audit_attempted:
                    continue
                execution = read(output / "execution.json")
                if execution.get("return_code") == 0 and execution.get("native_reached_target") is True:
                    log = open(ROOT / "verification" / (output.name + "_independent_audit.log"), "wb")
                    child = subprocess.Popen([sys.executable, "-B", str(ROOT / "code/audit_full_continuation.py"),
                        "--run", str(output), "--require-terminal"], cwd=ROOT, env=env,
                        stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                    log.close()
                    audit_children[str(output)] = child
                    audit_attempted.add(str(output))
            for output, child in list(audit_children.items()):
                if child.poll() is not None:
                    result = read(Path(output) / "independent_continuation_audit.json")
                    events.append({"utc": datetime.now(timezone.utc).isoformat(), "run": output,
                        "event": "terminal_independent_audit", "passed": result.get("passed") is True,
                        "return_code": child.returncode})
                    del audit_children[output]
            # Fill vacancies with previously untried depths only.
            for case in plan:
                if len(running) >= capacity:
                    break
                if case["id"] in attempted:
                    continue
                attempted.add(case["id"])
                import ssd_audit
                original = ssd_audit.inspect(ROOT / case["run"], False)
                write(ROOT / "verification" / (case["id"] + "_continuation_source_audit.json"), original)
                if original.get("passed") is not True:
                    events.append({"case_id": case["id"], "event": "source_audit_rejected",
                                   "errors": original.get("errors")})
                    continue
                # Refresh the actual count immediately before each launch.
                running = actual_processes()
                if len(running) >= capacity:
                    attempted.remove(case["id"])
                    break
                name = f"{case['id']}_from{int(case['checkpoint_elapsed'])}_dt025_managed"
                output = ROOT / "runs_continuation_v16" / name
                if output.exists():
                    events.append({"case_id": case["id"], "event": "existing_output_not_restarted"})
                    continue
                outlog = open(ROOT / "verification" / (name + ".out.log"), "wb")
                errlog = open(ROOT / "verification" / (name + ".err.log"), "wb")
                cmd = [sys.executable, "-B", "-u", str(SCRIPT), "--source", str(ROOT / case["run"]),
                       "--checkpoint", case["checkpoint"], "--max-dt", ".25", "--output", str(output)]
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=outlog, stderr=errlog,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                outlog.close()
                errlog.close()
                owned_children[str(output)] = child
                row = {"case_id": case["id"], "pid": child.pid, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source": str(ROOT / case["run"]), "output": str(output), "script_sha256": frozen_script,
                    "max_dt_s": .25, "target_duration_s": 120.,
                    "source_checkpoint_elapsed_s": case["checkpoint_elapsed"],
                    "previous_best_elapsed_s": case["elapsed"], "completed": False}
                launch_history.append(row)
                write(RECEIPTS, launch_history)
                running[os.path.normcase(str(output))] = {"pid": child.pid, "output": str(output), "newly_launched": True}
            running = actual_processes()
            progress = []
            for process in running.values():
                path = Path(process["output"])
                progress.append({**process, **read(path / "progress.json")})
            terminal = []
            for row in launch_history:
                result = read(Path(row["output"]) / "independent_continuation_audit.json")
                if result.get("passed") is True and result.get("require_terminal") is True:
                    terminal.append({"case_id": row.get("case_id", "z2082"), "run": row["output"],
                                     "audit_sha256": digest(Path(row["output"]) / "independent_continuation_audit.json")})
            remaining = [x for x in plan if x["id"] not in attempted]
            finished = not running and not remaining and not audit_children
            write(STATE, {"status": "finished_with_unresolved_cases" if finished else "maintaining_requested_actual_solvers",
                "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(),
                "max_actual_PDE": capacity, "actual_PDE_count": len(running), "running": progress,
                "remaining_untried_case_count": len(remaining), "qualified_terminal_continuations": terminal,
                "attempted_depths": sorted(attempted), "events": events,
                "failed_depths_retried_in_identical_variant": False,
                "existing_solvers_terminated": False, "final_delivery_complete": False})
            if finished:
                break
            time.sleep(10)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
