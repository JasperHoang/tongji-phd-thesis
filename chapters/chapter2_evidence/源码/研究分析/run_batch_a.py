"""Launch batch A gate runs in parallel under a total wall-clock budget.

Reads a manifest (JSON list of runs), looks up each original run's entry and arguments
in batchA/survey/runs.csv, and starts `python -B -u batch_a_gate.py run ...` per run,
one process each, at most `--parallel` at a time.

Budget rule: a run starts only if the wall time used by finished runs, plus the full cap
of every run still going, plus its own cap stay within `--budget-h`. Wall time already
used is kept in batchA/runner_ledger.json, so a restart does not reset the budget.
A run that exceeds its cap is killed (its entry cleanup then does not run; the gate
report stays at "running" and is reported as stale). Runs with a finished gate report
are skipped. On any exit, including Ctrl+C, children still running are killed and the
status file says so. Children get their own process group, so a console Ctrl+C reaches
only the runner. Writes batchA/runner_status.json, batchA/runner_ledger.json, batchA/logs/.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
RESEARCH = SCRIPTS.parent
BATCH = RESEARCH / "batchA"
SURVEY = RESEARCH / "batchA" / "survey"
CAMPAIGN = RESEARCH.parent / "16_煤层PL3D_150m_3m_180s_20261027"
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
REQUIRED = ("run_id", "original_run", "wall_cap_s")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_plan(manifest: Path) -> list[dict]:
    survey = {row["run_dir"]: row for row in csv.DictReader((SURVEY / "runs.csv").open(encoding="utf-8-sig"))}
    wrapped = set(read_json(SURVEY / "wrapper_launched.json") or [])
    plan, seen = [], set()
    for item in json.loads(manifest.read_text(encoding="utf-8")):
        missing = [key for key in REQUIRED if key not in item]
        if missing:
            raise ValueError(f"Manifest item lacks {missing}: {item}")
        if not isinstance(item["wall_cap_s"], (int, float)) or item["wall_cap_s"] <= 0:
            raise ValueError(f"Invalid wall_cap_s: {item}")
        row = survey.get(item["original_run"])
        if row is None or row["args_problem"] or row["n_frozen_changed"] != "0" or row["evidence_synced"] != "True":
            raise ValueError(f"Not a usable surveyed run: {item['original_run']}")
        if item["original_run"] in wrapped:
            raise ValueError(f"Original run was launched through a wrapper script: {item['original_run']}")
        if item["run_id"].lower() in seen:
            raise ValueError(f"Duplicate run id (case-insensitive on NTFS): {item['run_id']}")
        seen.add(item["run_id"].lower())
        plan.append({**item, "entry": row["entry"], "entry_args": json.loads(row["args_json"])})
    return plan


def command(item: dict, batch_dir: Path | None = None) -> list[str]:
    batch_args = [] if batch_dir is None else ["--batch-dir", str(batch_dir)]
    return [sys.executable, "-B", "-u", str(SCRIPTS / "batch_a_gate.py"), *batch_args, "run", "--run-id", item["run_id"],
            "--entry", item["entry"], "--entry-args-json", json.dumps(item["entry_args"], ensure_ascii=False),
            "--original-run", str(CAMPAIGN / item["original_run"]),
            "--max-attempts", str(item.get("max_attempts", 1)),
            "--first-dt-base", repr(float(item.get("first_dt_base", 1.0))),
            "--first-dt-power", str(int(item.get("first_dt_power", 0))),
            "--capture-supply", str(int(item.get("capture_supply", 0)))] + (
                ["--capture-wet"] if item.get("capture_wet") else [])


def report_state(run_id: str, batch_dir: Path | None = None) -> str | None:
    """'finished', 'stale' (report left at running/preflight by an earlier run) or None."""
    batch = BATCH if batch_dir is None else batch_dir
    report = read_json(batch / "gate" / f"{run_id}.json")
    if report is None:
        return "stale" if (batch / "gate" / f"{run_id}.json").exists() or (batch / "root/r" / run_id).exists() else None
    return "finished" if report.get("status") == "finished" else "stale"


def run(plan: list[dict], parallel: int, budget_s: float, batch_dir: Path | None = None) -> dict:
    from batch_a_gate import resolve_batch_dir
    batch = resolve_batch_dir(batch_dir)
    logs = batch / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (batch / "root/r").mkdir(parents=True, exist_ok=True)
    ledger_path = batch / "runner_ledger.json"
    ledger = read_json(ledger_path) or {"used_wall_s": 0.0, "runs": {}}
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **{key: "1" for key in THREAD_KEYS}}
    states = {item["run_id"]: report_state(item["run_id"], batch_dir) for item in plan}
    pending = [item for item in plan if states[item["run_id"]] is None]
    status = {"started_utc": now(), "budget_s": budget_s, "parallel": parallel, "planned": len(plan),
              "skipped_finished": sorted(k for k, v in states.items() if v == "finished"),
              "stale_not_relaunched": sorted(k for k, v in states.items() if v == "stale"), "runs": {}}
    running: dict[str, tuple[subprocess.Popen, float, dict, list]] = {}

    def save() -> None:
        status.update(updated_utc=now(), used_wall_s=ledger["used_wall_s"], running=sorted(running),
                      pending=[item["run_id"] for item in pending])
        write_json(batch / "runner_status.json", status)
        write_json(ledger_path, ledger)

    def finish(run_id: str, code: int | None, elapsed: float, note: str | None = None) -> None:
        process, _, item, handles = running.pop(run_id)
        for handle in handles:
            handle.close()
        ledger["used_wall_s"] += elapsed
        ledger["runs"][run_id] = {"wall_s": elapsed, "finished_utc": now(), "note": note}
        gate = read_json(batch / "gate" / f"{run_id}.json") or {}
        status["runs"][run_id].update(return_code=code, wall_s=elapsed, gate_status=gate.get("status"),
                                      gate_passed=gate.get("passed"), finished_utc=now(), note=note)

    save()
    try:
        while pending or running:
            for run_id, (process, started, item, _) in list(running.items()):
                elapsed = time.monotonic() - started
                code = process.poll()
                if code is None and elapsed > item["wall_cap_s"]:
                    process.kill()
                    finish(run_id, process.wait(), elapsed, "killed_at_cap")
                    save()
                elif code is not None:
                    finish(run_id, code, elapsed)
                    save()
            while pending and len(running) < parallel:
                item = pending[0]
                reserved = sum(entry[2]["wall_cap_s"] for entry in running.values())
                if ledger["used_wall_s"] + reserved + item["wall_cap_s"] > budget_s:
                    break
                pending.pop(0)
                handles = []
                try:
                    handles.append((logs / f"{item['run_id']}.out").open("w", encoding="utf-8"))
                    handles.append((logs / f"{item['run_id']}.err").open("w", encoding="utf-8"))
                    process = subprocess.Popen(command(item, batch_dir), stdout=handles[0], stderr=handles[1], env=env,
                                               cwd=str(batch / "root/r"),
                                               creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                except OSError as error:
                    for handle in handles:
                        handle.close()
                    status["runs"][item["run_id"]] = {"launch_error": f"{type(error).__name__}: {error}"}
                    save()
                    continue
                running[item["run_id"]] = (process, time.monotonic(), item, handles)
                status["runs"][item["run_id"]] = {"started_utc": now(), "pid": process.pid,
                                                  "purpose": item.get("purpose"), "wall_cap_s": item["wall_cap_s"]}
                save()
            if pending and not running:
                status["stopped_reason"] = "next run would exceed the wall-clock budget"
                break
            time.sleep(2.0)
    finally:
        for run_id, (process, started, _, _) in list(running.items()):
            process.kill()
            finish(run_id, process.wait(), time.monotonic() - started, "killed_runner_exit")
        status["finished_utc"] = now()
        save()
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--batch-dir", type=Path)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--budget-h", type=float, default=28.0)
    parser.add_argument("--only", nargs="*", help="Run only these run ids (e.g. the smoke test)")
    args = parser.parse_args()
    if not 1 <= args.parallel <= 6:
        raise ValueError("parallel must be 1..6 (user-approved limit)")
    if args.batch_dir is not None:
        from batch_a_gate import resolve_batch_dir
        args.batch_dir = resolve_batch_dir(args.batch_dir)
        if not args.manifest.resolve().is_relative_to(args.batch_dir):
            raise ValueError("Manifest must be inside the selected batch directory")
        if "--budget-h" not in sys.argv:
            raise ValueError("A new batch requires an explicit --budget-h")
    plan = load_plan(args.manifest)
    if args.only:
        plan = [item for item in plan if item["run_id"] in set(args.only)]
    status = run(plan, args.parallel, args.budget_h * 3600.0, args.batch_dir)
    print(json.dumps({"used_wall_s": status["used_wall_s"], "runs": len(status["runs"]),
                      "stale_not_relaunched": status["stale_not_relaunched"],
                      "stopped_reason": status.get("stopped_reason")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
