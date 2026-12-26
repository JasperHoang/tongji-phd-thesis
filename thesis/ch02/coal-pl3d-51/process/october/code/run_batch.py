"""Run independent immutable PL3D cases with bounded process concurrency."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_one(case: dict, timeout: int, adapter: Path) -> dict:
    case_id = case["case_id"]
    output = ROOT / case["run_directory"]
    output.parent.mkdir(parents=True, exist_ok=True)
    config = ROOT / case["config"]
    log = output.parent / (case_id + ".adapter.log")
    started = time.perf_counter()
    env = os.environ.copy()
    for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
    command = [sys.executable, "-B", str(adapter), "--config", str(config),
               "--output", str(output), "--timeout", str(timeout)]
    with log.open("w", encoding="utf-8") as handle:
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                    timeout=timeout + 360, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return {"case_id": case_id, "return_code": result.returncode,
                    "wall_s": time.perf_counter() - started, "adapter_log": log.relative_to(ROOT).as_posix(),
                    "finished_utc": timestamp()}
        except subprocess.TimeoutExpired as error:
            # The adapter enforces the shorter PDE child timeout; retain this outer failure too.
            return {"case_id": case_id, "return_code": -1, "wall_s": time.perf_counter() - started,
                    "adapter_log": log.relative_to(ROOT).as_posix(), "failure_reason": str(error),
                    "finished_utc": timestamp()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", default="campaign.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--state", default="batch_status.json")
    parser.add_argument("--adapter", default=None)
    args = parser.parse_args()
    campaign = json.loads((ROOT / args.campaign).read_text(encoding="utf-8"))
    adapter = ROOT / (args.adapter or campaign.get("metadata", {}).get("solver_adapter", "code/solve_case.py"))
    if not adapter.is_file():
        parser.error(f"Solver adapter is missing: {adapter}")
    candidates = [c for c in campaign["cases"] if c["case_id"] not in args.exclude
                  and (args.ids is None or c["case_id"] in args.ids)]
    state_path = ROOT / args.state
    state = {"started_utc": timestamp(), "campaign": args.campaign, "workers": args.workers,
             "case_count": len(candidates), "solver_adapter": str(adapter), "finished": [], "skipped_existing": [], "running": []}
    pending = []
    for case in candidates:
        output = ROOT / case["run_directory"]
        if output.exists():
            state["skipped_existing"].append(case["case_id"])
        else:
            pending.append(case)
    write_json(state_path, state)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        running: dict = {}
        while pending or running:
            while pending and len(running) < args.workers:
                case = pending.pop(0)
                future = pool.submit(run_one, case, args.timeout, adapter)
                running[future] = case
                print(json.dumps({"event": "launch", "case_id": case["case_id"]}), flush=True)
            state["running"] = [c["case_id"] for c in running.values()]
            state["pending_count"] = len(pending)
            state["updated_utc"] = timestamp()
            write_json(state_path, state)
            done, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                case = running.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    record = {"case_id": case["case_id"], "return_code": -2, "failure_reason": repr(error)}
                state["finished"].append(record)
                print(json.dumps({"event": "finish", **record}), flush=True)
    state.update(finished_utc=timestamp(), running=[], pending_count=0)
    write_json(state_path, state)


if __name__ == "__main__":
    main()
