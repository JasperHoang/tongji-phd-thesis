"""Launch the eight prepared authorized C1 runs with a bounded queue and shared ledger."""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_from_seed_variant as seed

ORDER = ("z2019_B", "z2019_T", "z2070_B", "z2070_T", "z2067_B", "z2067_T", "z2079_B", "z2079_T")


def main() -> None:
    """Keep at most three C1 solvers active and stop scheduling on a protection error."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    running_elsewhere = 0
    for name in ("batchH2", "batchH2w"):
        path = seed.R / name / "runner_status.json"
        if path.exists():
            running_elsewhere += len(seed.read(path).get("running", []))
    if args.parallel + running_elsewhere > 6:
        raise RuntimeError("Would exceed six total concurrent research solves")
    for run_id in ORDER:
        if not seed.read(seed.BATCH / "reports" / f"{run_id}_prepare.json")["passed"]:
            raise RuntimeError(f"Prepare did not pass: {run_id}")
        if (seed.BATCH / "reports" / f"{run_id}.json").exists():
            raise FileExistsError(f"This driver will not relaunch an existing run: {run_id}")
    status_path = seed.BATCH / "batch_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    status = {"pending": list(ORDER), "running": [], "finished": [], "errors": {}, "parallel": args.parallel}
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {}
        while status["pending"] or futures:
            while status["pending"] and len(futures) < args.parallel and not status["errors"]:
                run_id = status["pending"].pop(0)
                cap = seed.identity(run_id)[2]
                future = pool.submit(seed.execute, run_id, None, True, cap, 9.5)
                futures[future] = run_id
            status["running"] = list(futures.values())
            seed.write(status_path, status)
            if not futures:
                break
            done, _ = wait(futures, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                run_id = futures.pop(future)
                try:
                    future.result()
                except (OSError, ValueError, RuntimeError, TimeoutError) as error:
                    status["errors"][run_id] = {"type": type(error).__name__, "message": str(error)}
                else:
                    status["finished"].append(run_id)
    status["running"] = []
    status["all_finished"] = len(status["finished"]) == 8
    seed.write(status_path, status)
    if status["errors"]:
        raise RuntimeError(f"C1 queue stopped: {status['errors']}")


if __name__ == "__main__":
    main()
