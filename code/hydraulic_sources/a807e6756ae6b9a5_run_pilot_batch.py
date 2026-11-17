"""Bounded independent pilot runs; every process writes a fresh case directory."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
CASES = ("u020_layered_pi", "u020_zero_pi", "u052_layered_pi", "u072_layered_pi", "u052_zero_pi", "u072_zero_pi")


def run(case):
    if (ROOT / "STOP_PILOTS.flag").exists():
        return {"case": case, "returncode": 125, "status": "not_launched_stop_flag"}
    cfg = ROOT / "configs" / (case + ".json")
    out = ROOT / "runs" / case
    if out.exists():
        raise FileExistsError(out)
    start = time.time()
    with (ROOT / "logs" / (case + ".log")).open("wb") as stream:
        p = subprocess.Popen([str(PYTHON), "-I", "-B", "-X", "utf8", "-u", str(ROOT / "code/run_hydraulic.py"),
                              "--config", str(cfg), "--output", str(out)], stdout=stream, stderr=subprocess.STDOUT,
                             cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        launch = {"case": case, "pid": p.pid, "start_epoch": start, "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}
        (ROOT / "logs" / (case + "_launch.json")).write_text(json.dumps(launch, indent=2), "utf-8")
        while p.poll() is None:
            if (ROOT / "STOP_PILOTS.flag").exists():
                p.terminate()
                break
            time.sleep(1)
        code = p.wait()
    launch.update(returncode=code, wall_s=time.time()-start)
    (ROOT / "logs" / (case + "_exit.json")).write_text(json.dumps(launch, indent=2), "utf-8")
    print(json.dumps(launch), flush=True)
    return launch


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(run, CASES))
    (ROOT / "pilot_execution.json").write_text(json.dumps(outcomes, indent=2), "utf-8")
    raise SystemExit(any(row["returncode"] for row in outcomes))
