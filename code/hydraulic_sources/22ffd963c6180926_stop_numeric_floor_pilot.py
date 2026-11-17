"""Stop only this campaign's obsolete 1-Pa diagnostic pilot processes."""
from pathlib import Path
import json
import time
import psutil

ROOT = Path(__file__).resolve().parents[1]
children = []
parents = {}
for launch in (ROOT / "logs").glob("*_launch.json"):
    row = json.loads(launch.read_text("utf-8"))
    if not psutil.pid_exists(row["pid"]):
        continue
    proc = psutil.Process(row["pid"])
    cmd = proc.cmdline()
    if not any(str(ROOT / "code/run_hydraulic.py").lower() == s.lower() for s in cmd):
        raise RuntimeError("PID no longer belongs to this campaign")
    parent = proc.parent()
    if parent and any("run_pilot_batch.py" in s for s in parent.cmdline()) and Path(parent.cwd()).resolve() == ROOT:
        parents[parent.pid] = parent
    children.append((proc, row))
for proc in parents.values():
    proc.terminate()
psutil.wait_procs(list(parents.values()), timeout=5)
for proc, row in children:
    proc.terminate()
psutil.wait_procs([p for p, r in children], timeout=10)
for proc, row in children:
    row.update(status="diagnostic_interrupted", reason="Positive absolute pressure is insufficient: accepted tip pressure can be below layer pore pressure. Reassess outflow-only Carter admissibility before formal runs.", stopped_epoch=time.time())
    (ROOT / "runs" / row["case"] / "interruption.json").write_text(json.dumps(row, indent=2), "utf-8")
print(json.dumps({"stopped_parent_pids": list(parents), "stopped_case_pids": [p.pid for p, r in children]}))
