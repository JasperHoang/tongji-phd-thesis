"""Prepare and launch only the four authorized C1 seed pairs in isolated output.

Configuration changes are synthetic controls, not new geological observations.
No solver module is imported here. Original constructor and launch are subprocesses.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_a_gate import fingerprint

R = Path(__file__).resolve().parent.parent
CAMPAIGN = R.parent / "16_煤层PL3D_150m_3m_180s_20261027"
PROJECT = Path("G:/thesis_code/Fortran转Python_sr311")
BATCH = R / "batchC1"
PY = Path("H:/miniconda3/envs/sr311/python.exe")
THREADS = ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
CAPS = {"2019": (5400, 10800), "2070": (1800, 3600), "2067": (1800, 3600), "2079": (1800, 5400)}


def read(path: Path) -> dict:
    """Read a required JSON record."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    """Atomically write task-owned metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"source_type": "derived", **value}, ensure_ascii=False,
                                    indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path: Path) -> str:
    """Hash a small configuration or source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment() -> dict:
    """Exactly reproduce finish_pipeline.environment without importing that module."""
    env = os.environ.copy()
    for key in THREADS:
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
    return env


def differences(old: object, new: object, path: tuple = ()) -> list[dict]:
    """Return every changed leaf, including changed type, list length or dictionary keys."""
    if type(old) is not type(new):
        return [{"path": list(path), "old": old, "new": new}]
    if isinstance(old, dict) and old.keys() == new.keys():
        return [d for k in old for d in differences(old[k], new[k], (*path, k))]
    if isinstance(old, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, (*path, i))]
    return [] if old == new else [{"path": list(path), "old": old, "new": new}]


def validate_changes(old: dict, new: dict, allowed: set[tuple]) -> list[dict]:
    """Reject undeclared changes; final time must retain an exact original snapshot."""
    changes = differences(old, new)
    if any(tuple(row["path"]) not in allowed for row in changes):
        raise ValueError("Undeclared configuration change")
    if new["final_time_s"] not in old["snapshot_times_s"]:
        raise ValueError("Final time is not an exact source snapshot")
    return changes


def variant(source: dict, stresses: dict[str, float], ranges: dict[str, tuple], index: int) -> tuple:
    """Apply code-selected layer stresses and exact snapshot final time only."""
    result = copy.deepcopy(source)
    if set(stresses) != set(ranges) or not 0 <= index < len(source["snapshot_times_s"]):
        raise ValueError("Each layer needs an expected interval and a valid snapshot index")
    allowed = {("final_time_s",)}
    for code, value in stresses.items():
        matches = [i for i, layer in enumerate(source["layers"]) if layer["name"].split()[0] == code]
        if len(matches) != 1:
            raise ValueError(f"Layer code is not unique: {code}")
        i = matches[0]
        layer = source["layers"][i]
        if any(abs(layer[k] - expected) > 1e-9 for k, expected in
               zip(("top_depth_m", "bottom_depth_m"), ranges[code], strict=True)):
            raise ValueError(f"Layer interval differs: {code}")
        result["layers"][i]["stress_pa"] = value
        allowed.add(("layers", i, "stress_pa"))
    result["final_time_s"] = source["snapshot_times_s"][index]
    return result, validate_changes(source, result, allowed)


def identity(run_id: str) -> tuple[str, str, int]:
    """Restrict launches to the eight approved identities and individual caps."""
    match = re.fullmatch(r"z(2019|2067|2070|2079)_([BT])", run_id)
    if not match:
        raise ValueError("Only an approved core C1 B/T identity is allowed")
    case, role = match.groups()
    return case, role, CAPS[case][role == "T"]


def definition(run_id: str) -> tuple[dict, str, int]:
    """Verify source configuration against the frozen H1-3 and original launch records."""
    case, role, cap = identity(run_id)
    data = read(R / "handoff_H1H2/h1_3/c1_case_definition.json")["cases"][case]
    source = Path(data["source_config"])
    original = read(CAMPAIGN / "runs_accelerated_v15" / data["original_run"] / "launch_manifest.json")
    if sha(source) != data["source_sha256"] or sha(source) != original["config_source"]["sha256"]:
        raise RuntimeError("Original configuration hash changed")
    return data, role, cap


def make_config(run_id: str, stresses: dict, ranges: dict, index: int) -> Path:
    """Write an exclusive synthetic variant and a complete leaf-level diff."""
    data, role, _ = definition(run_id)
    expected = {layer["name"].split()[0]: data["replacement_stress_pa"] for layer in data["layers"]}
    if role != "T" or stresses != expected or index != data["snapshot_index"]:
        raise ValueError("Requested variant differs from the four approved interventions")
    source = Path(data["source_config"])
    value, changes = variant(read(source), stresses, ranges, index)
    path = BATCH / "configs" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    write(path.with_name(f"{run_id}_diff.json"), {"source": str(source), "source_sha256": sha(source),
          "output_sha256": sha(path), "changes": changes, "intervention_is_synthetic": True})
    return path


def protected() -> dict:
    """Fingerprint every prescribed immutable subtree using the gate's method."""
    paths = [CAMPAIGN / p for p in ("code", "inputs", "configs_heterogeneous_q030_t120", "runs_accelerated_v15")]
    paths += [PROJECT / "research/b106_pressure_front_20261009/harness_v10", PROJECT / "single_fracture",
              PROJECT / "deliverables/PL3D_PyFrac_Runtime_20261009/single_fracture"]
    return {str(p): fingerprint(Path("\\\\?\\" + str(p.resolve())) if os.name == "nt" else p) for p in paths}


def run_process(command: list[str], log: Path, timeout: float) -> dict:
    """Run one owned wrapper invisibly; terminate only its process tree on timeout."""
    import psutil
    start = time.perf_counter()
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, env=environment(), stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        timed_out = False
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            children = psutil.Process(process.pid).children(recursive=True)
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            process.kill()
            code = process.wait(timeout=15)
            psutil.wait_procs(children, timeout=15)
    return {"return_code": code, "timed_out": timed_out, "wall_s": time.perf_counter() - start}


@contextmanager
def ledger_lock():
    """Serialize short budget reservations without holding a lock during a solve."""
    BATCH.mkdir(exist_ok=True)
    path = BATCH / "ledger.lock"
    deadline = time.monotonic() + 20
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError("C1 budget ledger lock is busy")
            time.sleep(.1)
    try:
        yield
    finally:
        path.unlink()


def reserve_budget(run_id: str, timeout: int, budget_h: float) -> None:
    """Reserve the full cap before launch, accounting for all active and finished runs."""
    with ledger_lock():
        path = BATCH / "ledger.json"
        data = read(path) if path.exists() else {"runs": {}}
        if run_id in data["runs"]:
            raise FileExistsError("This named run has already reserved its budget")
        used = sum(row.get("wall_s", row["reserved_s"]) for row in data["runs"].values())
        if budget_h > 9.5 or used + timeout > budget_h * 3600:
            raise ValueError("C1 cumulative wall budget would be exceeded")
        data["runs"][run_id] = {"reserved_s": timeout, "status": "reserved"}
        data["budget_h"] = budget_h
        write(path, data)


def execute(run_id: str, config: Path | None, launch: bool, timeout: int | None, budget_h: float) -> None:
    """Freeze, verify and run the original wrapper, without altering its solver environment."""
    data, role, cap = definition(run_id)
    output = BATCH / "runs" / run_id
    reports = BATCH / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"{run_id}{'' if launch else '_prepare'}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    expected = Path(data["source_config"]) if role == "B" else BATCH / "configs" / f"{run_id}.json"
    config = expected if config is None else config.resolve()
    if config.resolve() != expected.resolve():
        raise ValueError("Configuration path differs from the declared B/T source")
    if role == "T" and sha(config) != read(config.with_name(f"{run_id}_diff.json"))["output_sha256"]:
        raise RuntimeError("Variant configuration changed after deep comparison")
    if launch:
        prepared = read(reports / f"{run_id}_prepare.json")
        if not prepared["passed"] or read(output / "launch_manifest.json")["timeout_s"] != cap:
            raise RuntimeError("Matching successful prepare with the fixed solver timeout required")
        if timeout != cap:
            raise ValueError("Launch timeout must equal the approved individual cap")
    elif output.exists():
        raise FileExistsError("Existing output cannot be prepared again")
    command = [str(PY), "-B", "-u", str(CAMPAIGN / "code/solve_ssd_v15.py"), "--config", str(config),
               "--output", str(output), "--timeout", str(cap), "--launch-prepared" if launch else "--prepare-only"]
    before = protected()
    if launch:
        reserve_budget(run_id, cap, budget_h)
    report = {"run_id": run_id, "command": command, "config": str(config), "config_sha256": sha(config),
              "environment": {key: environment()[key] for key in (*THREADS, "PYTHONDONTWRITEBYTECODE",
                               "PYTHONIOENCODING", "PYTHONFAULTHANDLER")},
              "started_utc": datetime.now(timezone.utc).isoformat(), "fingerprint_before": before,
              "source_type": "new_variant" if role == "T" else "new_replay"}
    write(report_path, {**report, "status": "running"})
    result = run_process(command, reports / f"{run_id}{'' if launch else '_prepare'}.log", cap if launch else 180)
    after = protected()
    report.update(result, fingerprint_after=after, immutable_unchanged=before == after,
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  passed=result["return_code"] == 0 and not result["timed_out"] and before == after)
    write(report_path, report)
    if launch:
        with ledger_lock():
            ledger = read(BATCH / "ledger.json")
            ledger["runs"][run_id].update(result, status="finished", immutable_unchanged=before == after)
            write(BATCH / "ledger.json", ledger)
    if before != after or (not launch and not report["passed"]):
        raise RuntimeError("C1 prepare or immutable-tree check failed; stop and review")
    logging.getLogger(__name__).info("%s %s: return=%s; wall=%.1fs; immutable=%s", run_id, "launch" if launch else "prepare",
                 result["return_code"], result["wall_s"], before == after)


def main() -> None:
    """Run one concrete authorized preparation or launch."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cfg = sub.add_parser("make-config")
    cfg.add_argument("--case", required=True)
    cfg.add_argument("--run-id", required=True)
    cfg.add_argument("--set-layer-stress", action="append", required=True)
    cfg.add_argument("--expect-range", action="append", required=True)
    cfg.add_argument("--final-time-from-snapshot", type=int, required=True)
    for name in ("prepare", "launch"):
        child = sub.add_parser(name)
        child.add_argument("--run-id", required=True)
        child.add_argument("--config", type=Path)
        child.add_argument("--timeout", type=int)
        child.add_argument("--budget-h", type=float, default=9.5)
    args = parser.parse_args()
    if args.action == "make-config":
        if args.case != "z" + identity(args.run_id)[0]:
            raise ValueError("Case and run identity differ")
        stresses = {k: float(v) for k, v in (x.split("=", 1) for x in args.set_layer_stress)}
        ranges = {k: tuple(map(float, v.split(","))) for k, v in (x.split("=", 1) for x in args.expect_range)}
        make_config(args.run_id, stresses, ranges, args.final_time_from_snapshot)
    else:
        execute(args.run_id, args.config, args.action == "launch", args.timeout, args.budget_h)


if __name__ == "__main__":
    main()
