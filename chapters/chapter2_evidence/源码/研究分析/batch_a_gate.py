"""Batch A endpoint gate (research plan task 0.2).

Runs one original campaign continuation entry for at most N actual PDE attempts and
optionally scales the first attempt's time step. Compared with the original launch
`python -B -u <entry> <args> --output <dir>`, exactly two things differ:

1. While `Controller.run` executes, one outermost wrapper counts calls to
   `pyfrac.controller.attempt_time_step` and raises `GateStop` before call N+1. The
   entry's own `except`/`finally` then writes failure.json, exports the last accepted
   state, uninstalls its hooks in reverse order and syncs the diagnostic spool, as for
   any other failure. The wrapper is removed before the entry's hooks are uninstalled.
2. The entry's module-level `ROOT` points at a mirror root inside the research
   directory. In every batch A entry, `main()` uses ROOT only to require the output
   inside ROOT and to hash `code/ssd_v15/**/*.py`, `code/volume_schedule.py` and the
   frozen stress field; the mirror holds byte copies of exactly those files. Imports
   still resolve to the campaign files, because `ROOT / "code"` enters `sys.path` when
   the entry module is executed, before ROOT is redirected.

A first-step factor `base ** power` reproduces the step of native retry `power`
(0.8 for native retries, 0.5 for UniqueRetries) at the same call layer. Native retries
switch to larger steps after retry 11 (controller.py, maxReattempts = 24), so powers above
11 are refused for base 0.8.
Nothing is written to the campaign or the solver project. Run with `python -B`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
import uuid

RESEARCH = Path(__file__).resolve().parents[1]
CAMPAIGN = RESEARCH.parent / "16_煤层PL3D_150m_3m_180s_20261027"
SOLVER_VENDOR = Path(r"G:\thesis_code\Fortran转Python_sr311\single_fracture\vendor"
                     r"\PyFrac-1d405d09cf41c59bb652df7f35ec2f5d276bc9c5")
MIRRORED_TREE = "code/ssd_v15"
MIRRORED_FILES = ("code/volume_schedule.py", "inputs/heterogeneous_q030/stress_field.npz")
# Short ids keep the deepest diagnostic path under the 260-character Windows limit.
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,24}")
PARITY_KEYS = ("mode", "source", "checkpoint", "checkpoint_time_s", "target_time_s", "max_dt_s",
               "verified_initial_dt_s", "accelerated_tail_rate_m3_min", "rate_schedule",
               "physical_configuration_unchanged")
ENV_KEYS = ("PYTHONHASHSEED", "PYTHONIOENCODING", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMBA_CACHE_DIR")


@dataclass(frozen=True)
class GatePaths:
    """Campaign root, mirror root, report directory and trees that must stay unchanged."""

    campaign: Path
    mirror: Path
    reports: Path
    controller_module: str = "pyfrac.controller"
    watch: tuple[Path, ...] = ()
    # Campaign entries always sync an SSD evidence spool and log a balanced attempt ladder;
    # the stub entries of the unit tests do neither.
    campaign_evidence: bool = True

    @classmethod
    def default(cls, batch_dir: Path | None = None) -> GatePaths:
        batch, campaign = resolve_batch_dir(batch_dir), CAMPAIGN.resolve()
        return cls(campaign, (batch / "root").resolve(), (batch / "gate").resolve(),
                   watch=(campaign / "code", campaign / "inputs", SOLVER_VENDOR))


def resolve_batch_dir(batch_dir: Path | None) -> Path:
    """Keep the legacy default; explicit batches must be new research subtrees."""
    if batch_dir is None:
        return RESEARCH / "batchA"
    batch, research = Path(batch_dir).resolve(), RESEARCH.resolve()
    if batch == research or not batch.is_relative_to(research):
        raise ValueError("Explicit batch directory must be a subdirectory of the research root")
    if batch.is_relative_to(research / "batchA"):
        raise ValueError("Explicit batch directory cannot be batchA or any of its children")
    return batch


class GateStop(Exception):
    """Raised before the first actual PDE attempt beyond the gate's limit."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def mirrored_paths(campaign: Path) -> list[str]:
    tree = sorted(p.relative_to(campaign).as_posix() for p in (campaign / MIRRORED_TREE).rglob("*.py"))
    return tree + list(MIRRORED_FILES)


def check_mirror(paths: GatePaths) -> dict[str, str]:
    """Return {relative path: sha256}; raise unless the mirror equals the campaign files."""
    expected = mirrored_paths(paths.campaign)
    tree = [rel for rel in expected if rel.startswith(MIRRORED_TREE + "/")]
    present = sorted(p.relative_to(paths.mirror).as_posix() for p in (paths.mirror / MIRRORED_TREE).rglob("*.py"))
    if present != tree:
        raise RuntimeError(f"Mirror {MIRRORED_TREE} file set differs from the campaign")
    digests = {}
    for rel in expected:
        original, copy = sha(paths.campaign / rel), sha(paths.mirror / rel)
        if original != copy:
            raise RuntimeError(f"Mirror copy differs from the campaign: {rel}")
        digests[rel] = original
    return digests


def prepare_mirror(paths: GatePaths) -> dict[str, str]:
    """Copy missing mirror files; run once, before any gate run starts."""
    for rel in mirrored_paths(paths.campaign):
        target = paths.mirror / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(".cp-" + uuid.uuid4().hex[:12])
        shutil.copyfile(paths.campaign / rel, temporary)
        temporary.replace(target)
    return check_mirror(paths)


def fingerprint(root: Path) -> dict:
    """File count, bytes and latest mtime of a tree; detects any write into it."""
    count = size = latest = 0
    for directory, _, files in os.walk(root):
        for name in files:
            stat = os.stat(os.path.join(directory, name))
            count, size, latest = count + 1, size + stat.st_size, max(latest, stat.st_mtime_ns)
    return {"files": count, "bytes": size, "latest_mtime_ns": latest}


def manifest_parity(original: dict | None, new: dict | None, paths: GatePaths) -> dict:
    """Compare launch fields and frozen-source digests, mapping mirror paths to campaign paths."""
    if original is None or new is None:
        return {"matches": False, "differences": [{"key": "manifest_missing"}]}
    differences = [{"key": key, "original": original.get(key), "gate": new.get(key)} for key in PARITY_KEYS
                   if (key in original) != (key in new) or original.get(key) != new.get(key)]

    def normalized(sources: dict) -> dict:
        result = {}
        for path, digest in sources.items():
            location = Path(path)
            try:
                location = paths.campaign / location.relative_to(paths.mirror)
            except ValueError:
                pass
            result[os.path.normcase(str(location))] = digest
        return result

    old, current = normalized(original.get("sources_sha256", {})), normalized(new.get("sources_sha256", {}))
    differences += [{"key": "sources_sha256", "path": key, "original": old.get(key), "gate": current.get(key)}
                    for key in sorted(old.keys() | current.keys()) if old.get(key) != current.get(key)]
    return {"matches": not differences, "differences": differences}


class AfterImport(importlib.abc.MetaPathFinder):
    """Call back right after one module executes, so nothing is imported early."""

    def __init__(self, name: str, callback):
        self.name, self.callback, self.fired = name, callback, False

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name or self.fired:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Gate cannot locate {fullname}")
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)
            self.callback(module)

        spec.loader.exec_module = exec_module
        self.fired = True
        return spec


class AttemptGate:
    """Count actual PDE attempts during one Controller.run; stop before attempt N+1."""

    def __init__(self, max_attempts: int, first_dt_factor: float = 1.0, capture=None):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not 0 < first_dt_factor <= 1:
            raise ValueError("first_dt_factor must be in (0, 1]")
        self.max_attempts, self.first_dt_factor = max_attempts, first_dt_factor
        self.capture = capture  # optional supply_capture.SupplyCapture, attached for the run
        self.attempts: list[dict] = []
        self.stopped = False
        self.runs = 0
        self.clock = time.perf_counter()
        self.module = self.inner = self.installed = None
        self.owner = self.original_run = self.patched_run = None

    def patch_controller(self, module) -> None:
        """Wrap Controller.run of the freshly executed controller module."""
        if self.owner is not None:
            raise RuntimeError("Controller.run is already patched by this gate")
        self.owner, self.original_run = module.Controller, module.Controller.run
        gate, original = self, self.original_run

        @functools.wraps(original)
        def run(controller):
            gate.attach(module)
            try:
                if gate.capture is not None:
                    gate.capture.attach()
                try:
                    return original(controller)
                finally:
                    if gate.capture is not None:
                        gate.capture.detach()
            finally:
                gate.detach()

        self.patched_run = run
        self.owner.run = run

    def restore_controller(self) -> None:
        if self.owner is not None and self.owner.run is self.patched_run:
            self.owner.run = self.original_run

    def attach(self, module) -> None:
        if self.runs:
            raise RuntimeError("The gate covers exactly one Controller.run per process")
        self.runs += 1
        self.module, self.inner = module, module.attempt_time_step
        self.installed = self.wrap(self.inner)
        module.attempt_time_step = self.installed

    def detach(self) -> None:
        if self.module.attempt_time_step is not self.installed:
            raise RuntimeError("Another hook replaced the gate's attempt wrapper during the run")
        self.module.attempt_time_step = self.inner

    def wrap(self, inner):
        gate = self

        @functools.wraps(inner)
        def gated(*args, **kwargs):
            number = len(gate.attempts) + 1
            if number > gate.max_attempts:
                gate.stopped = True
                raise GateStop(f"Batch A gate: stop before actual PDE attempt {number}")
            old = args[0] if args else kwargs["Frac"]
            positional = len(args) > 7
            proposed = args[7] if positional else kwargs["timeStep"]
            forwarded = proposed
            if number == 1 and gate.first_dt_factor != 1.0:
                forwarded = float(proposed) * gate.first_dt_factor
                if positional:
                    args = (*args[:7], forwarded, *args[8:])
                else:
                    kwargs = {**kwargs, "timeStep": forwarded}
            row = {"attempt": number, "old_time_s": float(old.time), "proposed_dt_s": float(proposed),
                   "forwarded_dt_s": float(forwarded), "forwarded_dt_hex": float(forwarded).hex(),
                   "started_s": time.perf_counter() - gate.clock}
            gate.attempts.append(row)
            try:
                result = inner(*args, **kwargs)
            except BaseException as error:
                row["exception"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                row["wall_s"] = time.perf_counter() - gate.clock - row["started_s"]
            row["status"] = int(result[0])
            if row["status"] == 1 and result[1] is not None:
                row["returned_time_s"] = float(result[1].time)
            return result

        return gated


def environment() -> dict:
    modules = {name: getattr(sys.modules.get(name), "__version__", None)
               for name in ("numpy", "scipy", "numba", "dill")}
    try:
        from importlib import metadata
        recorded = {name: metadata.version(name) for name in ("numpy", "scipy")}
    except Exception:  # noqa: BLE001 - metadata is informational only
        recorded = None
    # module_versions: what was imported; metadata_versions: what pip/conda metadata says
    # (sr311 keeps a stale scipy 1.16.1 dist-info next to the imported 1.16.3, notes 核查 22).
    return {"python": sys.version, "executable": sys.executable, "pid": os.getpid(), "cwd": os.getcwd(),
            "dont_write_bytecode": bool(sys.flags.dont_write_bytecode), "module_versions": modules,
            "metadata_versions": recorded, "env": {key: os.environ.get(key) for key in ENV_KEYS}}


def preflight(paths: GatePaths, run_id: str, entry: Path, original_run: Path) -> tuple[Path, Path, dict]:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be 1-24 characters from [A-Za-z0-9_-]")
    entry, original_run = entry.resolve(), original_run.resolve()
    entry.relative_to(paths.campaign)
    original_run.relative_to(paths.campaign)
    if not entry.is_file():
        raise FileNotFoundError(entry)
    manifest = read_json(original_run / "continuation_manifest.json")
    if manifest is None:
        raise FileNotFoundError(original_run / "continuation_manifest.json")
    if not sys.flags.dont_write_bytecode:
        raise RuntimeError("Run the gate with python -B so no bytecode is written into the campaign")
    for name in ("numpy", "numba", paths.controller_module.split(".")[0]):
        if name in sys.modules:
            raise RuntimeError(f"{name} is already imported; the entry must import it first")
    if any(p.exists() for p in (paths.mirror / "r" / run_id, paths.reports / f"{run_id}.json",
                                paths.reports.parent / "capture" / run_id)):
        raise FileExistsError(f"Run id already used: {run_id}")
    return entry, original_run, manifest


def run_entry(paths: GatePaths, run_id: str, entry: Path, entry_args: list[str], gate: AttemptGate,
              output: Path) -> dict:
    """Execute the entry module's main() with ROOT redirected; never raises."""
    finder = AfterImport(paths.controller_module, gate.patch_controller)
    saved_argv, saved_path = sys.argv[:], sys.path[:]
    result: dict = {"return_code": None, "exception": None}
    sys.meta_path.insert(0, finder)
    # `python entry.py` puts the entry directory first; under -P/-I nothing is replaced.
    if getattr(sys.flags, "safe_path", False):
        sys.path.insert(0, str(entry.parent))
    else:
        sys.path[0] = str(entry.parent)
    try:
        if getattr(gate.capture, "wet_enabled", False):
            gate.capture.start()
        # dill pickles the entry's lambdas with a reference to this module name.
        name = "batch_a_entry_" + run_id.replace("-", "_")
        spec = importlib.util.spec_from_file_location(name, entry)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if Path(module.ROOT).resolve() != paths.campaign:
            raise RuntimeError(f"Entry ROOT is not the campaign root: {module.ROOT}")
        module.ROOT = paths.mirror
        sys.argv = [str(entry), *entry_args, "--output", str(output)]
        result["main_started_s"] = time.perf_counter() - gate.clock
        result["return_code"] = module.main()
    except SystemExit as error:
        result["return_code"] = error.code
    except BaseException as error:
        result["exception"] = {"type": type(error).__name__, "message": str(error),
                               "traceback": traceback.format_exc()}
    finally:
        result["main_finished_s"] = time.perf_counter() - gate.clock
        sys.argv = saved_argv
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        gate.restore_controller()
        if getattr(gate.capture, "wet_enabled", False):
            try:
                gate.capture.stop()
            except RuntimeError as error:
                result["exception"] = {"type": type(error).__name__, "message": str(error)}
    result["sys_path_added"] = [p for p in sys.path if p not in saved_path]
    sys.path[:] = saved_path
    result["controller_patched"] = finder.fired and gate.owner is not None
    return result


def original_first_step(original_run: Path, manifest: dict) -> dict:
    """Old time and step that the original run's attempt 1 received at the gate's call layer.

    The gate wraps every entry hook, so it sees the step before ActualAttemptLimit caps it
    (`native_proposed_dt_s`); entries without that hook log the same value as the balanced
    ladder's `proposed_dt_s`.
    """
    t0 = float(manifest["checkpoint_time_s"])
    limit = read_json(original_run / "actual_step_limit.json") or {}
    events = [e for e in limit.get("events") or [] if e.get("old_time_s") == t0]
    if events:
        return {"old_time_s": t0, "dt_s": events[0].get("native_proposed_dt_s"), "source": "actual_step_limit"}
    path = original_run / "patch_evidence/balanced_time_steps/balanced_time_steps.jsonl"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {"old_time_s": t0, "dt_s": None, "source": "missing"}
    for line in lines:
        try:
            row = json.loads(line.strip("\x00 "))
        except json.JSONDecodeError:
            continue
        if row.get("previous_time_s") == t0:
            return {"old_time_s": t0, "dt_s": row.get("proposed_dt_s"), "source": "balanced_time_steps"}
    return {"old_time_s": t0, "dt_s": None, "source": "missing"}


def spool_summary(output: Path) -> dict | None:
    mapping = read_json(output / "patch_evidence/ssd_spool.json")
    if mapping is None:
        return None
    receipt = read_json(output / "patch_evidence/ssd_spool_sync.json") or {}
    return {"sync_finished": mapping.get("sync_finished") is True, "stage": mapping.get("SSD_stage"),
            "file_count": receipt.get("file_count"), "bytes": receipt.get("bytes")}


def run_gate(paths: GatePaths, run_id: str, entry: Path, entry_args: list[str], original_run: Path,
             max_attempts: int = 1, first_dt_base: float = 1.0, first_dt_power: int = 0,
             capture_supply: int = 0, capture_module: str | None = None,
             capture_wet: bool = False) -> dict:
    """Run one entry through the gate and write <reports>/<run_id>.json.

    capture_supply > 0 saves up to that many supply-check systems to <reports>/../capture/<run_id>/.
    """
    report_path = paths.reports / f"{run_id}.json"
    report = {"run_id": run_id, "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "entry": str(entry), "entry_args": entry_args, "original_run": str(original_run),
              "max_attempts": max_attempts, "first_dt_base": first_dt_base, "first_dt_power": first_dt_power,
              "capture_supply": capture_supply}
    try:
        if first_dt_base == 0.8 and first_dt_power > 11:
            raise ValueError("native retries above 11 use larger steps; base 0.8 needs power <= 11")
        factor = first_dt_base ** first_dt_power
        capture = None
        if capture_wet:
            manifest = read_json(Path(original_run) / "continuation_manifest.json") or {}
            if manifest.get("mode") != "equal_volume_two_rate_continuation_v27" or capture_supply <= 0:
                raise ValueError("Wet capture requires v27 mode and a positive capture limit")
        if capture_supply:
            from supply_capture import SUPPLY_MODULE, SupplyCapture
            capture_type = SupplyCapture
            if capture_wet:
                from wet_supply_capture import WetSupplyCapture
                capture_type = WetSupplyCapture
            capture = capture_type(paths.reports.parent / "capture" / run_id, capture_supply,
                                   capture_module or SUPPLY_MODULE)
        gate = AttemptGate(max_attempts, factor, capture)
        entry, original_run, original_manifest = preflight(paths, run_id, entry, original_run)
        mirror_before = check_mirror(paths)
        paths.reports.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf-8"):  # atomic reservation of the run id
            pass
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        report.update(status="preflight_failed", passed=False,
                      preflight_error={"type": type(error).__name__, "message": str(error)})
        if not report_path.exists():
            write_json(report_path, report)
        return report
    output = paths.mirror / "r" / run_id
    report.update(entry=str(entry), original_run=str(original_run), output=str(output),
                  first_dt_factor=factor, first_dt_factor_hex=factor.hex())
    write_json(report_path, report)
    watched = {"original_run": original_run, **{f"watch_{i}": path for i, path in enumerate(paths.watch)}}
    source = Path(original_manifest.get("source") or "")
    if original_manifest.get("source") and source.is_dir():
        watched["source"] = source
    before = {key: fingerprint(path) for key, path in watched.items()}

    result = run_entry(paths, run_id, entry, entry_args, gate, output)
    report.update(attempts=gate.attempts, stopped_by_gate=gate.stopped, entry_result=result)
    try:
        evaluate(paths, report, gate, result, output, original_run, original_manifest, mirror_before,
                 watched, before, max_attempts)
    except Exception as error:  # noqa: BLE001 - the report must never stay at "running"
        report.update(status="finished", passed=False, finished_utc=datetime.now(timezone.utc).isoformat(),
                      evaluation_error={"type": type(error).__name__, "message": str(error),
                                        "traceback": traceback.format_exc()})
    write_json(report_path, report)
    return report


def evaluate(paths: GatePaths, report: dict, gate: AttemptGate, result: dict, output: Path, original_run: Path,
             original_manifest: dict, mirror_before: dict, watched: dict, before: dict, max_attempts: int) -> None:
    failure = read_json(output / "failure.json")
    execution = read_json(output / "execution.json")
    try:
        mirror_unchanged = check_mirror(paths) == mirror_before
    except (RuntimeError, OSError):
        mirror_unchanged = False
    unchanged = {}
    for key, path in watched.items():
        try:
            unchanged[key] = fingerprint(path) == before[key]
        except OSError:
            unchanged[key] = False
    spool = spool_summary(output)
    parity = manifest_parity(original_manifest, read_json(output / "continuation_manifest.json"), paths)
    expected = original_first_step(original_run, original_manifest) if paths.campaign_evidence else None
    first = gate.attempts[0] if gate.attempts else None
    checks = {
        "controller_patched_once": result["controller_patched"] and gate.runs == 1,
        "attempts_within_limit": 1 <= len(gate.attempts) <= max_attempts,
        "entry_raised_nothing": result["exception"] is None,
        "only_gate_stop_failure": (failure is None) if not gate.stopped else
                                  (isinstance(failure, dict) and failure.get("type") == "GateStop"),
        "entry_sources_unchanged": bool(execution) and execution.get("sources_unchanged") is True,
        "mirror_unchanged": mirror_unchanged,
        "watched_trees_unchanged": all(unchanged.values()),
        "manifest_parity": parity["matches"],
        "evidence_synced": (spool is not None and spool["sync_finished"]) if paths.campaign_evidence else
                           (spool is None or spool["sync_finished"]),
    }
    if expected is not None:
        # The same launch must hand attempt 1 the same old time and step, bit for bit.
        checks["first_attempt_matches_original"] = (
            first is not None and isinstance(expected["dt_s"], float)
            and first["old_time_s"] == expected["old_time_s"] and first["proposed_dt_s"] == expected["dt_s"])
    if gate.capture is not None:
        checks["supply_capture_clean"] = gate.capture.owner is not None and gate.capture.errors == 0
        report["supply_capture"] = {"directory": str(gate.capture.directory), "rows": gate.capture.rows,
                                    "saved": gate.capture.saved, "errors": gate.capture.errors}
    report.update(
        status="finished", finished_utc=datetime.now(timezone.utc).isoformat(), passed=all(checks.values()),
        checks=checks, unchanged={key: [str(watched[key]), value] for key, value in unchanged.items()},
        failure=failure, execution=execution, manifest_parity=parity, spool=spool,
        original_first_step=expected, environment=environment(),
        timing={"setup_wall_s": None if first is None else first["started_s"] - result.get("main_started_s", 0.),
                "first_attempt_wall_s": None if first is None else first.get("wall_s"),
                "main_wall_s": result["main_finished_s"] - result.get("main_started_s", result["main_finished_s"])})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mirror", help="Create or verify the mirror root once, before any gate run")
    run = commands.add_parser("run", help="Run one continuation entry through the gate")
    run.add_argument("--run-id", required=True)
    run.add_argument("--entry", type=Path, required=True)
    run.add_argument("--entry-args-json", required=True, help="JSON list of entry arguments, without --output")
    run.add_argument("--original-run", type=Path, required=True, help="Campaign run whose start is replayed")
    run.add_argument("--max-attempts", type=int, default=1)
    run.add_argument("--first-dt-base", type=float, default=1.0)
    run.add_argument("--first-dt-power", type=int, default=0)
    run.add_argument("--capture-supply", type=int, default=0,
                     help="Save up to this many supply-check systems (0 = off)")
    run.add_argument("--capture-wet", action="store_true")
    args = parser.parse_args()
    paths = GatePaths.default(args.batch_dir)
    if args.command == "mirror":
        digests = prepare_mirror(paths)
        print(json.dumps({"mirror": str(paths.mirror), "files": len(digests)}, ensure_ascii=False))
        return 0
    entry_args = json.loads(args.entry_args_json)
    if not isinstance(entry_args, list) or not all(isinstance(a, str) for a in entry_args) or "--output" in entry_args:
        raise ValueError("--entry-args-json must be a JSON list of strings without --output")
    report = run_gate(paths, args.run_id, args.entry, entry_args, args.original_run,
                      args.max_attempts, args.first_dt_base, args.first_dt_power, args.capture_supply,
                      capture_wet=args.capture_wet)
    print(json.dumps({"run_id": args.run_id, "status": report["status"], "passed": report.get("passed")}), flush=True)
    return 0 if report.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
