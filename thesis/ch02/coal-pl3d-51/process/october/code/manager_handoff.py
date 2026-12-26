"""Explicit single-controller suspend/handoff; never signal a PDE process tree.

Default is read-only inspection. --prepare --output ... is a root-operated
action: suspend only the verified old manager, observe all native PDEs, freeze
state/campaign/lock bytes, and produce handoff.json for the replacement manager.
The old manager is deliberately left suspended. No automatic termination occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid
import sys
from unittest import mock

import psutil

import finish_pipeline as base

sys.modules.setdefault("manager_handoff", sys.modules[__name__])

ROOT = Path(__file__).resolve().parents[1]
STATE = "verification/pipeline120_status.json"
LOCK = "verification/duration120_pipeline.lock"
ARCHIVE = "code/versions/run_duration120_pipeline_cbf6fe842aaa.py"
SOURCE_SHA = "cbf6fe842aaa81dc7531ba00a4b01b79b71514c483cda345da3f6303f957b713"
SOURCE_36_SHA = "36fe139b14a8629dc6eb1cf019b34a205b97de338c5b486f9be0642f9a900ff8"
SOURCE_ARCHIVES = {
    SOURCE_SHA: ARCHIVE,
    SOURCE_36_SHA: "code/versions/run_duration120_pipeline_36fe139b14a8.py",
}
MANAGER = "code/run_duration120_pipeline.py"


class TransactionClaim:
    """Serialize prepare, claim, commit, rollback and resume against each other."""
    def __init__(self, root: Path, token: str | None = None):
        self.path = root / "verification/duration120_takeover.claim"
        self.token = token or uuid.uuid4().hex

    def __enter__(self):
        with self.path.open("x", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "created": psutil.Process().create_time(), "token": self.token}, handle)
        return self

    def __exit__(self, *_):
        if self.path.exists() and read(self.path).get("token") == self.token:
            self.path.unlink()


def atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def stable_bytes(path: Path) -> bytes:
    for attempt in range(5):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return data
        time.sleep(.1)
    raise RuntimeError("File is still changing: " + str(path))


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read(path: Path) -> dict:
    return json.loads(stable_bytes(path).decode("utf-8-sig"))


def argument(cmd: list[str], key: str) -> str | None:
    try:
        return cmd[cmd.index(key) + 1]
    except (ValueError, IndexError):
        return None


def same_path(left: str | Path, right: Path) -> bool:
    return os.path.normcase(os.path.abspath(str(left))) == os.path.normcase(str(right.resolve()))


def manager_identity(root: Path, pid: int, created: float, process_provider=psutil.Process):
    proc = process_provider(pid)
    if abs(proc.create_time() - created) > .01:
        raise RuntimeError("Source PID creation time differs; possible PID reuse")
    cwd = Path(proc.cwd())
    scripts = [(cwd / x).resolve() if not Path(x).is_absolute() else Path(x).resolve()
               for x in proc.cmdline() if x.lower().endswith(".py")]
    if (root / MANAGER).resolve() not in scripts:
        raise RuntimeError("PID is not this delivery's 120 s controller")
    return proc


def native_pdes(root: Path) -> list[dict]:
    rows = []
    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            if "python" not in (proc.info.get("name") or "").lower():
                continue
            cmd = proc.info.get("cmdline") or []
            value = argument(cmd, "--child-directory")
            if not value:
                continue
            run = Path(value).resolve()
            if not run.is_relative_to(root):
                continue
            cpu = proc.cpu_times()
            rows.append({"pid": proc.pid, "create_time": proc.create_time(), "run_directory": run.relative_to(root).as_posix(),
                         "command": cmd, "status": proc.status(), "cpu_user_s": cpu.user, "cpu_system_s": cpu.system})
        except psutil.NoSuchProcess:
            continue
    return sorted(rows, key=lambda x:x["run_directory"])


def source_info(root: Path, source_pid: int | None) -> dict:
    state = read(root / STATE)
    lock = read(root / LOCK)
    pid = source_pid or int(state["pid"])
    if pid != state.get("pid") or pid != lock.get("pid"):
        raise RuntimeError("Source PID differs between state, lock and requested source")
    created = float(lock["created"])
    if abs(created - float(state.get("process_created", created))) > .01:
        raise RuntimeError("State and lock creation times differ")
    proc = manager_identity(root, pid, created)
    source_sha = state.get("script_sha256")
    archive = SOURCE_ARCHIVES.get(source_sha)
    if state.get("mode") != "watch120" or not archive:
        raise RuntimeError("Source is not an explicitly whitelisted archived controller")
    if base.digest(root / archive) != source_sha:
        raise RuntimeError("Archived original controller bytes differ")
    return {"pid": pid, "create_time": created, "lock_token": lock["token"], "status": proc.status(),
            "command": proc.cmdline(), "source_script_sha256": source_sha, "archived_source": archive,
            "source_state": state, "source_lock": lock, "native_PDEs": native_pdes(root)}


def _prepare(root: Path, output: Path, source_pid: int | None, max_pde: int, observe: float) -> dict:
    if not base.host_process_visibility():
        raise RuntimeError("Handoff requires host process visibility")
    output = base.inside(root, output)
    if output.exists():
        raise FileExistsError("Use a fresh handoff output directory")
    before = source_info(root, source_pid)
    proc = manager_identity(root, before["pid"], before["create_time"])
    output.mkdir(parents=True)
    intent = {"schema_version": 1, "status": "preparing", "source_pid": before["pid"],
              "source_create_time": before["create_time"], "started_utc": base.utc(),
              "only_source_manager_may_be_suspended": True, "PDE_stop_requested": False}
    base.atomic(output / "intent.json", intent)
    # psutil on Windows calls proc_suspend_or_resume(pid), suspending only this
    # PID's threads. No children(), terminate(), kill(), taskkill or CtrlC call.
    try:
        if proc.status() != psutil.STATUS_STOPPED:
            proc.suspend()
        deadline = time.monotonic() + 5
        while proc.status() != psutil.STATUS_STOPPED:
            if time.monotonic() > deadline:
                raise RuntimeError("Old controller did not enter STOPPED state")
            time.sleep(.1)
        # Snapshot only after the old writer has stopped. Existing reservation
        # transactions are recovered by the replacement's original recovery code.
        blobs = {"state": stable_bytes(root / STATE), "campaign": stable_bytes(root / "campaign.json"),
                 "lock": stable_bytes(root / LOCK)}
        state, lock = json.loads(blobs["state"]), json.loads(blobs["lock"])
        if state.get("pid") != before["pid"] or lock.get("token") != before["lock_token"]:
            raise RuntimeError("Source identity/lock changed before suspension")
        for key, name in (("state", "pipeline120_status.before.json"), ("campaign", "campaign.before.json"), ("lock", "source_lock.before.json")):
            with (output / name).open("xb") as handle:
                handle.write(blobs[key])
        document = {"schema_version": 1, "status": "suspended_observing", "created_utc": base.utc(), "root": str(root),
            "source_pid": before["pid"], "source_create_time": before["create_time"], "source_lock_token": before["lock_token"],
            "source_command": before["command"], "source_script_sha256": before["source_script_sha256"], "archived_source": before["archived_source"],
            "receiver_script_sha256": base.digest(root / MANAGER), "helper_sha256": base.digest(Path(__file__)),
            "max_pde": max_pde, "source_state_sha256": sha_bytes(blobs["state"]), "campaign_sha256": sha_bytes(blobs["campaign"]),
            "source_lock_sha256": sha_bytes(blobs["lock"]), "frozen_scope_sha256": base.canonical(state["frozen_scope"]),
            "owned_attempts_sha256": base.canonical(state.get("owned_attempts", {})),
            "snapshots": {"state": "pipeline120_status.before.json", "campaign": "campaign.before.json", "lock": "source_lock.before.json"},
            "source_manager_status": proc.status(), "source_manager_only_suspended": True, "source_left_suspended": True,
            "native_PDE_count_before": len(before["native_PDEs"]), "native_PDEs_before": before["native_PDEs"],
            "native_PDE_continuity": [], "all_native_PDEs_continued": False,
            "PDE_stop_requested": False, "original_run_or_config_modified": False,
            "cleanup_policy": "Keep old manager suspended. Do not terminate its process tree; cleanup only after all original child jobs naturally exit."}
        # This non-ready record also supplies an exact, guarded rollback CLI if
        # the subsequent continuity observation is inconclusive.
        base.atomic(output / "handoff.json", document)
        time.sleep(observe)
        continuity = []
        for item in before["native_PDEs"]:
            row = {**item}
            try:
                child = psutil.Process(item["pid"])
                same = abs(child.create_time() - item["create_time"]) < .01
                cpu = child.cpu_times()
                row.update(alive_same_PID=same, after_status=child.status(), after_cpu_user_s=cpu.user,
                           after_cpu_system_s=cpu.system, cpu_delta_s=(cpu.user + cpu.system - item["cpu_user_s"] - item["cpu_system_s"]))
                row["continued_without_suspension"] = bool(same and row["after_status"] != psutil.STATUS_STOPPED and row["cpu_delta_s"] > 0)
            except psutil.NoSuchProcess:
                row.update(alive_same_PID=False, continued_without_suspension=False,
                           note="PID exited during observation; inspect original execution before retrying handoff")
            continuity.append(row)
        if proc.status() != psutil.STATUS_STOPPED or not all(x["continued_without_suspension"] for x in continuity):
            document.update(status="observation_failed", native_PDE_continuity=continuity)
            base.atomic(output / "handoff.json", document)
            base.atomic(output / "observation_failed.json", {**intent, "status": "inspection_required", "native_PDE_continuity": continuity,
                        "source_left_suspended": True, "source_lock_unchanged": base.digest(root / LOCK) == sha_bytes(blobs["lock"])})
            raise RuntimeError("PDE continuity observation was not conclusive; old manager remains suspended. Inspect evidence or use --resume-source before a new attempt.")
        if stable_bytes(root / STATE) != blobs["state"] or stable_bytes(root / "campaign.json") != blobs["campaign"] or stable_bytes(root / LOCK) != blobs["lock"]:
            raise RuntimeError("Control state/campaign/lock changed while the old writer was suspended")
        document.update(status="ready_for_takeover", native_PDE_continuity=continuity,
                        all_native_PDEs_continued=all(x["continued_without_suspension"] for x in continuity))
        base.atomic(output / "handoff.json", document)
        return document
    except BaseException as error:
        # No receiver can race this rollback: prepare holds TransactionClaim.
        # Only the original lock owner is resumed, without changing its state.
        abort = {"status": "prepare_abort_guard_check", "source_pid": before["pid"],
                 "source_create_time": before["create_time"], "error": str(error),
                 "PDE_stop_requested": False, "created_utc": base.utc()}
        try:
            current = read(root / LOCK)
            current_state = read(root / STATE)
            source = manager_identity(root, before["pid"], before["create_time"])
            if (current.get("pid") != before["pid"] or current.get("token") != before["lock_token"]
                    or abs(float(current["created"]) - before["create_time"]) > .01
                    or current_state.get("pid") != before["pid"] or (output / "receiver_receipt.json").exists()):
                raise RuntimeError("Source lock/state changed; automatic resume forbidden")
            base.atomic(output / "prepare_abort.json", abort)
            if source.status() == psutil.STATUS_STOPPED:
                source.resume()
            abort.update(status="prepare_aborted_source_restored", source_status=source.status(),
                         source_resumed=True, source_lock_unchanged=True, finished_utc=base.utc())
            base.atomic(output / "prepare_abort.json", abort)
        except BaseException as rollback_error:
            abort.update(status="prepare_abort_needs_inspection", rollback_error=str(rollback_error), source_resumed=False)
            base.atomic(output / "prepare_abort.json", abort)
        raise


def prepare(root: Path, output: Path, source_pid: int | None, max_pde: int, observe: float) -> dict:
    with TransactionClaim(root):
        return _prepare(root, output, source_pid, max_pde, observe)


def validate_handoff(root: Path, path: Path, max_pde: int, process_provider=psutil.Process, *, for_resume=False) -> dict:
    path = base.inside(root, path)
    doc = read(path)
    valid_status = {"ready_for_takeover", "suspended_observing", "observation_failed"} if for_resume else {"ready_for_takeover"}
    if (doc.get("schema_version") != 1 or doc.get("status") not in valid_status
        or Path(doc.get("root", "")).resolve() != root or doc.get("max_pde") != max_pde
        or doc.get("source_script_sha256") not in SOURCE_ARCHIVES or doc.get("source_manager_only_suspended") is not True
        or doc.get("source_left_suspended") is not True or (not for_resume and doc.get("all_native_PDEs_continued") is not True)
        or doc.get("PDE_stop_requested") is not False or doc.get("original_run_or_config_modified") is not False):
        raise RuntimeError("Invalid handoff scope, requested cap or continuity proof")
    source_sha = doc["source_script_sha256"]
    archive = SOURCE_ARCHIVES[source_sha]
    if doc.get("archived_source") != archive or base.digest(root / archive) != source_sha or base.digest(root / MANAGER) != doc["receiver_script_sha256"]:
        raise RuntimeError("Archived source or prepared receiver code changed")
    state, lock = read(root / STATE), read(root / LOCK)
    for current, digest_key, snapshot_key in ((root / STATE, "source_state_sha256", "state"),
        (root / "campaign.json", "campaign_sha256", "campaign"), (root / LOCK, "source_lock_sha256", "lock")):
        snapshot = base.inside(path.parent, doc["snapshots"][snapshot_key])
        if base.digest(current) != doc[digest_key] or base.digest(snapshot) != doc[digest_key]:
            raise RuntimeError("Handoff current/snapshot hash differs: " + str(current))
    if (state.get("pid") != doc["source_pid"] or state.get("script_sha256") != source_sha or lock.get("pid") != doc["source_pid"]
        or lock.get("token") != doc["source_lock_token"] or abs(float(lock["created"]) - doc["source_create_time"]) > .01
        or base.canonical(state.get("frozen_scope")) != doc["frozen_scope_sha256"]
        or base.canonical(state.get("owned_attempts", {})) != doc["owned_attempts_sha256"]):
        raise RuntimeError("Source identity, lock token, scope or owned attempts differ")
    source = manager_identity(root, doc["source_pid"], doc["source_create_time"], process_provider)
    if source.status() != psutil.STATUS_STOPPED:
        raise RuntimeError("Old controller must still be STOPPED; two active writers are forbidden")
    return doc


def _rollback_receiver_locked(root: Path, path: Path, token: str, reason: str, process_provider=psutil.Process) -> dict:
    """Rollback only this receiver, before any scheduler tick was permitted."""
    doc = read(path)
    owner = read(root / LOCK)
    state = read(root / STATE)
    source = manager_identity(root, doc["source_pid"], doc["source_create_time"], process_provider)
    if (owner.get("token") != token or owner.get("pid") != os.getpid()
            or abs(float(owner["created"]) - psutil.Process().create_time()) > .01
            or source.status() != psutil.STATUS_STOPPED
            or base.digest(root / "campaign.json") != doc["campaign_sha256"]
            or base.canonical(state.get("owned_attempts", {})) != doc["owned_attempts_sha256"]
            or base.canonical(state.get("frozen_scope")) != doc["frozen_scope_sha256"]
            or state.get("pid") not in {doc["source_pid"], os.getpid()}):
        raise RuntimeError("Receiver rollback CAS identity/state check failed; source remains suspended")
    receipt_path = path.parent / "receiver_receipt.json"
    if receipt_path.exists() and read(receipt_path).get("receiver", {}).get("token") != token:
        raise RuntimeError("Different receiver receipt exists; source resume forbidden")
    original_state = base.inside(path.parent, doc["snapshots"]["state"])
    original_lock = base.inside(path.parent, doc["snapshots"]["lock"])
    if base.digest(original_state) != doc["source_state_sha256"] or base.digest(original_lock) != doc["source_lock_sha256"]:
        raise RuntimeError("Rollback snapshot bytes differ")
    result = {"status": "receiver_abort_restoring", "source_pid": doc["source_pid"],
              "receiver_pid": os.getpid(), "receiver_token": token, "reason": reason,
              "PDE_stop_requested": False, "started_utc": base.utc()}
    base.atomic(path.parent / "receiver_abort.json", result)
    atomic_bytes(root / STATE, original_state.read_bytes())
    atomic_bytes(root / LOCK, original_lock.read_bytes())
    receipt_path.unlink(missing_ok=True)
    source.resume()
    result.update(status="receiver_aborted_source_restored", source_resumed=True,
                  source_status=source.status(), original_state_and_lock_byte_restored=True, finished_utc=base.utc())
    base.atomic(path.parent / "receiver_abort.json", result)
    return result


def rollback_receiver(root: Path, path: Path, token: str, reason: str) -> dict:
    with TransactionClaim(root):
        return _rollback_receiver_locked(root, path, token, reason)


def claim_handoff(root: Path, path: Path, max_pde: int, token: str, process_provider=psutil.Process) -> dict:
    # An exclusive short-lived claim closes the validate->replace race between
    # two prospective receivers; the normal manager lock then guards the run.
    with TransactionClaim(root, token):
        doc = validate_handoff(root, path, max_pde, process_provider)
        receipt_path = path.parent / "receiver_receipt.json"
        if receipt_path.exists():
            raise RuntimeError("This handoff already has a receiver receipt")
        owner = {"pid": os.getpid(), "created": psutil.Process().create_time(), "token": token,
                 "handoff_file": str(path), "source_pid": doc["source_pid"]}
        receipt = {"schema_version": 1, "status": "receiver_lock_claimed", "claimed_utc": base.utc(),
                   "handoff_file": str(path), "handoff_sha256": base.digest(path), "source_pid": doc["source_pid"],
                   "source_create_time": doc["source_create_time"], "source_lock_token": doc["source_lock_token"],
                   "source_state_sha256": doc["source_state_sha256"], "campaign_sha256": doc["campaign_sha256"],
                   "owned_attempts_sha256": doc["owned_attempts_sha256"], "frozen_scope_sha256": doc["frozen_scope_sha256"],
                   "new_max_pde": max_pde, "receiver": owner, "source_left_suspended": True,
                   "native_PDE_continuity": doc["native_PDE_continuity"], "PDE_stop_requested": False}
        replaced = False
        try:
            base.atomic(root / LOCK, owner)
            replaced = True
            base.atomic(receipt_path, receipt)
            return receipt
        except BaseException as error:
            # Include the rare replace-then-error case from a filesystem writer.
            if replaced or read(root / LOCK).get("token") == token:
                _rollback_receiver_locked(root, path, token, str(error), process_provider)
            raise


def commit_receiver(root: Path, path: Path, token: str) -> dict:
    with TransactionClaim(root):
        doc, owner, state = read(path), read(root / LOCK), read(root / STATE)
        receipt_path = path.parent / "receiver_receipt.json"
        receipt = read(receipt_path)
        source = manager_identity(root, doc["source_pid"], doc["source_create_time"])
        if (owner.get("token") != token or owner.get("pid") != os.getpid()
                or state.get("pid") != os.getpid() or receipt.get("receiver", {}).get("token") != token
                or receipt.get("status") != "receiver_lock_claimed" or source.status() != psutil.STATUS_STOPPED
                or base.canonical(state.get("owned_attempts", {})) != doc["owned_attempts_sha256"]
                or base.canonical(state.get("frozen_scope")) != doc["frozen_scope_sha256"]
                or base.digest(root / "campaign.json") != doc["campaign_sha256"]):
            raise RuntimeError("Receiver-ready CAS failed; no scheduler tick has been authorized")
        receipt.update(status="receiver_ready", ready_utc=base.utc(), receiver_initialized_state_sha256=base.digest(root / STATE))
        base.atomic(receipt_path, receipt)
        return receipt


def resume_source(root: Path, path: Path) -> dict:
    with TransactionClaim(root):
        doc = read(path)
        if (path.parent / "receiver_receipt.json").exists():
            raise RuntimeError("A receiver claimed this handoff. Do not resume the old writer")
        validate_handoff(root, path, int(doc["max_pde"]), for_resume=True)
        source = manager_identity(root, doc["source_pid"], doc["source_create_time"])
        source.resume()
        result = {"source_pid": source.pid, "resumed_utc": base.utc(), "status": source.status(),
                  "PDE_stop_requested": False, "receiver_started": False}
        base.atomic(path.parent / "source_resumed.json", result)
        return result


def self_test(root: Path) -> dict:
    checks = {}
    parent = root / "verification"
    with tempfile.TemporaryDirectory(prefix="handoff_qa_", dir=parent) as temporary:
        fixture = Path(temporary).resolve()
        if not fixture.is_relative_to(parent.resolve()):
            raise RuntimeError("QA cleanup path escaped workspace")
        (fixture / "code/versions").mkdir(parents=True)
        (fixture / ARCHIVE).write_bytes((root / ARCHIVE).read_bytes())
        (fixture / SOURCE_ARCHIVES[SOURCE_36_SHA]).write_bytes((root / SOURCE_ARCHIVES[SOURCE_36_SHA]).read_bytes())
        (fixture / MANAGER).write_bytes(b"# isolated receiver fixture: never executed\n")
        folder = fixture / "verification/handoffs/fixture"
        folder.mkdir(parents=True)
        source_lock = {"pid": 999999, "created": 123.5, "token": "original_lock_token"}
        state = {"pid": 999999, "mode": "watch120", "script_sha256": SOURCE_SHA, "frozen_scope": {"fixture": True},
                 "owned_attempts": {"z1950": [{"phase": "launched", "run_directory": "existing"}]}}
        base.atomic(fixture / STATE, state); base.atomic(fixture / LOCK, source_lock)
        base.atomic(fixture / "campaign.json", {"fixture": True})
        snapshots = {"state": "state.json", "lock": "lock.json", "campaign": "campaign.json"}
        for name, source in (("state", fixture / STATE), ("lock", fixture / LOCK), ("campaign", fixture / "campaign.json")):
            (folder / snapshots[name]).write_bytes(source.read_bytes())
        doc = {"schema_version": 1, "status": "ready_for_takeover", "root": str(fixture), "max_pde": 16,
            "source_script_sha256": SOURCE_SHA, "archived_source": ARCHIVE, "receiver_script_sha256": base.digest(fixture / MANAGER),
            "source_manager_only_suspended": True, "source_left_suspended": True, "all_native_PDEs_continued": True,
            "PDE_stop_requested": False, "original_run_or_config_modified": False,
            "source_state_sha256": base.digest(fixture / STATE), "source_lock_sha256": base.digest(fixture / LOCK),
            "campaign_sha256": base.digest(fixture / "campaign.json"), "snapshots": snapshots,
            "source_pid": 999999, "source_create_time": 123.5, "source_lock_token": "original_lock_token",
            "owned_attempts_sha256": base.canonical(state["owned_attempts"]), "frozen_scope_sha256": base.canonical(state["frozen_scope"]),
            "native_PDE_continuity": []}
        path = folder / "handoff.json"; base.atomic(path, doc)
        class FakeSource:
            pid = 999999
            def __init__(self, *, created=123.5, status=psutil.STATUS_STOPPED):
                self.created, self.state, self.resume_calls, self.suspend_calls = created, status, 0, 0
            def create_time(self): return self.created
            def cwd(self): return str(fixture)
            def cmdline(self): return ["python", str(fixture / MANAGER)]
            def status(self): return self.state
            def suspend(self): self.suspend_calls += 1; self.state = psutil.STATUS_STOPPED
            def resume(self): self.resume_calls += 1; self.state = psutil.STATUS_RUNNING
        source = FakeSource()
        provider = lambda pid: source
        checks["exact_suspended_source_and_snapshots_accepted"] = bool(validate_handoff(fixture, path, 16, provider))
        # New supported source version, same transaction protocol and budgets.
        original_state_bytes, original_doc_bytes = (fixture / STATE).read_bytes(), path.read_bytes()
        original_snapshot_bytes = (folder / snapshots["state"]).read_bytes()
        base.atomic(fixture / STATE, {**state, "script_sha256": SOURCE_36_SHA})
        (folder / snapshots["state"]).write_bytes((fixture / STATE).read_bytes())
        base.atomic(path, {**doc, "source_script_sha256": SOURCE_36_SHA,
            "archived_source": SOURCE_ARCHIVES[SOURCE_36_SHA], "max_pde": 20,
            "source_state_sha256": base.digest(fixture / STATE)})
        checks["archived_36fe_source_to20_handoff_accepted"] = bool(validate_handoff(fixture, path, 20, provider))
        (fixture / STATE).write_bytes(original_state_bytes)
        (folder / snapshots["state"]).write_bytes(original_snapshot_bytes)
        path.write_bytes(original_doc_bytes)
        for label, cap, proc in (("wrong_cap_refused", 15, provider),
            ("PID_reuse_refused", 16, lambda pid: FakeSource(created=456.)),
            ("running_old_writer_refused", 16, lambda pid: FakeSource(status=psutil.STATUS_RUNNING))):
            try:
                validate_handoff(fixture, path, cap, proc); checks[label] = False
            except RuntimeError:
                checks[label] = True
        old_state = (fixture / STATE).read_bytes()
        base.atomic(fixture / STATE, {**state, "owned_attempts": {}})
        try:
            validate_handoff(fixture, path, 16, provider); checks["changed_reservations_refused"] = False
        except RuntimeError:
            checks["changed_reservations_refused"] = True
        (fixture / STATE).write_bytes(old_state)
        receipt = claim_handoff(fixture, path, 16, "new_receiver_token", provider)
        checks["same_owned_attempts_carried_by_receipt"] = receipt["owned_attempts_sha256"] == base.canonical(state["owned_attempts"])
        checks["new_lock_has_receiver_identity_and_token"] = read(fixture / LOCK)["token"] == "new_receiver_token"
        checks["old_state_not_rewritten_by_claim"] = (fixture / STATE).read_bytes() == old_state
        try:
            claim_handoff(fixture, path, 16, "second_receiver", provider); checks["second_receiver_refused"] = False
        except RuntimeError:
            checks["second_receiver_refused"] = True
        checks["short_claim_released"] = not (fixture / "verification/duration120_takeover.claim").exists()
        # Exact CAS rollback after successful lock claim but before receiver ready.
        with TransactionClaim(fixture):
            _rollback_receiver_locked(fixture, path, "new_receiver_token", "injected before-ready initialization failure", provider)
        checks["unready_receiver_rollback_restores_old_lock_state_and_source"] = (
            source.state == psutil.STATUS_RUNNING and (fixture / STATE).read_bytes() == old_state
            and base.digest(fixture / LOCK) == doc["source_lock_sha256"] and not (folder / "receiver_receipt.json").exists())
        source.state = psutil.STATUS_STOPPED
        actual_atomic = base.atomic
        def fail_receipt(destination, value):
            if destination.name == "receiver_receipt.json":
                raise OSError("Injected receipt write failure")
            return actual_atomic(destination, value)
        with mock.patch.object(base, "atomic", side_effect=fail_receipt):
            try:
                claim_handoff(fixture, path, 16, "receipt_failure_token", provider)
                checks["receipt_failure_CAS_rolls_back"] = False
            except OSError:
                checks["receipt_failure_CAS_rolls_back"] = (source.state == psutil.STATUS_RUNNING
                    and base.digest(fixture / LOCK) == doc["source_lock_sha256"]
                    and read(folder / "receiver_abort.json").get("original_state_and_lock_byte_restored") is True)
        source.state = psutil.STATUS_STOPPED
        with TransactionClaim(fixture):
            try:
                resume_source(fixture, path); checks["resume_serialized_against_takeover"] = False
            except FileExistsError:
                checks["resume_serialized_against_takeover"] = source.state == psutil.STATUS_STOPPED
        # Exercise the real receiver Lock context's initialization-failure path.
        import run_duration120_pipeline as manager
        old_cap, manager.MAX_PDE = manager.MAX_PDE, 16
        try:
            with mock.patch.object(sys.modules[__name__], "manager_identity", return_value=source):
                try:
                    with manager.Lock(fixture, path):
                        base.atomic(fixture / STATE, {**state, "pid": os.getpid(), "status": "receiver_initializing"})
                        raise RuntimeError("Injected receiver initialization failure")
                except RuntimeError as exc:
                    checks["receiver_context_init_failure_restores_original_writer"] = (
                        "Injected receiver" in str(exc) and source.state == psutil.STATUS_RUNNING
                        and (fixture / STATE).read_bytes() == old_state
                        and base.digest(fixture / LOCK) == doc["source_lock_sha256"])
        finally:
            manager.MAX_PDE = old_cap
        source.state = psutil.STATUS_RUNNING
        source_before = {"pid": source.pid, "create_time": 123.5, "lock_token": source_lock["token"],
            "source_script_sha256": SOURCE_SHA, "archived_source": ARCHIVE,
            "command": source.cmdline(), "native_PDEs": [{"pid": 999998, "create_time": 77., "cpu_user_s": 0.,
                "cpu_system_s": 0., "run_directory": "fixture_never_executed"}]}
        module = sys.modules[__name__]
        failed_output = fixture / "verification/handoffs/observation_failure"
        with mock.patch.object(base, "host_process_visibility", return_value=True), \
             mock.patch.object(module, "source_info", return_value=source_before), \
             mock.patch.object(module, "manager_identity", return_value=source):
            try:
                prepare(fixture, failed_output, source.pid, 16, 0.)
                checks["prepare_observation_failure_resumes_only_fake_source"] = False
            except RuntimeError:
                abort = read(failed_output / "prepare_abort.json")
                checks["prepare_observation_failure_resumes_only_fake_source"] = (
                    source.state == psutil.STATUS_RUNNING and abort.get("source_resumed") is True
                    and abort.get("status") == "prepare_aborted_source_restored"
                    and base.digest(fixture / LOCK) == doc["source_lock_sha256"])
    result = {"mode": "handoff_self_test", "passed": all(checks.values()), "check_count": len(checks), "checks": checks,
              "actual_processes_suspended": 0, "PDE_launched": False, "campaign_modified": False,
              "helper_sha256": base.digest(Path(__file__)), "manager_sha256": base.digest(root / MANAGER), "created_utc": base.utc()}
    base.atomic(root / "verification/manager_handoff_self_test.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source-pid", type=int)
    parser.add_argument("--max-pde", type=int, choices=range(12, 21), default=12)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true", help="Explicitly suspend the old manager PID and prepare a handoff")
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--resume-source", type=Path, help="Rollback only an unconsumed, unchanged prepared handoff")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--observe-seconds", type=float, default=3.)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.self_test:
        result = self_test(root)
    else:
        if not base.host_process_visibility():
            parser.error("Use host process visibility for source inspection and handoff")
        if args.resume_source:
            result = resume_source(root, base.inside(root, args.resume_source))
        elif args.prepare:
            if args.output is None or not 2 <= args.observe_seconds <= 15:
                parser.error("--prepare needs a fresh --output and observation 2..15 seconds")
            result = prepare(root, args.output, args.source_pid, args.max_pde, args.observe_seconds)
        else:
            info = source_info(root, args.source_pid)
            result = {k:v for k,v in info.items() if k not in ("source_state", "source_lock")}
            result.update(mode="read_only_plan", requested_max_pde=args.max_pde, processes_suspended=0,
                          PDE_launched=False, campaign_modified=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
