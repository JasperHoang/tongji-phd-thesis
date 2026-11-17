"""Failure injection for teardown; no GPU or PDE required."""
import json
from types import SimpleNamespace

from run import finalize_adapters


def fake_adapter(name, events, failures=()):
    def action(kind):
        def execute(*args):
            events.append((name, kind))
            if kind in failures:
                raise RuntimeError(f"{name} {kind} failed")
            return {"ok": True}
        return execute
    return SimpleNamespace(report=action("report"), export=action("export"), uninstall=action("uninstall"))


def test_gpu_failures_do_not_skip_restores_or_mask_primary(tmp_path):
    events = []
    names = ["gpu_elasticity", "ehl_operator_cache", "scheduled_time_steps",
             "front_state_guard", "material_refresh_adapter"]
    adapters = [(n, fake_adapter(n, events, ("report", "uninstall") if i == 0 else ()))
                for i, n in enumerate(names)]
    original = ValueError("original solver error")
    failure, reports = finalize_adapters(tmp_path, {"name": "cuda"}, adapters, original)
    assert failure is original
    assert [n for n, action in events if action == "uninstall"] == names
    assert reports["gpu_elasticity"] is None
    saved = json.loads((tmp_path / "compute_backend.json").read_text())
    assert [e["action"] for e in saved["cleanup_errors"]] == ["report", "uninstall"]
    assert "cleanup failed" in original.__notes__[0]


def test_cleanup_error_fails_otherwise_successful_run(tmp_path):
    events = []
    metrics = {}
    failure, _ = finalize_adapters(tmp_path, metrics, [
        ("scheduled_time_steps", fake_adapter("schedule", events, ("export",))),
        ("front_state_guard", fake_adapter("guard", events))])
    assert isinstance(failure, RuntimeError)
    assert ("guard", "uninstall") in events
    assert metrics["cleanup_errors"][0]["action"] == "export"


def test_backend_export_failure_preserves_error_and_restores(tmp_path):
    events = []
    metrics = {}
    original = KeyboardInterrupt()
    failure, _ = finalize_adapters(tmp_path / "missing", metrics, [
        ("gpu_elasticity", fake_adapter("gpu", events))], original)
    assert failure is original
    assert ("gpu", "uninstall") in events
    assert metrics["cleanup_errors"][0]["adapter"] == "compute_backend"


def test_active_index_real_adapter_teardown_uses_embedded_report(tmp_path):
    from active_index_cache import install_active_index_cache
    adapter = install_active_index_cache()
    failure, reports = finalize_adapters(tmp_path, {}, [("active_index_cache", adapter)])
    assert failure is None
    assert adapter.report()["installed"] is False
    saved = json.loads((tmp_path / "compute_backend.json").read_text())
    assert saved["active_index_cache"] == reports["active_index_cache"]
    assert saved["cleanup_errors"] == []
