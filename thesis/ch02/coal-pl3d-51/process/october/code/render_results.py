"""Render saved PL3D fields without reconstructing or modifying solver states.

Usage: python code/render_results.py --root OUTPUT_ROOT
Only actual NPZ frames are plotted. Failed and incomplete cases remain visible.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import time
from typing import Any
from zipfile import BadZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np

from fracture_geometry import clip_artist_to_front


LITH_COLORS = {
    "coal": "#45464b", "mudstone": "#c5c5c0",
    "sandy_mudstone": "#c4bea9", "siltstone": "#e0d9bc",
    "fine_sandstone": "#f0e6c2", "carbonaceous_mudstone": "#888780",
    "argillaceous_parting": "#a5a199", "sandy_parting": "#c7b792",
    "limestone": "#bdd5dc", "bauxitic_mudstone": "#c7afa0",
}
STATUS_LABEL = {"completed": "目标时长数值核对完成", "partial": "部分结果", "failed": "计算失败", "pending": "待计算"}
SNAPSHOT_READ_ERRORS = (OSError, ValueError, KeyError, EOFError, BadZipFile)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_provenance() -> dict[str, str]:
    return {"renderer_sha256": sha256(Path(__file__)),
            "front_geometry_sha256": sha256(Path(__file__).with_name("fracture_geometry.py"))}


def part_path(path: Path) -> Path:
    """Keep the real extension so plotting backends write the intended format."""
    return path.with_name(f"{path.stem}.part{path.suffix}")


def atomic_replace(temporary: Path, output: Path) -> None:
    """Publish one complete derived asset, retrying brief Windows reader locks."""
    for attempt in range(5):
        try:
            temporary.replace(output)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))


def atomic_write_json(output: Path, document: dict[str, Any]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(output)
    try:
        temporary.write_text(json.dumps(clean_json(document), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        atomic_replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def save_figure_atomic(fig: plt.Figure, output: Path, *, dpi: int,
                       provenance: dict[str, Any] | None = None) -> None:
    """Render off-name, then publish the complete image and its provenance."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(output)
    try:
        fig.savefig(temporary, dpi=dpi, format=output.suffix.lstrip("."))
        record = None
        if output.suffix.lower() == ".png":
            record = {**code_provenance(), "png_sha256": sha256(temporary),
                      "source_npz_sha256": None, "solver_time_s": None,
                      "injection_duration_s": None, "exact_front_clip": False,
                      "generated_at": datetime.now(timezone.utc).isoformat(),
                      **(provenance or {})}
        atomic_replace(temporary, output)
        if record is not None:
            atomic_write_json(output.with_suffix(".render.json"), record)
    finally:
        temporary.unlink(missing_ok=True)


def frame_render_current(output: Path, source: Path, seed_time_s: float,
                         versions: dict[str, str]) -> bool:
    """An existing file is reusable only with matching per-image evidence."""
    if not output.is_file():
        return False
    record = read_json(output.with_suffix(".render.json"))
    return (record.get("exact_front_clip") is True
            and all(record.get(key) == value for key, value in versions.items())
            and record.get("source_npz_sha256") == sha256(source)
            and record.get("png_sha256") == sha256(output)
            and record.get("seed_time_s") == seed_time_s)


def relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path



def target_time_s(metadata: dict[str, Any], entry: dict[str, Any] | None = None) -> float:
    """Require a positive declared target; never infer it from a filename."""
    for source in (entry or {}, metadata):
        for key in ("target_time_s", "target_injection_duration_s"):
            if source.get(key) is not None:
                value = float(source[key])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid declared {key}: {source[key]}")
                return value
    raise ValueError("A declared target_time_s or target_injection_duration_s is required")

def display_time(solver_time_s: float, seed_time_s: float, mode: str) -> float:
    """Convert labels only; raw solver time and saved arrays remain unchanged."""
    shown = solver_time_s - seed_time_s if mode == "elapsed_from_seed" else solver_time_s
    return 0.0 if abs(shown) < 1e-8 else float(shown)


def read_snapshot(path: Path, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Briefly retry files being written by a live solver; never repair arrays."""
    for attempt in range(3):
        try:
            with np.load(path, allow_pickle=False) as data:
                return {key: data[key] for key in (keys or tuple(data.files))}
        except SNAPSHOT_READ_ERRORS:
            if attempt == 2:
                raise
            time.sleep(.15 * (attempt + 1))
    raise RuntimeError(f"Cannot read snapshot: {path}")


def read_snapshot_with_hash(path: Path) -> tuple[dict[str, np.ndarray], str]:
    """Hash precisely the immutable byte buffer used for this rendered frame."""
    for attempt in range(3):
        try:
            raw = path.read_bytes()
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            return arrays, hashlib.sha256(raw).hexdigest()
        except SNAPSHOT_READ_ERRORS:
            if attempt == 2:
                raise
            time.sleep(.15 * (attempt + 1))
    raise RuntimeError(f"Cannot read snapshot: {path}")


def load_layers(root: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    source = resolve(root, metadata.get("source_model", "inputs/regional_context_layers_150m.csv"))
    if not source.is_file():
        return []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("z_top_m", "z_bottom_m", "shmin_MPa", "E_static_GPa", "nu_static", "C_L_m_sqrts"):
            row[key] = float(row[key])
        row["is_target_coal"] = str(row.get("is_target_coal", "0")).strip().lower() in {"1", "true"}
    return rows


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 11,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def actual_frames(result_dir: Path) -> list[tuple[float, Path]]:
    candidates = list(result_dir.glob("state_*.npz"))
    candidates += [result_dir / "seed_state.npz", result_dir / "last_accepted_state.npz"]
    frames: dict[float, tuple[float, Path]] = {}
    for path in candidates:
        if not path.is_file():
            continue
        try:
            time_s = float(read_snapshot(path, ("time_s",))["time_s"])
            if math.isfinite(time_s):
                frames[round(time_s, 10)] = (time_s, path)
        except SNAPSHOT_READ_ERRORS:
            continue
    return sorted(frames.values())


def history_row(result_dir: Path, time_s: float) -> dict[str, Any]:
    path = result_dir / "history.csv"
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, ValueError):
        return {}
    matching = []
    for row in rows:
        try:
            if abs(float(row.get("time_s", "")) - time_s) < 1e-6:
                matching.append(row)
        except (TypeError, ValueError):
            continue
    return matching[-1] if matching else {}


def last_accepted_history_time(result_dir: Path) -> float | None:
    """Use the last complete accepted branch row, never a maximal or partial row."""
    path = result_dir / "history.csv"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
        # A live append may stop halfway through its final scalar record.
        # Its values are not published until the terminating newline exists.
        lines = text.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines.pop()
        latest = None
        for row in csv.DictReader(io.StringIO("".join(lines))):
            if None in row or any(value is None or not value.strip() for value in row.values()):
                continue
            try:
                moment = float(row["time_s"])
            except (KeyError, ValueError):
                continue
            if math.isfinite(moment) and moment >= 0:
                latest = moment
        return latest
    except (OSError, UnicodeError, csv.Error):
        return None


def value_from_history(summary: dict[str, Any], history: dict[str, Any], time_s: float, key: str) -> float | None:
    if history.get(key) not in (None, ""):
        return float(history[key])
    final = summary.get("final", {})
    if final.get("time_s") is not None and abs(float(final["time_s"]) - time_s) < 1e-6 and final.get(key) is not None:
        return float(final[key])
    if abs(float(summary.get("seed_time_s", -1)) - time_s) < 1e-6 and key == "leakoff_m3":
        return 0.0
    return None


def target_overlap(data: dict[str, np.ndarray], layers: list[dict[str, Any]]) -> np.ndarray:
    depth = np.asarray(data["depth_m"], dtype=float)
    hy = float(data["hy_m"])
    overlap = np.zeros_like(depth)
    for layer in layers:
        if layer["is_target_coal"]:
            overlap += np.maximum(0.0, np.minimum(depth + hy / 2, layer["z_bottom_m"]) - np.maximum(depth - hy / 2, layer["z_top_m"])) / hy
    return np.minimum(overlap, 1.0)


def scalar_text(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def export_cells(path: Path, data: dict[str, np.ndarray], overlap: np.ndarray, seed_time_s: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(data["x_m"])
    names = [key for key, value in data.items() if np.asarray(value).ndim == 1 and len(value) == count]
    temporary = part_path(path)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["cell_id", "time_s", "solver_time_s", "seed_time_s", "injection_duration_s", *names, "target_coal_vertical_overlap_fraction"])
            time_s = scalar_text(float(data["time_s"]))
            duration = scalar_text(float(data["time_s"]) - seed_time_s)
            for index in range(count):
                writer.writerow([index, time_s, time_s, scalar_text(seed_time_s), duration,
                                 *(scalar_text(data[name][index]) for name in names), scalar_text(overlap[index])])
        atomic_replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def current_branch_history_prefix(result_dir: Path, target: float) -> bytes:
    """Retain actual CSV bytes on the current accepted branch through target."""
    lines = (result_dir / "history.csv").read_bytes().splitlines(keepends=True)
    if not lines:
        raise ValueError("No current accepted history")
    header = next(csv.reader([lines[0].decode("utf-8-sig")]))
    time_index = header.index("time_s")
    branch: list[tuple[float, bytes]] = []
    for line in lines[1:]:
        if not line.endswith((b"\n", b"\r")):
            continue
        values = next(csv.reader([line.decode("utf-8")]))
        if len(values) != len(header) or any(not value.strip() for value in values):
            continue
        moment = float(values[time_index])
        if not math.isfinite(moment):
            continue
        while branch and branch[-1][0] >= moment - 1e-7:
            branch.pop()
        branch.append((moment, line))
    if not branch or branch[-1][0] < target - 1e-7:
        raise ValueError("Current accepted branch no longer covers the audited target")
    prefix = [(moment, line) for moment, line in branch if moment <= target + 1e-7]
    if not prefix or abs(prefix[-1][0] - target) > 1e-7:
        raise ValueError("Audited target is absent from the current accepted branch")
    return lines[0] + b"".join(line for _, line in prefix)


def terminal_snapshot_qualification(input_root: Path, entry: dict[str, Any], run_dir: Path,
                                    config_path: Path, selected: Path, seed: float,
                                    target: float, rate: float | None) -> dict[str, Any]:
    """Read and bind an independent prefix audit without altering source status.

    Report paths are relative to audit.json.parent; raw paths are relative to
    source_run. The audit grants target-state numeric qualification only.
    """
    declared = entry.get("terminal_snapshot_audit")
    result = {"requested": bool(declared), "passed": False, "errors": [],
              "audit_json": None, "audit_sha256": None, "source_execution_state": None,
              "source_execution_status_json": None, "original_validator_report_json": None,
              "original_validator_passed": None, "pressure_risk_json": None,
              "physical_pressure_risk_observed_in_prefix": None}
    if not declared:
        return result
    audit_path = resolve(input_root, declared)
    result["audit_json"] = audit_path.resolve().as_posix()
    if not audit_path.is_file():
        result["errors"] = ["Independent target-state audit is not available yet"]
        return result
    errors: list[str] = []

    def require(condition: bool, label: str) -> None:
        if not condition:
            errors.append(label)

    def close(value: Any, expected: float, label: str) -> None:
        try:
            good = math.isfinite(float(value)) and abs(float(value) - expected) <= 1e-7
        except (TypeError, ValueError):
            good = False
        require(good, label)

    def bound_path(base: Path, value: Any, label: str) -> Path | None:
        if not isinstance(value, str) or not value:
            errors.append(label + ": missing relative path")
            return None
        path = (base / value).resolve()
        try:
            path.relative_to(base.resolve())
        except ValueError:
            errors.append(label + ": path leaves declared base")
            return None
        return path

    def checked_report(base: Path, record: dict[str, Any], label: str) -> tuple[Path | None, dict[str, Any]]:
        path = bound_path(base, record.get("report_rel"), label)
        if path is None or not path.is_file():
            errors.append(label + ": report unavailable")
            return path, {}
        require(sha256(path) == record.get("report_sha256"), label + ": report hash differs")
        return path, read_json(path)

    try:
        raw = audit_path.read_bytes()
        audit = json.loads(raw.decode("utf-8-sig"))
        result["audit_sha256"] = hashlib.sha256(raw).hexdigest()
        require(isinstance(audit, dict), "Audit must be a JSON object")
        if not isinstance(audit, dict):
            raise ValueError("Audit is not an object")
        require(audit.get("schema_version") == 1, "Unsupported target-state audit schema")
        require(audit.get("adoption_kind") == "actual_saved_terminal_snapshot_prefix_numeric_audit", "Wrong audit qualification kind")
        require(audit.get("passed") is True, "Independent prefix audit did not pass")
        require(audit.get("path_base") == "audit_json_parent" and audit.get("raw_npz_path_base") == "source_run", "Audit path bases are not explicit")
        for key, expected in (("physical_validation_claimed", False), ("PDE_launched", False),
                              ("source_run_child_success_claimed", False), ("source_run_terminal_time_relabelled", False),
                              ("no_interpolated_states", True)):
            require(audit.get(key) is expected, "Invalid audit declaration: " + key)
        gates = audit.get("checks", {})
        required_gates = {"physical_config_equal_except_schedule", "Q_is_003", "frozen_field_hash_matches",
                          "frozen_sources_inputs_match_manifest", "source_config_matches_results",
                          "actual_seed_and_terminal_saved", "all_new_requested_snapshots_exist",
                          "current_accepted_capture_identity", "current_history_prefix_still_identical", "current_branch_reached_target",
                          "copied_immutable_source_bytes_still_identical", "all_prefix_numerical_checks_pass"}
        require(isinstance(gates, dict) and required_gates.issubset(gates)
                and all(value is True for value in gates.values()), "Prefix audit numerical gates are not all true")
        close(audit.get("target_duration_s"), target, "Audit target duration differs")
        close(audit.get("seed_time_s"), seed, "Audit seed clock differs")
        close(audit.get("target_model_time_s"), seed + target, "Audit target model clock differs")
        if rate is None:
            errors.append("Requested injection rate is unavailable")
        else:
            close(audit.get("injection_rate_m3_s"), float(rate), "Audit injection rate differs")
            close(audit.get("nominal_added_volume_m3"), float(rate) * target, "Audit nominal target volume differs")
        source_run = Path(audit.get("source_run", "")).resolve()
        require(source_run == run_dir.resolve(), "Audit source run differs from selected run")
        terminal = bound_path(source_run, audit.get("raw_npz_rel"), "Terminal NPZ")
        require(terminal is not None and terminal == selected.resolve(), "Audit terminal differs from selected real NPZ")
        require(sha256(selected) == audit.get("raw_npz_sha256"), "Audited terminal NPZ hash differs")
        require(Path(audit.get("target_config_source", "")).resolve() == config_path.resolve(), "Audited target config path differs")
        require(sha256(config_path) == audit.get("new_config_sha256"), "Audited target config hash differs")
        source_config = run_dir / "config.json"
        require(sha256(source_config) == audit.get("source_config_sha256"), "Original run config hash differs")
        require(sha256(run_dir / "results/config.json") == audit.get("source_exported_config_sha256"), "Original exported config hash differs")
        original_config, target_config = read_json(source_config), read_json(config_path)
        schedule_keys = {"final_time_s", "snapshot_times_s"}
        require({key: value for key, value in original_config.items() if key not in schedule_keys}
                == {key: value for key, value in target_config.items() if key not in schedule_keys},
                "Requested config changes physics outside the injection schedule")
        close(target_config.get("final_time_s"), seed + target, "Target config final clock differs")
        validator = audit.get("original_validator", {})
        original_report_path, original_report = checked_report(audit_path.parent, validator, "Original validator")
        if original_report_path is not None:
            audited_history = original_report_path.parent / "history.csv"
            require(audited_history.is_file()
                    and current_branch_history_prefix(run_dir / "results", seed + target) == audited_history.read_bytes(),
                    "Current accepted history prefix differs from the independently audited branch")
        endpoint_checks = {"solver_reported_no_failure", "final_time_reached",
                           "all_requested_snapshots_exported", "final_snapshot_matches_final_time"}
        require(set(validator.get("excluded_long_run_checks", [])) == endpoint_checks, "Original-validator exclusions differ")
        require(validator.get("failed_prefix_numerical_checks") == [], "Original prefix numerical checks failed")
        original_checks = original_report.get("checks", {})
        require(isinstance(original_checks, dict) and bool(original_checks)
                and all(value is True for key, value in original_checks.items() if key not in endpoint_checks),
                "Original report has failed prefix checks")
        require(original_report.get("passed") is validator.get("original_passed"), "Original validator status differs")
        reports = audit.get("per_state_reports", [])
        terminal_report_found = False
        require(isinstance(reports, list) and bool(reports), "No per-state validation reports")
        for index, report in enumerate(reports if isinstance(reports, list) else []):
            label = f"Prefix state {index}"
            _, state_report = checked_report(audit_path.parent, report, label)
            raw_path = bound_path(source_run, report.get("raw_npz_rel"), label + " NPZ")
            require(raw_path is not None and raw_path.is_file()
                    and sha256(raw_path) == report.get("raw_npz_sha256"), label + ": raw hash differs")
            state_checks = state_report.get("checks", {})
            require(report.get("passed") is True and isinstance(state_checks, dict) and bool(state_checks)
                    and all(value is True for value in state_checks.values()), label + ": numerical checks failed")
            terminal_report_found |= raw_path is not None and raw_path == selected.resolve()
        require(terminal_report_found, "Selected terminal has no per-state report")
        status_path = bound_path(audit_path.parent, audit.get("source_run_execution_status_rel"), "Source execution status")
        require(status_path is not None and status_path.is_file(), "Original execution evidence is unavailable")
        result.update(source_execution_state=audit.get("source_execution_state"),
                      source_execution_status_json=status_path.as_posix() if status_path is not None else None,
                      original_validator_report_json=original_report_path.as_posix() if original_report_path is not None else None,
                      original_validator_passed=validator.get("original_passed"),
                      physical_pressure_risk_observed_in_prefix=audit.get("physical_pressure_risk_observed_in_prefix"))
        risk_path = bound_path(audit_path.parent, audit.get("pressure_risk_rel"), "Prefix pressure-risk report")
        require(risk_path is not None and risk_path.is_file(), "Prefix pressure-risk evidence is unavailable")
        result["pressure_risk_json"] = risk_path.as_posix() if risk_path is not None else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, csv.Error) as error:
        errors.append(f"Cannot bind independent prefix audit: {type(error).__name__}: {error}")
    result.update(passed=not errors, errors=errors)
    return result


def inspect_case(root: Path, entry: dict[str, Any], metadata: dict[str, Any], layers: list[dict[str, Any]], *, data_root: Path | None = None) -> tuple[dict[str, Any], list[tuple[float, Path]]]:
    input_root = data_root or root
    case_id = entry["case_id"]
    run_dir = resolve(input_root, entry.get("run_directory", f"runs/{case_id}"))
    result_dir = run_dir / "results" if (run_dir / "results").exists() else run_dir
    config_path = resolve(input_root, entry.get("config", f"configs/{case_id}.json"))
    config = read_json(config_path)
    solver_summary = read_json(result_dir / "summary.json")
    validation = read_json(result_dir / "validation.json")
    adapter_status = read_json(run_dir / "adapter_status.json")
    failure = (read_json(result_dir / "failure.json") or solver_summary.get("failure")
               or read_json(run_dir / "coal_adapter_error.json") or {})
    execution = read_json(run_dir / "execution.json")
    child_execution = read_json(run_dir / "child_execution.json")
    pressure_risk_path = run_dir / "pressure_risk.json"
    pressure_risk = read_json(pressure_risk_path)
    if not isinstance(pressure_risk, dict):
        pressure_risk = {}
    accepted_pressure_risk = pressure_risk.get("physical_pressure_risk_observed") is True
    risk_times = {}
    for key in ("current_last_model_time_s", "current_injection_elapsed_s"):
        try:
            value = float(pressure_risk.get(key))
        except (TypeError, ValueError):
            value = None
        risk_times[key] = value if value is not None and math.isfinite(value) else None
    target = target_time_s(metadata, entry)
    mode = str(entry.get("time_display_mode", metadata.get("time_display_mode", "solver_time")))
    if mode not in {"solver_time", "elapsed_from_seed"}:
        raise ValueError(f"Unknown time_display_mode for {case_id}: {mode}")
    seed_record = solver_summary.get("seed_time_s", entry.get("seed_time_s", metadata.get("seed_time_s")))
    if seed_record is None and (result_dir / "seed_state.npz").is_file():
        seed_record = float(read_snapshot(result_dir / "seed_state.npz", ("time_s",))["time_s"])
    if seed_record is None and mode == "elapsed_from_seed":
        raise ValueError(f"Elapsed injection display requires a recorded seed time: {case_id}")
    seed_time = float(seed_record) if seed_record is not None else 0.0
    solver_target = float(entry.get("solver_target_time_s", config.get("final_time_s", seed_time + target if mode == "elapsed_from_seed" else target)))
    source_config_path = resolve(input_root, entry.get("source_run_config", run_dir / "config.json"))
    source_config = read_json(source_config_path)
    actual_run_target = source_config.get("final_time_s")
    if actual_run_target is None:
        actual_run_target = read_json(run_dir / "launch_manifest.json").get("target_s")
    try:
        actual_run_target = float(actual_run_target)
        if not math.isfinite(actual_run_target):
            actual_run_target = None
    except (TypeError, ValueError):
        actual_run_target = None
    native_run_target_matches = actual_run_target is not None and abs(actual_run_target - solver_target) < 1e-6
    result_cap = entry.get("result_time_cap_s")
    if result_cap is not None:
        result_cap = float(result_cap)
        if not math.isfinite(result_cap) or result_cap < seed_time:
            raise ValueError(f"Invalid result_time_cap_s for {case_id}: {result_cap}")
    history_last_time = last_accepted_history_time(result_dir)
    snapshot_cap = min(value for value in (result_cap, history_last_time) if value is not None) if (result_cap is not None or history_last_time is not None) else None
    frames = [(moment, path) for moment, path in actual_frames(result_dir)
              if snapshot_cap is None or moment <= snapshot_cap + 1e-6]
    last_solver_time = history_last_time if history_last_time is not None else solver_summary.get("final", {}).get("time_s")
    progress_source = ("history.csv:last_complete_accepted_row" if history_last_time is not None
                       else "solver_summary.final" if last_solver_time is not None else None)
    source_run_last_solver_time = last_solver_time
    progress_capped = result_cap is not None and last_solver_time is not None and float(last_solver_time) > result_cap
    if progress_capped:
        last_solver_time = result_cap
    last_display_time = None if last_solver_time is None else display_time(float(last_solver_time), seed_time, mode)
    injection_rate = config.get("injection_rate_m3_s", entry.get("injection_rate_m3_s", metadata.get("injection_rate_m3_s")))
    row = {**entry, "status": "pending", "target_time_s": target, "last_time_s": None,
           "last_accepted_time_s": last_display_time, "solver_last_accepted_time_s": last_solver_time,
           "last_accepted_progress_source": progress_source,
           "source_run_last_accepted_solver_time_s": source_run_last_solver_time,
           "source_run_config": relative(source_config_path, root),
           "source_run_actual_target_time_s": actual_run_target,
           "native_run_target_matches_requested": native_run_target_matches,
           "last_accepted_progress_capped_at_target": progress_capped,
           "result_time_cap_s": result_cap,
           "current_branch_snapshot_upper_bound_s": snapshot_cap,
           "seed_time_s": seed_time, "solver_time_s": None, "solver_target_time_s": solver_target,
           "seed_time_known": seed_record is not None,
           "time_display_mode": mode, "injection_duration_s": None,
           "requested_injection_duration_s": target if mode == "elapsed_from_seed" else None,
           "post_seed_injected_volume_m3": None,
           "nominal_target_volume_m3": float(injection_rate) * target if injection_rate is not None and mode == "elapsed_from_seed" else None,
           "nominal_requested_volume_m3": float(injection_rate) * target if injection_rate is not None and mode == "elapsed_from_seed" else None,
           "length_m": None, "height_m": None, "area_m2": None, "volume_m3": None,
           "max_aperture_mm": None, "pnet_min_mpa": None, "pnet_max_mpa": None,
           "negative_fluid_cells": None, "abs_pnet_gt100mpa_cells": None,
           "abs_pnet_gt1000mpa_cells": None, "figure": None, "raw_npz": None,
           "all_cells_csv": None, "config": relative(config_path, root), "failure_reason": None,
           "quality_flags": [], "snapshots": [], "validation_passed": validation.get("passed"),
           "original_validation_passed": validation.get("passed"),
           "source_execution_return_code": execution.get("return_code"),
           "source_child_execution_passed": child_execution.get("passed"),
           "terminal_snapshot_audit_passed": None, "target_state_numeric_validation_passed": False,
           "completion_qualification": None,
           "pde_launched": adapter_status.get("pde_launched"),
           "physical_validation": False, "injection_rate_m3_s": injection_rate,
           "leakoff_m3": None, "mass_relative_error": None, "pumped_since_seed_m3": None,
           "wall_time_s": execution.get("process_wall_s", solver_summary.get("wall_time_s")),
           "history_csv": relative(result_dir / "history.csv", root) if (result_dir / "history.csv").is_file() else None,
           "validation_json": relative(result_dir / "validation.json", root) if (result_dir / "validation.json").is_file() else None,
           "accepted_step_pressure_risk_observed": accepted_pressure_risk,
           "pressure_risk_json": relative(pressure_risk_path, root) if pressure_risk else None,
           "pressure_risk_source_solver_time_s": risk_times["current_last_model_time_s"],
           "pressure_risk_source_injection_duration_s": risk_times["current_injection_elapsed_s"],
           "pressure_risk_note": ("接受步诊断曾见负流体压力变量；诊断不能替代当前完整保存场的压力格数或极值。"
                                  if accepted_pressure_risk else None)}
    if accepted_pressure_risk:
        elapsed = risk_times["current_injection_elapsed_s"]
        cutoff = f"诊断截至注液{elapsed:.3f}s；" if elapsed is not None else ""
        row["quality_flags"].append(f"接受步诊断曾见负流体压力变量（{cutoff}非当前保存场统计）")
    if failure:
        row["failure_reason"] = f"{failure.get('type', 'SolverFailure')}: {failure.get('message', '')}"
    elif execution.get("timed_out"):
        row["failure_reason"] = "计算超时；保留最后实际写盘状态"
    elif execution.get("return_code") not in (None, 0):
        row["failure_reason"] = f"运行退出码{execution['return_code']}；详见运行日志"
    elif adapter_status.get("failure_reason"):
        row["failure_reason"] = str(adapter_status["failure_reason"])
    if not frames:
        if row["failure_reason"] or child_execution.get("passed") is False or adapter_status.get("status") == "failed_or_partial":
            row["status"] = "failed"
        return row, frames
    time_s, path = frames[-1]
    data = read_snapshot(path)
    active = np.asarray(data["active"], dtype=bool)
    area_cell = float(data["hx_m"]) * float(data["hy_m"])
    width = np.asarray(data["aperture_m"], dtype=float)
    fill = np.asarray(data["fill_fraction"], dtype=float)
    pressure = np.asarray(data["net_pressure_pa"], dtype=float)[active]
    fluid = np.asarray(data["fluid_pressure_pa"], dtype=float)[active]
    front = np.asarray(data["front_segments_m"], dtype=float)
    finite_front = front.ndim == 2 and front.shape[1] == 4 and len(front) > 0 and np.all(np.isfinite(front))
    shown_time = display_time(time_s, seed_time, mode)
    duration = time_s - seed_time
    row.update({"last_time_s": shown_time, "snapshot_time_s": shown_time,
                "solver_time_s": time_s, "injection_duration_s": duration,
                "area_m2": float(np.sum(fill) * area_cell), "volume_m3": float(np.sum(width) * area_cell),
                "max_aperture_mm": float(np.max(width) * 1000),
                "pnet_min_mpa": float(np.min(pressure) / 1e6) if len(pressure) else None,
                "pnet_max_mpa": float(np.max(pressure) / 1e6) if len(pressure) else None,
                "negative_fluid_cells": int(np.sum(fluid < 0)),
                "abs_pnet_gt100mpa_cells": int(np.sum(np.abs(pressure) > 1e8)),
                "abs_pnet_gt1000mpa_cells": int(np.sum(np.abs(pressure) > 1e9)),
                "nonfinite_active_pressure_cells": int(np.sum(~np.isfinite(pressure)) + np.sum(~np.isfinite(fluid))),
                "negative_aperture_cells": int(np.sum(width < 0)),
                "active_cells": int(np.sum(active)), "closed_cells": int(np.sum(data.get("closed", np.zeros_like(active)))),
                "raw_npz": relative(path, root), "source_npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "figure": f"cases/{case_id}/fracture_rainbow.png", "all_cells_csv": f"cases/{case_id}/selected_all_cells.csv.gz"})
    if finite_front:
        row.update({"length_m": float(np.ptp(front[:, [0, 2]])), "height_m": float(np.ptp(front[:, [1, 3]])),
                    "top_depth_m": float(np.min(front[:, [1, 3]])), "bottom_depth_m": float(np.max(front[:, [1, 3]]))})
    overlap = target_overlap(data, layers)
    row.update({"target_coal_area_m2": float(np.sum(fill * overlap) * area_cell),
                "target_coal_volume_m3": float(np.sum(width * overlap) * area_cell),
                "target_partition_method": "Vertical cell/layer overlap times saved cell-average field; partial tip occupancy introduces unresolved within-cell overlap uncertainty."})
    history = history_row(result_dir, time_s)
    for key in ("leakoff_m3", "mass_relative_error", "pumped_since_seed_m3", "expected_volume_m3"):
        row[key] = value_from_history(solver_summary, history, time_s, key)
    q = row.get("injection_rate_m3_s")
    row["post_seed_injected_volume_m3"] = row["pumped_since_seed_m3"] if row["pumped_since_seed_m3"] is not None else (float(q) * duration if q is not None else None)
    row["max_mass_relative_error"] = solver_summary.get("max_mass_relative_error")
    row["boundary_clear"] = history.get("boundary_clear", solver_summary.get("final", {}).get("boundary_clear"))
    at_target = abs(time_s - solver_target) < 1e-6
    if mode == "elapsed_from_seed":
        at_target = at_target and abs(duration - target) < 1e-6
    qualification = terminal_snapshot_qualification(input_root, entry, run_dir, config_path, path,
                                                   seed_time, target, float(q) if q is not None else None)
    audited_target = at_target and qualification["passed"]
    from continuation_publication import qualify as qualify_continuation
    continuation = qualify_continuation(input_root, entry, run_dir, path)
    continuation_target = at_target and continuation["passed"]
    native_target = (at_target and validation.get("passed") is True and not row["failure_reason"]
                     and execution.get("return_code") == 0 and child_execution.get("passed") is True
                     and native_run_target_matches)
    row.update({"terminal_snapshot_audit_passed": qualification["passed"] if qualification["requested"] else None,
                "terminal_snapshot_audit_errors": qualification["errors"],
                "terminal_snapshot_audit_json": relative(Path(qualification["audit_json"]), root) if qualification["audit_json"] else None,
                "terminal_snapshot_audit_sha256": qualification["audit_sha256"],
                "terminal_snapshot_source_execution_state": qualification["source_execution_state"],
                "terminal_snapshot_source_execution_status_json": relative(Path(qualification["source_execution_status_json"]), root) if qualification["source_execution_status_json"] else None,
                "terminal_snapshot_original_validator_report_json": relative(Path(qualification["original_validator_report_json"]), root) if qualification["original_validator_report_json"] else None,
                "terminal_snapshot_original_validator_passed": qualification["original_validator_passed"],
                "terminal_snapshot_prefix_pressure_risk_json": relative(Path(qualification["pressure_risk_json"]), root) if qualification["pressure_risk_json"] else None,
                "physical_pressure_risk_observed_in_target_prefix": qualification["physical_pressure_risk_observed_in_prefix"],
                "strict_continuation_audit_passed": continuation["passed"] if continuation["requested"] else None,
                "strict_continuation_audit_errors": continuation["errors"],
                "strict_continuation_certificate": entry.get("strict_continuation_certificate"),
                "target_state_numeric_validation_passed": bool(native_target or audited_target or continuation_target),
                "completion_qualification": ("independent_saved_snapshot_prefix_audit" if audited_target
                                             else "independent_strict_continuation_audit" if continuation_target
                                             else "original_solver_validation" if native_target else None)})
    row["status"] = "completed" if native_target or audited_target or continuation_target else "partial"
    if continuation_target:
        row["quality_flags"].append("120s完整续算通过独立全状态、实际时间步、供液与守恒审核；原执行记录保留")
    if not at_target:
        clock = "实际注液" if mode == "elapsed_from_seed" else "实际模型时刻"
        row["quality_flags"].append(f"{clock}{shown_time:.3f}s，未到{target:g}s")
    if audited_target:
        row["quality_flags"].append("目标保存态通过独立数值审计；原长run进程及验证状态另列")
    elif qualification["requested"]:
        row["quality_flags"].append("目标保存态独立审计待完成或未通过")
    if row["failure_reason"]:
        row["quality_flags"].append("源长run未完成，保留其原失败记录" if audited_target else "求解失败，保留最后接受态")
    if validation.get("passed") is False and not audited_target:
        row["quality_flags"].append("数值验证未通过")
        if not row["failure_reason"]:
            failed = [str(key) for key, value in validation.get("checks", {}).items() if value is False]
            row["failure_reason"] = "数值验证未通过" + ("：" + "、".join(failed[:6]) if failed else "")
    elif validation.get("passed") is not True and not audited_target:
        row["quality_flags"].append("无终态数值验证报告" if row["failure_reason"] else "数值验证待完成")
    if audited_target and qualification["physical_pressure_risk_observed_in_prefix"] is True:
        row["quality_flags"].append("目标时间前缀诊断曾见负流体压力变量；数值核对不代表物理验收")
    if row["negative_fluid_cells"]:
        row["quality_flags"].append("存在负流体压力变量")
    if row["abs_pnet_gt1000mpa_cells"]:
        row["quality_flags"].append("存在|净压|>1000MPa网格")
    elif row["abs_pnet_gt100mpa_cells"]:
        row["quality_flags"].append("存在|净压|>100MPa网格")
    if row["nonfinite_active_pressure_cells"] or row["negative_aperture_cells"]:
        row["quality_flags"].append("非有限场值或负开度")
    if not finite_front:
        row["quality_flags"].append("前缘数据缺失或非有限")
    return row, frames


def add_layer_background(ax: plt.Axes, layers: list[dict[str, Any]], xlim: tuple[float, float], ylim: tuple[float, float], *, alpha: float = .16) -> None:
    for layer in layers:
        top, bottom = layer["z_top_m"], layer["z_bottom_m"]
        if bottom <= min(ylim) or top >= max(ylim):
            continue
        ax.axhspan(top, bottom, color=LITH_COLORS.get(layer["lithology"], "#dedede"), alpha=alpha, zorder=0)
        if layer["is_target_coal"]:
            ax.axhline(top, color="#3e4956", lw=.45, alpha=.65, zorder=1)
            ax.axhline(bottom, color="#3e4956", lw=.45, alpha=.65, zorder=1)
    ax.set_xlim(xlim)
    ax.set_ylim(max(ylim), min(ylim))


def footprint_limits(data: dict[str, np.ndarray], source_depth: float) -> tuple[tuple[float, float], tuple[float, float]]:
    front = np.asarray(data["front_segments_m"], dtype=float)
    if len(front) and np.all(np.isfinite(front)):
        xs, zs = front[:, [0, 2]], front[:, [1, 3]]
        xmax = max(5.0, float(np.max(np.abs(xs))) * 1.12 + 1)
        top = min(float(zs.min()), source_depth) - 3
        bottom = max(float(zs.max()), source_depth) + 3
    else:
        xmax, top, bottom = 10.0, source_depth - 10, source_depth + 10
    # Limits preserve equal metric scale; do not stretch the crack footprint.
    if bottom - top < 10:
        mid = (top + bottom) / 2
        top, bottom = mid - 5, mid + 5
    return (-xmax, xmax), (top, bottom)


def render_frame(path: Path, output: Path, row: dict[str, Any], layers: list[dict[str, Any]], vmax_mm: float, *, terminal: bool) -> None:
    data, source_hash = read_snapshot_with_hash(path)
    x, depth = np.asarray(data["x_m"]), np.asarray(data["depth_m"])
    values = np.asarray(data["aperture_m"]) * 1000
    frame_max_aperture_mm = float(np.max(values))
    mask = np.asarray(data["active"], dtype=bool) & (np.asarray(data["fill_fraction"]) > 0)
    hx, hy = float(data["hx_m"]), float(data["hy_m"])
    ux, ix = np.unique(x, return_inverse=True)
    uz, iz = np.unique(depth, return_inverse=True)
    raster = np.full((len(uz), len(ux)), np.nan)
    raster[iz[mask], ix[mask]] = values[mask]
    xlim, ylim = footprint_limits(data, float(row["injection_depth_m"]))
    plot_height = min(6.6, max(2.3, 6.8 * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
    fig_height = plot_height + 2.25
    fig = plt.figure(figsize=(9.2, fig_height))
    grid = fig.add_gridspec(1, 2, width_ratios=(.075, 1), left=.075, right=.90,
                            bottom=1.25 / fig_height, top=1 - .85 / fig_height, wspace=.03)
    lithax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1], sharey=lithax)
    add_layer_background(ax, layers, xlim, ylim)
    for layer in layers:
        lithax.add_patch(Rectangle((0, layer["z_top_m"]), 1, layer["z_bottom_m"] - layer["z_top_m"],
                                  facecolor=LITH_COLORS.get(layer["lithology"], "#dedede"), edgecolor="white", linewidth=.3))
        if layer["is_target_coal"]:
            lithax.add_patch(Rectangle((.8, layer["z_top_m"]), .2, layer["z_bottom_m"] - layer["z_top_m"], facecolor="#b64e36", lw=0))
    lithax.set_xlim(0, 1)
    lithax.set_xticks([])
    lithax.set_ylabel("模型深度 / m")
    lithax.set_ylim(ylim[1], ylim[0])
    lithax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(labelleft=False)
    cmap = plt.get_cmap("rainbow").copy()
    cmap.set_bad((1, 1, 1, 0))
    image = ax.pcolormesh(np.r_[ux - hx / 2, ux[-1] + hx / 2], np.r_[uz - hy / 2, uz[-1] + hy / 2],
                         np.ma.masked_invalid(raster), cmap=cmap, norm=Normalize(0, vmax_mm), shading="flat", rasterized=True, zorder=2)
    front = np.asarray(data["front_segments_m"])
    exact_front_clip = False
    if front.ndim == 2 and front.shape[1] == 4:
        valid = np.all(np.isfinite(front), axis=1)
        if np.all(valid) and len(front):
            clip_artist_to_front(image, front, ax)
            exact_front_clip = image.get_clip_path() is not None
        ax.add_collection(LineCollection(front[valid].reshape(-1, 2, 2), colors="#253a48", linewidths=.8, zorder=3))
    ax.scatter([float(row.get("injection_x_m", 0))], [float(row["injection_depth_m"])], marker="*", s=85, c="white", edgecolors="#243d56", linewidth=.9, zorder=5)
    ax.axvline(float(row.get("injection_x_m", 0)), color="#46677f", lw=.6, ls=(0, (3, 3)), alpha=.6, zorder=1)
    ax.set_xlabel("裂缝面内水平距离 / m")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim[1], ylim[0])
    ax.grid(color="#cad0d5", lw=.45, alpha=.6, zorder=0)
    # Equal physical aspect can shrink the fracture axes. Align the lithology
    # strip and colorbar to that final axes box, preserving a shared depth scale.
    fig.canvas.draw()
    box = ax.get_position()
    lith_box = lithax.get_position()
    lithax.set_position([lith_box.x0, box.y0, lith_box.width, box.height])
    cax = fig.add_axes([.925, box.y0, .015, box.height])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("整格平均开度 / mm", fontsize=9)
    solver_time = float(data["time_s"])
    seed_time = float(row.get("seed_time_s", 0.0))
    mode = row.get("time_display_mode", "solver_time")
    time_s = display_time(solver_time, seed_time, mode)
    fig.text(.075, 1 - .27 / fig_height, f"煤层 PL3D 逐深度压裂  |  注入深度 {row['injection_depth_m']:.1f} m", fontsize=14, fontweight="bold", color="#1d384e")
    q = row.get("injection_rate_m3_s")
    qtext = f"{q * 60:g} m³/min" if q is not None else "待定"
    clock = "实际注液" if mode == "elapsed_from_seed" else "模型时刻"
    fig.text(.075, 1 - .55 / fig_height, f"{clock} = {time_s:.3f} s   ·   目标 {row['target_time_s']:g} s   ·   Q = {qtext}   ·   统一色标 0–{vmax_mm:g} mm", fontsize=9, color="#44545f")
    fig.text(.075, 1 - .76 / fig_height,
             f"原始求解器 t = {solver_time:.6f} s；种子 t = {seed_time:.6f} s；种子后注液时长 = {solver_time - seed_time:.6f} s。原始NPZ时间不改写。",
             fontsize=7, color="#64727b")
    if terminal:
        fmt = lambda key, unit: "—" if row.get(key) is None else f"{row[key]:.3f} {unit}"
        metric = fig.text(.075, .72 / fig_height,
                          f"缝长 {fmt('length_m','m')}   缝高 {fmt('height_m','m')}   面积 {fmt('area_m2','m²')}   储液 {fmt('volume_m3','m³')}   最大整格平均开度 {frame_max_aperture_mm:.3f} mm",
                          fontsize=8.5)
        width_px = metric.get_window_extent(fig.canvas.get_renderer()).width
        available_px = fig.bbox.width * .855
        if width_px > available_px:
            metric.set_fontsize(8.5 * available_px / width_px)
        pmin, pmax = row.get("pnet_min_mpa"), row.get("pnet_max_mpa")
        pressure_text = "压力场不可用" if pmin is None or pmax is None else f"活动网格净压范围 [{pmin:.3g}, {pmax:.3g}] MPa"
        flags = "；".join(row.get("quality_flags", [])) or "数值检查通过；物理可信度未完成现场校准"
        target_label = "注液" if mode == "elapsed_from_seed" else "模型t="
        status_label = f"{target_label}{row['target_time_s']:g} s数值核对完成" if row["status"] == "completed" else STATUS_LABEL[row["status"]]
        warning_color = "#a44330" if row.get("quality_flags") else "#455563"
        fig.text(.075, .46 / fig_height, f"{status_label}  |  {pressure_text}", fontsize=8, color=warning_color)
        fig.text(.075, .26 / fig_height, flags, fontsize=7.5, color=warning_color)
    else:
        fig.text(.075, .72 / fig_height, f"本帧最大整格平均开度 {frame_max_aperture_mm:.3f} mm", fontsize=9)
        fig.text(.075, .47 / fig_height, "真实写盘历史帧；只展示此时刻保存的原开度与原前缘，不作时间插值。", fontsize=9, color="#455563")
    fig.text(.075, .08 / fig_height, "区域综合合成地层，非单井实测。红色侧条：目标煤层。几何面积不等于长期有效支撑面积。", fontsize=7.2, color="#69747c")
    try:
        save_figure_atomic(fig, output, dpi=240 if terminal else 135,
                           provenance={"artifact_type": "fracture_frame", "source_npz": path.resolve().as_posix(),
                                       "source_npz_sha256": source_hash, "exact_front_clip": exact_front_clip,
                                       "solver_time_s": solver_time, "seed_time_s": seed_time,
                                       "injection_duration_s": solver_time - seed_time,
                                       "target_injection_duration_s": row["requested_injection_duration_s"],
                                       "nominal_target_volume_m3": row["nominal_target_volume_m3"],
                                       "completion_qualification": row.get("completion_qualification"),
                                       "terminal_snapshot_audit_sha256": row.get("terminal_snapshot_audit_sha256"),
                                       "source_execution_return_code": row.get("source_execution_return_code"),
                                       "source_child_execution_passed": row.get("source_child_execution_passed"),
                                       "terminal": terminal, "case_id": row["case_id"],
                                       "injection_depth_m": row["injection_depth_m"],
                                       "injection_rate_m3_s": q, "color_scale_max_mm": vmax_mm,
                                       "partial_cell_rendering": "Saved whole-cell-average aperture clipped to the exact saved piecewise-linear front polygon; no extra FillF multiplication or division."})
    finally:
        plt.close(fig)


def save_overview(fig: plt.Figure, root: Path, stem: str, *,
                  provenance: dict[str, Any] | None = None) -> None:
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for suffix in ("png", "pdf", "svg"):
            save_figure_atomic(fig, folder / f"{stem}.{suffix}", dpi=300,
                               provenance={"artifact_type": "overview", "overview": stem,
                                           "exact_front_clip": False,
                                           "single_snapshot_applicable": False, **(provenance or {})})
    finally:
        plt.close(fig)


def render_geology(root: Path, metadata: dict[str, Any], layers: list[dict[str, Any]]) -> None:
    if not layers:
        return
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.2, 1.2, 1.2, 1.2, 1.2]})
    top, bottom = metadata.get("depth_start_m", 1950), metadata.get("depth_end_m", 2100)
    stress_field = resolve(root, metadata["stress_field"]) if metadata.get("stress_field") else None
    has_field = stress_field is not None and stress_field.is_file()
    for layer in layers:
        z1, z2 = layer["z_top_m"], layer["z_bottom_m"]
        axes[0].add_patch(Rectangle((0, z1), 1, z2-z1, facecolor=LITH_COLORS.get(layer["lithology"], "#ddd"), edgecolor="white", linewidth=.3))
        if layer["is_target_coal"]:
            axes[0].add_patch(Rectangle((.8, z1), .2, z2-z1, facecolor="#b64e36", lw=0))
        for ax, key, color in zip(axes[1:], ("shmin_MPa", "E_static_GPa", "nu_static", "C_L_m_sqrts"), ("#3775ba", "#3775ba", "#63855a", "#b64e36")):
            val = layer[key] * (1e6 if key == "C_L_m_sqrts" else 1)
            ax.plot([val, val], [z1, z2], color="#a2acb2" if key == "shmin_MPa" and has_field else color,
                    lw=.75 if key == "shmin_MPa" and has_field else 1.4)
            ax.axhspan(z1, z2, facecolor="#eceae3" if layer["is_target_coal"] else "white", alpha=.7, zorder=-1)
    axes[0].set_xlim(0, 1)
    axes[0].set_xticks([])
    if has_field:
        with np.load(stress_field, allow_pickle=False) as field:
            well_index = int(np.argmin(np.abs(field["x_m"])))
            stress_profile = np.asarray(field["stress_total_pa"][:, well_index], dtype=float) / 1e6
            well_depth = np.asarray(field["depth_m"], dtype=float)
        axes[1].plot(stress_profile, well_depth, color="#006d77", lw=1.0, label="二维场 x=0")
        axes[1].plot([], [], color="#a2acb2", lw=.75, label="分层基线")
        axes[1].legend(loc="lower left", fontsize=6, frameon=False)
    for ax, title in zip(axes, ("岩性与目标层", "井旁实际应力 / MPa" if has_field else "闭合应力 / MPa", "原层表 E / GPa", "原层表 ν", "Carter / 1e-6 m/√s")):
        ax.set_title(title, fontsize=9)
        ax.set_ylim(bottom, top)
        ax.grid(axis="y", lw=.4, color="#d6dce0", alpha=.6)
    axes[0].set_ylabel("模型绝对深度 / m")
    fig.suptitle("150 m 煤系区域合成地层与二维非均质应力输入" if has_field else "150 m 煤系区域合成地层与分层输入", x=.08, ha="left", fontsize=14, fontweight="bold", color="#1d384e")
    note = "非单井实测；原层表E/ν仅作背景，实际求解用全域统一E/ν。红侧条：原is_target_coal=1。"
    if has_field:
        note += " 应力为冻结二维场x=0实样，灰线为分层基线。"
    fig.text(.08, .025, note, fontsize=7.4, color="#6c5f54")
    fig.tight_layout(rect=(0, .05, 1, .95), pad=1.2)
    save_overview(fig, root, "geology", provenance={
        "source_model": str(resolve(root, metadata.get("source_model", "inputs/regional_context_layers_150m.csv"))),
        "stress_field": str(stress_field) if has_field else None,
        "stress_field_sha256": sha256(stress_field) if has_field else None,
        "stress_profile_definition": "Saved stress_total_pa at the node nearest x=0; layered baseline is not added a second time." if has_field else "Layered stress baseline."})


def render_overviews(root: Path, rows: list[dict[str, Any]], metadata: dict[str, Any], layers: list[dict[str, Any]]) -> None:
    good = [row for row in rows if row["last_time_s"] is not None]
    source_states = [{"case_id": row["case_id"], "source_npz": row.get("raw_npz"),
                      "source_npz_sha256": row.get("source_npz_sha256"),
                      "solver_time_s": row.get("solver_time_s"),
                      "injection_duration_s": row.get("injection_duration_s")} for row in good]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharex=True)
    for ax, key, label in zip(axes.ravel(), ("length_m", "height_m", "area_m2", "max_aperture_mm"), ("缝长 / m", "缝高 / m", "裂缝几何面积 / m²", "最大整格平均开度 / mm")):
        for row in good:
            if row.get(key) is not None:
                completed = row["status"] == "completed"
                ax.scatter(row["injection_depth_m"], row[key], marker="o" if completed else "x", color="#0f4d92" if completed else "#b64e36", s=28, lw=1.1)
        for layer in layers:
            if layer["is_target_coal"]:
                ax.axvspan(layer["z_top_m"], layer["z_bottom_m"], color="#a9b09a", alpha=.14, zorder=-1)
        ax.set_ylabel(label)
        ax.grid(color="#d2d8dc", alpha=.5, lw=.5)
        ax.set_xlim(metadata.get("depth_start_m", 1950)-1, metadata.get("depth_end_m", 2100)+1)
    axes[1, 0].set_xlabel("注入深度 / m")
    axes[1, 1].set_xlabel("注入深度 / m")
    target_label = "注液" if metadata.get("time_display_mode") == "elapsed_from_seed" else "模型t="
    handles = [plt.Line2D([], [], marker="o", ls="", color="#0f4d92", label=f"{target_label}{target_time_s(metadata):g} s数值核对完成"), plt.Line2D([], [], marker="x", ls="", color="#b64e36", label="部分真实保存结果（时刻不同，不作同时间比较）")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .035), ncol=2, fontsize=8)
    fig.suptitle("150 m / 3 m 间距：真实压裂结果随注入深度变化", x=.08, ha="left", color="#1d384e", fontsize=14, fontweight="bold")
    fig.text(.08, .012, "每个位置独立计算；淡灰带为目标煤层。未完成位置只绘其实际保存结果；无数据位置留空，不插值补算。", fontsize=8, color="#5e6c76")
    fig.tight_layout(rect=(0, .09, 1, .94), pad=1.4)
    save_overview(fig, root, "overview", provenance={"source_states": source_states})

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8), sharex=True)
    for row in good:
        depth = row["injection_depth_m"]
        if row.get("pnet_min_mpa") is not None and row.get("pnet_max_mpa") is not None:
            axes[0].plot([depth, depth], [row["pnet_min_mpa"], row["pnet_max_mpa"]], color="#7195b5", lw=1.1)
            axes[0].scatter([depth, depth], [row["pnet_min_mpa"], row["pnet_max_mpa"]], color="#0f4d92", s=9)
        axes[1].scatter(depth, row.get("negative_fluid_cells", 0), color="#b64e36", s=22, label="负流体压力格数" if row is good[0] else None)
        axes[1].scatter(depth, row.get("abs_pnet_gt100mpa_cells", 0), color="#0f4d92", s=20, marker="x", label="|净压|>100 MPa格数" if row is good[0] else None)
        if row.get("mass_relative_error") is not None:
            axes[2].scatter(depth, max(row["mass_relative_error"], 1e-16), color="#63855a", s=22)
    axes[0].set_yscale("symlog", linthresh=10)
    axes[0].set_ylabel("活动网格净压 / MPa")
    axes[0].axhline(100, color="#b64e36", ls="--", lw=.7)
    axes[0].axhline(-100, color="#b64e36", ls="--", lw=.7)
    axes[1].set_ylabel("诊断网格数")
    if good:
        axes[1].legend(loc="upper right", fontsize=8)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("全局质量相对误差")
    axes[2].axhline(1e-3, color="#b64e36", ls="--", lw=.7)
    axes[2].set_xlabel("注入深度 / m")
    for ax in axes:
        ax.grid(color="#d2d8dc", alpha=.5, lw=.5)
        ax.set_xlim(metadata.get("depth_start_m", 1950)-1, metadata.get("depth_end_m", 2100)+1)
    fig.suptitle("压力与质量收支诊断：保留原始异常", x=.08, ha="left", color="#1d384e", fontsize=14, fontweight="bold")
    fig.text(.08, .018, "100 MPa为描述性标记，不是物理验收门槛。质量误差很小不证明局部压力及前缘物理正确；零误差显示于1e-16。", fontsize=8, color="#655f59")
    fig.tight_layout(rect=(0, .04, 1, .94), pad=1.4)
    save_overview(fig, root, "pressure_diagnostics", provenance={"source_states": source_states})
    render_geology(root, metadata, layers)


def render_campaign(root: Path, campaign_path: Path, *, summary_only: bool, snapshots: bool, data_root: Path | None = None) -> dict[str, Any]:
    campaign = read_json(campaign_path)
    if not campaign or "cases" not in campaign:
        raise ValueError(f"Campaign metadata/cases not found: {campaign_path}")
    metadata = dict(campaign.get("metadata", {}))
    input_root = data_root or root
    layers = load_layers(input_root, metadata)
    if root.resolve() != input_root.resolve():
        metadata["source_model"] = str(resolve(input_root, metadata.get("source_model", "inputs/regional_context_layers_150m.csv")))
        for key in ("stress_field", "stress_field_metadata", "stress_field_figure"):
            if metadata.get(key):
                metadata[key] = str(resolve(input_root, metadata[key]))
    entries = campaign["cases"]
    rows: list[dict[str, Any]] = []
    all_frames: dict[str, list[tuple[float, Path]]] = {}
    vmax = .1
    for entry in entries:
        row, frames = inspect_case(root, entry, metadata, layers, data_root=input_root)
        rows.append(row)
        all_frames[entry["case_id"]] = frames
        for _, path in frames:
            finite = np.asarray(read_snapshot(path, ("aperture_m",))["aperture_m"], dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                vmax = max(vmax, float(np.max(finite) * 1000))
    vmax = math.ceil(vmax * 10) / 10
    previous = read_json(root / "summary.json")
    old_scale = previous.get("metadata", {}).get("color_scale_max_mm")
    versions = code_provenance()
    renderer_sha = versions["renderer_sha256"]
    geometry_sha = versions["front_geometry_sha256"]
    same_scale = (old_scale is not None and abs(float(old_scale) - vmax) < 1e-12
                  and previous.get("metadata", {}).get("renderer_sha256") == renderer_sha
                  and previous.get("metadata", {}).get("front_geometry_sha256") == geometry_sha)
    previous_rows = {row["case_id"]: row for row in previous.get("cases", [])}
    for row in rows:
        case_id = row["case_id"]
        frames = all_frames[case_id]
        if not frames:
            continue
        time_s, selected = frames[-1]
        row["snapshots"] = [{"time_s": display_time(moment, row["seed_time_s"], row["time_display_mode"]),
                             "solver_time_s": moment, "seed_time_s": row["seed_time_s"],
                             "injection_duration_s": moment - row["seed_time_s"],
                             "raw_npz": relative(path, root),
                             "figure": row["figure"] if abs(moment-time_s) < 1e-8 else f"cases/{case_id}/snapshots/t{display_time(moment,row['seed_time_s'],row['time_display_mode']):010.4f}s.png",
                             "is_terminal": abs(moment-time_s) < 1e-8} for moment, path in frames]
        if not summary_only:
            data = read_snapshot(selected)
            csv_path = root / row["all_cells_csv"]
            previous_row = previous_rows.get(case_id, {})
            csv_current = False
            if csv_path.is_file():
                with gzip.open(csv_path, "rt", encoding="utf-8") as handle:
                    csv_current = "solver_time_s" in handle.readline()
            if (not csv_current or csv_path.stat().st_mtime < selected.stat().st_mtime
                    or previous_row.get("seed_time_s") != row["seed_time_s"]):
                export_cells(csv_path, data, target_overlap(data, layers), row["seed_time_s"])
            output = root / row["figure"]
            changed = (previous_row.get("status") != row["status"] or previous_row.get("quality_flags") != row["quality_flags"]
                       or previous_row.get("terminal_snapshot_audit_sha256") != row.get("terminal_snapshot_audit_sha256")
                       or previous_row.get("target_time_s") != row["target_time_s"]
                       or previous_row.get("injection_rate_m3_s") != row["injection_rate_m3_s"]
                       or previous_row.get("time_display_mode") != row["time_display_mode"])
            if (not same_scale or changed or not frame_render_current(output, selected, row["seed_time_s"], versions)
                    or output.stat().st_mtime < selected.stat().st_mtime):
                render_frame(selected, output, row, layers, vmax, terminal=True)
            if snapshots:
                for frame, (_, path) in zip(row["snapshots"], frames):
                    if frame["is_terminal"]:
                        continue
                    output = root / frame["figure"]
                    if (not same_scale or not frame_render_current(output, path, row["seed_time_s"], versions)
                            or output.stat().st_mtime < path.stat().st_mtime):
                        render_frame(path, output, row, layers, vmax, terminal=False)
            else:
                for frame in row["snapshots"]:
                    if not frame["is_terminal"]:
                        frame["figure"] = None
        else:
            for frame in row["snapshots"]:
                if frame["figure"] and not (root / frame["figure"]).exists():
                    frame["figure"] = None
            if not (root / row["figure"]).is_file():
                row["figure"] = None
            if not (root / row["all_cells_csv"]).is_file():
                row["all_cells_csv"] = None
    modes = sorted({row["time_display_mode"] for row in rows})
    campaign_target = target_time_s(metadata)
    campaign_rate = metadata.get("injection_rate_m3_s")
    nominal_target_volume = (float(campaign_rate) * campaign_target
                             if campaign_rate is not None and modes == ["elapsed_from_seed"] else None)
    metadata.pop("nominal_Q180_volume_m3", None)
    metadata.update({"target_time_s": campaign_target,
                     "target_injection_duration_s": campaign_target if modes == ["elapsed_from_seed"] else metadata.get("target_injection_duration_s"),
                     "nominal_target_volume_m3": nominal_target_volume,
                     "nominal_injected_volume_m3": nominal_target_volume,
                     "target_time_source": "Declared campaign metadata; original raw/config clocks are unchanged",
                     "generated_at": datetime.now(timezone.utc).isoformat(), "color_scale_max_mm": vmax, "renderer_sha256": renderer_sha,
                     "front_geometry_sha256": geometry_sha,
                     "partial_cell_rendering": "Saved whole-cell-average aperture clipped to the exact saved piecewise-linear front polygon; no extra FillF multiplication or division.",
                     "source_evidence_status": "区域综合合成示意，非单井实测；未完成现场物理校准",
                     "counts": {status: sum(row["status"] == status for row in rows) for status in STATUS_LABEL},
                     "case_count": len(rows), "saved_state_case_count": sum(row["last_time_s"] is not None for row in rows),
                     "pressure_flag_case_count": sum(bool(row.get("negative_fluid_cells") or row.get("abs_pnet_gt100mpa_cells") or row.get("accepted_step_pressure_risk_observed") or row.get("physical_pressure_risk_observed_in_target_prefix")) for row in rows),
                     "saved_field_pressure_flag_case_count": sum(bool(row.get("negative_fluid_cells") or row.get("abs_pnet_gt100mpa_cells")) for row in rows),
                     "accepted_step_pressure_risk_case_count": sum(row.get("accepted_step_pressure_risk_observed") is True for row in rows),
                     "independent_snapshot_audit_case_count": sum(row.get("completion_qualification") == "independent_saved_snapshot_prefix_audit" for row in rows),
                     "completion_definition": "Actual target-duration saved state checked by original successful run validation or a separately bound prefix numerical audit; source exit/child/validator status remains unchanged and physical validation is not claimed.",
                     "pressure_thresholds_are_descriptive": True,
                     "area_definition": "A=sum(fill_fraction)*hx*hy; single planar footprint, not two wall faces or supported area",
                     "volume_definition": "V=sum(whole-cell-average aperture_m)*hx*hy; do not multiply fill_fraction again",
                     "new_interpolated_simulation_frames": 0,
                     "time_display_mode": modes[0] if len(modes) == 1 else "mixed",
                     "time_display_modes": modes,
                     "time_definition": ("last_time_s and snapshot.time_s are elapsed injection time from the prescribed seed; solver_time_s and raw NPZ/CSV time_s retain the unchanged solver clock."
                                         if all(row["time_display_mode"] == "elapsed_from_seed" for row in rows)
                                         else "Legacy last_time_s/snapshot.time_s use the solver clock; injection_duration_s separately reports solver_time_s minus seed_time_s. Raw NPZ/CSV time_s is unchanged.")})
    document = clean_json({"metadata": metadata, "cases": rows})
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "summary.json", document)
    fields = list(dict.fromkeys(key for row in document["cases"] for key, value in row.items() if not isinstance(value, (dict, list))))
    csv_output = root / "summary.csv"
    temporary = part_path(csv_output)
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*fields, "quality_flags"], extrasaction="ignore")
            writer.writeheader()
            for row in document["cases"]:
                writer.writerow({**{key: value for key, value in row.items() if key in fields}, "quality_flags": ";".join(row["quality_flags"])})
        atomic_replace(temporary, csv_output)
    finally:
        temporary.unlink(missing_ok=True)
    if not summary_only:
        style()
        render_overviews(root, document["cases"], metadata, layers)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--output", type=Path, help="Separate rendering destination; campaign inputs still resolve relative to --root.")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-snapshots", action="store_true")
    args = parser.parse_args()
    input_root = args.root.resolve()
    root = (args.output or input_root).resolve()
    style()
    document = render_campaign(root, (args.campaign or input_root / "campaign.json").resolve(), summary_only=args.summary_only,
                               snapshots=not args.no_snapshots, data_root=input_root)
    print(json.dumps({"root": str(root), "case_count": len(document["cases"]), "counts": document["metadata"]["counts"], "color_scale_max_mm": document["metadata"]["color_scale_max_mm"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
