"""Synchronize English depth-response figures from actual accepted PL3D states.

Uses immutable, hash-bound full-state records instead of an in-flight mutable
last-state file. Numeric data, independent geometry, pressure and seed-based
mass checks precede plotting. Different-duration points remain explicitly
separate from the qualified 120 s series. No PDE is run or modified here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np

from audit_full_continuation import decode
import build_site
from continuation_publication import adopt_finished, read, sha, write, WET_MODES
from live_update import publish_revision
from maintain_priority_capacity import actual_processes
import render_results as render
from verify_delivery import independent_front_geometry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "live_depth"
STATUS = ROOT / "verification/live_depth_updates_status.json"
BLUE, GRAY = "#0F4D92", "#89949D"
MAIN = [("max_row_length_m", "Maximum fracture length", r"$L_{max}$ / m"),
        ("max_column_height_m", "Maximum fracture height", r"$H_{max}$ / m"),
        ("area_m2", "Fracture footprint area", r"$A$ / m$^2$"),
        ("max_aperture_mm", "Maximum cell-average aperture", r"$w_{max}$ / mm"),
        ("volume_m3", "Fracture fluid volume", r"$V_f$ / m$^3$"),
        ("leakoff_m3", "Cumulative actual leakoff", r"$V_L$ / m$^3$"),
        ("storage_fraction_percent", "Fluid stored in the fracture", "Fraction / %"),
        ("pnet_max_mpa", "Maximum net pressure", r"$p_{net,max}$ / MPa")]
DIAGNOSTICS = [("elapsed_s", "Actual accepted injection duration", "Time / s"),
               ("mass_relative_error", "Global volume-balance residual", "Relative error"),
               ("minimum_fluid_pressure_mpa", "Minimum absolute fluid pressure", "Pressure / MPa"),
               ("pnet_min_mpa", "Minimum net pressure", r"$p_{net,min}$ / MPa"),
               ("target_area_percent", "Footprint inside target coal", "Area fraction / %"),
               ("target_volume_percent", "Fluid volume inside target coal", "Volume fraction / %")]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def tail_records(path: Path, budget: int = 2 ** 20) -> list[dict]:
    if not path.exists():
        return []
    with path.open("rb") as stream:
        offset = max(0, path.stat().st_size - budget)
        stream.seek(offset)
        data = stream.read()
    lines = data.splitlines()
    if offset and lines:
        lines = lines[1:]
    if data and not data.endswith(b"\n"):
        lines = lines[:-1]
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            continue
    return records


def cert_path(run: Path) -> Path:
    mapping = run / "patch_evidence/ssd_spool.json"
    if mapping.exists():
        recovered = False
        try:
            record = read(mapping)
        except (OSError, ValueError):
            # Explicit read-only recovery metadata binds the damaged original
            # mapping and retained SSD journal; never infer a successful run.
            record = read(run / "patch_evidence/ssd_spool_recovered.json")
            assert record["damaged_mapping_sha256"] == sha(mapping)
            recovered = True
        stage = Path(record["SSD_stage"])
        allowed = Path(r"C:\Users\CJHoang\.codex\visualizations\2026\10\27\01a17cf0-de28-79f3-aa3f-7e6f01d3e2cb\coal_pl3d_evidence_spool")
        if not stage.is_relative_to(allowed):
            raise ValueError("Unexpected retained evidence directory")
        path = stage / "accepted_supply_guard/accepted_supply.jsonl"
        if path.exists():
            if recovered:
                assert sha(path) == record["verified_supply_journal_sha256"]
            return path
    return run / "patch_evidence/accepted_supply_guard/accepted_supply.jsonl"


def array_sha(value) -> str:
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def from_full(run: Path, entry: dict) -> tuple[dict, dict]:
    path = Path(entry["full_state"]["path"])
    path.relative_to(run)
    expected = entry["full_state"]
    assert sha(path) == expected["sha256"]
    schema = path.with_name(path.stem + "_schema.json")
    assert sha(schema) == expected["schema_sha256"]
    fr = decode(path)
    cfg = read(run / "config.json")
    manifest = read(run / "continuation_manifest.json")
    prefix = read(run / "prefix_certificate.json")
    certificates = tail_records(cert_path(run), budget=2 ** 21)
    matches = [c for c in certificates if abs(c["time_s"] - float(fr.time)) < 1.e-9
               and c.get("passed") is True and c.get("width_sha256") == array_sha(fr.w)
               and c.get("fluid_pressure_sha256") == array_sha(fr.pFluid)
               and c.get("front_sha256") == array_sha(fr.Ffront)
               and c.get("actual_leakoff_sha256") == array_sha(fr.LkOff)]
    if not matches:
        raise ValueError("Latest full state has no exact accepted supply certificate")
    certificate = matches[-1]
    assert certificate["maximum_leakoff_bound_excess_m3"] <= 1.e-13
    assert certificate["maximum_limited_pressure_error_pa"] <= .01
    if float(fr.time) > manifest["checkpoint_time_s"] + 1.e-9:
        assert 0 < certificate["dt_s"] <= manifest["max_dt_s"] + 1.e-9
    n = fr.mesh.NumberOfElts
    fill = np.zeros(n)
    fill[np.asarray(fr.EltChannel, dtype=int)] = 1.
    fill[np.asarray(fr.EltTip, dtype=int)] = fr.FillF
    active = np.zeros(n, dtype=bool)
    active[np.asarray(fr.EltCrack, dtype=int)] = True
    front = np.asarray(fr.Ffront).copy()
    depth0 = cfg["injection_depth_m"]
    front[:, [1, 3]] = depth0 - front[:, [1, 3]]
    state = {"nx": fr.mesh.nx, "ny": fr.mesh.ny, "hx_m": fr.mesh.hx, "hy_m": fr.mesh.hy,
             "x_m": fr.mesh.CenterCoor[:, 0], "depth_m": depth0 - fr.mesh.CenterCoor[:, 1],
             "fill_fraction": fill, "active": active, "aperture_m": fr.w,
             "net_pressure_pa": fr.pNet, "fluid_pressure_pa": fr.pFluid,
             "front_segments_m": front, "time_s": fr.time}
    info = {"seed_time_s": prefix["original_seed_time_s"], "seed_volume_m3": prefix["original_seed_volume_m3"],
            "leakoff_m3": float(np.sum(fr.LkOffTotal)), "source": str(path), "source_sha256": expected["sha256"],
            "source_schema_sha256": expected["schema_sha256"], "source_run": str(run),
            "exact_supply_certificate": True, "actual_dt_s": certificate["dt_s"]}
    info['numerical_variant'] = manifest['mode']
    if manifest['mode'] in WET_MODES:
        coupling = tail_records(run / 'coupled_acceptance.jsonl', 2 ** 21)
        matches = [r for r in coupling if abs(r['time_s']-float(fr.time)) < 1.e-9
                   and r['width_sha256'] == array_sha(fr.w)
                   and r['pressure_sha256'] == array_sha(fr.pFluid)
                   and r['front_sha256'] == array_sha(fr.Ffront)
                   and r['leakoff_sha256'] == array_sha(fr.LkOff)]
        assert matches and matches[-1]['independent_geometry']['passed'] is True
        info.update(spatial_discretization=manifest['spatial_discretization'],
                    changed_discretization_start_time_s=manifest['changed_discretization_start_time_s'],
                    whole_history_recomputed_with_new_scheme=False)
    return state, info


def metrics(state: dict, info: dict, case: dict, layers: list) -> dict:
    active = np.asarray(state["active"], dtype=bool)
    width = np.asarray(state["aperture_m"])
    pf = np.asarray(state["fluid_pressure_pa"])[active]
    pn = np.asarray(state["net_pressure_pa"])[active]
    fill = np.asarray(state["fill_fraction"])
    assert np.all(np.isfinite(width)) and np.min(width) >= -1.e-10
    assert np.all(np.isfinite(pf)) and np.min(pf) >= 0 and np.all(np.isfinite(pn))
    assert np.all(np.isfinite(fill)) and np.min(fill) >= 0 and np.max(fill) <= 1
    assert np.all(fill[~active] == 0)
    _, geometry = independent_front_geometry(state)
    assert geometry["passed"], str(geometry)
    hx, hy = float(state["hx_m"]), float(state["hy_m"])
    elapsed = float(state["time_s"]) - info["seed_time_s"]
    assert 0 <= elapsed <= 120. + 1.e-7
    volume = float(width.sum() * hx * hy)
    leakoff = float(info["leakoff_m3"])
    supplied = info["seed_volume_m3"] + .03 * elapsed
    mass = abs(volume + leakoff - supplied) / max(supplied, 1.e-15)
    assert mass <= 1.e-6 and leakoff >= -1.e-13
    matrix = fill.reshape(int(state["ny"]), int(state["nx"]))
    area = float(fill.sum() * hx * hy)
    overlap = render.target_overlap(state, layers)
    front = state["front_segments_m"]
    result = {"case_id": case["case_id"], "depth_m": case["injection_depth_m"], "elapsed_s": elapsed,
              "qualified120": case["status"] == "completed", "max_row_length_m": float(matrix.sum(axis=1).max() * hx),
              "max_column_height_m": float(matrix.sum(axis=0).max() * hy), "area_m2": area,
              "max_aperture_mm": float(width.max() * 1000), "volume_m3": volume, "leakoff_m3": leakoff,
              "storage_fraction_percent": 100 * volume / supplied,
              "pnet_max_mpa": float(pn.max() / 1.e6), "pnet_min_mpa": float(pn.min() / 1.e6),
              "minimum_fluid_pressure_mpa": float(pf.min() / 1.e6), "mass_relative_error": mass,
              "target_area_percent": 100 * float(np.sum(fill * overlap) * hx * hy) / area,
              "target_volume_percent": 100 * float(np.sum(width * overlap) * hx * hy) / max(volume, 1.e-15),
              "front_length_envelope_m": float(np.ptp(front[:, [0, 2]])),
              "front_height_envelope_m": float(np.ptp(front[:, [1, 3]])),
              "geometry_audit": geometry, **info}
    if result["qualified120"]:
        assert abs(elapsed - 120.) < 1.e-7
    return result


def execution_state(run: Path, active_outputs: set[str]) -> str:
    failure = run / "failure.json"
    if failure.exists():
        try:
            if read(failure):
                return "stopped before target"
        except (OSError, ValueError, TypeError):
            pass
    execution = run / "execution.json"
    if execution.exists():
        try:
            result = read(execution)
        except (OSError, ValueError, TypeError):
            return "interrupted; exit record unreadable"
        if result.get("return_code") == 1:
            return "stopped before target"
        if result.get("return_code") == 0:
            return "target reached; qualification pending"
    if os.path.normcase(str(run.resolve())) in active_outputs:
        return "continuation"
    return "interrupted; no active solver"


def collect(document: dict, cache: dict) -> tuple[list, list]:
    layers = render.load_layers(ROOT, document["metadata"])
    active_outputs = set(actual_processes())
    jobs = {}
    for name in ("strict_v17_launches.json", "strict_v17_supplement_launches.json", "wet_v24_launches.json", "cycle_v26_launches.json"):
        path = ROOT / "verification" / name
        if path.exists():
            for row in read(path):
                jobs.setdefault(row["case_id"], []).append(row)
    rows, rejected = [], []
    for case in document["cases"]:
        identifier = case["case_id"]
        try:
            available=[]
            for candidate_job in jobs.get(identifier, []):
                candidate_entries=tail_records(Path(candidate_job['output']) / 'capture/accepted_full_index.jsonl',65536)
                if candidate_entries:
                    available.append((float(candidate_entries[-1]['time_s']),candidate_job,candidate_entries))
            # A new restart can begin at an earlier checkpoint. Never replace
            # a later checked field with that earlier branch merely by recency.
            _,job,entries=max(available,key=lambda a:a[0]) if available else (None,None,[])
            if case["status"] != "completed" and entries:
                entry = entries[-1]
                key = (entry["full_state"]["path"], entry["full_state"]["sha256"], False)
                if key not in cache:
                    state, info = from_full(Path(job["output"]), entry)
                    cache[key] = metrics(state, info, case, layers)
                row = dict(cache[key])
                row["run_state"] = execution_state(Path(job["output"]), active_outputs)
            else:
                if not case.get("raw_npz") or case.get("leakoff_m3") is None:
                    raise ValueError("No certified saved field available yet")
                path = (ROOT / case["raw_npz"]).resolve()
                digest = sha(path)
                key = (str(path), digest, case["status"] == "completed")
                if key not in cache:
                    state = render.read_snapshot(path)
                    seed_path = ROOT / case["run_directory"] / "results/seed_state.npz"
                    seed = render.read_snapshot(seed_path)
                    seed_volume = float(np.sum(seed["aperture_m"]) * seed["hx_m"] * seed["hy_m"])
                    info = {"seed_time_s": case["seed_time_s"], "seed_volume_m3": seed_volume,
                            "leakoff_m3": case["leakoff_m3"], "source": str(path), "source_sha256": digest,
                            "source_run": str((ROOT / case["run_directory"]).resolve()), "exact_supply_certificate": None}
                    info['numerical_variant'] = case.get('numerical_variant')
                    if info['numerical_variant'] in WET_MODES:
                        numerical = read(ROOT / case['run_directory'] / 'continuation_manifest.json')
                        info.update(spatial_discretization=numerical['spatial_discretization'],
                                    changed_discretization_start_time_s=numerical['changed_discretization_start_time_s'],
                                    whole_history_recomputed_with_new_scheme=False)
                    cache[key] = metrics(state, info, case, layers)
                    assert sha(path) == digest
                row = dict(cache[key])
                row["run_state"] = "qualified 120 s" if row["qualified120"] else "earlier saved state"
            rows.append(row)
        except (OSError, ValueError, KeyError, AssertionError) as error:
            rejected.append({"case_id": identifier, "reason": type(error).__name__ + ": " + str(error)})
    return rows, rejected


def savefig(fig, stem: str) -> dict:
    files = {}
    for suffix in ("png", "pdf", "svg"):
        path = OUT / (stem + "." + suffix)
        temporary = path.with_name("." + path.stem + ".tmp." + suffix)
        fig.savefig(temporary, dpi=300, facecolor="white")
        temporary.replace(path)
        files[suffix] = path.relative_to(ROOT).as_posix()
    plt.close(fig)
    return files


def panel_figure(rows: list, definitions: list, layers: list, *, qualified_only: bool, diagnostic: bool) -> dict:
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "svg.fonttype": "none", "pdf.fonttype": 42})
    columns = 2
    nrows = math.ceil(len(definitions) / columns)
    fig, axes = plt.subplots(nrows, columns, figsize=(15.4, nrows * 2.45 + 1.1), sharex=True)
    depths = np.arange(1950., 2101., 3.)
    by_depth = {row["depth_m"]: row for row in rows}
    for index, (ax, (key, title, ylabel)) in enumerate(zip(axes.flat, definitions)):
        final = np.asarray([by_depth[z][key] if z in by_depth and by_depth[z]["qualified120"] else np.nan for z in depths])
        if key == "mass_relative_error":
            final = np.maximum(final, 1.e-16)
        ax.plot(depths, final, "o-", color=BLUE, ms=4.1, lw=1.5, zorder=4)
        if not qualified_only:
            partial = [row for row in rows if not row["qualified120"]]
            values = [max(row[key], 1.e-16) if key == "mass_relative_error" else row[key] for row in partial]
            ax.scatter([row["depth_m"] for row in partial], values, marker="D", s=24,
                       facecolors="none", edgecolors=GRAY, lw=.9, zorder=3)
        for layer in layers:
            if layer["is_target_coal"]:
                ax.axvspan(layer["z_top_m"], layer["z_bottom_m"], color="#DCE6D6", alpha=.45, zorder=-1)
        ax.set_title(f"({chr(97 + index)}) {title}", loc="left", fontsize=11, fontweight="bold", color="#20394A")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1947, 2103)
        ax.xaxis.set_major_locator(MultipleLocator(30))
        ax.xaxis.set_minor_locator(MultipleLocator(3))
        ax.grid(axis="y", color="#D6DCE0", lw=.5)
        if key == "mass_relative_error":
            ax.set_yscale("log")
            ax.axhline(1.e-6, color="#B64342", lw=.8, ls="--")
        if key in ("storage_fraction_percent", "target_area_percent", "target_volume_percent"):
            ax.set_ylim(-3, 103)
        if key == "elapsed_s":
            ax.axhline(120, color=BLUE, lw=.9, ls="--")
            ax.set_ylim(0, 125)
    for ax in axes[-1, :]:
        ax.set_xlabel("Perforation measured depth (MD) / m")
    count = sum(row["qualified120"] for row in rows)
    label = "QUALIFIED 120 s RESULTS" if qualified_only else "ACCEPTED STATES / LIVE DEPTH RESPONSE"
    fig.suptitle(f"Coal PL3D | {label}\nQ = 1.8 m³/min | target = 120 s | qualified {count}/51", x=.075, ha="left", y=.988,
                 fontsize=14, color="#20394A", fontweight="bold")
    handles = [Line2D([], [], color=BLUE, marker="o", ms=5, label="Qualified 120 s; gaps remain unfilled")]
    if not qualified_only:
        handles.append(Line2D([], [], ls="", marker="D", mfc="none", mec=GRAY, label="Latest accepted; injection duration varies"))
    handles.append(Patch(facecolor="#DCE6D6", alpha=.6, label="Target coal interval"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .044), ncol=len(handles), frameon=False, fontsize=10)
    note = "Lmax / Hmax: maxima of FillF-weighted row / column lengths. Area: one planar footprint. Aperture: saved cell average."
    if diagnostic:
        note = "Target-coal fractions use cell/layer overlap. Zero mass residuals are shown at 1e-16. Numerical checks do not establish field calibration."
    fig.text(.075, .022, note, fontsize=8.1, color="#55636F")
    method_note = "Saved states only; no temporal/depth interpolation."
    if any(row.get('numerical_variant') in WET_MODES for row in rows):
        method_note = "Wet-area / wet-face flow in continued segments; original prefixes retained."
    fig.text(.075, .007, method_note + " Updated " + utc()[:19] + " UTC.", fontsize=8.1, color="#55636F")
    fig.tight_layout(rect=(.015, .078, .995, .98), h_pad=1.2, w_pad=2.)
    stem = "Qualified_120s_Depth_Metrics_EN" if qualified_only else "Live_Depth_Diagnostics_EN" if diagnostic else "Live_Depth_Metrics_EN"
    return savefig(fig, stem)


def export_csv(path: Path, rows: list) -> None:
    scalar = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
    columns = list(dict.fromkeys(k for row in scalar for k in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(scalar)
    temporary.replace(path)


def publish(cache: dict, previous: str | None) -> tuple[str, dict]:
    adopted = adopt_finished(ROOT)
    if adopted:
        render.style()
        document = render.render_campaign(ROOT, ROOT / "campaign.json", summary_only=False, snapshots=False)
    else:
        document = read(ROOT / "summary.json")
    actual_solver_count = len(actual_processes())
    rows, rejected = collect(document, cache)
    identity = hashlib.sha256(json.dumps([rows, rejected, actual_solver_count], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if identity == previous:
        return identity, {"heartbeat_only": True, "qualified_case_count": sum(row["qualified120"] for row in rows)}
    layers = render.load_layers(ROOT, document["metadata"])
    outputs = {"live": panel_figure(rows, MAIN, layers, qualified_only=False, diagnostic=False),
               "qualified": panel_figure(rows, MAIN, layers, qualified_only=True, diagnostic=False),
               "diagnostics": panel_figure(rows, DIAGNOSTICS, layers, qualified_only=False, diagnostic=True)}
    export_csv(OUT / "depth_metrics_latest.csv", rows)
    export_csv(OUT / "depth_metrics_qualified120.csv", [row for row in rows if row["qualified120"]])
    archive = OUT / "archived_before_sync"
    if not archive.exists():
        archive.mkdir()
        for stem in ("overview", "pressure_diagnostics"):
            for path in (ROOT / "figures").glob(stem + ".*"):
                if path.is_file():
                    shutil.copy2(path, archive / path.name)
    for kind, original in (("live", "overview"), ("diagnostics", "pressure_diagnostics")):
        for suffix, source in outputs[kind].items():
            target = ROOT / "figures" / (original + "." + suffix)
            temporary = target.with_name("." + target.name + ".sync.tmp")
            shutil.copyfile(ROOT / source, temporary)
            temporary.replace(target)
        write(ROOT / "figures" / (original + ".provenance.json"), {"kind": "live_accepted_depth_metrics",
              "live_manifest": "live_depth/manifest.json", "source_identity": identity, "same_duration_comparison": False,
              "qualified_120_series_separate": True, "maximum_length_definition": "max_z sum_x(FillF)*dx",
              "maximum_height_definition": "max_x sum_z(FillF)*dy"})
    qualified = sum(row["qualified120"] for row in rows)
    manifest = {"passed": True, "generated_utc": utc(), "refresh_interval_s": 60,
                "qualified_case_count": qualified, "planned_case_count": 51, "accepted_case_count": len(rows),
                "source_identity": identity, "outputs": outputs, "source_rows": rows, "rejected_sources": rejected,
                "csv_latest": "live_depth/depth_metrics_latest.csv", "csv_qualified": "live_depth/depth_metrics_qualified120.csv",
                "no_interpolation": True, "extra_FillF_width_scaling": False,
                "png_replaced_in_original_webpage": True,
                "figure_sha256": {path: sha(ROOT / path) for files in outputs.values() for path in files.values()}}
    write(OUT / "manifest.json", manifest)
    quick = ROOT / "quick_figures/manifest.json"
    if quick.exists() and read(quick).get("qualified_case_count") != qualified:
        # Runs only when a new terminal state is independently qualified.
        subprocess.run([sys.executable, "-B", str(ROOT / "code/build_available120_figures.py")],
                       cwd=ROOT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    revision = hashlib.sha256((identity + sha(ROOT / "summary.json")).encode()).hexdigest()[:20]
    document = read(ROOT / "summary.json")
    runtime = document["metadata"].get("runtime_status", {})
    runtime.update(actual_solver_count=actual_solver_count, checked_utc=utc())
    if any(row.get('numerical_variant') in WET_MODES for row in rows):
        runtime['note'] = ('续算已恢复。新续算在流量离散中计入前缘实际充填面积与连通边长，'
                           '各层滤失系数、地应力、排量和120 s目标保持不变。'
                           '续算从已验证存档接续；早期历史未按新离散方法重算。'
                           '120 s终态须经独立检查后计入完成数。')
        runtime['incident_note'] = runtime['note']
    document["metadata"].update(live_revision=revision, live_updates_active=True, live_poll_seconds=10,
                                live_updated_utc=utc(), live_depth_metrics="live_depth/manifest.json",
                                runtime_status=runtime)
    write(ROOT / "summary.json", document)
    result = build_site.build_site(ROOT, ROOT / "summary.json")
    assert not result["missing_referenced_files"], result["missing_referenced_files"]
    publish_revision(ROOT, revision, True, document["metadata"]["counts"])
    return identity, {"revision": revision, "qualified_case_count": qualified, "accepted_case_count": len(rows),
                      "rejected_source_count": len(rejected), "adopted_case_ids": adopted,
                      "actual_PDE_count": len(actual_processes()), "missing_referenced_files": []}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = OUT / "publisher.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    previous, cache, generations, last = None, {}, 0, {}
    try:
        while not (OUT / "publisher.stop").exists():
            started = time.monotonic()
            try:
                previous, result = publish(cache, previous)
                if not result.get("heartbeat_only"):
                    generations += 1
                    last = result
                elif last:
                    document = read(ROOT / "summary.json")
                    publish_revision(ROOT, last["revision"], True, document["metadata"]["counts"])
                write(STATUS, {"status": "once_complete" if args.once else "watching", "pid": os.getpid(),
                               "updated_utc": utc(), "generation_count": generations, "cycle_wall_s": time.monotonic() - started,
                               "refresh_interval_s": 60, "worker_threads": 1, "solver_processes_stopped": False, **last})
            except Exception as error:
                write(STATUS, {"status": "retry_after_error", "pid": os.getpid(), "updated_utc": utc(),
                               "generation_count": generations, "error": str(error), "traceback": traceback.format_exc()})
                print(traceback.format_exc(), flush=True)
                if args.once:
                    raise
            if args.once:
                break
            time.sleep(max(1., 60 - (time.monotonic() - started)))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
