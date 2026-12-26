"""Coal-section counterpart of the B106 three-panel fracture atlas.

Uses only real completed saved states for the new Q=.03 campaign. The principal
L(z) and H(x) are FillF-weighted strip-average occupied lengths. Cell-count and
true polygon scanline metrics are exported alongside, with distinct names.
Original B106 violin construction and collision-aware inset placement are
retained as unmodified reference code. No PDE is run by this module.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, MaxNLocator
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from render_results import inspect_case, target_time_s
from fracture_geometry import (front_components, front_path, polygon_area,
                               polygon_rectangle_area, scanline_intervals)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "composite_figure/reference_code"
INSET_SOURCE = Path("G:/thesis_code/Fortran转Python_sr311/research/b106_length_height_violin_20261022")
INK = "#20394a"
LITH_COLORS = {"coal": "#44464b", "mudstone": "#c8c8c3", "carbonaceous_mudstone": "#92908a",
               "sandy_mudstone": "#cec6ad", "siltstone": "#ded7b9", "fine_sandstone": "#efe4b9",
               "argillaceous_parting": "#a7a69f", "sandy_parting": "#c2b797",
               "limestone": "#c5d8dd", "bauxitic_mudstone": "#bfb19d"}
UNIT_NAMES = {"Taiyuan Fm regional context": "太原组\n区域段",
              "Taiyuan–Benxi transition": "太原—本溪\n过渡段",
              "Taiyuan–Benxi transition roof": "煤群顶板",
              "No.8+9 target coal interval": "8+9号煤群",
              "Benxi regional floor context": "煤群底板",
              "Benxi Fm regional context": "本溪组\n区域段",
              "Basal Benxi regional context": "本溪组底部"}
LITH_NAMES = {"coal": "煤层", "mudstone": "泥岩", "carbonaceous_mudstone": "炭质泥岩",
              "sandy_mudstone": "砂质泥岩", "siltstone": "粉砂岩", "fine_sandstone": "细砂岩",
              "argillaceous_parting": "泥质夹矸", "sandy_parting": "砂质夹矸",
              "limestone": "灰岩", "bauxitic_mudstone": "铝土质泥岩"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def reference_modules() -> tuple[Any, Any]:
    """Import unmodified, hash-recorded reference algorithms without old data."""
    sys.path.insert(0, str(REFERENCE))
    try:
        import inset_layout
        spec = importlib.util.spec_from_file_location("coal_reference_plot", REFERENCE / "plot_length_height.py")
        if spec is None or spec.loader is None:
            raise ImportError("Cannot load frozen reference plotting code")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    inset_layout.front_path = front_path
    inset_layout.inset_label = lambda name, depth: f"{name}\n起裂深度 {depth:.1f} m"
    return module, inset_layout


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    jumps = np.flatnonzero(np.diff(ids) > 1)
    return list(zip(np.r_[ids[0], ids[jumps + 1]].tolist(), np.r_[ids[jumps], ids[-1]].tolist()))


def lobe_peaks(depth: np.ndarray, width: np.ndarray) -> list[int]:
    """Original B106 unsmoothed .6/.5/2m two-peak criterion."""
    if not np.any(width > 0):
        return []
    padded = np.r_[-np.inf, width, -np.inf]
    candidates = [i for i in range(len(width)) if padded[i + 1] >= padded[i] and padded[i + 1] > padded[i + 2]
                  and width[i] >= .6 * width.max()]
    chosen = [candidates[0]]
    for p in candidates[1:]:
        q = chosen[-1]
        if width[q:p + 1].min() < .5 * min(width[q], width[p]) and depth[p] - depth[q] > 2.:
            chosen.append(p)
        elif width[p] > width[q]:
            chosen[-1] = p
    return chosen


def load_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def analyse_state(case: dict[str, Any], state: dict[str, np.ndarray], path: Path) -> tuple[dict, list[dict], list[dict], Any]:
    nx, ny = int(state["nx"]), int(state["ny"])
    hx, hy = float(state["hx_m"]), float(state["hy_m"])
    xgrid, zgrid = state["x_m"].reshape(ny, nx), state["depth_m"].reshape(ny, nx)
    order = np.argsort(zgrid[:, 0])
    if not np.allclose(xgrid, xgrid[0][None, :]) or not np.allclose(zgrid, zgrid[:, :1]):
        raise ValueError(f"Non-Cartesian state: {path}")
    x, z = xgrid[0], zgrid[order, 0]
    active = state["active"].astype(bool).reshape(ny, nx)[order]
    fill = state["fill_fraction"].reshape(ny, nx)[order]
    w = state["aperture_m"].reshape(ny, nx)[order] * 1000
    front = state["front_segments_m"]
    source_x = float(state["source_actual_x_m"])
    source_z = float(state["source_actual_depth_m"])
    if not np.all(np.isfinite(fill)) or np.min(fill) < -1e-10 or np.max(fill) > 1 + 1e-10:
        raise ValueError(f"Invalid occupancy in {case['case_id']}")
    if not np.allclose(fill[~active], 0., atol=1e-10):
        raise ValueError(f"Positive FillF outside active set: {case['case_id']}")
    count_l = active.sum(axis=1) * hx
    fill_l = fill.sum(axis=1) * hx
    count_h = active.sum(axis=0) * hy
    fill_h = fill.sum(axis=0) * hy
    poly_area = polygon_area(front)
    fill_area = float(fill.sum() * hx * hy)
    top, bottom = float(front[:, [1, 3]].min()), float(front[:, [1, 3]].max())
    left_bound, right_bound = float(front[:, [0, 2]].min()), float(front[:, [0, 2]].max())
    i0 = int(np.argmin(np.abs(x - source_x)))
    column_w = np.where(active[:, i0], w[:, i0], 0)
    peaks = lobe_peaks(z, column_w)
    tied = np.flatnonzero(np.isclose(fill_l, fill_l.max(), rtol=0, atol=1e-10))
    j_ref = int(min(tied, key=lambda j: (abs(z[j] - source_z), z[j])))
    # Allocate the source-crossing cell by its true within-cell front geometry;
    # retain the saved FillF as the authoritative total strip occupancy.
    split = np.clip((source_x - (x - hx / 2)) / hx, 0, 1)
    crossing = np.flatnonzero((x - hx / 2 < source_x) & (x + hx / 2 > source_x))
    for i in crossing:
        z0, z1 = z[j_ref] - hy / 2, z[j_ref] + hy / 2
        area_left = polygon_rectangle_area(front, x[i] - hx / 2, source_x, z0, z1)
        area_right = polygon_rectangle_area(front, source_x, x[i] + hx / 2, z0, z1)
        if area_left + area_right > 1e-15:
            split[i] = area_left / (area_left + area_right)
        elif fill[j_ref, i] > 1e-9:
            raise ValueError("Source-crossing cell occupancy and front disagree")
    left = float(np.sum(fill[j_ref] * split) * hx)
    right = float(fill_l[j_ref] - left)
    rows = []
    for j in np.flatnonzero(fill_l > 1e-12):
        intervals = scanline_intervals(front, float(z[j]), axis="depth")
        poly_length = float(sum(b - a for a, b in intervals))
        rows.append({"case_id": case["case_id"], "row_depth_m": float(z[j]),
                     "row_top_depth_m": max(float(z[j] - hy / 2), top),
                     "row_bottom_depth_m": min(float(z[j] + hy / 2), bottom),
                     "length_fill_mean_m": float(fill_l[j]), "length_active_count_m": float(count_l[j]),
                     "length_polygon_scanline_m": poly_length,
                     "polygon_scanline_segments": len(intervals),
                     "length_polygon_scanline_envelope_m": float(intervals[-1][1] - intervals[0][0]) if intervals else 0.,
                     "active_segments": len(contiguous_runs(active[j])),
                     "max_aperture_mm": float(np.max(np.where(active[j], w[j], 0)))})
    columns = []
    for i in np.flatnonzero(fill_h > 1e-12):
        intervals = scanline_intervals(front, float(x[i]), axis="x")
        columns.append({"case_id": case["case_id"], "column_x_m": float(x[i]),
                        "height_fill_mean_m": float(fill_h[i]), "height_active_count_m": float(count_h[i]),
                        "height_polygon_scanline_m": float(sum(b - a for a, b in intervals)),
                        "polygon_scanline_segments": len(intervals)})
    metrics = {"case_id": case["case_id"], "injection_depth_m": source_z,
               "L_max_fill_mean_m": float(fill_l.max()), "H_max_fill_mean_m": float(fill_h.max()),
               "L_max_active_count_m": float(count_l.max()), "H_max_active_count_m": float(count_h.max()),
               "L_max_polygon_scanline_m": max((r["length_polygon_scanline_m"] for r in rows), default=0),
               "H_max_polygon_scanline_m": max((c["height_polygon_scanline_m"] for c in columns), default=0),
               "length_front_envelope_m": right_bound - left_bound,
               "height_front_envelope_m": bottom - top, "front_top_depth_m": top, "front_bottom_depth_m": bottom,
               "L_max_ref_row_depth_m": float(z[j_ref]), "L_max_tied_rows": len(tied),
               "L_left_fill_mean_m": left, "L_right_fill_mean_m": right,
               "L_half_sum_error_m": left + right - float(fill_l.max()),
               "body_depth_m": float(z[int(np.argmax(column_w))]),
               "body_aperture_mm": float(column_w.max()), "lobe_count": len(peaks),
               "lobe_peak_depths_m": ";".join(f"{z[p]:.12g}" for p in peaks),
               "max_aperture_mm": float(w.max()), "area_fill_m2": fill_area,
               "area_front_polygon_m2": float(poly_area), "area_fill_front_difference_m2": fill_area - poly_area,
               "volume_m3": float(np.sum(state["aperture_m"]) * hx * hy), "hx_m": hx, "hy_m": hy,
               "raw_solver_time_s": float(state["time_s"]), "source_npz_sha256": hash_file(path),
               "source_npz": str(path.resolve()), "rows_with_active_gaps": sum(r["active_segments"] > 1 for r in rows),
               "rows_with_polygon_gaps": sum(r["polygon_scanline_segments"] > 1 for r in rows)}
    face = SimpleNamespace(x_edges=x[0] - hx / 2 + hx * np.arange(nx + 1),
                           u_edges=z[0] - hy / 2 + hy * np.arange(ny + 1),
                           aperture_mm=np.ma.masked_where(~active, w), front=front,
                           injection_u_m=source_z)
    return metrics, rows, columns, face


def load_layers(root: Path, metadata: dict) -> list[dict]:
    path = resolve(root, metadata.get("source_model", "inputs/regional_context_layers_150m.csv"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("z_top_m", "z_bottom_m", "E_static_GPa", "shmin_MPa"):
            row[key] = float(row[key])
        row["is_target_coal"] = str(row["is_target_coal"]).lower() in {"1", "true"}
    return rows


def latest_state(directory: Path, target: float) -> Path | None:
    matches = []
    for path in directory.glob("state_*.npz"):
        try:
            with np.load(path, allow_pickle=False) as z:
                t = float(z["time_s"])
            if abs(t - target) < 1e-6:
                matches.append(path)
        except (OSError, ValueError):
            continue
    return matches[0] if matches else None


def collect(root: Path, campaign: dict, *, smoke: bool = False) -> dict:
    layers = load_layers(root, campaign["metadata"])
    requested_duration = target_time_s(campaign["metadata"])
    metrics, rows, columns, faces, availability, identities = [], [], [], {}, [], []
    config_identities = []
    configs = []
    for case in campaign["cases"]:
        config_path = resolve(root, case["config"])
        config = read_json(config_path)
        configs.append(config)
        config_identities.append({"case_id": case["case_id"], "path": str(config_path.resolve()),
                                  "sha256": hash_file(config_path) if config_path.is_file() else None,
                                  "field_sha256": config.get("geology", {}).get("field_sha256")})
        run = resolve(root, case["run_directory"])
        result = run / "results"
        checked, _ = inspect_case(root, case, campaign["metadata"], layers)
        seed = float(checked["seed_time_s"])
        target = float(checked["solver_target_time_s"])
        valid = (checked["status"] == "completed" and checked["target_state_numeric_validation_passed"] is True
                 and checked.get("raw_npz") is not None and abs(target - seed - requested_duration) < 1e-6)
        path = resolve(root, checked["raw_npz"]) if valid else None
        if not smoke and config and not np.isclose(config["injection_rate_m3_s"], .03, rtol=0, atol=1e-14):
            raise ValueError(f"Old-rate input is forbidden in the new composite: {case['case_id']}")
        if not smoke and config and config.get("geology", {}).get("provider") != "tabulated_layered":
            raise ValueError(f"Missing requested 2D heterogeneous geology: {case['case_id']}")
        availability.append({"case_id": case["case_id"], "injection_depth_m": case["injection_depth_m"],
                             "status": checked["status"], "eligible_target_state": valid,
                             "target_injection_duration_s": requested_duration,
                             "execution_return_code": checked["source_execution_return_code"],
                             "validation_passed": checked["validation_passed"],
                             "source_child_execution_passed": checked["source_child_execution_passed"],
                             "completion_qualification": checked["completion_qualification"],
                             "target_state_numeric_validation_passed": checked["target_state_numeric_validation_passed"],
                             "terminal_snapshot_audit": checked.get("terminal_snapshot_audit_json"),
                             "terminal_snapshot_audit_sha256": checked.get("terminal_snapshot_audit_sha256"),
                             "terminal_snapshot_original_validator_passed": checked.get("terminal_snapshot_original_validator_passed")})
        if not valid:
            continue
        before = hash_file(path)
        data = load_state(path)
        if not np.isclose(float(data["source_actual_depth_m"]), case["injection_depth_m"], atol=1e-9):
            raise ValueError("NPZ source depth disagrees with campaign")
        metric, r, c, face = analyse_state(case, data, path)
        metric.update(injection_duration_s=float(data["time_s"]) - seed,
                      injection_rate_m3_s=config["injection_rate_m3_s"],
                      completion_qualification=checked["completion_qualification"],
                      terminal_snapshot_audit_sha256=checked.get("terminal_snapshot_audit_sha256"),
                      original_validation_passed=checked["validation_passed"],
                      source_execution_return_code=checked["source_execution_return_code"])
        metrics.append(metric); rows.extend(r); columns.extend(c); faces[case["case_id"]] = face
        identities.append({"case_id": case["case_id"], "path": str(path.resolve()), "sha256_before": before,
                           "sha256_after": hash_file(path), "unchanged": hash_file(path) == before})
    return {"metrics": metrics, "rows": rows, "columns": columns, "faces": faces,
            "availability": availability, "layers": layers, "identities": identities, "configs": configs,
            "config_identities": config_identities}


def well_profile(config: dict, layers: list[dict], root: Path, *, smoke: bool) -> tuple[list[dict], dict]:
    depth = np.linspace(1950, 2100, 1501)
    configured = config["layers"]
    tops = np.array([r["top_depth_m"] for r in configured])
    index = np.searchsorted(tops, depth, side="right") - 1
    baseline = np.array([configured[i]["stress_pa"] for i in index])
    field_meta = {"provider": config.get("geology", {}).get("provider"), "actual_heterogeneous_field_sampled": False}
    background = np.zeros_like(depth)
    residual = np.zeros_like(depth)
    geo = config.get("geology", {})
    if geo.get("provider") == "tabulated_layered":
        raw = Path(geo["field_file"])
        # Generated configurations use absolute frozen-field paths. Resolve a
        # relative field beside the case config only through the caller below.
        path = raw if raw.is_absolute() else root / raw
        if hash_file(path) != geo["field_sha256"]:
            raise ValueError("Frozen 2D stress field hash differs")
        with np.load(path, allow_pickle=False) as z:
            interpolation = RegularGridInterpolator((z["depth_m"], z["x_m"]), z["stress_background_pa"], bounds_error=True)
            background = interpolation(np.column_stack((depth, np.zeros_like(depth))))
        reference = np.array([configured[i]["stress_background_reference_pa"] for i in index])
        residual = background - reference
        field_meta.update(field_file=str(path.resolve()), field_sha256=hash_file(path),
                          actual_heterogeneous_field_sampled=True,
                          rule="layer.stress_pa + bilinear(background) - layer.reference")
    elif not smoke:
        raise ValueError("The requested composite must use the new tabulated 2D heterogeneous stress field")
    total = baseline + residual
    layer_tops = np.array([r["z_top_m"] for r in layers])
    layer_idx = np.clip(np.searchsorted(layer_tops, depth, side="right") - 1, 0, len(layers) - 1)
    records = [{"depth_m": float(d), "x_m": 0., "stress_total_MPa": float(s / 1e6),
                "stress_layer_baseline_MPa": float(b / 1e6), "stress_residual_MPa": float(r / 1e6),
                "E_original_layer_GPa": layers[int(i)]["E_static_GPa"],
                "E_applied_uniform_GPa": config["young_modulus_pa"] / 1e9,
                "source_layer": layers[int(i)]["display_id"]} for d, s, b, r, i in zip(depth, total, baseline, residual, layer_idx)]
    return records, field_meta


def make_dataset(ref: Any, values: dict) -> Any:
    cases, profiles = [], defaultdict(list)
    for row in values["metrics"]:
        peaks = tuple(float(v) for v in row["lobe_peak_depths_m"].split(";")) if row["lobe_count"] >= 2 else ()
        cases.append(ref.Case(row["case_id"], row["injection_depth_m"], row["front_top_depth_m"], row["front_bottom_depth_m"],
                              row["L_max_fill_mean_m"], row["H_max_fill_mean_m"], row["body_depth_m"], peaks,
                              row["L_left_fill_mean_m"], row["L_right_fill_mean_m"]))
    for row in values["rows"]:
        profiles[row["case_id"]].append(ref.Row(row["row_top_depth_m"], row["row_bottom_depth_m"],
                                             row["length_fill_mean_m"], row["max_aperture_mm"]))
    layers = [ref.Layer(i + 1, r["z_top_m"], r["z_bottom_m"], r["shmin_MPa"], r["E_static_GPa"]) for i, r in enumerate(values["layers"])]
    groups = []
    for i, row in enumerate(values["layers"]):
        label = row["stratigraphic_unit"]
        if groups and groups[-1]["label"] == label:
            groups[-1].update(bottom=row["z_bottom_m"], last=i + 1)
        else:
            groups.append({"label": label, "top": row["z_top_m"], "bottom": row["z_bottom_m"], "first": i + 1, "last": i + 1})
    strata = [ref.Stratum(UNIT_NAMES.get(g["label"], g["label"]), "", "", g["top"], g["bottom"], g["first"], g["last"]) for g in groups]
    return ref.Dataset(cases, dict(profiles), layers, strata, values["faces"], {})


def select_insets(values: dict, count: int = 6) -> list[tuple[str, str, str]]:
    metrics = values["metrics"]
    if not metrics:
        return []
    selected = np.unique(np.rint(np.linspace(0, len(metrics) - 1, min(count, len(metrics)))).astype(int))
    result = []
    for position, i in enumerate(selected):
        row = metrics[int(i)]; z = row["injection_depth_m"]
        host = next((r for r in values["layers"] if r["z_top_m"] <= z < r["z_bottom_m"]), values["layers"][-1])
        label = LITH_NAMES.get(host["lithology"], "代表裂缝")
        if host["lithology"] == "coal" and not host["is_target_coal"]:
            label = "非目标薄煤层"
        result.append((row["case_id"], label, "below" if position % 2 == 0 else "above"))
    return result


def draw_composite(values: dict, campaign: dict, profile: list[dict], output: Path, *, dpi: int, smoke: bool) -> dict:
    ref, insets_module = reference_modules()
    data = make_dataset(ref, values)
    completed, total = len(data.cases), len(campaign["cases"])
    requested_duration = target_time_s(campaign["metadata"])
    max_l = max((m["L_max_fill_mean_m"] for m in values["metrics"]), default=80.)
    length_top = max(20., math.ceil(max_l / 10) * 10)
    wtop = max(1., math.ceil(max((m["max_aperture_mm"] for m in values["metrics"]), default=1.) * 10) / 10)
    chart_top = max(40., math.ceil(max([m[k] for m in values["metrics"] for k in ("L_max_fill_mean_m", "H_max_fill_mean_m")] or [40]) * 1.18 / 20) * 20)
    selected = select_insets(values)
    cfg = replace(ref.PlotConfig(), dpi=dpi, width_in=11.7, main_in=3.2, bottom_panel_in=1.15,
                  top_in=.78, bottom_margin_in=.66, track_in=1.05, strata_in=.48, row_gap_in=.59,
                  length_limits_m=(0., length_top), stress_color_limits_MPa=(32., 43.),
                  stress_axis_MPa=(30., 45.), young_axis_GPa=(4., 22.), length_axis_m=(0., chart_top),
                  inset_cmap="rainbow", inset_aperture_limits_mm=(0., wtop), insets=tuple(selected),
                  inset_scale_in_per_m=.010, inset_colorbar_MD=(1991., 2011., 1952.),
                  inset_symmetric_offset=False, inset_max_extra_spacing_MD=130.)
    original_spec = ref.violin_spec
    def violin_spec(config: Any) -> Any:
        spec = original_spec(config)
        return replace(spec, title=f"(b) {total}个起裂位置的深度行平均占据长度 L(z) 与真实裂缝形态（{completed}个{requested_duration:g} s保存态）",
                       colorbar_label="深度行平均占据长度 L(z) / m",
                       legend_label="L(z)：ΣFillF × Δx（条带平均）",
                       lobe_label="注入列：显著开度双峰")
    ref.violin_spec = violin_spec
    ref.configure_style(cfg)
    W = cfg.width_in; H = cfg.bottom_margin_in + cfg.bottom_panel_in + cfg.row_gap_in + cfg.main_in + cfg.top_in
    rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
    lo = min([1950.] + [m["front_top_depth_m"] for m in values["metrics"]]) - 4
    hi = max([2100.] + [m["front_bottom_depth_m"] for m in values["metrics"]]) + 4
    xlim = (1948.5, 2101.5); scale = .88 * 3 / length_top
    ym = cfg.bottom_margin_in + cfg.bottom_panel_in + cfg.row_gap_in
    xt = cfg.left_in + cfg.strata_in; xm = xt + cfg.track_in; mw = W - xm - cfg.right_in
    fig = plt.figure(figsize=(W, H))
    ax_s = fig.add_axes(rect(cfg.left_in, ym, cfg.strata_in, cfg.main_in))
    ax_g = fig.add_axes(rect(xt, ym, cfg.track_in, cfg.main_in), sharey=ax_s)
    ax_b = fig.add_axes(rect(xm, ym, mw, cfg.main_in), sharey=ax_s)
    ax_c = fig.add_axes(rect(xm, cfg.bottom_margin_in, mw, cfg.bottom_panel_in), sharex=ax_b)
    ax_leg = fig.add_axes(rect(.07, .12, xm - .2, ym - .73))
    cax = fig.add_axes(rect(xm + mw + .08, ym, .10, cfg.main_in))
    for row in values["layers"]:
        ax_s.add_patch(Rectangle((0, row["z_top_m"]), 1, row["z_bottom_m"] - row["z_top_m"],
                                facecolor=LITH_COLORS.get(row["lithology"], "#ccc"), edgecolor="white", linewidth=.18))
        if row["is_target_coal"]:
            ax_s.add_patch(Rectangle((.82, row["z_top_m"]), .18, row["z_bottom_m"] - row["z_top_m"], facecolor="#af5036", edgecolor="none"))
    for stratum in data.strata:
        h_pt = (stratum.bottom_MD_m - stratum.top_MD_m) / (hi - lo) * cfg.main_in * 72
        if h_pt >= 10:
            ax_s.text(.46, (stratum.top_MD_m + stratum.bottom_MD_m) / 2, stratum.name,
                      ha="center", va="center", fontsize=6.1, color=INK)
    ax_s.set_ylim(hi, lo); ax_s.set_xlim(0, 1); ax_s.set_xticks([])
    ax_s.set_ylabel("模型绝对深度 / m", color=INK, fontsize=8)
    ax_s.yaxis.set_major_locator(MultipleLocator(20)); ax_s.yaxis.set_minor_locator(MultipleLocator(10))
    ax_s.text(.5, 1.02, "地层\n岩性", transform=ax_s.transAxes, ha="center", va="bottom", fontsize=7.5)
    ref.draw_layer_background(ax_g, data, lo, hi, cfg); ref.draw_strata_lines(ax_g, data, lo, hi, cfg)
    pz = np.array([r["depth_m"] for r in profile]); ps = np.array([r["stress_total_MPa"] for r in profile])
    pe = np.array([r["E_original_layer_GPa"] for r in profile])
    ax_g.plot(ps, pz, color="#25343f", lw=.8); ax_g.set_xlim(min(30., math.floor(ps.min())), max(45., math.ceil(ps.max())))
    ax_g.xaxis.set_major_locator(MaxNLocator(3)); ax_g.set_xlabel("井旁σ$_{h,min}$\nMPa", fontsize=7.8, labelpad=3)
    ax_g.tick_params(axis="y", left=False, labelleft=False); ax_g.grid(axis="x", color="#697986", alpha=.2, lw=.3)
    young = ax_g.twiny(); young.plot(pe, pz, color="#078573", lw=.7); young.set_xlim(4, 22); young.set_xticks([5, 10, 15, 20])
    young.set_xlabel("原层表静态E / GPa", fontsize=7.5, color="#078573", labelpad=2); young.tick_params(axis="x", colors="#078573")
    ref.draw_main(ax_b, data, lo, hi, xlim, scale, cfg)
    missing = [a for a in values["availability"] if not a["eligible_target_state"]]
    if missing:
        ax_b.scatter([a["injection_depth_m"] for a in missing], [a["injection_depth_m"] for a in missing],
                     marker="x", s=10, linewidth=.5, color="#a23f36", zorder=8)
    ax_b.set_ylim(hi, lo)
    metrics = {m["case_id"]: m for m in values["metrics"]}
    ref.draw_layer_background(ax_c, data, *xlim, cfg, vertical=True); ref.draw_strata_lines(ax_c, data, *xlim, cfg, vertical=True)
    depths = [a["injection_depth_m"] for a in values["availability"]]
    series = {}
    for key, label, colour, linestyle in (
        ("L_max_fill_mean_m", "L$_{max}$：最大行平均占据长度", cfg.length_color, "-"),
        ("H_max_fill_mean_m", "H$_{max}$：最大列平均占据高度", cfg.height_color, "--"),
        ("L_left_fill_mean_m", "左半长（L$_{max}$行）", cfg.left_half_color, "-."),
        ("L_right_fill_mean_m", "右半长（L$_{max}$行）", cfg.right_half_color, ":")):
        ys = [metrics[a["case_id"]][key] if a["case_id"] in metrics else np.nan for a in values["availability"]]
        ax_c.plot(depths, ys, color=colour, linestyle=linestyle, lw=1.2 if key.startswith(("L_max", "H_max")) else .9,
                  marker="o" if len(metrics) < len(depths) else None, markersize=2.5, label=label)
        series[key] = ys
    ax_c.set_xlim(*xlim); ax_c.set_ylim(0, chart_top); ax_c.grid(color="#72818c", alpha=.25, linewidth=.3)
    ax_c.xaxis.set_major_locator(MultipleLocator(15)); ax_c.yaxis.set_major_locator(MaxNLocator(4))
    ax_c.yaxis.tick_right(); ax_c.yaxis.set_label_position("right")
    ax_c.set_ylabel("条带平均占据长度 / m", fontsize=8); ax_c.set_xlabel("起裂深度（模型绝对深度）/ m", fontsize=8)
    ax_c.set_title("(c) 最大行长度、最大列高度及对应左右半长随起裂深度变化", loc="left", fontsize=8.8, pad=4, color=INK)
    ax_c.legend(ncol=2, fontsize=6.7, loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, handlelength=2.2)
    ax_leg.set_axis_off()
    handles = [Patch(facecolor=plt.get_cmap("viridis")(.6), edgecolor=INK, label="L(z)：ΣFillF·Δx"),
               Line2D([], [], color=INK, ls="--", label="起裂深度（1:1）"),
               Line2D([], [], color="black", marker="o", ls="none", ms=2.7, label="注入列最大开度深度"),
               Line2D([], [], color="#d01c8b", marker="o", mfc="none", ls="none", ms=5, label="注入列显著双峰"),
               Patch(facecolor="#af5036", label="左柱红条：目标煤层"),
               Line2D([], [], color="#a23f36", marker="x", ls="none", ms=4, label=f"无有效{requested_duration:g}s保存态（留空）"),
               Patch(facecolor="#ded5c1", label="背景：原层基线应力")]
    ax_leg.legend(handles=handles, loc="upper left", fontsize=6.6, frameon=True, handlelength=1.7, borderpad=.5)
    for ax in (ax_s, ax_g, young, ax_b, ax_c):
        ref.style_spines(ax)
    spec = ref.violin_spec(cfg)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, length_top), cmap=spec.cmap), cax=cax)
    cbar.set_label(spec.colorbar_label, fontsize=8); cbar.ax.tick_params(labelsize=7)
    placed, collisions = [], []
    layout_attempts = []
    if selected:
        # Reuse the reference occupancy/inset search. A physically smaller common
        # scale is tried if the full set has no collision-free placement.
        for n in (len(selected), 4, 3, 2):
            subset = selected if n >= len(selected) else [selected[i] for i in np.unique(np.rint(np.linspace(0, len(selected)-1, n)).astype(int))]
            for inset_scale in (.010, .008, .006):
                trial_cfg = replace(cfg, insets=tuple(subset), inset_scale_in_per_m=inset_scale)
                before_axes, before_texts = list(fig.axes), list(ax_b.texts)
                try:
                    placed, collisions = insets_module.draw_insets(fig, ax_b, data, scale, trial_cfg)
                    layout_attempts.append({"count": len(subset), "scale_in_per_m": inset_scale, "collisions": collisions})
                    if collisions:
                        raise ValueError("Detected inset collisions: " + "; ".join(collisions))
                    cfg = trial_cfg
                    break
                except (RuntimeError, ValueError) as error:
                    for axis in list(fig.axes):
                        if axis not in before_axes:
                            axis.remove()
                    for text in list(ax_b.texts):
                        if text not in before_texts:
                            text.remove()
                    layout_attempts.append({"count": len(subset), "scale_in_per_m": inset_scale, "error": str(error)})
                    placed, collisions = [], []
            if placed:
                break
        if not placed:
            raise RuntimeError("No collision-free representative inset layout; inspect layout_attempts and reduce the inset scale")
    ref.break_lines_under_text(fig, ax_b)
    fig.text(.025, .989, "(a) 地层与井旁地质力学参数", va="top", color=INK, fontsize=9)
    prefix = "隔离测试（旧数据，非新批次） | " if smoke else ""
    fig.text(.19, .035, prefix + f"Q={campaign['metadata']['injection_rate_m3_s'] * 60:g} m³/min；种子后注液{requested_duration:g} s；有效保存态{completed}/{total}。",
             fontsize=7.1, color=INK)
    fig.text(.19, .015, "主L/H为FillF条带平均占据量，非前缘包络跨度；贴图按原前缘裁剪、颜色保留原整格平均开度。分层E仅展示，求解采用统一E。",
             fontsize=6.6, color="#566b7a")
    output.mkdir(parents=True, exist_ok=True)
    stem = "SMOKE_旧数据综合图" if smoke else "煤层51位置_非均质应力_缝长缝高综合图"
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = output / f"{stem}.{suffix}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        paths.append(path)
    fig.canvas.draw()
    for item in placed:
        if abs(item["display_in_per_m_x"] - item["display_in_per_m_y"]) > 1e-10:
            raise ValueError("Inset aspect ratio differs from physical 1:1")
    plt.close(fig)
    return {"figure_files": {p.name: hash_file(p) for p in paths}, "completed_case_count": completed,
            "expected_case_count": total, "partial_results_omitted": [a["case_id"] for a in missing],
            "insets": placed, "inset_collisions": collisions, "layout_attempts": layout_attempts,
            "panel_c_series": series, "length_color_limit_m": length_top, "aperture_color_limit_mm": wtop,
            "main_length_definition": "L(z)=sum_x FillF(x,z)*hx, strip-average occupied length",
            "main_height_definition": "H(x)=sum_z FillF(x,z)*hy, strip-average occupied height",
            "true_geometric_metrics_exported_separately": True, "new_interpolated_PDE_results": 0}


def build(root: Path, campaign_path: Path, output: Path, *, allow_incomplete: bool, dpi: int, smoke: bool = False) -> dict:
    campaign = read_json(campaign_path)
    requested_duration = target_time_s(campaign["metadata"])
    if smoke:
        campaign["cases"] = [c for c in campaign["cases"] if c["case_id"] in {"z1950", "z1953"}]
        campaign["metadata"]["injection_rate_m3_s"] = .01
    elif (len(campaign.get("cases", [])) != 51 or not np.isclose(campaign["metadata"]["injection_rate_m3_s"], .03)):
        raise ValueError("Expected the new 51-case Q=.03m3/s campaign, not old preview results")
    values = collect(root, campaign, smoke=smoke)
    incomplete = [a for a in values["availability"] if not a["eligible_target_state"]]
    if incomplete and not allow_incomplete:
        raise RuntimeError(f"{len(incomplete)} positions lack verified {requested_duration:g}s results; use --allow-incomplete only for labelled progress figures")
    if not values["configs"] or not values["configs"][0]:
        raise ValueError("No physical configuration is available")
    profile, field_meta = well_profile(values["configs"][0], values["layers"], root, smoke=smoke)
    output.mkdir(parents=True, exist_ok=True)
    data_dir = output / "data"
    for name, rows in (("case_metrics.csv", values["metrics"]), ("row_lengths.csv", values["rows"]),
                       ("column_heights.csv", values["columns"]), ("case_availability.csv", values["availability"]),
                       ("well_geomechanics.csv", profile)):
        write_csv(data_dir / name, rows)
    result = draw_composite(values, campaign, profile, output, dpi=dpi, smoke=smoke)
    assertions = {"all_available_sources_byte_unchanged": all(r["unchanged"] for r in values["identities"]),
                  "left_plus_right_equals_primary_length": all(abs(r["L_half_sum_error_m"]) < 1e-9 for r in values["metrics"]),
                  "fill_polygon_area_agrees": all(abs(r["area_fill_front_difference_m2"]) < max(1e-7, 1e-9*r["area_fill_m2"]) for r in values["metrics"]),
                  "all_plotted_injection_durations_match_target": all(abs(r["injection_duration_s"] - requested_duration) < 1e-6 for r in values["metrics"]),
                  "inset_placement_no_detected_collisions": not result["inset_collisions"],
                  "data_rate_matches_declared_campaign": all(np.isclose(r["injection_rate_m3_s"], campaign["metadata"]["injection_rate_m3_s"]) for r in values["metrics"]),
                  "one_shared_frozen_field": smoke or len({r["field_sha256"] for r in values["config_identities"]}) == 1}
    metadata = {**result, "target_injection_duration_s": requested_duration,
                "injection_rate_m3_s": campaign["metadata"]["injection_rate_m3_s"],
                "nominal_target_volume_m3": campaign["metadata"]["injection_rate_m3_s"] * requested_duration,
                "smoke_test": smoke, "all_required_positions_completed": not incomplete,
                "qa_checks": assertions, "passed": all(assertions.values()), "stress_field": field_meta,
                "source_identities": values["identities"], "campaign_sha256": hash_file(campaign_path),
                "config_identities": values["config_identities"],
                "reference_code_sha256": {p.name: hash_file(p) for p in REFERENCE.glob("*.py")},
                "geometry_module_sha256": hash_file(ROOT / "code/fracture_geometry.py"),
                "script_sha256": hash_file(Path(__file__)),
                "qualification_renderer_sha256": hash_file(Path(__file__).with_name("render_results.py")),
                "completion_meaning": "Original successful run validation or a separately bound real saved-state prefix numerical audit; original source exit/child/validator statuses are retained",
                "lobe_rule": "Unsmoothed injection-column peaks >=.6*max, separated >2m, intervening trough <.5*smaller peak; no forced shape labels",
                "half_length_rule": "Use the max FillF-row; ties closest to source then shallower. Source-crossing cell allocated by polygon half-cell area ratio, saved FillF total retained.",
                "reference_metric_difference": "Original B106 main L/H counted active cells. New primary L/H use FillF weighting; both cell-count and true polygon scanline values are exported separately.",
                "violin_vertical_bounds": "Row strips are trimmed to the actual front top/bottom for display. Their width remains the full-grid-strip mean; the plotted violin area is not a physical fracture area integral.",
                "elasticity_note": "Layer E curve is original geological input, not the applied kernel; the simulation uses a common uniform E/nu."}
    write_json(output / "render_metadata.json", metadata)
    (output / "指标定义与使用说明.md").write_text(
        "# 煤层非均质综合图\n\n主指标：L(z)=ΣFillF·Δx；H(x)=ΣFillF·Δz，分别是深度行/横向列条带的平均占据长度。Lmax/Hmax不是前缘外包络跨度。\n\n"
        "data同时导出原图逻辑的active整格计数、真实前缘中心截线长度、外包络和FillF加权值，名称严格区分。左右半长取同一Lmax行；源列按前缘左右半格面积比例分配其FillF贡献，确保左右和=Lmax。小提琴上下端按真实前缘包络裁剪；其宽度仍是全网格行条带平均，绘出的面积不作为裂缝面积积分。\n\n"
        f"(a)井旁应力由实际冻结二维场x=0采样再加锐层界偏移，分层E仅作地质展示，内核统一E/ν。(b)只画已完成数值核对的{requested_duration:g}s真实保存态；未完成点留空，不能当低可压性。贴图裁剪原始非凸前缘，不用凸包，不w/FillF，也不将整格色块伸出前缘。\n\n"
        "代表图按有效起裂深度的等分位选择，标岩性和真实起裂深度，不强行命名T型/工字型。品红圈只按原始注入列真实开度双峰判据出现。原NPZ和求解器时钟保持不变。\n",
        encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--campaign", type=Path, default=Path("campaign.json"))
    parser.add_argument("--output", type=Path, default=Path("composite_figure/outputs"))
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.output = Path("composite_figure/verification/old_data_smoke")
    metadata = build(args.root.resolve(), resolve(args.root, args.campaign), resolve(args.root, args.output),
                     allow_incomplete=args.allow_incomplete, dpi=args.dpi, smoke=args.smoke)
    print(json.dumps({key: metadata[key] for key in ("completed_case_count", "expected_case_count", "passed", "all_required_positions_completed", "smoke_test")}, ensure_ascii=False))
