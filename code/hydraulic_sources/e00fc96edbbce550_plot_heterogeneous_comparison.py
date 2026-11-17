"""Plot real PL3D snapshots for synthetic A0/A1/A2 geology comparisons.

All outlines come from exported solver front segments. Aperture colours never
define geometry. Front-scan and solver tip-fill areas are reported separately.
Layer arrival is only the first observation in saved snapshots, not an exact
entry time. No source snapshots, configurations, or solver files are modified.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np

from analyze_morphology import read_state, segment_strip_area, slice_front
from plot_results import Snapshot, draw_background, draw_field, read_snapshot, save_figure, set_style


ROOT = Path(__file__).resolve().parent
AREA_TOLERANCE_M2 = 1e-8


@dataclass
class SavedState:
    path: Path
    snapshot: Snapshot
    raw: dict
    metrics: dict = field(default_factory=dict)
    layers: list[dict] = field(default_factory=list)


@dataclass
class Case:
    directory: Path
    config: dict
    label: str
    states: list[SavedState]
    validation: dict | None = None


def default_label(config: dict) -> str:
    name = str(config.get("name", "case"))
    for code, description in (("a0", "水平分层"), ("a1", "应力非均质"), ("a2", "应力＋韧度非均质")):
        if code in name.lower():
            return f"{code.upper()} | {description}"
    return str(config.get("label", name))


def load_case(directory: Path, label: str | None = None) -> Case:
    directory = directory.resolve()
    config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
    if any("young_modulus_pa" in layer or "poisson_ratio" in layer for layer in config["layers"]):
        raise ValueError("The current comparison assumes the common homogeneous elastic kernel.")
    states = []
    for path in sorted(directory.glob("state_*.npz")):
        states.append(SavedState(path, read_snapshot(path), read_state(path)))
    states.sort(key=lambda item: item.snapshot.time_s)
    if not states:
        raise FileNotFoundError(f"No real saved snapshots in {directory}.")
    times = [item.snapshot.time_s for item in states]
    if len(times) != len(set(times)):
        raise ValueError(f"Duplicate snapshot times in {directory}.")
    validation_path = directory/"validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.is_file() else None
    return Case(directory, config, label or default_label(config), states, validation)


def validation_status(case: Case, saved: SavedState) -> dict:
    report = case.validation
    record = next((item for item in report.get("states", []) if item["file"] == saved.path.name
                   and np.isclose(item["time_s"], saved.snapshot.time_s, atol=1e-6, rtol=0)), None) if report else None
    checks = record.get("checks", {}) if record else {}
    return {"case": case.config["name"], "time_s": saved.snapshot.time_s,
            "state_file": saved.path.name, "validation_path": str(case.directory/"validation.json"),
            "selected_snapshot_checks": checks,
            "selected_snapshot_checks_passed": bool(all(checks.values())) if checks else None,
            "whole_run_passed": report.get("passed") if report else None,
            "whole_run_configured_final_time_s": case.config["final_time_s"],
            "whole_run_failed_checks": [name for name, passed in report.get("checks", {}).items() if not passed] if report else [],
            "scope": "Saved validation.json checks are read without rerunning validation; snapshot checks do not certify whole-run acceptance or grid convergence."}


def validation_caption(cases: list[Case], selected: list[SavedState]) -> str:
    statuses = [validation_status(case, saved) for case, saved in zip(cases, selected)]
    time_s = selected[0].snapshot.time_s
    if any(status["selected_snapshot_checks_passed"] is False for status in statuses):
        failed = [status["case"] for status in statuses if status["selected_snapshot_checks_passed"] is False]
        raise ValueError(f"Selected snapshot validation failed for {failed}; use an earlier checked real snapshot.")
    if all(status["selected_snapshot_checks_passed"] is True for status in statuses):
        caption = f"{time_s:g} s 快照状态检查通过"
    else:
        caption = f"{time_s:g} s 快照缺少完整状态检查记录"
    failed_cases = [case for case, status in zip(cases, statuses) if status["whole_run_passed"] is False]
    if failed_cases:
        codes = [next((code for code in ("A0", "A1", "A2") if code.lower() in case.config["name"].lower()), case.label)
                 for case in failed_cases]
        finals = sorted({float(case.config["final_time_s"]) for case in failed_cases})
        final_label = "/".join(f"{value:g}" for value in finals)
        caption += f"；{'/'.join(codes)} 的 {final_label} s 全程验收未通过（保留原数据）"
    return caption


def common_states(cases: list[Case], time_s: float | None) -> tuple[float, list[SavedState], list[float]]:
    available = [item.snapshot.time_s for item in cases[0].states
                 if all(any(np.isclose(item.snapshot.time_s, other.snapshot.time_s, atol=1e-6, rtol=0)
                            for other in case.states) for case in cases[1:])]
    if not available:
        raise ValueError("The cases have no common real saved snapshot time.")
    selected_time = max(available) if time_s is None else float(time_s)
    if not any(np.isclose(selected_time, value, atol=1e-6, rtol=0) for value in available):
        raise ValueError(f"Requested {selected_time:g} s is unavailable in all cases; common times: {available}.")
    selected = [next(item for item in case.states if np.isclose(item.snapshot.time_s, selected_time,
                                                               atol=1e-6, rtol=0)) for case in cases]
    return selected_time, selected, available


def bounds_for(states: list[SavedState]) -> tuple[float, float, float, float]:
    fronts = [item.snapshot.front for item in states]
    return (max(min(float(front[:, [0, 2]].min()) for front in fronts)-10,
                min(item.snapshot.x_edges[0] for item in states)),
            min(max(float(front[:, [0, 2]].max()) for front in fronts)+10,
                max(item.snapshot.x_edges[-1] for item in states)),
            max(min(float(front[:, [1, 3]].min()) for front in fronts)-10,
                min(item.snapshot.depth_edges[0] for item in states)),
            min(max(float(front[:, [1, 3]].max()) for front in fronts)+10,
                max(item.snapshot.depth_edges[-1] for item in states)))


def layer_boundaries(ax: plt.Axes, config: dict, bounds: tuple, *, over_field: bool = False) -> None:
    boundaries = sorted({float(layer[key]) for layer in config["layers"]
                         for key in ("top_depth_m", "bottom_depth_m")})
    for depth in boundaries:
        if bounds[2] < depth < bounds[3]:
            if over_field:
                ax.axhline(depth, color="white", lw=1.25, alpha=0.75, zorder=4)
            ax.axhline(depth, color="#48545E", lw=0.5, alpha=0.7, zorder=4)


def grid_field(raw: dict, key: str) -> np.ndarray:
    if key not in raw:
        raise ValueError(f"Required exported physical input field {key!r} is missing.")
    nx, ny = int(raw["nx"]), int(raw["ny"])
    x, depth = raw["x_m"].reshape(ny, nx), raw["depth_m"].reshape(ny, nx)
    values = np.asarray(raw[key]).reshape(ny, nx)[np.ix_(np.argsort(depth[:, 0]), np.argsort(x[0]))]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite geology field {key!r}.")
    return values


def integrate_front_by_layer(saved: SavedState, layers: list[dict]) -> tuple[list[dict], float, float]:
    """Exact strip integration between segment vertices and layer interfaces.

    The shared slice routine supplies occupied intervals. Extra x=0 crossing
    levels make left/right area integration piecewise linear too. The input
    interfaces are horizontal; no colour-field segmentation is used.
    """
    front = saved.snapshot.front
    hy = float(saved.raw["hy_m"])
    levels = list(np.unique(front[:, [1, 3]].ravel()))
    levels.extend(float(layer[key]) for layer in layers for key in ("top_depth_m", "bottom_depth_m"))
    x1, z1, x2, z2 = front.T
    crossing = (x1*x2 < 0) & (x2 != x1)
    levels.extend((z1[crossing]-x1[crossing]*(z2[crossing]-z1[crossing])/(x2[crossing]-x1[crossing])).tolist())
    levels = np.unique(levels)
    top, bottom = float(front[:, [1, 3]].min()), float(front[:, [1, 3]].max())
    levels = levels[(levels >= top) & (levels <= bottom)]
    areas = np.zeros((len(layers), 3), dtype=float)
    outside = np.zeros(3, dtype=float)
    for lo, hi in zip(levels[:-1], levels[1:]):
        mid = float((lo+hi)/2)
        sample = slice_front(front, mid, hy)
        if not sample["valid"]:
            raise ValueError(f"Invalid front scan at {mid:g} m in {saved.path}.")
        left_width = sum(max(0.0, min(b, 0.0)-a) for a, b in sample["intervals_m"] if a < 0)
        right_width = sum(max(0.0, b-max(a, 0.0)) for a, b in sample["intervals_m"] if b > 0)
        strip = np.asarray([sample["occupied_width_m"], left_width, right_width])*(hi-lo)
        index = next((idx for idx, layer in enumerate(layers)
                      if layer["top_depth_m"] <= mid < layer["bottom_depth_m"]), None)
        if index is None:
            outside += strip
        else:
            areas[index] += strip
    depth = np.asarray(saved.raw["depth_m"])
    cell_area = float(saved.raw["hx_m"])*hy
    fill_area = np.asarray(saved.raw["fill_fraction"])*cell_area
    records = []
    for index, layer in enumerate(layers):
        mask = (depth >= layer["top_depth_m"]) & (depth < layer["bottom_depth_m"])
        records.append({"layer_index": index, "layer_name": layer["name"],
            "top_depth_m": float(layer["top_depth_m"]), "bottom_depth_m": float(layer["bottom_depth_m"]),
            "area_front_scan_m2": float(areas[index, 0]),
            "left_area_front_scan_m2": float(areas[index, 1]),
            "right_area_front_scan_m2": float(areas[index, 2]),
            "area_solver_fill_center_assignment_m2": float(np.sum(fill_area[mask])),
            "front_observed_in_layer": bool(areas[index, 0] > AREA_TOLERANCE_M2)})
    full = areas.sum(axis=0)+outside
    return records, float(full[1]), float(full[2])


def measure_saved(saved: SavedState, config: dict) -> None:
    state = saved.snapshot
    area_scan, invalid = segment_strip_area(state.front, float(saved.raw["hy_m"]))
    if invalid or area_scan is None:
        raise ValueError(f"Front scan failed in {saved.path}; no artificial closing or smoothing is allowed.")
    layer_rows, area_left, area_right = integrate_front_by_layer(saved, config["layers"])
    xlo, xhi = float(state.front[:, [0, 2]].min()), float(state.front[:, [0, 2]].max())
    left, right = max(0.0, -xlo), max(0.0, xhi)
    area_layer_sum = sum(item["area_front_scan_m2"] for item in layer_rows)
    saved.metrics = {"time_s": state.time_s, "state_file": saved.path.name,
        "length_m": state.length_m, "left_half_length_m": left, "right_half_length_m": right,
        "height_m": state.height_m, "top_depth_m": float(state.front[:, [1, 3]].min()),
        "bottom_depth_m": float(state.front[:, [1, 3]].max()),
        "length_asymmetry_signed_fraction": (right-left)/(right+left) if right+left else 0.0,
        "length_asymmetry_absolute_fraction": abs(right-left)/(right+left) if right+left else 0.0,
        "area_front_scan_m2": area_scan, "area_solver_fill_m2": state.area_m2,
        "area_front_minus_fill_m2": area_scan-state.area_m2,
        "area_front_fill_relative_difference_to_fill": abs(area_scan-state.area_m2)/state.area_m2 if state.area_m2 else None,
        "left_area_front_scan_m2": area_left, "right_area_front_scan_m2": area_right,
        "area_asymmetry_signed_fraction": (area_right-area_left)/area_scan if area_scan else 0.0,
        "area_asymmetry_absolute_fraction": abs(area_right-area_left)/area_scan if area_scan else 0.0,
        "area_listed_layers_front_scan_m2": area_layer_sum,
        "area_outside_listed_layers_front_scan_m2": area_scan-area_layer_sum,
        "front_left_right_area_sum_difference_m2": area_left+area_right-area_scan,
        "volume_m3": state.volume_m3, "max_aperture_mm": float(np.max(state.aperture_mm)),
        "closed_active_cell_count": int(np.sum(state.closed_cells))}
    saved.layers = layer_rows


def collect_statistics(cases: list[Case], through_time_s: float) -> tuple[list[dict], list[dict], list[dict]]:
    whole, layers, arrivals = [], [], []
    for case in cases:
        observed = {index: False for index in range(len(case.config["layers"]))}
        previous = None
        for saved in case.states:
            if saved.snapshot.time_s > through_time_s+1e-6:
                continue
            measure_saved(saved, case.config)
            status = validation_status(case, saved)
            whole.append({"case": case.config["name"], "case_label": case.label,
                          "snapshot_state_checks_passed": status["selected_snapshot_checks_passed"],
                          "whole_run_passed": status["whole_run_passed"], **saved.metrics})
            for item in saved.layers:
                layers.append({"case": case.config["name"], "case_label": case.label,
                               "time_s": saved.snapshot.time_s, "state_file": saved.path.name, **item})
                index = item["layer_index"]
                if item["front_observed_in_layer"] and not observed[index]:
                    observed[index] = True
                    arrivals.append({"case": case.config["name"], "case_label": case.label,
                        "layer_index": index, "layer_name": item["layer_name"],
                        "first_observed_snapshot_time_s": saved.snapshot.time_s,
                        "previous_snapshot_time_s": previous,
                        "state_file": saved.path.name,
                        "time_semantics": "First positive front-scan area in a saved snapshot; not exact physical first-entry time."})
            previous = saved.snapshot.time_s
        for index, layer in enumerate(case.config["layers"]):
            if not observed[index]:
                arrivals.append({"case": case.config["name"], "case_label": case.label,
                    "layer_index": index, "layer_name": layer["name"],
                    "first_observed_snapshot_time_s": None, "previous_snapshot_time_s": previous,
                    "state_file": None, "time_semantics": "Not observed by the latest included saved snapshot."})
    return whole, layers, arrivals


def annotate_geometry(ax: plt.Axes, saved: SavedState) -> None:
    m = saved.metrics
    ax.text(0.5, -0.25,
        f"左 / 右半长 {m['left_half_length_m']:.1f} / {m['right_half_length_m']:.1f} m  ·  缝高 {m['height_m']:.1f} m\n"
        f"前缘面积 {m['area_front_scan_m2']:.0f} m²  ·  长度非对称率 {m['length_asymmetry_absolute_fraction']:.1%}",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.2, color="#233744", linespacing=1.6)


def plot_comparison(cases: list[Case], selected: list[SavedState], output: Path, validation_note: str) -> tuple[list[str], dict]:
    fig, axes = plt.subplots(1, len(cases), figsize=(5.7*len(cases), 6.3),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    bounds = bounds_for(selected)
    maximum = max(float(np.max(saved.snapshot.aperture_mm)) for saved in selected)
    norm = Normalize(0, max(maximum, 1e-12))
    for index, (ax, case, saved) in enumerate(zip(axes[0], cases, selected)):
        draw_background(ax, case.config, bounds, labels=False)
        image = draw_field(ax, saved.snapshot, case.config, "aperture", norm, "turbo")
        layer_boundaries(ax, case.config, bounds)
        ax.set_title(f"({chr(97+index)}) {case.label}", fontsize=12.0, fontweight="bold", pad=12)
        annotate_geometry(ax, saved)
    axes[0, 0].set_ylabel("深度 (m)")
    bar = fig.colorbar(image, ax=list(axes[0]), fraction=0.018, pad=0.014, shrink=0.80)
    bar.set_label("单元平均裂缝开度 (mm)", fontsize=11)
    fig.suptitle(f"合成分层单缝 | 二维地质非均质对比（t = {selected[0].snapshot.time_s:g} s）",
                 fontsize=16, fontweight="bold")
    fig.supxlabel("★ 注入点    实线：原始裂缝前缘    细横线：固定层界    合成参数，尚未现场校准\n"+validation_note,
                  fontsize=9.6)
    return save_figure(fig, output, "heterogeneous_aperture_comparison"), {
        "shared_bounds_m": list(bounds), "shared_aperture_range_mm": [0.0, maximum],
        "selected_snapshot_paths": [str(saved.path) for saved in selected]}


def plot_geology(case: Case, saved: SavedState, bounds: tuple, output: Path, validation_note: str) -> tuple[list[str], dict]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.0), sharey=True, layout="constrained")
    ranges = {}
    for ax, key, title, unit, cmap in zip(axes,
            ("stress_pa", "toughness_pa_sqrt_m"),
            ("(a) 合成闭合应力 σ(x, z)", "(b) 合成断裂韧度 KIC(x, z)"),
            ("闭合应力 (MPa)", "断裂韧度 (MPa√m)"), ("viridis", "cividis")):
        values = grid_field(saved.raw, key)*1e-6
        if key == "toughness_pa_sqrt_m" and np.any(values < 0):
            raise ValueError("Negative fracture toughness in exported geology.")
        state = saved.snapshot
        xcenters = (state.x_edges[:-1]+state.x_edges[1:])/2
        zcenters = (state.depth_edges[:-1]+state.depth_edges[1:])/2
        visible = values[np.ix_((zcenters >= bounds[2]) & (zcenters <= bounds[3]),
                               (xcenters >= bounds[0]) & (xcenters <= bounds[1]))]
        lo, hi = float(visible.min()), float(visible.max())
        ranges[key] = [lo, hi]
        draw_background(ax, case.config, bounds)
        image = ax.pcolormesh(state.x_edges, state.depth_edges, values, shading="flat", cmap=cmap,
                             norm=Normalize(lo, hi if hi > lo else lo+1e-6), rasterized=True, zorder=2)
        layer_boundaries(ax, case.config, bounds, over_field=True)
        ax.add_collection(LineCollection(state.front.reshape(-1, 2, 2), colors="white", linewidths=2.6, zorder=5))
        ax.add_collection(LineCollection(state.front.reshape(-1, 2, 2), colors="#152A36", linewidths=1.1, zorder=6))
        ax.scatter([0], [case.config["injection_depth_m"]], marker="*", s=105,
                   facecolor="white", edgecolor="#152A36", linewidth=1.1, zorder=7)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.015, shrink=0.80)
        bar.set_label(unit)
    axes[0].set_ylabel("深度 (m)")
    fig.suptitle(f"{case.label} | 地质输入与真实裂缝前缘（t = {saved.snapshot.time_s:g} s）",
                 fontsize=15.5, fontweight="bold")
    fig.supxlabel("颜色为导出的合成地质输入；黑色轮廓为真实前缘。水平层界固定，层内属性随位置变化。\n"+validation_note,
                  fontsize=9.6)
    return save_figure(fig, output, "heterogeneous_a2_geology_front"), {
        "bounds_m": list(bounds), "visible_geology_ranges_in_mpa_units": ranges,
        "geology_source": str(saved.path), "fields": ["stress_pa", "toughness_pa_sqrt_m"]}


def plot_evolution(case: Case, through_time_s: float, output: Path, validation_note: str) -> tuple[list[str], dict]:
    available = [item for item in case.states if item.snapshot.time_s <= through_time_s+1e-6]
    indices = np.unique(np.rint(np.linspace(0, len(available)-1, min(4, len(available)))).astype(int))
    selected = [available[index] for index in indices]
    bounds = bounds_for(selected)
    maximum = max(float(np.max(item.snapshot.aperture_mm)) for item in selected)
    norm = Normalize(0, max(maximum, 1e-12))
    fig, axes = plt.subplots(1, len(selected), figsize=(5.15*len(selected), 6.2),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    for index, (ax, saved) in enumerate(zip(axes[0], selected)):
        draw_background(ax, case.config, bounds)
        image = draw_field(ax, saved.snapshot, case.config, "aperture", norm, "turbo")
        layer_boundaries(ax, case.config, bounds)
        ax.set_title(f"({chr(97+index)}) t = {saved.snapshot.time_s:g} s", fontsize=12, fontweight="bold", pad=12)
        annotate_geometry(ax, saved)
    axes[0, 0].set_ylabel("深度 (m)")
    bar = fig.colorbar(image, ax=list(axes[0]), fraction=0.018, pad=0.014, shrink=0.80)
    bar.set_label("单元平均裂缝开度 (mm)")
    fig.suptitle(f"{case.label} | 保存快照中的裂缝演化", fontsize=16, fontweight="bold")
    fig.supxlabel("各面板为实际保存时刻，共用坐标与开度色标；未生成中间形态或平滑前缘。\n"+validation_note,
                  fontsize=9.6)
    return save_figure(fig, output, "heterogeneous_a2_aperture_evolution"), {
        "bounds_m": list(bounds), "times_s": [item.snapshot.time_s for item in selected],
        "shared_aperture_range_mm": [0.0, maximum],
        "snapshot_paths": [str(item.path) for item in selected]}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot export an empty metrics table: {path}.")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--time-s", type=float, help="Choose a real common snapshot; default is latest common time.")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"heterogeneous_comparison")
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.results):
        parser.error("One --labels entry is required per --results directory.")
    cases = [load_case(path, label) for path, label in zip(args.results, args.labels or [None]*len(args.results))]
    selected_time, selected, common_times = common_states(cases, args.time_s)
    validation_note = validation_caption(cases, selected)
    whole, layers, arrivals = collect_statistics(cases, selected_time)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"heterogeneous_geometry_by_snapshot.csv", whole)
    write_csv(output/"heterogeneous_layer_areas.csv", layers)
    write_csv(output/"heterogeneous_first_observed_layers.csv", arrivals)
    statistics = {
        "through_time_s": selected_time, "geometric_snapshots": whole,
        "layer_areas": layers, "first_observed_layers": arrivals,
        "area_semantics": {"front_scan": "Even/odd intersections with original front segments, integrated between vertex depths and exact horizontal layer interfaces; includes created footprint even if cells close.",
            "solver_fill": "sum(exported fill_fraction)*hx*hy; reported independently and not substituted for the front outline.",
            "layer_solver_fill": "Solver fill area assigned to a layer by cell-center depth; this is a discrete allocation, not exact cutting of partial cells by layer interfaces."},
        "asymmetry_definition": {"length": "signed=(right_half-left_half)/(right_half+left_half); absolute=abs(signed); origin x=0 is the injection.",
            "area": "signed=(right_front_scan_area-left_front_scan_area)/total_front_scan_area; absolute=abs(signed)."},
        "arrival_semantics": "Only first observed positive front-scan layer area in saved snapshots. No exact arrival is inferred from scalar history.csv.",
        "arrival_positive_area_tolerance_m2": AREA_TOLERANCE_M2,
    }
    (output/"heterogeneous_geometry_statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    set_style()
    paths, comparison_meta = plot_comparison(cases, selected, output, validation_note)
    representative_index = next((idx for idx, case in enumerate(cases) if "a2" in case.config["name"].lower()), len(cases)-1)
    representative = cases[representative_index]
    geology_paths, geology_meta = plot_geology(representative, selected[representative_index], bounds_for(selected), output, validation_note)
    paths += geology_paths
    evolution_paths, evolution_meta = plot_evolution(representative, selected_time, output, validation_note)
    paths += evolution_paths
    sources = []
    for case in cases:
        for saved in case.states:
            if saved.snapshot.time_s <= selected_time+1e-6:
                sources.append({"path": str(saved.path), "sha256": hashlib.sha256(saved.path.read_bytes()).hexdigest(),
                                "time_s": saved.snapshot.time_s, "case": case.config["name"]})
    metadata = {"plots": paths, "comparison_time_s": selected_time, "common_real_snapshot_times_s": common_times,
        "comparison": comparison_meta, "geology": geology_meta, "representative_evolution": evolution_meta,
        "sources": sources, "config_paths": [str(case.directory/"config.json") for case in cases],
        "validation_note": validation_note,
        "selected_state_validation": [validation_status(case, saved) for case, saved in zip(cases, selected)],
        "included_snapshot_validation": [validation_status(case, saved) for case in cases for saved in case.states
                                         if saved.snapshot.time_s <= selected_time+1e-6],
        "front_semantics": "Exact exported piecewise-linear front, no smoothing, fitting, colour-derived outline, or fabricated intermediate snapshots.",
        "scope": "Single planar hydraulic fracture; homogeneous elastic E and nu; synthetic geology not calibrated to a field well; no proppant transport or effective stimulated area.",
        "elastic_parameters": [{"case": case.config["name"], "young_modulus_pa": case.config["young_modulus_pa"],
            "poisson_ratio": case.config["poisson_ratio"]} for case in cases],
        "zero_carter_leakoff_in_all_configured_layers": all(all(layer["carter_m_sqrt_s"] == 0 for layer in case.config["layers"]) for case in cases),
        "coordinates": "Horizontal distance x in m, depth in m increasing downward; depth=injection_depth_m-y.",
        "injection_depths_m": [case.config["injection_depth_m"] for case in cases],
        "viewport": "All compared front envelopes plus up to 10 m margin, clipped to recorded mesh bounds; shared equal physical aspect ratio in aperture/geology panels.",
        "layer_geometry": "Fixed horizontal layer interfaces; spatial geology textures change physical properties, not interface elevations.",
        "statistics_paths": [str(output/name) for name in ("heterogeneous_geometry_by_snapshot.csv", "heterogeneous_layer_areas.csv",
                              "heterogeneous_first_observed_layers.csv", "heterogeneous_geometry_statistics.json")]}
    (output/"heterogeneous_plot_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "comparison_time_s": selected_time,
                      "plot_count": len(paths), "snapshot_count": len(whole), "plots": paths}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
