"""Compare actual planar fronts, aperture, geology and complete vertical cuts.

Only real common saved snapshots are used. The shared vertical-section module
measures every occupied depth interval and treats vertex cuts explicitly.
No front smoothing, morphology processing, colour threshold or PDE is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from analyze_vertical_sections import (
    analyze_front_sections, genuine_three_leaf_support, genuine_two_leaf_support, vertical_slice,
)
from plot_heterogeneous_comparison import (
    Case, SavedState, bounds_for, common_states, grid_field, layer_boundaries,
    load_case, measure_saved, validation_status,
)
from plot_results import LAYER_COLORS, draw_background, draw_field, save_figure, set_style


ROOT = Path(__file__).resolve().parent
LINE_COLORS = ("#803A99", "#006D77", "#335CAC", "#AA4E13", "#BF2C55")
CASE_COLORS = ("#1F6796", "#A54C39", "#537C42")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_caption(cases: list[Case], selected: list[SavedState], diagnostic: bool) -> str:
    statuses = [validation_status(case, state) for case, state in zip(cases, selected)]
    failed = [case.label for case, status in zip(cases, statuses)
              if status["selected_snapshot_checks_passed"] is False]
    if failed and not diagnostic:
        raise ValueError(f"Selected state checks failed for {failed}; --diagnostic is required to show unchecked delivery data.")
    time = selected[0].snapshot.time_s
    if failed:
        caption = f"诊断图：{time:g} s 快照状态检查未通过（{'、'.join(failed)}）"
    elif all(status["selected_snapshot_checks_passed"] is True for status in statuses):
        caption = f"{time:g} s 快照状态检查通过"
    else:
        caption = f"{time:g} s 快照缺少完整状态检查记录"
    whole_failed = [case.label for case, status in zip(cases, statuses) if status["whole_run_passed"] is False]
    if whole_failed:
        caption += f"；{'、'.join(whole_failed)} 全程验收未通过"
    return caption


def exact_generic_in_band(lo: float, hi: float, preferred: float, events: np.ndarray) -> float:
    """Pick a real noncritical x inside an existing measured support band.

    Partitioning by both fronts' vertex x positions avoids silently shifting a
    requested line past a geometric event. This only selects a display query;
    the geometry and its measured support ranges remain untouched.
    """
    if lo < preferred < hi and not np.any(events == preferred):
        return float(preferred)
    cuts = np.unique(np.r_[lo, events[(events > lo) & (events < hi)], hi])
    candidates = [float(a+(b-a)/2) for a, b in zip(cuts[:-1], cuts[1:]) if a < a+(b-a)/2 < b]
    if not candidates:
        raise ValueError(f"No representable noncritical x in support band ({lo}, {hi}).")
    return min(candidates, key=lambda x: abs(x-preferred))


def representative_lines(analyses: list[dict], selected: list[SavedState]) -> tuple[list[float], list[dict]]:
    """Prefer broad measured three-/two-interval bands plus a central line."""
    events = np.unique(np.concatenate([state.snapshot.front[:, [0, 2]].ravel() for state in selected]))
    candidates = []
    for case_index, analysis in enumerate(analyses):
        # Prefer measured bands whose separated intervals occupy different
        # physical leaf layers. Same-layer side pockets stay in raw-count
        # diagnostics and are not promoted to a three-leaf classification.
        genuine_groups = ([(3, analysis["genuine_three_leaf_support"])]
                          if analysis["genuine_three_leaf_support"] is not None else [])
        genuine_groups += [(2, item) for item in analysis["genuine_two_leaf_support_by_pair"]]
        for count, group in genuine_groups:
            word = "three" if count == 3 else "two"
            for band in group[f"gap_resolved_{word}_leaf_bands"]:
                candidates.append({"case_index": case_index, "interval_count": count,
                    "x_range_m": band["x_range_m"], "support_width_m": band["nonzero_x_measure_m"],
                    "preferred_x_m": band["representative_section"]["query_x_m"],
                    "different_physical_leaf_layers": True, "leaf_layer_indices": group["leaf_layer_indices"],
                    "gap_resolved_by_hy": True, "band_width_at_least_hx": band["band_width_at_least_hx"]})
        for count in (3, 2):
            for band in analysis["support_by_interval_count"].get(str(count), {}).get("bands", []):
                candidates.append({"case_index": case_index, "interval_count": count,
                    "x_range_m": band["x_range_m"], "support_width_m": band["nonzero_x_measure_m"],
                    "preferred_x_m": band["representative_section"]["query_x_m"],
                    "different_physical_leaf_layers": False, "scope": "Raw interval count only; no physical three-leaf claim."})
    choices: list[dict] = []
    for count in (3, 2):
        bands = sorted((band for band in candidates if band["interval_count"] == count),
                       key=lambda band: (band["different_physical_leaf_layers"],
                                         band.get("band_width_at_least_hx", False), band["support_width_m"]), reverse=True)
        for band in bands:
            x = exact_generic_in_band(*band["x_range_m"], band["preferred_x_m"], events)
            if all(abs(x-item["x_m"]) > 1e-8 for item in choices):
                choices.append({**band, "x_m": x, "selection": "measured support band representative"})
                break
    xmin, xmax = min(state.snapshot.front[:, [0, 2]].min() for state in selected), max(state.snapshot.front[:, [0, 2]].max() for state in selected)
    central = exact_generic_in_band(float(xmin), float(xmax), 0.0, events)
    choices.append({"x_m": central, "selection": "noncritical central query; no coordinates or fronts moved"})
    # If a three-interval band is absent, retain one opposite-side measured
    # two-interval band when it exists. Do not manufacture the missing count.
    if len(choices) < 3:
        for band in sorted(candidates, key=lambda item: item["support_width_m"], reverse=True):
            x = exact_generic_in_band(*band["x_range_m"], band["preferred_x_m"], events)
            if all(abs(x-item["x_m"]) > 1e-8 for item in choices):
                choices.append({**band, "x_m": x, "selection": "additional measured support band"})
                break
    if len(choices) < 3:
        for fraction in (0.25, 0.75):
            x = exact_generic_in_band(float(xmin), float(xmax), float(xmin+(xmax-xmin)*fraction), events)
            if all(abs(x-item["x_m"]) > 1e-8 for item in choices):
                choices.append({"x_m": x, "selection": "generic interior query; no multi-interval claim"})
            if len(choices) == 3:
                break
    choices.sort(key=lambda item: item["x_m"])
    return [item["x_m"] for item in choices], choices


def evaluate_lines(selected: list[SavedState], queries_by_case: list[list[float]], side: str) -> list[list[dict]]:
    sections = [[vertical_slice(state.snapshot.front, x, float(state.raw["hx_m"]), side=side)
                 for x in queries] for state, queries in zip(selected, queries_by_case)]
    for state, rows in zip(selected, sections):
        for section in rows:
            if not section["valid"]:
                raise ValueError(f"Invalid vertical cut x={section['query_x_m']:g} in {state.path}: "
                                 f"{section['reason']}. Choose a noncritical --x-lines value or explicitly name --section-side left/right.")
    return sections


def overlay_lines(ax: plt.Axes, sections: list[dict], bounds: tuple) -> None:
    for index, section in enumerate(sections):
        x = section["evaluated_x_m"]
        color = LINE_COLORS[index % len(LINE_COLORS)]
        artist = ax.axvline(x, color=color, linestyle="--", linewidth=0.95, zorder=8)
        artist.set_path_effects([pe.Stroke(linewidth=2.15, foreground="white", alpha=0.82), pe.Normal()])
        ax.text(x, bounds[2]+0.02*(bounds[3]-bounds[2]), f"V{index+1}", ha="center", va="top",
                color=color, fontsize=8.5, zorder=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.3})


def note_footer(caption: str) -> str:
    return "整格平均开度，绘图仅按原始前缘裁剪；虚线为竖向截面。足迹含闭合区；合成参数，尚未现场校准。\n"+caption


def plot_aperture(cases: list[Case], selected: list[SavedState], sections: list[list[dict]],
                  analyses: list[dict], bounds: tuple, output: Path, caption: str,
                  geometry_examples: bool = False, case_specific: bool = False,
                  figure_title: str | None = None) -> tuple[list[str], dict]:
    maximum = max(float(np.max(state.snapshot.aperture_mm)) for state in selected)
    norm = Normalize(0, max(maximum, 1e-12))
    fig, axes = plt.subplots(1, len(cases), figsize=(6.6*len(cases), 7.0),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for index, (ax, case, state, rows, analysis) in enumerate(zip(axes[0], cases, selected, sections, analyses)):
        draw_background(ax, case.config, bounds, labels=False)
        mesh = draw_field(ax, state.snapshot, case.config, "aperture", norm, "turbo")
        layer_boundaries(ax, case.config, bounds)
        overlay_lines(ax, rows, bounds)
        m = state.metrics
        cut_description = (f"各案自身截面 V1：x = {rows[0]['query_x_m']:g} m，{rows[0]['interval_count']} 段"
            if case_specific else f"竖线段数 V1…：{' / '.join(str(row['interval_count']) for row in rows)}")
        leaf_support = analysis["genuine_three_leaf_support"]
        leaf_description = ("上/中/下三叶几何判据：不适用（本案未定义三个物理叶层）"
            if leaf_support is None else
            f"上/中/下三叶几何判据：{'满足' if leaf_support['satisfies_geometric_band_and_gap_criteria'] else '未满足'}"
            f"（每个间隙 ≥ {float(state.raw['hy_m']):g} m；条带宽 ≥ {float(state.raw['hx_m']):g} m）")
        ax.set_title(f"({chr(97+index)}) {case.label}", fontweight="bold", fontsize=12.3, pad=11)
        ax.text(0.5, -0.18, f"缝长 {m['length_m']:.1f} m · 缝高 {m['height_m']:.1f} m · 前缘面积 {m['area_front_scan_m2']:.0f} m²\n"
                f"{cut_description} · "
                f"单一简单闭环：{'是' if analysis['topology']['single_simple_closed_loop'] else '未证实'}\n"
                +leaf_description,
                transform=ax.transAxes, ha="center", va="top", fontsize=9.0, color="#233744", linespacing=1.65)
    axes[0, 0].set_ylabel("深度 (m)")
    bar = fig.colorbar(mesh, ax=list(axes[0]), fraction=0.023, pad=0.013, shrink=0.80)
    bar.set_label("单元平均裂缝开度 (mm)")
    title = figure_title or ("PL3D单缝：真实三段与两段截面示例" if geometry_examples else "合成分层单缝 | 真实前缘与竖向截面")
    fig.suptitle(f"{title}（t = {selected[0].snapshot.time_s:g} s）",
                 fontsize=15.5, fontweight="bold")
    fig.supxlabel(note_footer(caption), fontsize=9.2)
    return save_figure(fig, output, "multilobe_aperture_comparison"), {
        "bounds_m": list(bounds), "shared_aperture_range_mm": [0.0, maximum],
        "field_semantics": "Unmodified whole-cell mean aperture; no division by tip FillF or local-width reconstruction.",
        "display_semantics_zh": "整格平均开度，绘图仅按原始前缘裁剪",
        "field_clip": "QuadMesh clipped to the original connected solver-front polygon, stitched from raw segment endpoints without smoothing or a convex hull.",
        "actual_section_counts_by_case": [[row["interval_count"] for row in rows] for rows in sections]}


def geology_field(case: Case, state: SavedState, key: str) -> tuple[np.ndarray, dict]:
    if key in state.raw:
        return grid_field(state.raw, key)*1e-6, {"source": str(state.path), "exported_field": key}
    # Old horizontal-layer examples did not export toughness. Their exact
    # configured horizontal field is available; a spatial field is never
    # silently replaced by this baseline.
    mode = case.config.get("geology", {}).get("mode", "spatial_provider" if case.config.get("geology") else "layered")
    if mode not in {"layered", "horizontal_layers"}:
        raise ValueError(f"Spatial geology field {key} is missing from {state.path}; cannot substitute a layered baseline.")
    depths = np.asarray(state.raw["depth_m"])
    values = np.full(depths.shape, np.nan)
    for index, layer in enumerate(case.config["layers"]):
        mask = (depths >= layer["top_depth_m"]) & (depths < layer["bottom_depth_m"])
        if index == len(case.config["layers"])-1:
            mask |= depths == layer["bottom_depth_m"]
        values[mask] = float(layer[key])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Configured layered field {key} does not cover all mesh centres in {state.path}.")
    raw = {**state.raw, key: values}
    return grid_field(raw, key)*1e-6, {"source": str(case.directory/"config.json"),
        "configured_field": key, "mode": "exact horizontal layer constants; no synthetic spatial substitute"}


def plot_geology(cases: list[Case], selected: list[SavedState], sections: list[list[dict]],
                 bounds: tuple, output: Path, caption: str) -> tuple[list[str], dict]:
    settings = (("stress_pa", "闭合应力 σ(x, z)", "MPa", "viridis"),
                ("toughness_pa_sqrt_m", "断裂韧度 KIC(x, z)", "MPa√m", "cividis"))
    fields = [[geology_field(case, state, key) for key, *_ in settings] for case, state in zip(cases, selected)]
    ranges = []
    for column in range(2):
        visible = []
        for state, row in zip(selected, fields):
            x = (state.snapshot.x_edges[:-1]+state.snapshot.x_edges[1:])/2
            z = (state.snapshot.depth_edges[:-1]+state.snapshot.depth_edges[1:])/2
            visible.append(row[column][0][np.ix_((z >= bounds[2]) & (z <= bounds[3]), (x >= bounds[0]) & (x <= bounds[1]))])
        ranges.append((min(float(v.min()) for v in visible), max(float(v.max()) for v in visible)))
    fig, axes = plt.subplots(len(cases), 2, figsize=(13.7, 5.2*len(cases)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for row_index, (case, state, cuts, row) in enumerate(zip(cases, selected, sections, fields)):
        for column, (key, title, unit, cmap) in enumerate(settings):
            ax = axes[row_index, column]
            values = row[column][0]
            lo, hi = ranges[column]
            draw_background(ax, case.config, bounds)
            mesh = ax.pcolormesh(state.snapshot.x_edges, state.snapshot.depth_edges, values, shading="flat",
                cmap=cmap, norm=Normalize(lo, hi if hi > lo else lo+1e-6), rasterized=True, zorder=2)
            layer_boundaries(ax, case.config, bounds, over_field=True)
            ax.add_collection(LineCollection(state.snapshot.front.reshape(-1, 2, 2), colors="white", linewidths=2.6, zorder=5))
            ax.add_collection(LineCollection(state.snapshot.front.reshape(-1, 2, 2), colors="#152A36", linewidths=1.15, zorder=6))
            ax.scatter([0], [case.config["injection_depth_m"]], marker="*", s=95, color="white", edgecolor="#152A36", zorder=7)
            overlay_lines(ax, cuts, bounds)
            ax.set_title(f"({chr(97+row_index*2+column)}) {case.label} | {title}", fontsize=11.6, fontweight="bold", pad=10)
            if column == 0:
                ax.set_ylabel("深度 (m)")
            bar = fig.colorbar(mesh, ax=ax, fraction=0.032, pad=0.015, shrink=0.80)
            bar.set_label(unit)
    fig.suptitle(f"合成地质输入与真实前缘（t = {selected[0].snapshot.time_s:g} s）", fontsize=15.5, fontweight="bold")
    fig.supxlabel("颜色为地质输入，同一物理量共用色标；黑线为真实前缘。固定水平层界，层内属性可随位置变化。\n"+caption,
                  fontsize=9.2)
    return save_figure(fig, output, "multilobe_geology_front"), {
        "bounds_m": list(bounds), "shared_geology_ranges_mpa_units": {setting[0]: list(ranges[i]) for i, setting in enumerate(settings)},
        "sources_by_case": [[item[1] for item in row] for row in fields]}


def plot_intervals(cases: list[Case], selected: list[SavedState], sections: list[list[dict]],
                   x_lines: list[float], bounds: tuple, output: Path, caption: str,
                   case_specific: bool = False) -> list[str]:
    panels = ([{"line_index": 0, "x": rows[0]["query_x_m"], "case_indices": [index]}
               for index, rows in enumerate(sections)] if case_specific else
              [{"line_index": index, "x": x, "case_indices": list(range(len(cases)))}
               for index, x in enumerate(x_lines)])
    panel_width = 4.8 if case_specific else max(4.0, 2.2*len(cases))
    fig, axes = plt.subplots(1, len(panels), figsize=(panel_width*len(panels), 7.1), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, panel in zip(axes[0], panels):
        line_index, x, case_indices = panel["line_index"], panel["x"], panel["case_indices"]
        for index, layer in enumerate(cases[case_indices[0]].config["layers"]):
            ax.axhspan(layer["top_depth_m"], layer["bottom_depth_m"], color=LAYER_COLORS[index % len(LAYER_COLORS)], alpha=0.5)
            ax.axhline(layer["top_depth_m"], color="#8F9499", lw=0.5, alpha=0.7)
        for position, case_index in enumerate(case_indices):
            section = sections[case_index][line_index]
            ax.plot([position, position], [bounds[2], bounds[3]], color="#CDD2D6", lw=0.85, zorder=1)
            for interval_index, (top, bottom) in enumerate(section["depth_intervals_m"]):
                ax.plot([position, position], [top, bottom], color=CASE_COLORS[case_index], lw=8,
                        solid_capstyle="butt", zorder=3)
                ax.scatter([position, position], [top, bottom], s=13, color=CASE_COLORS[case_index], zorder=4)
                label = f"{interval_index+1}：{top:.2f}–{bottom:.2f} m" if case_specific else f"{interval_index+1}"
                ax.text(position+0.11, (top+bottom)/2, label, color=CASE_COLORS[case_index],
                        ha="left", va="center", fontsize=9.0)
            if case_specific:
                intervals = section["depth_intervals_m"]
                for (_, end), (start, _) in zip(intervals[:-1], intervals[1:]):
                    ax.text(position+0.11, (end+start)/2, f"间隙 {start-end:.2f} m", color="#535B61",
                            ha="left", va="center", fontsize=8.3)
            if not section["depth_intervals_m"]:
                ax.text(position, (bounds[2]+bounds[3])/2, "无占据区间", rotation=90, ha="center", va="center", fontsize=8.5)
        counts = " / ".join(str(sections[index][line_index]["interval_count"]) for index in case_indices)
        shifted = any(sections[index][line_index]["selected_one_sided_limit"] is not None for index in case_indices)
        prefix = cases[case_indices[0]].label+"\n" if case_specific else ""
        ax.set_title(prefix+f"V{line_index+1} | x = {x:.4f} m"+("（单侧极限）" if shifted else "")+
                     f"\n段数：{counts}", fontsize=11.0, color=LINE_COLORS[line_index % len(LINE_COLORS)], pad=11)
        ax.set_xlim(-0.35, 1.1) if case_specific else ax.set_xlim(-0.5, len(cases)-0.45)
        ax.set_ylim(bounds[3], bounds[2])
        ax.set_xticks([]) if case_specific else ax.set_xticks(range(len(cases)), [case.label for case in cases], fontsize=9.0)
        ax.yaxis.set_major_locator(MaxNLocator(9))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.grid(axis="y", color="#BDC7CE", lw=0.45, alpha=0.5)
    axes[0, 0].set_ylabel("深度 (m)")
    title = "各案自身固定竖线的全部占据深度区间" if case_specific else "同一固定竖线的全部占据深度区间"
    fig.suptitle(f"{title}（t = {selected[0].snapshot.time_s:g} s）", fontsize=15.5, fontweight="bold")
    fig.supxlabel("粗线逐段显示真实前缘交点间区间；空白间隙未连接。段号对应导出的端点表；截面多段不等于整张裂缝断开。\n"+caption,
                  fontsize=9.2)
    return save_figure(fig, output, "multilobe_vertical_intervals")


def export_sections(output: Path, cases: list[Case], selected: list[SavedState], sections: list[list[dict]]) -> str:
    rows = []
    for case, state, cuts in zip(cases, selected, sections):
        for line_index, cut in enumerate(cuts):
            intervals = cut["depth_intervals_m"] or [(None, None)]
            for interval_index, (top, bottom) in enumerate(intervals):
                rows.append({"case": case.config["name"], "label": case.label, "time_s": state.snapshot.time_s,
                    "state_file": state.path.name, "line_id": f"V{line_index+1}", "query_x_m": cut["query_x_m"],
                    "evaluated_x_m": cut["evaluated_x_m"], "x_shift_m": cut["x_shift_m"],
                    "selected_one_sided_limit": cut["selected_one_sided_limit"], "interval_count": cut["interval_count"],
                    "interval_index": interval_index+1 if top is not None else None, "top_depth_m": top,
                    "bottom_depth_m": bottom, "occupied_height_m": bottom-top if top is not None else 0.0,
                    "valid": cut["valid"], "reason": cut["reason"]})
    path = output/"multilobe_vertical_intervals.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--figure-title", help="Optional title for the aperture comparison; actual time is appended.")
    parser.add_argument("--comparison-note", help="Explicit scope note appended to all figure captions and stored in metadata.")
    parser.add_argument("--time-s", type=float, help="Actual common saved time; defaults to latest common snapshot.")
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument("--x-lines", nargs="+", type=float, help="Shared fixed x cuts; default selects measured 3-/2-interval support bands and a central line.")
    query_group.add_argument("--case-x-lines", nargs="+", type=float,
                             help="One separate fixed x cut per case, in --results order; not a shared-x comparison.")
    parser.add_argument("--geometry-examples", action="store_true",
                        help="Label the figure as three-/two-interval geometry examples, explicitly not a single-factor contrast.")
    parser.add_argument("--section-side", choices=("strict", "left", "right"), default="strict")
    parser.add_argument("--neck-ratio", type=float, default=0.9, help="Descriptive measured neck ratio; not solver acceptance.")
    parser.add_argument("--leaf-layer-indices", nargs=3, type=int, default=[1, 3, 5],
                        help="Three distinct depth-ordered physical leaf layers; defaults to upper/target/lower layers 1,3,5.")
    parser.add_argument("--leaf-layer-indices-by-case", nargs="+",
                        help="Per-case leaf indices, e.g. none 1,3,5 1,3,5; none means the physical three-leaf criterion is inapplicable, while raw interval diagnostics remain available.")
    parser.add_argument("--diagnostic", action="store_true", help="Explicitly show a snapshot whose recorded state checks failed, prominently labelled.")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"multilobe_comparison")
    args = parser.parse_args()
    if len(args.results) not in (2, 3):
        parser.error("This comparison requires two or three result directories.")
    if args.labels is not None and len(args.labels) != len(args.results):
        parser.error("One label is required per result directory.")
    if args.x_lines and (len(args.x_lines) > len(LINE_COLORS) or not all(np.isfinite(args.x_lines))):
        parser.error("Choose one to five finite --x-lines coordinates.")
    if args.case_x_lines and (len(args.case_x_lines) != len(args.results) or not all(np.isfinite(args.case_x_lines))):
        parser.error("Choose one finite --case-x-lines coordinate per case.")
    if args.leaf_layer_indices_by_case is None:
        leaf_indices_by_case = [args.leaf_layer_indices for _ in args.results]
    else:
        if len(args.leaf_layer_indices_by_case) != len(args.results):
            parser.error("One --leaf-layer-indices-by-case entry is required per case.")
        leaf_indices_by_case = []
        for value in args.leaf_layer_indices_by_case:
            if value.lower() == "none":
                leaf_indices_by_case.append(None)
                continue
            try:
                indices = [int(index) for index in value.split(",")]
            except ValueError:
                parser.error("Leaf indices must be none or three comma-separated integers.")
            if len(indices) != 3 or indices != sorted(set(indices)):
                parser.error("Specify exactly three distinct ascending leaf indices or none.")
            leaf_indices_by_case.append(indices)
    cases = [load_case(path, label) for path, label in zip(args.results, args.labels or [None]*len(args.results))]
    time_s, selected, available = common_states(cases, args.time_s)
    caption = checked_caption(cases, selected, args.diagnostic)
    if args.geometry_examples:
        caption += "；几何示例，非单因素对照"
    if args.comparison_note:
        caption += "\n"+args.comparison_note
    analyses = []
    for case, state, indices in zip(cases, selected, leaf_indices_by_case):
        measure_saved(state, case.config)
        hx, hy = float(state.raw["hx_m"]), float(state.raw["hy_m"])
        analysis = analyze_front_sections(state.snapshot.front, hx, hy, case.config["layers"], args.neck_ratio)
        analysis["physical_leaf_layer_indices"] = indices
        analysis["genuine_three_leaf_support"] = (genuine_three_leaf_support(
            state.snapshot.front, hx, hy, case.config["layers"], indices) if indices is not None else None)
        analysis["genuine_two_leaf_support_by_pair"] = ([genuine_two_leaf_support(
            state.snapshot.front, hx, hy, case.config["layers"], pair)
            for pair in ((indices[0], indices[1]), (indices[1], indices[2]), (indices[0], indices[2]))]
            if indices is not None else [])
        analyses.append(analysis)
    case_specific = args.case_x_lines is not None
    if case_specific:
        x_lines = list(args.case_x_lines)
        queries_by_case = [[x] for x in x_lines]
        line_selection = [{"case": case.config["name"], "x_m": x, "selection": "explicit case-specific physical query"}
                          for case, x in zip(cases, x_lines)]
    elif args.x_lines is None:
        x_lines, line_selection = representative_lines(analyses, selected)
        queries_by_case = [x_lines for _ in cases]
    else:
        x_lines = list(args.x_lines)
        line_selection = [{"x_m": x, "selection": "explicit user query"} for x in x_lines]
        queries_by_case = [x_lines for _ in cases]
    sections = evaluate_lines(selected, queries_by_case, args.section_side)
    bounds = bounds_for(selected)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    plots, aperture_meta = plot_aperture(cases, selected, sections, analyses, bounds, output, caption,
                                       geometry_examples=args.geometry_examples, case_specific=case_specific,
                                       figure_title=args.figure_title)
    geology_plots, geology_meta = plot_geology(cases, selected, sections, bounds, output, caption)
    plots += geology_plots
    plots += plot_intervals(cases, selected, sections, x_lines, bounds, output, caption, case_specific=case_specific)
    csv_path = export_sections(output, cases, selected, sections)
    metadata = {"plots": plots, "comparison_time_s": time_s, "common_real_snapshot_times_s": available,
        "aperture": aperture_meta, "geology": geology_meta, "representative_x_selection": line_selection,
        "cut_comparison_mode": "case-specific physical x recorded per case; query positions may coincide" if case_specific else "shared physical x for all cases",
        "comparison_role": "Validated geometry-type examples; different layering resistance and lateral heterogeneity, not a single-factor causal contrast." if args.geometry_examples else "Configured case comparison; see source configuration for controlled and differing inputs.",
        "comparison_note": args.comparison_note, "figure_title": args.figure_title,
        "sections_by_case": [{"case": case.config["name"], "sections": cuts} for case, cuts in zip(cases, sections)],
        "sources": [{"case": case.config["name"], "snapshot_path": str(state.path), "snapshot_sha256": sha256(state.path),
            "snapshot_time_s": state.snapshot.time_s, "config_path": str(case.directory/"config.json"),
            "config_sha256": sha256(case.directory/"config.json"), "validation": validation_status(case, state),
            "validation_sha256": sha256(case.directory/"validation.json") if case.validation is not None else None}
            for case, state in zip(cases, selected)],
        "section_analysis_module": {"path": str(ROOT/"analyze_vertical_sections.py"), "sha256": sha256(ROOT/"analyze_vertical_sections.py")},
        "selected_geometry": [{"case": case.config["name"], "metrics": state.metrics,
            "physical_leaf_layer_indices": analysis["physical_leaf_layer_indices"],
            "front_topology": analysis["topology"], "maximum_vertical_interval_count": analysis["maximum_vertical_interval_count"],
            "two_interval_nonzero_x_measure_m": analysis["two_interval_nonzero_x_measure_m"],
            "three_interval_nonzero_x_measure_m": analysis["three_interval_nonzero_x_measure_m"],
            "genuine_three_leaf_support": analysis["genuine_three_leaf_support"],
            "genuine_two_leaf_support_by_pair": analysis["genuine_two_leaf_support_by_pair"],
            "support_by_interval_count": analysis["support_by_interval_count"],
            "horizontal_layer_and_neck_evidence": analysis["horizontal_layer_and_neck_evidence"]}
            for case, state, analysis in zip(cases, selected, analyses)],
        "validation_caption": caption, "diagnostic_mode": args.diagnostic, "intervals_csv": csv_path,
        "front_semantics": "Exact original solver segments. No smoothing, colour-derived contour, morphology operation, invented intermediate shape or PDE execution.",
        "section_semantics": "All occupied depth intervals from even/odd intersections with real front segments at the explicitly recorded physical x for each case. Critical cuts require an explicitly named one-sided limit, with evaluated x and shift recorded.",
        "area_semantics": "Hydraulic planar footprint includes created closed zones; exact front-scan and solver fill areas remain distinct. No proppant effective area or conductivity claim.",
        "static_geometry": "Static local concavity and multiple cut intervals do not establish temporal front retreat.",
        "physical_leaf_layer_indices": args.leaf_layer_indices if args.leaf_layer_indices_by_case is None else None,
        "physical_leaf_layer_indices_by_case": [{"case": case.config["name"], "indices": indices}
                                                for case, indices in zip(cases, leaf_indices_by_case)],
        "physical_leaf_criterion_scope": "Only cases with three explicitly designated physical leaf layers are evaluated; none/null is inapplicable, not a failed or passed criterion. Exactly three cut intervals must overlap different ordered upper/target/lower physical leaf layers. Shared analysis solves all gap>=hy inequalities over the full measured support band; band width>=hx is a descriptive resolution gate, not PDE acceptance or convergence. Pair supports can overlap and must not be summed to count leaves.",
        "scope": "Single planar fracture, synthetic geology not calibrated to a field well; homogeneous elastic E/nu; no proppant transport.",
        "elastic_parameters": [{"case": case.config["name"], "young_modulus_pa": case.config["young_modulus_pa"],
            "poisson_ratio": case.config["poisson_ratio"]} for case in cases],
        "configured_layer_carter_coefficients_m_sqrt_s": [{"case": case.config["name"],
            "coefficients": [layer["carter_m_sqrt_s"] for layer in case.config["layers"]]} for case in cases],
        "declared_experiment_configuration": [{"case": case.config["name"], "description": case.config.get("description"),
            "geology": case.config.get("geology", {"mode": "layered"}),
            "material_sampling": case.config.get("material_sampling"), "mesh": case.config["mesh"]} for case in cases],
        "coordinates": "x in m measured from injection x=0; absolute physical depth in m increasing down; depth=injection_depth_m-y. Shared equal physical aspect ratio in aperture/geology panels.",
        "layer_geometry": "Horizontal configured interfaces stay fixed; spatial property texture is not interface displacement.",
    }
    path = output/"multilobe_plot_metadata.json"
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "time_s": time_s, "x_lines_m": x_lines, "plot_count": len(plots),
                      "selected_section_counts_by_case": aperture_meta["actual_section_counts_by_case"],
                      "metadata": str(path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
