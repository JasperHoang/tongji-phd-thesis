"""Compare actual single-fracture fields and fronts at one shared final time.

No geometry is fitted or smoothed. The aperture field and exact front rendering
are shared with plot_results; depth-slice measurements are shared with
analyze_morphology. The plotted area is hydraulic fracture plane area, not an
effective propped or stimulated area.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from analyze_morphology import sample_depths, slice_front
from plot_results import (
    LAYER_COLORS, Snapshot, draw_background, draw_field, read_snapshot,
    save_figure, set_style,
)


ROOT = Path(__file__).resolve().parent
CASE_COLORS = ("#0F4D92", "#B64342", "#42949E", "#9A4D8E")
CASE_LINES = ("-", "--", "-.", ":")


@dataclass
class ComparisonCase:
    directory: Path
    label: str
    config: dict
    summary: dict
    snapshot_path: Path
    state: Snapshot
    depth_profile: list[dict]
    profile_source: str


def read_profile(directory: Path, path: Path, state: Snapshot, config: dict) -> tuple[list[dict], str]:
    """Reuse measured CSV samples, or the shared front-slicing implementation."""
    csv_path = directory / "front_width_by_depth.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = [row for row in csv.DictReader(handle)
                    if np.isclose(float(row["time_s"]), state.time_s, atol=1e-6, rtol=0)
                    and row["state_file"] == path.name]
        if rows:
            if any(row["valid"].lower() != "true" for row in rows):
                raise ValueError(f"{csv_path}: invalid final-time front intersections.")
            return [{"depth_m": float(row["depth_m"]), "span_m": float(row["span_m"]),
                     "interval_count": int(row["interval_count"]),
                     "depth_shift_m": float(row["depth_shift_m"])} for row in rows], str(csv_path)
    with np.load(path, allow_pickle=False) as source:
        hy = float(source["hy_m"])
    rows = [slice_front(state.front, float(depth), hy)
            for depth in sample_depths(state.front, config["layers"], hy, hy/4)]
    if any(not row["valid"] for row in rows):
        raise ValueError(f"{path}: invalid front intersections; refusing to join an invented outline.")
    return rows, "analyze_morphology.sample_depths + slice_front; direct exported front"


def read_case(directory: Path, label: str | None) -> ComparisonCase:
    directory = directory.resolve()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    target_time = float(config["final_time_s"])
    if not summary.get("reached_final_time", False):
        raise ValueError(f"{directory}: the run did not reach its configured final time.")
    selected: tuple[Path, Snapshot] | None = None
    for path in sorted(directory.glob("state_*.npz")):
        with np.load(path, allow_pickle=False) as source:
            time_s = float(source["time_s"])
        if np.isclose(time_s, target_time, atol=1e-6, rtol=0):
            if selected is not None:
                raise ValueError(f"{directory}: duplicate final-time snapshots.")
            selected = path, read_snapshot(path)
    if selected is None:
        raise FileNotFoundError(f"{directory}: missing {target_time:g} s snapshot.")
    path, state = selected
    profile, profile_source = read_profile(directory, path, state, config)
    return ComparisonCase(directory, label or config["name"], config, summary,
                          path, state, profile, profile_source)


def barrier_label(config: dict) -> str:
    depth = float(config["injection_depth_m"])
    target = next((layer for layer in config["layers"]
                   if layer["top_depth_m"] <= depth < layer["bottom_depth_m"]), None)
    barriers = [float(layer["stress_pa"])*1e-6 for layer in config["layers"]
                if "薄夹层" in layer["name"]]
    if not barriers or target is None:
        return "分层参数见应力剖面"
    if np.allclose(barriers, barriers[0]):
        stress = barriers[0]
        contrast = stress-float(target["stress_pa"])*1e-6
        return f"薄夹层应力 {stress:g} MPa  |  高于目标层 {contrast:g} MPa"
    return "薄夹层应力 " + "/".join(f"{value:g}" for value in barriers) + " MPa"


def shared_bounds(cases: list[ComparisonCase]) -> tuple[float, float, float, float]:
    """View the union of true fronts with a 10 m margin, retaining barriers."""
    margin = 10.0
    return (min(float(case.state.front[:, [0, 2]].min()) for case in cases)-margin,
            max(float(case.state.front[:, [0, 2]].max()) for case in cases)+margin,
            min(float(case.state.front[:, [1, 3]].min()) for case in cases)-margin,
            max(float(case.state.front[:, [1, 3]].max()) for case in cases)+margin)


def plot_aperture_comparison(cases: list[ComparisonCase], output: Path) -> tuple[list[str], float]:
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6*len(cases), 6.1),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    maximum = max(float(np.max(case.state.aperture_mm)) for case in cases)
    norm = Normalize(0, max(maximum, 1e-12))
    bounds = shared_bounds(cases)
    for index, (ax, case) in enumerate(zip(axes[0], cases)):
        draw_background(ax, case.config, bounds, labels=False)
        image = draw_field(ax, case.state, case.config, "aperture", norm, "turbo")
        ax.set_title(f"({chr(97+index)}) {case.label}\n{barrier_label(case.config)}",
                     fontsize=11.5, fontweight="bold", pad=13, linespacing=1.8)
        ax.text(0.5, -0.25,
                f"缝长 {case.state.length_m:.1f} m  ·  缝高 {case.state.height_m:.1f} m\n"
                f"裂缝平面面积 {case.state.area_m2:.0f} m²  ·  流体体积 {case.state.volume_m3:.3f} m³",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.4,
                linespacing=1.6, color="#233744")
    axes[0, 0].set_ylabel("深度 (m)")
    bar = fig.colorbar(image, ax=list(axes[0]), fraction=0.018, pad=0.014, shrink=0.78)
    bar.set_label("单元平均裂缝开度 (mm)", fontsize=11)
    fig.suptitle(f"合成分层单缝 | 薄夹层阻力对裂缝形态的影响（t = {cases[0].state.time_s:g} s）",
                 fontsize=16, fontweight="bold")
    fig.supxlabel("★ 注入点    实线：原始裂缝前缘    背景：合成岩层    三方案共用坐标与开度色标",
                  fontsize=10)
    return save_figure(fig, output, "morphology_aperture_comparison"), maximum


def plot_span_and_stress(cases: list[ComparisonCase], output: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.8), sharey=True,
                             layout="constrained", gridspec_kw={"width_ratios": [1.05, 1]})
    bounds = shared_bounds(cases)
    for ax in axes:
        for index, layer in enumerate(cases[0].config["layers"]):
            ax.axhspan(layer["top_depth_m"], layer["bottom_depth_m"],
                       color=LAYER_COLORS[index % len(LAYER_COLORS)], alpha=0.48, zorder=0)
            ax.axhline(layer["top_depth_m"], color="#8F9499", lw=0.6, alpha=0.65, zorder=1)
        ax.set_ylim(bounds[3], bounds[2])
        ax.yaxis.set_major_locator(MaxNLocator(9))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.grid(axis="x", color="#CED4D8", lw=0.55, alpha=0.55)
    for index, case in enumerate(cases):
        rows = sorted(case.depth_profile, key=lambda row: row["depth_m"])
        color, linestyle = CASE_COLORS[index % len(CASE_COLORS)], CASE_LINES[index % len(CASE_LINES)]
        axes[0].plot([row["span_m"] for row in rows], [row["depth_m"] for row in rows],
                     color=color, linestyle=linestyle, lw=2.0, label=case.label, zorder=3)
        stress, depth = [], []
        for layer in case.config["layers"]:
            stress.extend([float(layer["stress_pa"])*1e-6]*2)
            depth.extend([layer["top_depth_m"], layer["bottom_depth_m"]])
        axes[1].plot(stress, depth, color=color, linestyle=linestyle, lw=2.0,
                     label=case.label, zorder=3)
    for layer in cases[0].config["layers"]:
        top, bottom = max(layer["top_depth_m"], bounds[2]), min(layer["bottom_depth_m"], bounds[3])
        if top < bottom:
            axes[1].text(1.025, (top+bottom)/2, layer["name"],
                         transform=axes[1].get_yaxis_transform(), ha="left", va="center",
                         fontsize=9.4, color="#44484C", clip_on=False)
    axes[0].set_xlim(left=0)
    axes[0].set_ylabel("深度 (m)")
    axes[0].set_xlabel("真实前缘的水平左右跨度 (m)")
    axes[1].set_xlabel("闭合应力 (MPa)")
    axes[0].set_title("(a) 裂缝轮廓跨度随深度变化", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_title("(b) 输入的分层闭合应力", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].legend(loc="upper left", fontsize=10)
    fig.suptitle(f"合成分层单缝 | 原始轮廓与分层应力对照（t = {cases[0].state.time_s:g} s）",
                 fontsize=16, fontweight="bold")
    fig.supxlabel("前缘线段作水平交点扫描；没有平滑或拟合。面积和跨度均指水力裂缝几何。", fontsize=10)
    return save_figure(fig, output, "morphology_span_stress_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"morphology_comparison")
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.results):
        parser.error("--labels must have one value per --results directory.")
    labels = args.labels if args.labels is not None else [None]*len(args.results)
    cases = [read_case(directory, label) for directory, label in zip(args.results, labels)]
    if not np.allclose([case.state.time_s for case in cases], cases[0].state.time_s, atol=1e-6, rtol=0):
        parser.error("All comparison cases must have the same final snapshot time.")
    geometries = [[(layer["top_depth_m"], layer["bottom_depth_m"]) for layer in case.config["layers"]]
                  for case in cases]
    if any(geometry != geometries[0] for geometry in geometries[1:]):
        parser.error("Layer geometries must match for the shared depth-profile panel.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    paths, maximum = plot_aperture_comparison(cases, output)
    paths += plot_span_and_stress(cases, output)
    metadata = {
        "plots": paths,
        "time_s": cases[0].state.time_s,
        "shared_bounds_m": list(shared_bounds(cases)),
        "viewport_semantics": "Union of the exact fronts from all compared states plus 10 m on all sides; equal physical x-depth aspect ratio in aperture panels. Full raw meshes retained.",
        "color_variable": "Original cell-averaged whole fracture aperture in mm.",
        "shared_aperture_range_mm": [0.0, maximum],
        "front_semantics": "Exact exported piecewise-linear front; no smoothing, fitted outline, or color-derived footprint.",
        "area_semantics": "Hydraulic fracture plane area; not effective stimulated area or propped conductivity area.",
        "depth_profile_semantics": "Horizontal span between leftmost and rightmost exact front intersections; tiny endpoint-depth shifts are recorded by the shared analysis routine.",
        "cases": [{
            "label": case.label, "results_directory": str(case.directory),
            "snapshot": str(case.snapshot_path), "config": str(case.directory/"config.json"),
            "summary": str(case.directory/"summary.json"), "profile_source": case.profile_source,
            "time_s": case.state.time_s, "length_m": case.state.length_m,
            "height_m": case.state.height_m, "area_m2": case.state.area_m2,
            "volume_m3": case.state.volume_m3,
            "maximum_interval_count": max(row["interval_count"] for row in case.depth_profile),
            "maximum_depth_shift_m": max(abs(row["depth_shift_m"]) for row in case.depth_profile),
        } for case in cases],
    }
    (output/"comparison_plot_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
