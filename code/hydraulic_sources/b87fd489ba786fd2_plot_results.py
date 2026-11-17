"""Plot exported single-fracture states without altering their fields or front.

The colored field is the original cell-averaged aperture or net pressure. It is
clipped by the solver's piecewise-linear fracture front, never interpolated into
an invented fracture geometry. All plot coordinates are length and depth in m.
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
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
LAYER_COLORS = ["#E8D9B1", "#DCECF1", "#E2D9EC", "#F2DED4", "#D6E9D7", "#E4EAD0", "#DEDDEB"]


def set_style() -> None:
    """Use an available Chinese font and reproducible vector/raster exports."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]
    chosen = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [chosen, "DejaVu Sans"], "font.size": 10.5,
        "axes.unicode_minus": False, "axes.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none",
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


@dataclass
class Snapshot:
    time_s: float
    x_edges: np.ndarray
    depth_edges: np.ndarray
    aperture_mm: np.ma.MaskedArray
    net_pressure_mpa: np.ma.MaskedArray
    closed_cells: np.ndarray
    pressure_metadata: dict
    front: np.ndarray
    area_m2: float
    volume_m3: float

    @property
    def length_m(self) -> float:
        return float(np.ptp(self.front[:, [0, 2]]))

    @property
    def height_m(self) -> float:
        return float(np.ptp(self.front[:, [1, 3]]))


def read_snapshot(path: Path) -> Snapshot:
    with np.load(path, allow_pickle=False) as source:
        nx, ny = int(source["nx"]), int(source["ny"])
        x = source["x_m"].reshape(ny, nx)
        depth = source["depth_m"].reshape(ny, nx)
        if not np.allclose(x, x[0][None, :]) or not np.allclose(depth, depth[:, 0][:, None]):
            raise ValueError(f"{path}: expected a Cartesian x-fast mesh.")
        x_order = np.argsort(x[0])
        depth_order = np.argsort(depth[:, 0])
        hx, hy = float(source["hx_m"]), float(source["hy_m"])
        centers_x, centers_depth = x[0, x_order], depth[depth_order, 0]
        x_edges = np.r_[centers_x-hx/2, centers_x[-1]+hx/2]
        depth_edges = np.r_[centers_depth-hy/2, centers_depth[-1]+hy/2]
        active = source["active"].reshape(ny, nx)[np.ix_(depth_order, x_order)]
        closed = source["closed"].reshape(ny, nx)[np.ix_(depth_order, x_order)] & active
        aperture = source["aperture_m"].reshape(ny, nx)[np.ix_(depth_order, x_order)]*1000
        pressure = source["net_pressure_pa"].reshape(ny, nx)[np.ix_(depth_order, x_order)]*1e-6
        if not np.all(np.isfinite(aperture[active])) or not np.all(np.isfinite(pressure[active])):
            raise ValueError(f"{path}: non-finite active fields.")
        open_cells = active & ~closed
        if not np.any(open_cells):
            raise ValueError(f"{path}: no open cells have interpretable fluid pressure.")
        pressure_metadata = {
            "time_s": float(source["time_s"]),
            "open_raw_range_mpa": [float(pressure[open_cells].min()), float(pressure[open_cells].max())],
            "closed_raw_range_mpa": [float(pressure[closed].min()), float(pressure[closed].max())] if np.any(closed) else None,
            "open_cells": int(open_cells.sum()), "closed_pressure_masked_cells": int(closed.sum()),
            "inactive_masked_cells": int((~active).sum()),
        }
        front = np.asarray(source["front_segments_m"], dtype=float).copy()
        if front.ndim != 2 or front.shape[1] != 4 or not np.all(np.isfinite(front)):
            raise ValueError(f"{path}: malformed front segments.")
        return Snapshot(
            time_s=float(source["time_s"]), x_edges=x_edges, depth_edges=depth_edges,
            aperture_mm=np.ma.array(aperture, mask=~active),
            net_pressure_mpa=np.ma.array(pressure, mask=~open_cells),
            closed_cells=closed, pressure_metadata=pressure_metadata, front=front,
            area_m2=float(np.sum(source["fill_fraction"])*hx*hy),
            volume_m3=float(np.sum(source["aperture_m"])*hx*hy),
        )


def front_path(front: np.ndarray) -> MplPath:
    """Stitch exact segment endpoints into closed paths, retaining every corner."""
    segments = front.reshape(-1, 2, 2)
    # PyFrac usually exports ordered segments. Connectivity also supports an
    # unordered export or multiple components without assuming a convex hull.
    tolerance = max(float(np.ptp(front[:, [0, 2]])), float(np.ptp(front[:, [1, 3]])), 1.0)*1e-8
    remaining = set(range(len(segments)))
    vertices, codes = [], []
    while remaining:
        first_idx = min(remaining)
        remaining.remove(first_idx)
        first, end = segments[first_idx].copy()
        component = [first, end]
        while not np.allclose(end, first, atol=tolerance, rtol=0):
            next_idx = next((idx for idx in sorted(remaining)
                if np.linalg.norm(segments[idx, 0]-end) <= tolerance
                or np.linalg.norm(segments[idx, 1]-end) <= tolerance), None)
            if next_idx is None:
                raise ValueError("Solver front is not a connected closed polygon; cannot clip its field exactly.")
            remaining.remove(next_idx)
            edge = segments[next_idx]
            end = edge[1].copy() if np.linalg.norm(edge[0]-end) <= tolerance else edge[0].copy()
            component.append(end)
        vertices.extend(component)
        codes.extend([MplPath.MOVETO]+[MplPath.LINETO]*(len(component)-2)+[MplPath.CLOSEPOLY])
    return MplPath(np.asarray(vertices), np.asarray(codes))


def draw_background(ax: plt.Axes, config: dict, bounds: tuple[float, float, float, float], labels: bool = False) -> None:
    xmin, xmax, zmin, zmax = bounds
    for idx, layer in enumerate(config["layers"]):
        top, bottom = layer["top_depth_m"], layer["bottom_depth_m"]
        ax.axhspan(top, bottom, color=LAYER_COLORS[idx % len(LAYER_COLORS)], alpha=0.85, zorder=0)
        ax.axhline(top, color="#8F9499", lw=0.6, alpha=0.7, zorder=1)
        if labels and top < zmax and bottom > zmin:
            mid = (max(top, zmin)+min(bottom, zmax))/2
            ax.text(xmax-0.018*(xmax-xmin), mid, layer["name"], ha="right", va="center",
                fontsize=7.3, color="#44484C", zorder=5,
                bbox={"facecolor":"white", "edgecolor":"none", "alpha":0.72, "pad":1.3})
    ax.axvline(0, color="#697E83", ls=":", lw=0.7, alpha=0.7, zorder=1)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmax, zmin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("距注入点的水平距离 (m)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.tick_params(labelsize=9)


def draw_field(ax: plt.Axes, snapshot: Snapshot, config: dict, field: str, norm: Normalize, cmap: str):
    values = snapshot.aperture_mm if field == "aperture" else snapshot.net_pressure_mpa
    clip = PathPatch(front_path(snapshot.front), transform=ax.transData)
    if field == "pressure":
        # Closed-cell exported values include extreme values whose physical
        # pressure meaning has not been validated. Preserve the raw NPZ and
        # explicitly exclude them from fluid-pressure
        # interpretation and the color scale, displaying the region in gray.
        closed = np.ma.array(np.ones(snapshot.closed_cells.shape), mask=~snapshot.closed_cells)
        closed_image = ax.pcolormesh(snapshot.x_edges, snapshot.depth_edges, closed,
            shading="flat", cmap=ListedColormap(["#A8ADB1"]), vmin=0, vmax=1,
            rasterized=True, zorder=2)
        closed_image.set_clip_path(clip)
    mesh = ax.pcolormesh(snapshot.x_edges, snapshot.depth_edges, values,
        shading="flat", cmap=cmap, norm=norm, rasterized=True, zorder=2)
    # Clip partially filled tip-cell rectangles to the actual solver front.
    mesh.set_clip_path(clip)
    ax.add_collection(LineCollection(snapshot.front.reshape(-1, 2, 2), colors="#233744", linewidths=1.1, zorder=3))
    ax.scatter([0], [config["injection_depth_m"]], marker="*", s=105, facecolor="white",
        edgecolor="#173941", linewidth=1.1, zorder=4)
    return mesh


def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> list[str]:
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = outdir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)
        paths.append(str(path))
    plt.close(fig)
    return paths


def plot_evolution(states: list[Snapshot], config: dict, outdir: Path) -> list[str]:
    fig, axes = plt.subplots(1, len(states), figsize=(5.15*len(states), 6.1), sharex=True, sharey=True,
        layout="constrained", squeeze=False)
    bounds = (states[-1].x_edges[0], states[-1].x_edges[-1], states[-1].depth_edges[0], states[-1].depth_edges[-1])
    norm = Normalize(0, max(float(np.max(state.aperture_mm)) for state in states))
    for idx, (ax, state) in enumerate(zip(axes[0], states)):
        draw_background(ax, config, bounds, labels=(idx == len(states)-1))
        image = draw_field(ax, state, config, "aperture", norm, "turbo")
        ax.set_title(f"({chr(97+idx)})  t = {state.time_s:g} s", fontweight="bold", fontsize=12.5, pad=12)
        ax.text(0.025, 0.025, f"缝长 {state.length_m:.1f} m  ·  缝高 {state.height_m:.1f} m\n"
            f"裂缝平面面积 {state.area_m2:.0f} m²  ·  流体体积 {state.volume_m3:.3f} m³",
            transform=ax.transAxes, fontsize=8.8, ha="left", va="bottom", color="#233744",
            bbox={"facecolor":"white", "edgecolor":"none", "alpha":0.92, "pad":4})
    axes[0, 0].set_ylabel("深度 (m)")
    bar = fig.colorbar(image, ax=list(axes[0]), fraction=0.018, pad=0.015, shrink=0.9)
    bar.set_label("单元平均裂缝开度 (mm)", fontsize=11)
    fig.suptitle("合成分层单缝 | 水力裂缝开度与前缘演化", fontsize=16, fontweight="bold")
    fig.supxlabel("★ 注入点    实线：求解器输出的裂缝前缘    背景：合成岩层；不含支撑剂输运", fontsize=9.5)
    return save_figure(fig, outdir, "fracture_aperture_evolution")


def plot_final(state: Snapshot, config: dict, outdir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.3), sharey=True, layout="constrained")
    bounds = (state.x_edges[0], state.x_edges[-1], state.depth_edges[0], state.depth_edges[-1])
    pressure_min, pressure_max = float(np.min(state.net_pressure_mpa)), float(np.max(state.net_pressure_mpa))
    pressure_norm = TwoSlopeNorm(vmin=min(pressure_min, -1e-6), vcenter=0,
        vmax=max(pressure_max, 1e-6)) if pressure_min < 0 else Normalize(0, max(pressure_max, 1e-6))
    settings = [
        ("aperture", Normalize(0, float(np.max(state.aperture_mm))), "turbo", "单元平均裂缝开度 (mm)", "(a) 裂缝开度"),
        ("pressure", pressure_norm, "RdBu_r" if pressure_min < 0 else "viridis", "开放单元净压力 (MPa)", "(b) 开放单元净压力"),
    ]
    for ax, (field, norm, cmap, label, title) in zip(axes, settings):
        draw_background(ax, config, bounds)
        image = draw_field(ax, state, config, field, norm, cmap)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
        bar = fig.colorbar(image, ax=ax, fraction=0.044, pad=0.02, shrink=0.86)
        bar.set_label(label)
    axes[0].set_ylabel("深度 (m)")
    fig.suptitle(f"合成分层单缝 | t = {state.time_s:g} s 的计算场", fontsize=16, fontweight="bold")
    fig.supxlabel("净压力 = 流体压力 − 局部闭合应力；灰色：闭合单元，压力不作物理解读。前缘未平滑。", fontsize=9.5)
    return save_figure(fig, outdir, "fracture_final_fields")


def plot_history(history_path: Path, summary: dict, outdir: Path) -> list[str]:
    with history_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("Empty accepted-step history.")
    data = {key: np.asarray([float(row[key]) for row in rows]) for key in (
        "time_s", "length_m", "height_m", "volume_m3", "expected_volume_m3", "mass_relative_error", "leakoff_m3")}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), layout="constrained")
    axes[0].plot(data["time_s"], data["length_m"], color="#0F4D92", lw=2, label="缝长")
    axes[0].plot(data["time_s"], data["height_m"], color="#42949E", lw=2, label="缝高")
    axes[0].set_ylabel("前缘跨度 (m)")
    axes[0].legend(loc="upper left")
    axes[0].set_title("(a) 裂缝几何演化", fontweight="bold")
    axes[1].plot(data["time_s"], data["expected_volume_m3"], color="#B64342", lw=2.3, label="初始体积 + 注入 − 滤失")
    axes[1].plot(data["time_s"], data["volume_m3"], color="#0F4D92", lw=1.4, ls="--", label="开度积分体积")
    axes[1].set_ylabel("裂缝流体体积 (m³)")
    axes[1].legend(loc="upper left", fontsize=9)
    axes[1].set_title("(b) 体积守恒", fontweight="bold")
    error_percent = data["mass_relative_error"]*100
    axes[2].plot(data["time_s"], error_percent, color="#0F4D92", lw=1.6)
    axes[2].set_ylabel("体积平衡相对误差 (%)")
    axes[2].set_title("(c) 数值平衡误差", fontweight="bold")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[2].text(0.04, 0.93, f"最大误差 {max(error_percent):.3g}%\n末时刻累计滤失 {data['leakoff_m3'][-1]:.4f} m³",
        transform=axes[2].transAxes, ha="left", va="top", fontsize=9.5)
    for ax in axes:
        ax.set_xlabel("模拟时间 (s)")
        ax.set_xlim(data["time_s"][0], data["time_s"][-1])
        ax.grid(axis="y", color="#D5DADD", lw=0.6, alpha=0.7)
    fig.suptitle("合成分层单缝 | 几何演化与体积平衡", fontsize=16, fontweight="bold")
    fig.supxlabel(f"由径向初始裂缝开始；初始时刻 {summary['seed_time_s']:.3f} s，平衡从该时刻计量。", fontsize=9.5)
    return save_figure(fig, outdir, "fracture_history_balance")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results"/"layered")
    args = parser.parse_args()
    directory = args.results.resolve()
    config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    requested = np.asarray(config["snapshot_times_s"], dtype=float)
    states = sorted((read_snapshot(path) for path in directory.glob("state_*.npz")), key=lambda state: state.time_s)
    selected = []
    for time_s in requested:
        match = next((state for state in states if np.isclose(state.time_s, time_s, atol=1e-6, rtol=0)), None)
        if match is None:
            raise FileNotFoundError(f"Missing requested snapshot at {time_s:g} s in {directory}.")
        selected.append(match)
    set_style()
    paths = plot_evolution(selected, config, directory)
    paths += plot_final(selected[-1], config, directory)
    paths += plot_history(directory/"history.csv", summary, directory)
    metadata = {
        "plots": paths, "snapshot_times_s": [state.time_s for state in selected],
        "field_semantics": "Original cell-averaged whole aperture (mm); original net pressure (MPa) only in open cells.",
        "front_semantics": "Exact exported piecewise-linear segments; no smoothing or geometry substitution.",
        "field_clip": "Cell fields clipped by connected solver-front polygon; inactive cells masked.",
        "area_semantics": "Hydraulic fracture plane area; no proppant conductivity or effective stimulated area.",
        "coordinates": "horizontal distance and depth in m; depth increases downward.",
        "pressure_masking": "Closed active cells are gray, excluded from pressure colors and physical fluid-pressure interpretation; raw NPZ values preserved.",
        "pressure_ranges_and_masks": [state.pressure_metadata for state in selected],
    }
    (directory/"plot_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
