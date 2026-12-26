"""Animate actual declared-target fracture states across independent initiation depths.

Every GIF frame is a saved PDE state. There are no interpolated fracture
polygons, openings or newly simulated depths. The fixed background is the same
frozen two-dimensional stress realization used by the campaign.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from fracture_geometry import clip_artist_to_front, geometry_audit
from render_results import inspect_case


ROOT = Path(__file__).resolve().parents[1]
LITH_COLORS = {"coal": "#45464b", "mudstone": "#c5c5c0", "sandy_mudstone": "#c4bea9",
               "siltstone": "#e0d9bc", "fine_sandstone": "#f0e6c2", "carbonaceous_mudstone": "#888780",
               "argillaceous_parting": "#a5a199", "sandy_parting": "#c7b792", "limestone": "#bdd5dc",
               "bauxitic_mudstone": "#c7afa0"}
EARTH = LinearSegmentedColormap.from_list("frozen_stress_earth", ["#f2eee4", "#dfd3ba", "#afa99a"])


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_layers(root: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    with resolve(root, metadata["source_model"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("z_top_m", "z_bottom_m", "shmin_MPa"):
            row[key] = float(row[key])
        row["is_target_coal"] = str(row["is_target_coal"]).strip().lower() in {"1", "true"}
    return rows


def palette_image() -> Image.Image:
    rainbow = plt.get_cmap("rainbow")(np.linspace(0, 1, 192))[:, :3]
    earth = EARTH(np.linspace(0, 1, 48))[:, :3]
    fixed = np.array([[255,255,255],[0,0,0],[30,52,70],[69,70,75],[197,197,192],[196,190,169],
                      [224,217,188],[240,230,194],[136,135,128],[165,161,153],[199,183,146],
                      [189,213,220],[199,175,160],[182,78,54],[147,139,126],[225,227,224]]) / 255
    palette = np.rint(np.vstack([rainbow, earth, fixed]) * 255).astype(np.uint8)
    image = Image.new("P", (1, 1))
    image.putpalette(palette.ravel().tolist())
    return image



def target_duration_s(metadata: dict[str, Any], expected_duration: float | None = None) -> float:
    """Obtain one explicit, consistent injection target from campaign metadata."""
    values = [float(metadata[key]) for key in ("target_injection_duration_s", "target_time_s")
              if metadata.get(key) is not None]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("A positive declared campaign injection duration is required")
    target = values[0]
    if any(abs(value - target) > 1e-6 for value in values[1:]):
        raise ValueError("Campaign target-duration declarations disagree")
    if expected_duration is not None and abs(target - expected_duration) > 1e-6:
        raise ValueError(f"Campaign target {target:g}s differs from requested {expected_duration:g}s")
    return target

def make_canvas(metadata: dict[str, Any], layers: list[dict[str, Any]], bounds: tuple[float, float, float, float],
                vmax: float, stress: dict[str, np.ndarray] | None, target_duration: float) -> tuple:
    xmin, xmax, top, bottom = bounds
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 9, "axes.linewidth": .7})
    fig = plt.figure(figsize=(8.6, 10.6), dpi=120)
    ax = fig.add_axes([.10, .055, .73, .91])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_ylabel("模型深度 / m")
    if stress is not None:
        # Stored total already contains the sharp baseline once. No smoothing
        # or second baseline addition is applied to this display.
        dx = float(stress["x_m"][1] - stress["x_m"][0])
        dz = float(stress["depth_m"][1] - stress["depth_m"][0])
        ax.imshow(stress["stress_total_pa"] / 1e6, origin="lower", interpolation="nearest",
                  extent=(stress["x_m"][0]-dx/2, stress["x_m"][-1]+dx/2,
                          stress["depth_m"][0]-dz/2, stress["depth_m"][-1]+dz/2),
                  cmap=EARTH, vmin=30, vmax=45, aspect="equal", zorder=0)
    else:
        for layer in layers:
            ax.axhspan(layer["z_top_m"], layer["z_bottom_m"], color=EARTH(np.clip((layer["shmin_MPa"] - 30) / 15, 0, 1)), zorder=0)
    for layer in layers:
        ax.axhline(layer["z_top_m"], color="#a49d90", lw=.35, alpha=.8, zorder=1)
    ax.grid(axis="y", color="#b5b5ab", lw=.45, alpha=.5)
    fig.canvas.draw()
    box = ax.get_position()
    track = fig.add_axes([box.x1, box.y0, .045, box.height], sharey=ax)
    track.add_patch(Rectangle((0, top), 1, bottom-top, facecolor="#efefeb", edgecolor="#d0d1cc", hatch="//", lw=.25))
    for index, layer in enumerate(layers):
        hatch = "" if layer["lithology"] == "coal" else (".." if "sand" in layer["lithology"] else "--")
        track.add_patch(Rectangle((0, layer["z_top_m"]), 1, layer["z_bottom_m"]-layer["z_top_m"],
                                  facecolor=LITH_COLORS.get(layer["lithology"], "#dedede"),
                                  edgecolor="#9d988e", lw=.25, hatch=hatch))
        if layer["is_target_coal"]:
            track.add_patch(Rectangle((.88, layer["z_top_m"]), .12, layer["z_bottom_m"]-layer["z_top_m"],
                                      facecolor="#b64e36", edgecolor="none"))
    track.set_xlim(0, 1)
    track.set_ylim(bottom, top)
    track.set_xticks([])
    track.tick_params(axis="y", left=False, labelleft=False)
    cax = fig.add_axes([box.x1 + .064, box.y0, .018, box.height])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap="rainbow"), cax=cax)
    colorbar.set_label("整格平均开度 / mm")
    caption = fig.text(.10, .982, "", fontsize=9, color="#1e3446", ha="left", va="top")
    fig.text(.10, .014, f"各深度独立模拟 · 每帧为真实{target_duration:g} s保存态 · 无形态插值", fontsize=7.5, color="#53616b")
    return fig, ax, caption


def build(root: Path, summary_path: Path, output: Path, *, duration_ms: int = 400,
          preview: bool = False, expected_count: int = 51, expected_rate: float = .03,
          expected_duration: float | None = None) -> dict[str, Any]:
    document = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    metadata = document["metadata"]
    target = target_duration_s(metadata, expected_duration)
    cases = sorted(document["cases"], key=lambda row: (row["injection_depth_m"], row["case_id"]))
    failures = []
    for case in cases:
        if case.get("status") != "completed" or case.get("raw_npz") is None:
            failures.append(case["case_id"] + ": no validated target state")
        numerical_passed = case.get("target_state_numeric_validation_passed", case.get("validation_passed"))
        if numerical_passed is not True:
            failures.append(case["case_id"] + ": target-state numerical qualification did not pass")
        if case.get("injection_duration_s") is None or abs(case["injection_duration_s"] - target) > 1e-6:
            failures.append(case["case_id"] + f": actual injection duration is not {target:g}s")
        if case.get("injection_rate_m3_s") is None or abs(case["injection_rate_m3_s"] - expected_rate) > 1e-12:
            failures.append(case["case_id"] + ": injection rate differs")
    if len(cases) != expected_count:
        failures.append(f"Expected {expected_count} cases, received {len(cases)}")
    if not preview and (len(cases) != 51 or not np.allclose([case["injection_depth_m"] for case in cases], np.arange(1950, 2101, 3))):
        failures.append("Depth sequence is not the required 51 positions")
    if failures:
        raise ValueError("Cannot create a target-state depth animation: " + "; ".join(failures[:12]))
    layers = load_layers(root, metadata)
    for case in cases:
        current, _ = inspect_case(root, case, metadata, layers)
        if (current["status"] != "completed" or current.get("target_state_numeric_validation_passed") is not True
                or current.get("raw_npz") is None
                or resolve(root, current["raw_npz"]).resolve() != resolve(root, case["raw_npz"]).resolve()
                or current.get("terminal_snapshot_audit_sha256") != case.get("terminal_snapshot_audit_sha256")):
            raise ValueError(f"{case['case_id']}: current source branch/target qualification differs; refresh summary before rendering")
    stress_path = resolve(root, metadata["stress_field"]) if metadata.get("stress_field") else None
    stress = None
    stress_sha = None
    if stress_path is not None:
        stress_sha = sha(stress_path)
        if metadata.get("stress_field_sha256") and stress_sha != metadata["stress_field_sha256"]:
            raise ValueError("Frozen stress field hash differs")
        with np.load(stress_path, allow_pickle=False) as source:
            stress = {key: np.asarray(source[key]) for key in ("x_m", "depth_m", "stress_total_pa")}
    elif not preview:
        raise ValueError("The final heterogeneous campaign must identify its frozen 2D stress field")
    sources = []
    xmin, xmax, top, bottom, vmax = 0., 0., 1950., 2100., .1
    for case in cases:
        path = resolve(root, case["raw_npz"])
        digest = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            state = {key: archive[key] for key in archive.files}
        duration = float(state["time_s"]) - float(case["seed_time_s"])
        if abs(duration - target) > 1e-6:
            raise ValueError(f"{case['case_id']}: raw NPZ is not an actual {target:g}s injection state")
        audit = geometry_audit(state)
        if not audit["passed"]:
            raise ValueError(f"{case['case_id']}: front polygon does not match saved FillF")
        front = state["front_segments_m"]
        xmin, xmax = min(xmin, float(front[:, [0, 2]].min())), max(xmax, float(front[:, [0, 2]].max()))
        top, bottom = min(top, float(front[:, [1, 3]].min())), max(bottom, float(front[:, [1, 3]].max()))
        vmax = max(vmax, float(np.max(state["aperture_m"]) * 1000))
        sources.append({"case": case, "path": path, "sha256": digest, "geometry": audit})
    halfwidth = max(60., math.ceil(max(abs(xmin), abs(xmax)) / 10) * 10 + 5)
    bounds = (-halfwidth, halfwidth, math.floor(top / 10) * 10 - 5, math.ceil(bottom / 10) * 10 + 5)
    vmax = math.ceil(max(vmax, float(metadata.get("color_scale_max_mm", 0))) * 10) / 10
    output.mkdir(parents=True, exist_ok=True)
    frame_dir = output / "frames"
    frame_dir.mkdir(exist_ok=True)
    palette = palette_image()
    fig, ax, caption = make_canvas(metadata, layers, bounds, vmax, stress, target)
    frames, frame_records, artists = [], [], []
    for index, source in enumerate(sources):
        for artist in artists:
            artist.remove()
        artists = []
        case = source["case"]
        with np.load(source["path"], allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        x, depth = data["x_m"], data["depth_m"]
        ux, ix = np.unique(x, return_inverse=True)
        uz, iz = np.unique(depth, return_inverse=True)
        hx, hy = float(data["hx_m"]), float(data["hy_m"])
        active = data["active"].astype(bool) & (data["fill_fraction"] > 0)
        raster = np.full((len(uz), len(ux)), np.nan)
        raster[iz[active], ix[active]] = data["aperture_m"][active] * 1000
        cmap = plt.get_cmap("rainbow").copy()
        cmap.set_bad((1, 1, 1, 0))
        image = ax.pcolormesh(np.r_[ux-hx/2, ux[-1]+hx/2], np.r_[uz-hy/2, uz[-1]+hy/2],
                              np.ma.masked_invalid(raster), cmap=cmap, norm=Normalize(0, vmax),
                              shading="flat", zorder=3)
        clip_artist_to_front(image, data["front_segments_m"], ax)
        line = LineCollection(data["front_segments_m"].reshape(-1, 2, 2), colors="#1e3446", linewidths=.65, zorder=4)
        ax.add_collection(line)
        point = ax.scatter([float(data.get("source_actual_x_m", 0.))], [case["injection_depth_m"]],
                           s=20, c="white", edgecolors="#1e3446", linewidths=.8, zorder=5)
        artists.extend([image, line, point])
        caption.set_text(("预览 / " if preview else "") + f"起裂深度 {case['injection_depth_m']:.1f} m   ·   注液 {target:g} s   ·   Q={expected_rate*60:g} m³/min")
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), "RGB")
        indexed = rgb.quantize(palette=palette, dither=Image.Dither.NONE)
        frames.append(indexed)
        frame_path = frame_dir / (case["case_id"] + ".png")
        indexed.convert("RGB").save(frame_path)
        frame_records.append({"case_id": case["case_id"], "injection_depth_m": case["injection_depth_m"],
                              "raw_npz": str(source["path"].resolve()), "raw_sha256": source["sha256"],
                              "raw_time_s": float(data["time_s"]), "seed_time_s": case["seed_time_s"],
                              "actual_injection_duration_s": float(data["time_s"]) - float(case["seed_time_s"]), "figure": "frames/" + frame_path.name,
                              "geometry_audit": source["geometry"],
                              "completion_qualification": case.get("completion_qualification", "original_solver_validation"),
                              "terminal_snapshot_audit_sha256": case.get("terminal_snapshot_audit_sha256"),
                              "original_validation_passed": case.get("original_validation_passed", case.get("validation_passed")),
                              "source_execution_return_code": case.get("source_execution_return_code")})
    plt.close(fig)
    name = ("PREVIEW_" if preview else "") + f"Coal_150m_3m_{target:g}s_Layered_Depth.gif"
    gif = output / name
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, disposal=2, optimize=False)
    exact = []
    with Image.open(gif) as decoded:
        if decoded.n_frames != len(frames):
            raise ValueError("GIF encoding altered the actual source-frame count")
        for index in range(decoded.n_frames):
            decoded.seek(index)
            same = np.array_equal(np.asarray(decoded.convert("RGB")), np.asarray(frames[index].convert("RGB")))
            exact.append(bool(same))
            if not same:
                raise ValueError(f"GIF frame {index} differs from its independently rendered source frame")
    for source in sources:
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("An animation source NPZ changed during rendering")
    preview_indices = sorted({0, len(frames)//3, 2*len(frames)//3, len(frames)-1})
    for index in preview_indices:
        frames[index].convert("RGB").save(output / ("preview_" + cases[index]["case_id"] + ".png"))
    report = {"gif": name, "is_preview": preview, "target_injection_duration_s": target,
              "injection_rate_m3_s": expected_rate, "nominal_target_volume_m3": expected_rate * target, "frame_count": len(frames), "frame_duration_ms": duration_ms,
              "cycle_duration_s": len(frames)*duration_ms/1000, "interpolated_frames": 0,
              "source_depths_m": [case["injection_depth_m"] for case in cases], "bounds_m": bounds,
              "color_scale_max_mm": vmax, "color_quantity": "Unmodified whole-cell-average aperture_m * 1000",
              "partial_cell_rendering": "Exact saved front polygon clip, not full tip rectangles",
              "stress_field_sha256": stress_sha, "raw_sources_unchanged": True,
              "background_quantity": "Frozen stress_total_pa/1e6, with the baseline included exactly once" if stress is not None else "Layered background for an explicitly marked diagnostic preview",
              "background_color_range_mpa": [30, 45],
              "geometry_module_sha256": sha(Path(__file__).with_name("fracture_geometry.py")),
              "animation_builder_sha256": sha(Path(__file__)),
              "qualification_renderer_sha256": sha(Path(__file__).with_name("render_results.py")),
              "completion_meaning": "Real target-duration states independently checked numerically; original long-run exit/child status is retained and physical validation is not claimed",
              "decoded_frames_pixel_identical_to_indexed_sources": all(exact), "disposal": 2,
              "source_frames": frame_records, "passed": True}
    (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = json.dumps([{k: row[k] for k in ("case_id", "injection_depth_m", "figure")} for row in frame_records], ensure_ascii=False).replace("<", "\\u003c")
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>煤层逐深度裂缝形态扫掠</title><style>body{{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#edece6;color:#1e3446}}main{{max-width:950px;margin:auto;padding:20px}}img{{max-width:100%;height:auto;display:block;margin:auto;background:white}}.controls{{display:flex;gap:12px;align-items:center;margin:14px 0}}input{{flex:1}}button,a{{padding:8px 14px}}p{{font-size:14px;line-height:1.7}}</style><main><h2>{'预览：' if preview else ''}煤层逐深度裂缝形态扫掠</h2><p>每帧为独立起裂位置的真实注液{target:g}s保存态，Q={expected_rate*60:g} m³/min，新增注液{expected_rate*target:g} m³；未做形态插值。背景为同一冻结地应力场；前缘按实际占据多边形裁剪。</p><div class="controls"><button id="play">暂停</button><input id="depth" type="range" min="0" max="{len(frames)-1}" value="0"><span id="label"></span></div><img id="frame" src="{frame_records[0]['figure']}" alt="逐深度真实裂缝形态"><p><a href="{name}">打开循环GIF</a> <a href="verification.json">数据与逐帧验证</a></p></main><script>const frames={payload};let current=0,playing=true;const frame=document.getElementById('frame'),slider=document.getElementById('depth'),label=document.getElementById('label'),button=document.getElementById('play');function show(i){{current=i;frame.src=frames[i].figure;slider.value=i;label.textContent=frames[i].injection_depth_m.toFixed(1)+' m';}}slider.addEventListener('input',()=>show(Number(slider.value)));button.addEventListener('click',()=>{{playing=!playing;button.textContent=playing?'暂停':'播放';}});setInterval(()=>{{if(playing)show((current+1)%frames.length)}},{duration_ms});show(0);</script></html>'''
    (output / "index.html").write_text(html, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration-ms", type=int, default=400)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--expected-count", type=int, default=51)
    parser.add_argument("--expected-rate", type=float, default=.03)
    parser.add_argument("--expected-duration", type=float, help="Optional check against the declared campaign injection target.")
    args = parser.parse_args()
    result = build(args.root.resolve(), args.summary or args.root / "summary.json", args.output or args.root / "depth_sweep",
                   duration_ms=args.duration_ms, preview=args.preview, expected_count=args.expected_count, expected_rate=args.expected_rate,
                   expected_duration=args.expected_duration)
    print(json.dumps({key: value for key, value in result.items() if key != "source_frames"}, ensure_ascii=False, indent=2))
