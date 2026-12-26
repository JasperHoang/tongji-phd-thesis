"""Publish current qualified 120s figures, explicitly preserving missing depths."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np

import build_depth_animation as animation
from fracture_geometry import clip_artist_to_front, geometry_audit
import render_results as render

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    temp.replace(path)


def render_case(arguments):
    root, row, layers, vmax = arguments
    render.style()
    source = root / row["raw_npz"]
    target = root / row["figure"]
    render.render_frame(source, target, row, layers, vmax, terminal=True)
    return row["case_id"]


def gallery(cases, layers, output, vmax, total):
    render.style()
    count = len(cases)
    columns = min(5, count)
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(17., rows * 3.3 + .5),
                             squeeze=False, layout="constrained")
    states, identities = [], []
    xmin = xmax = upper = lower = 0.
    for row in cases:
        path = ROOT / row["raw_npz"]
        digest = sha(path)
        state = render.read_snapshot(path)
        audit = geometry_audit(state)
        if not audit["passed"]:
            raise ValueError("Saved front and FillF disagree: " + row["case_id"])
        active = state["active"].astype(bool)
        if np.any(state["fluid_pressure_pa"][active] < 0):
            raise ValueError("Negative accepted pressure: " + row["case_id"])
        front = state["front_segments_m"].copy()
        front[:, [1, 3]] -= row["injection_depth_m"]
        xmin, xmax = min(xmin, front[:, [0, 2]].min()), max(xmax, front[:, [0, 2]].max())
        upper, lower = min(upper, front[:, [1, 3]].min()), max(lower, front[:, [1, 3]].max())
        states.append((row, state, front))
        identities.append({"case_id": row["case_id"], "raw_npz": row["raw_npz"], "sha256": digest,
                           "geometry": audit, "actual_injection_duration_s": float(state["time_s"]) - row["seed_time_s"]})
    half = math.ceil(max(abs(xmin), abs(xmax)) / 5) * 5 + 2
    top, bottom = math.floor(upper / 5) * 5 - 2, math.ceil(lower / 5) * 5 + 2
    norm = Normalize(0, vmax)
    for ax, (row, state, front) in zip(axes.flat, states):
        depth0 = row["injection_depth_m"]
        ux, ix = np.unique(state["x_m"], return_inverse=True)
        uz, iz = np.unique(state["depth_m"], return_inverse=True)
        hx, hy = float(state["hx_m"]), float(state["hy_m"])
        xe = np.r_[ux - hx / 2, ux[-1] + hx / 2]
        ze = np.r_[uz - hy / 2, uz[-1] + hy / 2] - depth0
        stress = np.zeros((len(uz), len(ux)))
        stress[iz, ix] = state["stress_pa"] / 1.e6
        ax.pcolormesh(xe, ze, stress, cmap=animation.EARTH, vmin=30, vmax=45,
                      shading="flat", alpha=.75, rasterized=True, zorder=0)
        for layer in layers:
            z = layer["z_top_m"] - depth0
            if top < z < bottom:
                ax.axhline(z, color="#92948d", lw=.35, alpha=.55, zorder=1)
        active = state["active"].astype(bool) & (state["fill_fraction"] > 0)
        aperture = np.full(stress.shape, np.nan)
        aperture[iz[active], ix[active]] = state["aperture_m"][active] * 1000
        image = ax.pcolormesh(xe, ze, np.ma.masked_invalid(aperture), cmap="rainbow", norm=norm,
                              shading="flat", rasterized=True, zorder=3)
        clip_artist_to_front(image, front, ax)
        ax.add_collection(LineCollection(front.reshape(-1, 2, 2), colors="#153448", lw=.65, zorder=4))
        ax.scatter([0], [0], s=15, c="white", edgecolors="#153448", lw=.7, zorder=5)
        ax.set(xlim=(-half, half), ylim=(bottom, top), aspect="equal",
               title=f"射孔深度 {depth0:g} m")
        ax.tick_params(labelsize=8)
        ax.set_xlabel("水平距离 / m", fontsize=9)
        ax.set_ylabel("相对射孔深度 / m", fontsize=9)
    for ax in list(axes.flat)[len(states):]:
        ax.set_visible(False)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="rainbow"),
                           ax=list(axes.flat), shrink=.78, pad=.015, aspect=35)
    colorbar.set_label("整格平均裂缝开度 / mm", fontsize=11)
    fig.suptitle(f"煤层PL3D裂缝终态图集｜合格 {count}/{total} 个层位\n"
                 "注液120 s · 排量1.8 m³/min · 每例新增注液3.6 m³；各图采用相同空间比例与色标",
                 fontsize=15)
    stem = output / f"120s_合格{count}例_裂缝形态图集"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=300, facecolor="white")
    plt.close(fig)
    if not all(sha(ROOT / row["raw_npz"]) == row["sha256"] for row in identities):
        raise RuntimeError("A raw terminal state changed during gallery rendering")
    return identities, stem


def main():
    document = json.loads((ROOT / "summary.json").read_text("utf-8-sig"))
    cases = sorted([row for row in document["cases"] if row["status"] == "completed"
                    and row.get("target_state_numeric_validation_passed") is True],
                   key=lambda row: row["injection_depth_m"])
    if not cases or any(abs(row["injection_duration_s"] - 120) > 1.e-7
                        or abs(row["injection_rate_m3_s"] - .03) > 1.e-12 for row in cases):
        raise ValueError("Need actual qualified 120s Q=.03 states")
    output = ROOT / "quick_figures"
    output.mkdir(exist_ok=True)
    layers = animation.load_layers(ROOT, document["metadata"])
    vmax = math.ceil(max(row["max_aperture_mm"] for row in cases) * 10) / 10
    total = len(document["cases"])
    identities, stem = gallery(cases, layers, output, vmax, total)
    print("Gallery exported", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(render_case, (ROOT, row, layers, vmax)) for row in cases]
        for job in as_completed(jobs):
            print("Case figure replaced: " + job.result(), flush=True)
    subset = {"metadata": {**document["metadata"], "color_scale_max_mm": vmax,
              "preview_available_case_count": len(cases), "planned_case_count": total,
              "excluded_unfinished_case_count": total - len(cases)}, "cases": cases}
    subset_path = output / "qualified120_summary.json"
    write(subset_path, subset)
    original_canvas = animation.make_canvas

    def labelled_canvas(*args, **kwargs):
        fig, ax, caption = original_canvas(*args, **kwargs)
        caption.set_y(.978)
        fig.text(.10, .997, f"阶段图集：已完成{len(cases)}/{total}；其余{total-len(cases)}个层位省略，深度存在缺口",
                 fontsize=9, fontweight="bold", color="#963f31", va="top")
        return fig, ax, caption

    animation.make_canvas = labelled_canvas
    animation_output = ROOT / "depth_sweep/available120_preview"
    report = animation.build(ROOT, subset_path, animation_output, duration_ms=700,
                             preview=True, expected_count=len(cases), expected_rate=.03, expected_duration=120.)
    gif = next(animation_output.glob("PREVIEW_*.gif"))
    preference_path = ROOT / "composite_figure/figure_preferences.json"
    preference = json.loads(preference_path.read_text("utf-8")) if preference_path.exists() else {}
    composite_stem = "煤层51位置_非均质应力_缝长缝高综合图"
    if preference.get("language") == "en" and preference.get("violin_quantity") == "width":
        from build_english_width_figure import build as build_english_width
        build_english_width(ROOT / "composite_figure/outputs", dpi=300)
        composite_stem = "Coal_120s_MaxWidth_Violins_EN"
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "preview": True, "qualified_case_count": len(cases), "planned_case_count": total,
        "missing_case_ids": [row["case_id"] for row in document["cases"] if row not in cases],
        "target_injection_duration_s": 120., "injection_rate_m3_min": 1.8,
        "new_interpolated_PDE_results": 0, "raw_sources_unchanged": True,
        "source_states": identities,
        "gallery_png": stem.with_suffix(".png").relative_to(ROOT).as_posix(),
        "gallery_pdf": stem.with_suffix(".pdf").relative_to(ROOT).as_posix(),
        "gallery_svg": stem.with_suffix(".svg").relative_to(ROOT).as_posix(),
        "gif": gif.relative_to(ROOT).as_posix(),
        "animation_page": (animation_output / "index.html").relative_to(ROOT).as_posix(),
        "animation_verification": (animation_output / "verification.json").relative_to(ROOT).as_posix(),
        "composite_png": f"composite_figure/outputs/{composite_stem}.png",
        "composite_pdf": f"composite_figure/outputs/{composite_stem}.pdf"}
    if composite_stem == "Coal_120s_MaxWidth_Violins_EN":
        manifest["composite_svg"] = f"composite_figure/outputs/{composite_stem}.svg"
        manifest["composite_style"] = {"language": "en", "violin_quantity": "width", "aperture_colorbars": False}
    manifest["figure_sha256"] = {manifest[key]: sha(ROOT / manifest[key]) for key in
        ("gallery_png", "gallery_pdf", "gallery_svg", "gif", "composite_png", "composite_pdf")}
    write(output / "manifest.json", manifest)
    # Existing live updater watches this top-level folder; publish last.
    shutil.copyfile(gif, ROOT / "depth_sweep" / f"PREVIEW_{len(cases)}of{total}_120s.gif")
    print(json.dumps({"qualified_cases": len(cases), "planned_cases": total, "manifest": str(output / "manifest.json")}), flush=True)


if __name__ == "__main__":
    main()
