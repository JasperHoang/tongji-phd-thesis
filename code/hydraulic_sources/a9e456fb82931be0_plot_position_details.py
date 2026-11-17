"""Plot six frozen primary pilots at their genuine last accepted times.

These figures document endpoints, including incomplete runs; they do not form
a common-120-second leakoff comparison. No rejected trial is plotted.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "图件/位置详情"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_case(case_id: str, mapping: dict) -> dict:
    folder = Path(mapping.get(case_id, str(ROOT / "runs" / case_id)))
    summary = read_json(folder / "summary.json")
    index = read_json(folder / "accepted_history/index.json")["steps"]
    with (folder / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    complete = bool(summary["reached_final_time"]) and abs(float(history[-1]["time_s"]) - 120.) < 1e-8
    source = folder / ("state_00120.000s.npz" if complete else "last_accepted_state.npz")
    with np.load(source, allow_pickle=False) as archive:
        state = {key: archive[key].copy() for key in archive.files}
    time_s = float(state["time_s"])
    assert len(index) == len(history)
    assert abs(time_s - float(history[-1]["time_s"])) < 1e-8
    assert abs(time_s - float(index[-1]["time_s"])) < 1e-8
    assert abs(time_s - float(summary["final"]["time_s"])) < 1e-8
    assert hashlib.sha256(state["aperture_m"].tobytes()).hexdigest() == index[-1]["state_key"][1]
    assert hashlib.sha256(state["fluid_pressure_pa"].tobytes()).hexdigest() == index[-1]["state_key"][2]
    assert np.isfinite(state["aperture_m"]).all() and np.all(state["aperture_m"] >= -1e-10)
    assert np.isfinite(state["fluid_pressure_pa"][state["active"]]).all()
    assert np.all(state["fluid_pressure_pa"][state["active"]] >= 0)
    if complete:
        acceptance = read_json(folder / "hydraulic_acceptance.json")
        assert acceptance["passed"] and abs(acceptance["time_s"] - 120) < 1e-8
    return {"case_id": case_id, "position_id": case_id.split("_")[0],
            "scenario": case_id.split("_")[1], "time_s": time_s,
            "status": "complete_120s" if complete else "failed_before_120s",
            "source": source, "folder": folder, "state": state,
            "history": history, "summary": summary}


def draw(case: dict, max_width_mm: float, x_span: float, u_span: float) -> dict:
    z, rows = case["state"], case["history"]
    nx, ny = int(z["nx"]), int(z["ny"])
    shape = ny, nx
    active = z["active"].reshape(shape)
    x, u = z["x_m"].reshape(shape), z["depth_m"].reshape(shape)
    aperture = z["aperture_m"].reshape(shape) * 1e3
    source_x, source_u = float(z["source_actual_x_m"]), float(z["source_actual_depth_m"])
    scenario_label = "无滤失对照" if case["scenario"] == "zero" else "分层滤失"
    complete = case["status"] == "complete_120s"
    status_label = "完成120秒并通过检查" if complete else "提前终止，仅作诊断"
    color = "#2674A6" if case["scenario"] == "zero" else "#C45D28"

    fig = plt.figure(figsize=(13.8, 4.7), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=(2.3, .85, 1.55))
    ax_map, ax_profile, ax_budget = [fig.add_subplot(grid[0, column]) for column in range(3)]
    im = ax_map.pcolormesh(x, u, np.ma.masked_where(~active, aperture), shading="nearest",
                          vmin=0, vmax=max_width_mm, cmap="viridis", rasterized=True)
    ax_map.add_collection(LineCollection(z["front_segments_m"].reshape(-1, 2, 2),
                                        colors="#33424B", linewidths=.65))
    ax_map.plot(source_x, source_u, marker="*", ms=7, mec="white", mew=.5, color="#A83232", label="射孔")
    ax_map.axvline(source_x, color="0.45", lw=.6, ls=":")
    ax_map.set(xlim=(source_x - x_span, source_x + x_span),
               ylim=(source_u + u_span, source_u - u_span),
               xlabel="裂缝平面内水平距离 (m)", ylabel="层段相对深度 $u$ (m)",
               title="(a) 裂缝开度与真实前缘")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.legend(frameon=False, loc="upper right")
    fig.colorbar(im, ax=ax_map, orientation="horizontal", fraction=.06, pad=.12,
                 label="整格平均裂缝开度 (mm)")

    column = int(np.argmin(np.abs(x[0] - source_x)))
    assert abs(float(x[0, column]) - source_x) < 1e-8
    order = np.argsort(u[:, column])
    center_depths = u[order, column]
    profile = np.where(active[order, column], aperture[order, column], np.nan)
    hz = float(z["hy_m"])
    edges = np.r_[center_depths - hz / 2, center_depths[-1] + hz / 2]
    ax_profile.stairs(profile, edges, orientation="horizontal", baseline=None, color=color, lw=1.35)
    ax_profile.axhline(source_u, color="#A83232", lw=.8, ls=":")
    ax_profile.set(xlim=(0, max_width_mm * 1.04), ylim=(source_u + u_span, source_u - u_span),
                   xlabel="整格平均开度 (mm)", ylabel="层段相对深度 $u$ (m)",
                   title="(b) 射孔处栅格剖面")
    ax_profile.grid(axis="x", alpha=.15)

    times = np.array([float(row["time_s"]) for row in rows])
    volume = np.array([float(row["volume_m3"]) for row in rows])
    leakoff = np.array([float(row["leakoff_m3"]) for row in rows])
    total = float(rows[0]["volume_m3"]) + np.array([float(row["pumped_since_seed_m3"]) for row in rows])
    ax_budget.plot(times, total, color="#303B43", lw=1.4, ls="--", label="含种子总输入")
    ax_budget.plot(times, volume, color="#2674A6", lw=1.5, label="缝内流体体积")
    ax_budget.plot(times, leakoff, color="#C45D28", lw=1.4, label="累计滤失体积")
    ax_budget.scatter([times[-1]] * 3, [total[-1], volume[-1], leakoff[-1]],
                      c=["#303B43", "#2674A6", "#C45D28"], s=13, zorder=5)
    ax_budget.axvline(120, color="0.45", lw=.7, ls=":")
    ax_budget.set(xlim=(0, 125), ylim=(0, 2.52), xlabel="实际接受时刻 (s)", ylabel="体积 (m³)",
                  title="(c) 实际液量收支")
    ax_budget.legend(frameon=False, loc="upper left")
    ax_budget.grid(alpha=.15)
    ax_budget.text(.04, .03,
                   f"已达 {case['time_s']:.3f} s\n输入 {total[-1]:.4f} m³\n滤失 {leakoff[-1]:.4f} m³",
                   transform=ax_budget.transAxes, fontsize=8, va="bottom",
                   bbox={"facecolor": "white", "edgecolor": "#D9E0E3", "pad": 5})
    fig.suptitle(f"{case['position_id']} · {scenario_label} · {case['time_s']:.3f} s｜{status_label}", fontsize=13)
    fig.supxlabel("仅绘制已接受状态；不同终止时刻不可作为共同120秒的滤失效果对照。剖面保持原栅格分辨率。", fontsize=8, color="#50636D")
    base = OUT / (case["case_id"] + "_水力状态")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix("." + suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {"case_id": case["case_id"], "position_id": case["position_id"], "scenario": case["scenario"],
            "time_s": case["time_s"], "status": case["status"], "status_label": status_label,
            "image": str(base.with_suffix(".png")), "pdf": str(base.with_suffix(".pdf")),
            "svg": str(base.with_suffix(".svg")), "source": str(case["source"]),
            "source_sha256": sha(case["source"]), "history_sha256": sha(case["folder"] / "history.csv"),
            "accepted_index_sha256": sha(case["folder"] / "accepted_history/index.json"),
            "width_pressure_match_last_accepted_state": True,
            "common_color_limit_mm": max_width_mm, "common_x_half_span_m": x_span,
            "common_depth_half_span_m": u_span, "profile_actual_x_m": source_x,
            "source_depth_u_m": source_u, "profile_cell_height_m": hz,
            "total_input_including_seed_m3": float(total[-1]), "leakoff_m3": float(leakoff[-1]),
            "fracture_volume_m3": float(volume[-1]), "generated_local": datetime.now().astimezone().isoformat()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = read_json(ROOT / "pilot_results_registry.json")
    cases = [read_case(f"u{u:03d}_{scenario}_pi", mapping)
             for u in (20, 52, 72) for scenario in ("zero", "layered")]
    maximum = max(float(case["state"]["aperture_m"].max() * 1e3) for case in cases)
    max_width_mm = float(np.ceil(maximum / .25) * .25)
    x_span = max(float(np.abs(case["state"]["x_m"][case["state"]["active"]]
                              - case["state"]["source_actual_x_m"]).max()) for case in cases)
    u_span = max(float(np.abs(case["state"]["depth_m"][case["state"]["active"]]
                              - case["state"]["source_actual_depth_m"]).max()) for case in cases)
    x_span, u_span = float(np.ceil((x_span + 2) / 5) * 5), float(np.ceil((u_span + 2) / 5) * 5)
    records = [draw(case, max_width_mm, x_span, u_span) for case in cases]
    (OUT / "位置水力图索引.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
    files = [{"file": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
             for path in sorted(OUT.iterdir()) if path.suffix in (".png", ".pdf", ".svg")]
    (OUT / "图件验证.json").write_text(json.dumps({
        "generated_local": datetime.now().astimezone().isoformat(), "source_code_sha256": sha(Path(__file__)),
        "case_count": len(records), "last_accepted_state_matches": True, "files": files,
        "scope": "Six frozen primary pilots at actual accepted endpoints; no common120s layered comparison.",
    }, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({"cases": len(records), "figure_files": len(files), "all_last_accepted_state_matches": True}))


if __name__ == "__main__":
    main()
