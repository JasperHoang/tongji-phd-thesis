"""Freeze the regional coal section and create independent PL3D case inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "08_可复现代码/shenfu_vertical_well_fracability/outputs/detailed_geology_heterogeneity_v6_english_150m/regional_context_layers_150m.csv"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    if path.parent.name == "configs" and (path.parent.parent / "runs" / path.stem).exists():
        raise ValueError(f"Refusing to alter the frozen input of an existing run: {path}")
    path.write_text(content, encoding="utf-8")


def prepare(rate: float = 0.01, seed_radius: float = 2.0, trial_directory: str = "rate_trials_r2") -> dict:
    inputs = ROOT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    frozen = inputs / "regional_context_layers_150m.csv"
    if frozen.exists() and frozen.read_bytes() != SOURCE.read_bytes():
        raise ValueError("An existing frozen regional model differs from the source")
    if not frozen.exists():
        shutil.copy2(SOURCE, frozen)
    with frozen.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for previous, following in zip(rows, rows[1:]):
        if float(previous["z_bottom_m"]) != float(following["z_top_m"]):
            raise ValueError("Input stratigraphy has a gap or overlap")
    thickness = [float(row["z_bottom_m"]) - float(row["z_top_m"]) for row in rows]
    if abs(sum(thickness) - 150.0) > 1e-8:
        raise ValueError("Expected exactly 150m of input stratigraphy")
    elastic_e = sum(h * float(row["E_static_GPa"]) for h, row in zip(thickness, rows)) / 150 * 1e9
    elastic_nu = sum(h * float(row["nu_static"]) for h, row in zip(thickness, rows)) / 150
    layers = [{"name": row["display_id"] + " " + row["name"],
               "top_depth_m": float(row["z_top_m"]), "bottom_depth_m": float(row["z_bottom_m"]),
               "stress_pa": float(row["shmin_MPa"]) * 1e6,
               "toughness_pa_sqrt_m": 0.6e6,
               "carter_m_sqrt_s": float(row["C_L_m_sqrts"])} for row in rows]
    top = {**layers[0], "name": "Declared constant upper model extension", "top_depth_m": 1890.0, "bottom_depth_m": 1950.0}
    bottom = {**layers[-1], "name": "Declared constant lower model extension", "top_depth_m": 2100.0, "bottom_depth_m": 2160.0}
    layers = [top, *layers, bottom]
    metadata = {
        "title": "煤层150m逐深度PL3D压裂扫描",
        "depth_start_m": 1950.0, "depth_end_m": 2100.0, "scan_step_m": 3.0,
        "case_count": 51, "target_time_s": 180.0, "injection_rate_m3_s": rate,
        "nominal_injected_volume_m3": rate * 180.0,
        "young_modulus_pa": elastic_e, "poisson_ratio": elastic_nu,
        "viscosity_pa_s": 0.03, "initial_radius_m": seed_radius,
        "source_model": "inputs/regional_context_layers_150m.csv",
        "source_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "solver_source": "G:/thesis_code/Fortran转Python_sr311/single_fracture",
        "numerical_method": "Pinned PyFrac PL3D with declared v9 incremental_contact patch",
        "assumptions": [
            "原150m地层为区域综合合成示意，非单井实测；保留原is_target_coal。",
            "全域统一E/nu取150m原层表的厚度加权算术平均；不代表分层弹性。",
            "KIC统一0.6MPa√m，继承参考研究假设，非煤层实测韧度。",
            "闭合应力和Carter系数按原层表分层变化；无新增随机场。",
            "模型上、下边界常值保持外延至1890和2160m，属于合成边界情景。",
            "深度均为本模型绝对深度，不使用B106的近似MD换算。",
            f"预置圆形裂缝种子半径{seed_radius:g}m；不能解释为完整岩石井壁起裂。",
            "51个独立位置试验，不含顺序多段压裂应力干扰；未完成现场物理校准。",
        ],
    }

    def case_config(depth: float, injection_rate: float, name: str) -> dict:
        return {
            "name": name, "description": "Independent coal regional-composite depth scan; see campaign assumptions.",
            "injection_depth_m": depth, "injection_x_m": 0.0,
            "young_modulus_pa": elastic_e, "poisson_ratio": elastic_nu,
            "viscosity_pa_s": 0.03, "injection_rate_m3_s": injection_rate,
            "initial_radius_m": seed_radius, "seed_initialization": "elastic_equilibrated_M_width",
            "final_time_s": 180.0, "snapshot_times_s": [3.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
            "mesh": {"depth_reference_m": depth, "x_bounds_m": [-80.0, 80.0],
                     "y_bounds_m": [-40.0, 40.0], "nx": 161, "ny": 161},
            "layers": layers, "geology": {"provider": "notebook31", "mode": "layered"},
            "material_sampling": "cellwise", "strict_final_time": True,
            "front_state_guard": True, "enforce_scheduled_times": True,
            "time_step_prefactor": 0.5, "max_time_steps": 4000,
            "compute_backend": "cpu_cached", "active_index_optimization": True,
            "scan_metadata": {"nominal_depth_range_m": [1950, 2100], "step_m": 3,
                              "independent_case": True, "input_model_sha256": metadata["source_sha256"]},
        }

    cases = []
    for depth in range(1950, 2101, 3):
        case_id = f"z{depth:04d}"
        config_path = Path("configs") / f"{case_id}.json"
        write_json(ROOT / config_path, case_config(float(depth), rate, case_id))
        cases.append({"case_id": case_id, "injection_depth_m": float(depth), "config": config_path.as_posix(),
                      "run_directory": f"runs/{case_id}", "target_time_s": 180.0})
    campaign = {"metadata": metadata, "cases": cases}
    write_json(ROOT / "campaign.json", campaign)
    trials = []
    for depth in (1974, 2022, 2061):
        for trial_rate in (0.005, 0.01, 0.02):
            case_id = f"z{depth:04d}_q{int(trial_rate * 1000):03d}"
            config_path = Path(trial_directory) / "configs" / f"{case_id}.json"
            write_json(ROOT / config_path, case_config(float(depth), trial_rate, case_id))
            trials.append({"case_id": case_id, "injection_depth_m": float(depth), "config": config_path.as_posix(),
                           "injection_rate_m3_s": trial_rate, "nominal_injected_volume_m3": trial_rate * 180,
                           "run_directory": f"{trial_directory}/runs/{case_id}", "target_time_s": 180.0})
    trial_metadata = {**metadata, "title": "煤层三个排量试算比较",
                      "injection_rate_m3_s": None, "nominal_injected_volume_m3": None,
                      "rate_options_m3_s": [0.005, 0.01, 0.02],
                      "nominal_volume_options_m3": [0.9, 1.8, 3.6], "case_count": len(trials),
                      "time_display_mode": "solver_time", "model_final_time_s": 180.0,
                      "note": "Pilot final model time is 180s; actual post-seed duration is 180 minus the saved seed time."}
    write_json(ROOT / trial_directory / "campaign.json", {"metadata": trial_metadata, "cases": trials})
    write_json(ROOT / "inputs/physical_assumptions.json", metadata)
    return {"case_count": len(cases), "trial_count": len(trials), "E_GPa": elastic_e / 1e9,
            "nu": elastic_nu, "rate_m3_s": rate, "source_layers": len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=0.01)
    parser.add_argument("--seed-radius", type=float, default=2.0)
    parser.add_argument("--trial-directory", default="rate_trials_r2")
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("rate must be positive")
    print(json.dumps(prepare(args.rate, args.seed_radius, args.trial_directory), ensure_ascii=False))
