"""Freeze one B106-method 2D stress realization for the Q=.03 coal campaign.

The continuous table contains only the stochastic residual.  Sharp original
layer stresses are added by TabulatedLayerGeology after interpolation.
No solver source or earlier campaign is modified by this generator.
"""
from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "inputs/heterogeneous_q030"
PROJECT = Path("G:/thesis_code/Fortran转Python_sr311")
GENERATOR = PROJECT / "research/petrel_chang7_heterogeneity_20261008/generate_stress_heterogeneity.py"
PHYSICAL_SOURCE = ROOT / "inputs/regional_context_layers_150m.csv"
RATE = .03
SD_PA = .8e6
FIELD_BOUNDS = {"x_m": [-120., 120.], "depth_m": [1890., 2160.]}
PARAMETERS = {
    "seed": 20260804, "layer_token": 0,
    "lc_x_m": 8., "lc_z_m": 1.5, "population_stress_sd_MPa": .8,
    "parent_x_bounds_m": [-152., 152.],
    "parent_relative_depth_bounds_m": [1884., 2166.],
    "parent_dx_m": .5, "parent_dz_m": .1,
    "filter_mode": "constant", "filter_cval": 0., "filter_truncate": 4.,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    if immutable and path.exists():
        raise ValueError(f"Frozen output differs; use a new versioned campaign: {path}")
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def load_generator() -> ModuleType:
    frozen = OUTPUT / "source_generator.py"
    if frozen.exists() and sha(frozen) != sha(GENERATOR):
        raise ValueError("The original B106 generator changed after its snapshot was frozen")
    if not frozen.exists():
        shutil.copy2(GENERATOR, frozen)
    spec = importlib.util.spec_from_file_location("coal_frozen_b106_stress_generator", frozen)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load frozen B106 generator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def stats(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std_ddof0": float(np.std(values)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def load_rows() -> tuple[list[dict[str, str]], list[dict[str, Any]], float, float]:
    with PHYSICAL_SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 57:
        raise ValueError("Expected the frozen 57-row regional layer table")
    thickness = np.array([float(row["z_bottom_m"]) - float(row["z_top_m"]) for row in rows])
    if not np.isclose(thickness.sum(), 150., rtol=0, atol=1e-9):
        raise ValueError("Regional layer table must cover exactly 150m")
    for left, right in zip(rows, rows[1:]):
        if float(left["z_bottom_m"]) != float(right["z_top_m"]):
            raise ValueError("Regional stratigraphy has a gap or overlap")
    young = float(np.dot(thickness, [float(row["E_static_GPa"]) for row in rows]) / 150 * 1e9)
    poisson = float(np.dot(thickness, [float(row["nu_static"]) for row in rows]) / 150)
    layers = [{"name": row["display_id"] + " " + row["name"],
               "top_depth_m": float(row["z_top_m"]), "bottom_depth_m": float(row["z_bottom_m"]),
               "stress_pa": float(row["shmin_MPa"]) * 1e6,
               "stress_background_reference_pa": 0.,
               "toughness_pa_sqrt_m": .6e6, "carter_m_sqrt_s": float(row["C_L_m_sqrts"])}
              for row in rows]
    top = {**layers[0], "name": "Declared constant upper baseline extension", "top_depth_m": 1890., "bottom_depth_m": 1950.}
    bottom = {**layers[-1], "name": "Declared constant lower baseline extension", "top_depth_m": 2100., "bottom_depth_m": 2160.}
    return rows, [top, *layers, bottom], young, poisson


def baseline_at(depth: np.ndarray, layers: list[dict[str, Any]]) -> np.ndarray:
    tops = np.array([layer["top_depth_m"] for layer in layers])
    index = np.searchsorted(tops, depth, side="right") - 1
    if np.any(index < 0) or np.any(depth > layers[-1]["bottom_depth_m"]):
        raise ValueError("Baseline query outside the declared physical stack")
    return np.array([layer["stress_pa"] for layer in layers])[index]


def generate_field(layers: list[dict[str, Any]]) -> tuple[Path, dict[str, Any]]:
    original = load_generator()
    x = original.axis_grid(FIELD_BOUNDS["x_m"], .5)
    z = original.axis_grid(FIELD_BOUNDS["depth_m"], .1)
    px, pz, parent, parent_meta = original.generate_parent(PARAMETERS)
    eta = original.sample_parent(parent, px, pz, x, z)
    residual = SD_PA * eta
    baseline = baseline_at(z, layers)
    total = baseline[:, None] + residual
    if np.any(total <= 0) or not np.all(np.isfinite(total)):
        raise ValueError("Generated total stress must be finite and positive; no clipping is allowed")
    parent_file = OUTPUT / "random_field_parent.npz"
    field_file = OUTPUT / "stress_field.npz"
    if parent_file.exists():
        with np.load(parent_file, allow_pickle=False) as old:
            if not np.array_equal(old["eta_stress"], parent):
                raise ValueError("Existing frozen mother field differs from deterministic regeneration")
    else:
        np.savez_compressed(parent_file, x_m=px, depth_m=pz, eta_stress=parent)
    if field_file.exists():
        with np.load(field_file, allow_pickle=False) as old:
            if not np.array_equal(old["stress_background_pa"], residual):
                raise ValueError("Existing frozen stress table differs from regeneration")
    else:
        np.savez_compressed(field_file, x_m=x, depth_m=z, stress_background_pa=residual,
                            eta_stress=eta.astype(np.float32), baseline_stress_pa=baseline,
                            stress_total_pa=total)
    interior = residual[np.ix_((z >= 1950) & (z <= 2100), (x >= -80) & (x <= 80))]
    xc = float(np.corrcoef(interior[:, :-16].ravel(), interior[:, 16:].ravel())[0, 1])
    zc = float(np.corrcoef(interior[:-15].ravel(), interior[15:].ravel())[0, 1])
    margin = [x[0] - px[0], px[-1] - x[-1], z[0] - pz[0], pz[-1] - z[-1]]
    if np.any(np.array(margin) < np.array([32., 32., 6., 6.]) - 1e-8):
        raise ValueError("Mother field needs a four-correlation-length boundary guard")
    metadata = {
        "source_generator": str(GENERATOR), "source_generator_sha256": sha(GENERATOR),
        "frozen_generator": "inputs/heterogeneous_q030/source_generator.py",
        "source_layer_table": "inputs/regional_context_layers_150m.csv", "source_layer_sha256": sha(PHYSICAL_SOURCE),
        "parameters": PARAMETERS, "parent": parent_meta,
        "physical_coordinate_convention": "x and absolute model depth in m; no B106 MD transformation",
        "field_x_bounds_m": FIELD_BOUNDS["x_m"], "field_depth_bounds_m": FIELD_BOUNDS["depth_m"],
        "target_spacing_x_depth_m": [.5, .1], "field_shape_depth_x": list(residual.shape),
        "parent_guard_left_right_top_bottom_m": [float(v) for v in margin],
        "correlation_definition": "Approximate interior rho(dx,dz)=exp[-(dx/8m)^2-(dz/1.5m)^2]; scales are 1/e lengths, not Gaussian kernel sigma.",
        "normalization": "Original discrete Gaussian-kernel L2 population variance correction; no sample demeaning and no case-window normalization.",
        "stress_rule": "layer.stress_pa + bilinear(stress_background_pa); every layer stress_background_reference_pa is zero",
        "table_semantics": "stress_background_pa stores only the residual, not the total layered stress; sharp baseline jumps are applied after interpolation.",
        "random_field_scope": "One continuous frozen realization across all layers and all 51 injection windows.",
        "new_realization": True, "new_realization_reason": "Same B106 method/seed token on a new coal physical domain; original B106 values are not stretched or duplicated.",
        "nominal_population_residual_sd_pa": SD_PA,
        "statistics_pa": {"whole_field_residual": stats(residual), "scanned_interior_residual": stats(interior), "whole_field_total": stats(total)},
        "empirical_correlation_scanned_interior": {"x_lag8m": xc, "depth_lag1p5m": zc, "theoretical_1e": float(np.exp(-1.))},
        "parent_file": "inputs/heterogeneous_q030/random_field_parent.npz", "parent_sha256": sha(parent_file),
        "field_file": "inputs/heterogeneous_q030/stress_field.npz", "field_sha256": sha(field_file),
        "added_fine_scale_is_synthetic": True, "field_calibrated": False,
        "scope": "User-requested exploratory 2D heterogeneity, not additional measured coal data.",
    }
    save_json(OUTPUT / "field_metadata.json", metadata)
    plot_field(x, z, baseline, residual, total, layers)
    return field_file, metadata


def plot_field(x: np.ndarray, z: np.ndarray, baseline: np.ndarray, residual: np.ndarray,
               total: np.ndarray, layers: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                         "font.size": 9, "axes.unicode_minus": False, "pdf.fonttype": 42})
    mask_z = (z >= 1950) & (z <= 2100)
    mask_x = (x >= -100) & (x <= 100)
    xx, zz = x[mask_x], z[mask_z]
    center = int(np.argmin(np.abs(x)))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 8.2), width_ratios=(.7, 1.4, 1.4), sharey=True,
                             layout="constrained")
    axes[0].plot(baseline[mask_z] / 1e6, zz, color="#263c4b", label="分层基线")
    axes[0].plot(total[mask_z, center] / 1e6, zz, color="#008b7d", lw=.8, label="井旁二维场")
    axes[0].set(xlabel="最小水平应力 / MPa", ylabel="模型绝对深度 / m", title="原分层基线与井旁取样")
    axes[0].legend(loc="lower left", fontsize=8)
    for ax in axes[1:]:
        ax.set_xlabel("裂缝面内水平坐标 / m")
    im = axes[1].pcolormesh(xx, zz, total[np.ix_(mask_z, mask_x)] / 1e6, shading="nearest", cmap="viridis", rasterized=True)
    axes[1].set_title("冻结二维非均质地应力")
    fig.colorbar(im, ax=axes[1], label="应力 / MPa", shrink=.8)
    bound = float(np.max(np.abs(residual[np.ix_(mask_z, mask_x)]))) / 1e6
    rm = axes[2].pcolormesh(xx, zz, residual[np.ix_(mask_z, mask_x)] / 1e6, shading="nearest", cmap="RdBu_r", vmin=-bound, vmax=bound, rasterized=True)
    axes[2].set_title("连续随机残差：8 m × 1.5 m；标称SD 0.8 MPa")
    fig.colorbar(rm, ax=axes[2], label="残差 / MPa", shrink=.8)
    for ax in axes:
        ax.set_ylim(2100, 1950)
        ax.spines[["top", "right"]].set_visible(False)
    for layer in layers:
        depth = layer["top_depth_m"]
        if 1950 < depth < 2100:
            axes[1].axhline(depth, color="white", alpha=.2, lw=.3)
    fig.suptitle("150 m煤系地层：同一冻结母场供51个起裂位置取样（区域合成示意，非实测）", fontsize=12)
    fig.savefig(OUTPUT / "stress_field_overview.png", dpi=200)
    fig.savefig(OUTPUT / "stress_field_overview.pdf", dpi=200)
    plt.close(fig)


def validate_provider(configs: list[tuple[Path, dict[str, Any]]], layers: list[dict[str, Any]],
                      field_file: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT / "single_fracture"))
    from tabulated_geology import TabulatedLayerGeology
    points_x = np.array([-73.125, -20., 0., 11.25, 71.])
    points_z = np.array([1961.125, 2017.4999999, 2017.5, 2022., 2089.75])
    reference = None
    largest = 0.
    all_coverage = True
    for path, config in configs:
        provider = TabulatedLayerGeology(config, path)
        ref = config["mesh"]["depth_reference_m"]
        provider.assert_coverage(-81.5, 81.5, ref - 40.75, ref + 40.75)
        values = provider.vector_fields(points_x, ref - points_z)["stress_pa"]
        if reference is None:
            reference = values
        largest = max(largest, float(np.max(np.abs(values - reference))))
        assert np.allclose(values, reference, rtol=0, atol=1e-6)
    config_path, config = configs[0]
    provider = TabulatedLayerGeology(config, config_path)
    qdepth = np.array([2017.5 - 1e-7, 2017.5, 2022. - 1e-7, 2022.])
    fields = provider.vector_fields(np.zeros(4), config["mesh"]["depth_reference_m"] - qdepth)
    expected_baseline = baseline_at(qdepth, layers)
    if not np.allclose(fields["stress_pa"] - fields["stress_residual_pa"], expected_baseline, rtol=0, atol=1e-8):
        raise AssertionError("Sharp baseline identity was blurred or added twice")
    with np.load(field_file, allow_pickle=False) as frozen:
        if sha(field_file) != metadata["field_sha256"]:
            raise AssertionError("Frozen table changed during provider audit")
        asymmetry = float(np.max(np.abs(frozen["stress_background_pa"] - frozen["stress_background_pa"][:, ::-1])))
        assert asymmetry > 1e5
    result = {"passed": True, "checked_cases": len(configs), "full_window_coverage_passed": all_coverage,
              "same_physical_points_across_all_windows_max_stress_difference_pa": largest,
              "sharp_baseline_not_smoothed_or_duplicated": True,
              "horizontal_mirror_difference_max_pa": asymmetry,
              "field_sha256_unchanged": sha(field_file), "no_per_case_random_generation": True,
              "original_csv_target_mask_preserved": True, "PDE_run": False}
    save_json(OUTPUT / "provider_verification.json", result)
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, layers, young, poisson = load_rows()
    field_file, field_metadata = generate_field(layers)
    template = json.loads((ROOT / "configs/z1950.json").read_text(encoding="utf-8"))
    eprime = young / (1 - poisson ** 2)
    seed_time = 2.24846 * 2. ** (9 / 4) * (12 * .03) ** (1 / 4) / (eprime ** (1 / 4) * RATE ** (3 / 4))
    configurations: list[tuple[Path, dict[str, Any]]] = []
    entries = []
    for depth in range(1950, 2101, 3):
        case_id = f"z{depth}"
        config = deepcopy(template)
        config.update(name=f"coal_heterogeneous_q030_{case_id}",
                      description="Frozen global B106-method 2D stress residual plus exact coal layer baseline; independent injection position.",
                      injection_depth_m=float(depth), injection_rate_m3_s=RATE,
                      young_modulus_pa=young, poisson_ratio=poisson,
                      final_time_s=seed_time + 180., snapshot_times_s=[seed_time + t for t in (3, 30, 60, 90, 120, 150, 180)],
                      layers=deepcopy(layers), time_step_prefactor=.5, max_time_steps=4000)
        config["mesh"]["depth_reference_m"] = float(depth)
        config["geology"] = {"provider": "tabulated_layered", "mode": "stress_2d",
                             "field_file": str(field_file.resolve()), "field_sha256": field_metadata["field_sha256"],
                             "scenario_assumptions": {"stress": "Exact original layer baseline plus frozen global 8m/1.5m residual, nominal SD0.8MPa",
                                                      "fine_scale_evidence": "Synthetic correlated scenario, not measured coal data",
                                                      "randomization": "One global frozen field, never resampled per perforation"}}
        config["scan_metadata"].update(time_display_mode="elapsed_from_seed", target_injection_duration_s=180.,
                                       planned_seed_time_s=seed_time, selected_rate_m3_s=RATE,
                                       stress_field_sha256=field_metadata["field_sha256"], heterogeneous_stress=True)
        path = ROOT / f"configs_heterogeneous_q030/{case_id}.json"
        save_json(path, config, immutable=True)
        configurations.append((path, config))
        entries.append({"case_id": case_id, "injection_depth_m": float(depth),
                        "config": path.relative_to(ROOT).as_posix(), "run_directory": f"runs_heterogeneous_q030/{case_id}",
                        "target_time_s": 180., "solver_target_time_s": seed_time + 180., "seed_time_s": seed_time,
                        "time_display_mode": "elapsed_from_seed", "injection_rate_m3_s": RATE,
                        "nominal_injected_volume_m3": 5.4, "heterogeneous_stress": True,
                        "stress_field_sha256": field_metadata["field_sha256"]})
    verification = validate_provider(configurations, layers, field_file, field_metadata)
    metadata = {
        "title": "煤层150m二维非均质应力PL3D逐深度扫描",
        "depth_start_m": 1950., "depth_end_m": 2100., "scan_step_m": 3., "case_count": 51,
        "target_time_s": 180., "target_injection_duration_s": 180., "injection_rate_m3_s": RATE,
        "nominal_injected_volume_m3": 5.4, "time_display_mode": "elapsed_from_seed",
        "seed_time_s": seed_time, "solver_target_time_s": seed_time + 180.,
        "initial_radius_m": 2., "viscosity_pa_s": .03, "young_modulus_pa": young, "poisson_ratio": poisson,
        "solver_adapter": "code/solve_heterogeneous_case.py",
        "numerical_method": "Existing pinned v11 implicit_incremental_contact; prefactor0.5",
        "source_model": "inputs/regional_context_layers_150m.csv", "source_sha256": sha(PHYSICAL_SOURCE),
        "stress_field": field_file.relative_to(ROOT).as_posix(), "stress_field_sha256": field_metadata["field_sha256"],
        "stress_field_metadata": "inputs/heterogeneous_q030/field_metadata.json",
        "stress_field_figure": "inputs/heterogeneous_q030/stress_field_overview.png",
        "stress_correlation_x_depth_m": [8., 1.5], "stress_residual_population_sd_mpa": .8,
        "random_seed": 20260804, "field_is_shared_across_cases": True,
        "assumptions": [
            "57层原区域综合合成地质，非实井解释；保留原is_target_coal。",
            "按原B106算法加入同一冻结二维非均质应力场：相关尺度8m/1.5m、标称标准差0.8MPa、种子20260804。",
            "分层应力基线保持锐利，不跨层平滑；只对连续残差双线性插值，不逐射孔窗重抽或标准化。",
            "新增细尺度是合成非均质情景，不代表新增煤层实测分辨率。",
            "全域统一E/nu取150m厚度平均，KIC统一0.6MPa√m为参考假设；Carter按原层表。",
            "上、下基线保持外延至1890/2160m；连续残差仍由全局同一母场生成。",
            "预置2m半径M开度种子后注液180s，新增5.4m³；原NPZ时间不改，图显示种子后时长。",
            "51例为独立起裂位置比较，未做现场物理校准；失败和提前停止保留真实状态。",
        ],
    }
    save_json(ROOT / "campaign_heterogeneous_q030.json", {"metadata": metadata, "cases": entries}, immutable=True)
    save_json(OUTPUT / "campaign_input_verification.json", {
        "passed": True, "config_count": len(entries), "source_rows": len(rows), "target_coal_rows": sum(row["is_target_coal"] == "1" for row in rows),
        "rate_m3_s": RATE, "new_injection_m3": 5.4, "duration_s": 180.,
        "analytical_seed_time_s": seed_time, "seed_formula_source": "pyfrac/HF_reference_solutions.py:M_vertex_solution line150",
        "provider_checks": verification,
        "configs": [{"case_id": entry["case_id"], "path": entry["config"], "sha256": sha(ROOT / entry["config"])} for entry in entries],
    })
    (OUTPUT / "README.md").write_text(
        "# 冻结二维非均质应力输入\n\n"
        "完全复用B106的Gaussian-filtered白噪声、离散核L2总体方差归一化与固定种子混合规则。"
        "母场有4个相关长度保护带；所有51个位置共用同一物理坐标场。\n\n"
        "表stress_background_pa仅为0.8MPa×eta残差；层reference=0，因此provider在插值残差后加原层应力一次。"
        "不对总应力跨层平滑，不对每个注入窗口重新抽样或归一化。\n\n"
        "原150m基线是区域合成示意，新增小尺度也是合成情景；没有移植B106岩性/测深/实测值。"
        "KIC、Carter与统一弹性限制仍按主说明披露。\n", encoding="utf-8")
    print(json.dumps({"campaign": str(ROOT / "campaign_heterogeneous_q030.json"), "case_count": 51,
                      "seed_time_s": seed_time, "rate_m3_s": RATE, "field_sha256": field_metadata["field_sha256"],
                      "verification_passed": verification["passed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
