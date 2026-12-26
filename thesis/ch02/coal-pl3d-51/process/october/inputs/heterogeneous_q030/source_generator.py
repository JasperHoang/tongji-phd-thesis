"""Add the archived Notebook31 stochastic method to a fixed B106 stress field.

The realization is new because the parent domain is new. Correlation scales,
population variance correction and seed mixing follow the original generator.
No flow/elasticity/fracture solve is invoked and source files are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "petrel_chang7_2d_20261007"
LEGACY = Path("G:/thesis_code/控缝高P3D模拟器_归并版_2026-06-23/投稿打包_EFM_2026-07-14/EFM/EFM_Caprock_Fracture_Notebook_Standalone_2026-08-04/04_Code/run_efm_global_correlated_stress.py")
PARAMETERS = {
    "seed": 20260804, "layer_token": 0,
    "lc_x_m": 8.0, "lc_z_m": 1.5, "population_stress_sd_MPa": 0.8,
    "parent_x_bounds_m": [-152.0, 152.0], "parent_relative_depth_bounds_m": [-83.0, 149.5],
    "parent_dx_m": 0.5, "parent_dz_m": 0.1,
    "filter_mode": "constant", "filter_cval": 0.0, "filter_truncate": 4.0,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def axis_grid(bounds: list[float], spacing: float) -> np.ndarray:
    steps = (bounds[1] - bounds[0]) / spacing
    if spacing <= 0 or steps <= 0 or not np.isclose(steps, round(steps), rtol=0, atol=1e-8):
        raise ValueError("Parent bounds must align with positive spacing")
    return bounds[0] + np.arange(int(round(steps)) + 1) * spacing


def gaussian_output_std(sigma_cells: float) -> float:
    """Original discrete white-noise variance correction, no window rescaling."""
    radius = max(8, int(math.ceil(6.0 * sigma_cells)))
    impulse = np.zeros(2 * radius + 1)
    impulse[radius] = 1.0
    kernel = gaussian_filter1d(impulse, sigma=max(sigma_cells, .35), mode="constant", cval=0, truncate=4)
    return float(np.linalg.norm(kernel))


def generate_parent(parameters: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    p = parameters
    x = axis_grid(p["parent_x_bounds_m"], p["parent_dx_m"])
    z = axis_grid(p["parent_relative_depth_bounds_m"], p["parent_dz_m"])
    token = f"global-parent-v1|{int(p['seed'])}|{float(p['lc_x_m']):.9g}|{float(p['lc_z_m']):.9g}|{int(p['layer_token'])}"
    mixed_seed = int(hashlib.sha256(token.encode("ascii")).hexdigest()[:16], 16)
    sigma_z = max(p["lc_z_m"] / (2 * p["parent_dz_m"]), .35)
    sigma_x = max(p["lc_x_m"] / (2 * p["parent_dx_m"]), .35)
    white = np.random.default_rng(mixed_seed).standard_normal((len(z), len(x)))
    filtered = gaussian_filter(white, sigma=(sigma_z, sigma_x), mode=p["filter_mode"],
                               cval=p["filter_cval"], truncate=p["filter_truncate"])
    normalizer = gaussian_output_std(sigma_z) * gaussian_output_std(sigma_x)
    eta = np.asarray(filtered / normalizer, dtype=np.float32)
    return x, z, eta, {"seed_token": token, "mixed_seed_uint64": mixed_seed,
                      "sigma_cells_z_x": [sigma_z, sigma_x],
                      "sigma_physical_z_x_m": [sigma_z * p["parent_dz_m"], sigma_x * p["parent_dx_m"]],
                      "discrete_output_std_before_normalization": normalizer,
                      "parent_shape_z_x": list(eta.shape),
                      "parent_eta_array_sha256": hashlib.sha256(eta.tobytes(order="C")).hexdigest()}


def sample_parent(parent: np.ndarray, px: np.ndarray, pz: np.ndarray,
                  x: np.ndarray, z: np.ndarray) -> np.ndarray:
    xi = (x - px[0]) / (px[1] - px[0])
    zi = (z - pz[0]) / (pz[1] - pz[0])
    if xi.min() < 0 or xi.max() > parent.shape[1]-1 or zi.min() < 0 or zi.max() > parent.shape[0]-1:
        raise ValueError("Requested field is outside fixed mother grid; extrapolation prohibited")
    zz, xx = np.meshgrid(zi, xi, indexing="ij")
    return np.asarray(map_coordinates(parent, np.asarray([zz, xx]), order=1, mode="nearest", prefilter=False), dtype=float)


def field_stats(value: np.ndarray, mask: np.ndarray) -> dict:
    selected = value[mask]
    return {"samples": int(selected.size), "mean": float(selected.mean()), "std_ddof0": float(selected.std()),
            "min": float(selected.min()), "max": float(selected.max())}


def main() -> None:
    input_path = SOURCE / "B106_2d_shmin_MPa.npz"
    source_hash = sha256(input_path)
    with np.load(input_path, allow_pickle=False) as archive:
        source = {name: archive[name] for name in archive.files}
    source_metadata = json.loads((SOURCE / "section_metadata.json").read_text(encoding="utf-8"))
    x, z = source["x_m"], source["relative_depth_m"]
    baseline = source["SHMIN_PHS_MPa"]
    valid = source["inside_model"]
    chang7 = valid & source["chang7_mask"]
    if not np.array_equal(np.isfinite(baseline), valid):
        raise ValueError("Base stress mask mismatch")
    px, pz, parent, parent_meta = generate_parent(PARAMETERS)
    margins = [x[0]-px[0], px[-1]-x[-1], z[0]-pz[0], pz[-1]-z[-1]]
    if np.any(np.asarray(margins) < np.array([4*PARAMETERS['lc_x_m']]*2 + [4*PARAMETERS['lc_z_m']]*2)-1e-8):
        raise ValueError("Parent guard must be >=4 correlation lengths on each side")
    eta = sample_parent(parent, px, pz, x, z)
    residual = np.where(valid, PARAMETERS["population_stress_sd_MPa"] * eta, np.nan)
    total = baseline + residual
    if np.any(total[valid] <= 0) or not np.all(np.isfinite(total[valid])):
        raise ValueError("Nonpositive/nonfinite total stress; no clipping is permitted")
    md0, md1 = source_metadata["B106_target_MD_m"]
    u0, u1 = source_metadata["B106_C711_to_C73Bottom_relative_m"]
    md = md0 + (z-u0)*(md1-md0)/(u1-u0)
    result = {**source, "eta_stress": eta, "stress_baseline_MPa": baseline,
              "stress_residual_MPa": residual, "stress_total_MPa": total,
              "stress_total_Pa": total * 1e6, "approximate_MD_m": md}
    np.savez_compressed(HERE / "random_field_parent.npz", x_m=px, relative_depth_m=pz, eta_stress=parent)
    np.savez_compressed(HERE / "B106_stress_heterogeneous.npz", **result)
    headers = ["x_m", "relative_depth_m", "approximate_MD_m", "inside_model", "chang7", "global_id_0based",
               "stress_baseline_MPa", "stress_residual_MPa", "stress_total_MPa", "stress_total_Pa"]
    with (HERE / "B106_stress_heterogeneous.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for zi in range(len(z)):
            for xi in range(len(x)):
                writer.writerow([x[xi], z[zi], md[zi], int(valid[zi,xi]), int(chang7[zi,xi]), int(source["global_id"][zi,xi]),
                                 *([baseline[zi,xi], residual[zi,xi], total[zi,xi], total[zi,xi]*1e6] if valid[zi,xi] else [""]*4)])
    input_candidates = SOURCE / "B106_perforation_candidates_1m_shmin_MPa.csv"
    with input_candidates.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        original_columns = reader.fieldnames
    column_x = {float(v): i for i,v in enumerate(x)}
    row_z = {float(v): i for i,v in enumerate(z)}
    for row in rows:
        zi, xi = row_z[float(row["relative_depth_m"])], column_x[float(row["x_m"])]
        row.update(approximate_MD_m=md[zi], stress_baseline_MPa=baseline[zi,xi],
                   stress_residual_MPa=residual[zi,xi], stress_total_MPa=total[zi,xi], stress_total_Pa=total[zi,xi]*1e6)
    with (HERE / "B106_perforation_candidates_1m_heterogeneous.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=original_columns + ["approximate_MD_m", "stress_baseline_MPa", "stress_residual_MPa", "stress_total_MPa", "stress_total_Pa"])
        writer.writeheader()
        writer.writerows(rows)
    if sha256(input_path) != source_hash:
        raise ValueError("Source file changed")
    outputs = ["random_field_parent.npz", "B106_stress_heterogeneous.npz", "B106_stress_heterogeneous.csv", "B106_perforation_candidates_1m_heterogeneous.csv"]
    metadata = {
        "parameters": PARAMETERS, "parent": parent_meta,
        "method": "Gaussian-filtered white noise with discrete population variance normalization, then bilinear frozen-parent sampling",
        "correlation_definition": "Interior approximate rho(hx,hz)=exp[-(hx/8m)^2-(hz/1.5m)^2]; supplied scales are 1/e correlation lengths, not kernel sigma",
        "additive_rule": "stress_total_MPa = source SHMIN_PHS_MPa + 0.8*eta_stress; baseline never smoothed",
        "normalization": "Product of discrete Gaussian kernel L2 norms; no sample demeaning or window standardization",
        "parent_guard_left_right_top_bottom_m": [float(v) for v in margins],
        "new_realization": True,
        "new_realization_reason": "Same generating method and seed token on a new B106 parent domain; old 80m snapshot is not stretched or repeated",
        "coordinates": {"field": "fixed B106 x and relative-depth physical metre coordinates; independent of perforation location",
                        "display_only": "approximate_MD = 1818 + relative_depth*(143.38/143.31); not used for correlation distances",
                        "target_dx_dz_m": [float(x[1]-x[0]), float(z[1]-z[0])], "shape_z_x": list(total.shape)},
        "random_field_scope": "One continuous field across all layers; not restarted at layer boundaries or injection points",
        "mask_rule": "eta on full rectangle; stress fields NaN outside original inside_model; source arrays and masks preserved",
        "units": {"stress": "MPa", "stress_total_Pa": "Pa", "YME_STA_raw": "GPa", "POR_raw": "%", "PR_STA_raw": "dimensionless"},
        "statistics": {"inside": {"baseline_MPa": field_stats(baseline,valid), "residual_MPa": field_stats(residual,valid), "total_MPa": field_stats(total,valid)},
                       "chang7": {"baseline_MPa": field_stats(baseline,chang7), "residual_MPa": field_stats(residual,chang7), "total_MPa": field_stats(total,chang7)}},
        "source": {"path": str(input_path), "sha256": source_hash, "section_metadata_sha256": sha256(SOURCE / "section_metadata.json"),
                   "current_unit_map_sha256": sha256(SOURCE / "current_property_units.json"), "candidate_csv_sha256": sha256(input_candidates), "unchanged": True},
        "legacy_method": {"path": str(LEGACY), "sha256": sha256(LEGACY), "lines": "75-171", "stress_seed": 20260804,
                          "reference": "single_fracture/data/notebook31/mother_identity.json; mapped_notebook31 with identity coordinate scales"},
        "output_files": {name: {"sha256": sha256(HERE/name), "bytes": (HERE/name).stat().st_size} for name in outputs},
        "generator_sha256": sha256(Path(__file__)),
        "source_native_horizontal_resolution_m_approx": 20,
        "added_subgrid_heterogeneity_is_synthetic": True, "PDE_run": False, "solver_ready": False,
        "remaining_model_constraints": "KIC/Carter, fracture azimuth, uniform-elasticity assumption and lower domain buffer remain separate requirements",
    }
    json_save(HERE / "stress_heterogeneity_metadata.json", metadata)
    print(json.dumps({"parent": parent_meta, "chang7": metadata["statistics"]["chang7"], "PDE_run": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
