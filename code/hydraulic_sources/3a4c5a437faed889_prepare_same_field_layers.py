"""Prepare fresh layer-crossing cases while retaining the original A2 fields."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from geology_factory import load_geology


ROOT = Path(__file__).resolve().parent


def layer(name: str, top: float, bottom: float, stress_mpa: float,
          toughness_mpa_sqrt_m: float) -> dict:
    return {"name": name, "top_depth_m": top, "bottom_depth_m": bottom,
            "stress_pa": stress_mpa * 1e6,
            "toughness_pa_sqrt_m": toughness_mpa_sqrt_m * 1e6,
            "carter_m_sqrt_s": 0.0}


def prepare(evidence_dir: Path) -> dict:
    source_path = ROOT / "configs/notebook31_cell_A2.json"
    original = json.loads(source_path.read_text(encoding="utf-8"))
    base = deepcopy(original)
    base.update(final_time_s=90.0, snapshot_times_s=[30.0, 60.0, 90.0],
                strict_final_time=True, front_state_guard=True,
                enforce_scheduled_times=True)
    names = ["samefield_original90", "samefield_layers_medium90",
             "samefield_layers_strong90"]
    configs = []
    for name, barrier in zip(names, [None, 33.4, 34.1]):
        config = deepcopy(base)
        config["name"] = name
        config["description"] = (
            "Original Notebook31 A2 physics and frozen full-amplitude fields; "
            "fresh 90 s run under the common current numerical adapters. "
            "No proppant or explicit bedding-interface law.")
        if barrier is not None:
            config["layers"] = [
                layer("上部高应力围岩", 1998, 2028, 36, 1.4),
                layer("上部可扩展层", 2028, 2042, 31, .6),
                layer("上部4米阻力夹层", 2042, 2046, barrier, .8),
                layer("原注入目标层A", 2046, 2058, 32, .6),
                layer("下部4米阻力夹层", 2058, 2062, barrier, .8),
                layer("下部可扩展层", 2062, 2072, 31.2, .6),
                layer("下部高应力围岩", 2072, 2078, 36, 1.4),
            ]
            config["geology"] = {
                "provider": "mapped_notebook31", "source_config": source_path.name,
                "depth_reference_m": 2052, "source_depth_reference_m": 2052,
                "depth_scale": 1, "x_scale": 1, "stress_residual_scale": 1,
                "toughness_multiplier_exponent": 1, "mirror_x": False,
            }
            config["description"] += (
                " New seven-layer baseline with two thin barriers and three "
                "growth layers; identity coordinates, unchanged residual and "
                "positive toughness multiplier. New total sigma/K follow the "
                "new baseline; no extra interface resistance is superposed.")
        configs.append(config)

    paths = [ROOT / f"configs/{name}.json" for name in names]
    if any(path.exists() for path in paths) or evidence_dir.exists():
        raise FileExistsError("Use fresh configuration names and evidence directory.")
    x, y = np.meshgrid(np.linspace(-120, 120, 161), np.linspace(-24, 52, 153))
    x, y = x.ravel(), y.ravel()
    original_geology = load_geology(original, source_path)
    original_fields = original_geology.vector_fields(x, y)
    reports = []
    checks = []
    for path, config in zip(paths, configs):
        geology = load_geology(config, path)
        geology.assert_coverage(-122.25, 122.25, 1999.25, 2076.75)
        fields = geology.vector_fields(x, y)
        case_checks = {
            "original_residual_exact": bool(np.array_equal(
                fields["stress_residual_pa"], original_fields["stress_residual_pa"])),
            "original_toughness_multiplier_exact": bool(np.array_equal(
                fields["toughness_multiplier"], original_fields["toughness_multiplier"])),
            "original_depth_coordinates_exact": bool(np.array_equal(
                fields["depth_m"], original_fields["depth_m"])),
            "uniform_elasticity_unchanged": config["young_modulus_pa"] == original["young_modulus_pa"]
                and config["poisson_ratio"] == original["poisson_ratio"],
            "pump_and_seed_unchanged": all(config[key] == original[key] for key in
                ("viscosity_pa_s", "injection_rate_m3_s", "initial_radius_m",
                 "seed_initialization", "injection_depth_m", "mesh")),
        }
        if "archive_query_x_m" in fields:
            case_checks["archive_x_identity"] = bool(np.array_equal(fields["archive_query_x_m"], x))
        if "archive_query_depth_m" in fields:
            case_checks["archive_depth_identity"] = bool(np.array_equal(
                fields["archive_query_depth_m"], original_fields["depth_m"]))
        seed_region = (x*x + y*y <= (original["initial_radius_m"] + 1.5)**2)
        # This is a conservative preflight region; the exported seed is audited separately.
        case_checks["conservative_seed_region_stress_exact"] = bool(np.array_equal(
            fields["stress_pa"][seed_region], original_fields["stress_pa"][seed_region]))
        case_checks["conservative_seed_region_toughness_exact"] = bool(np.array_equal(
            fields["toughness_pa_sqrt_m"][seed_region],
            original_fields["toughness_pa_sqrt_m"][seed_region]))
        checks.extend(case_checks.values())
        reports.append({"config_path": str(path), "checks": case_checks,
                        "mesh_center_count": int(x.size),
                        "metadata": geology.metadata()})
    if not all(checks):
        raise ValueError("Original-field or common-seed identity preflight failed.")

    evidence_dir.mkdir(parents=True)
    for path, config in zip(paths, configs):
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"passed": True, "source_config": str(source_path),
              "source_config_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "scope": "Full-amplitude original residual/multiplier at identical coordinates; "
                       "new layer baselines change total sigma/K. No PDE success is claimed.",
              "cases": reports}
    (evidence_dir / "input_identity_preflight.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.evidence_dir.resolve())
    print(json.dumps({"passed": result["passed"],
                      "configs": [case["config_path"] for case in result["cases"]]},
                     ensure_ascii=False, indent=2))
