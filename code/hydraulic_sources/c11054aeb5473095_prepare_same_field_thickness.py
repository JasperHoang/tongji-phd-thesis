"""Prepare one declared thickness comparison without changing the frozen A2 field."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from geology_factory import load_geology


ROOT = Path(__file__).resolve().parent


def prepare() -> dict:
    evidence_dir = ROOT / "results/samefield_thickness2_comparison_20261005"
    configs = []
    reports = []
    x, y = np.meshgrid(np.linspace(-120, 120, 161), np.linspace(-24, 52, 153))
    x, y = x.ravel(), y.ravel()
    original_path = ROOT / "configs/notebook31_cell_A2.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    original_fields = load_geology(original, original_path).vector_fields(x, y)
    for label in ("medium", "strong"):
        source_path = ROOT / f"configs/samefield_stress_{label}180.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        config = deepcopy(source)
        config["name"] = f"samefield_thickness2_{label}180"
        config["description"] = (
            "Declared thickness-only physical scenario relative to the 4 m stress-only "
            "case: upper barrier 2044-2046 m, lower barrier 2058-2060 m. "
            "Adjacent growth layers extend into the released thickness. Original full "
            "A2 residual/multiplier, coordinates, target layer, seed, stress/K baselines, "
            "E/nu, pump, mesh, numerical adapters and 180 s schedule unchanged. "
            "Not a numerical repair, screenshot calibration or guaranteed multilobe result."
        )
        layers = config["layers"]
        layers[1]["bottom_depth_m"] = 2044
        layers[2]["top_depth_m"] = 2044
        layers[2]["name"] = "上部2米阻力夹层"
        layers[4]["bottom_depth_m"] = 2060
        layers[4]["name"] = "下部2米阻力夹层"
        layers[5]["top_depth_m"] = 2060
        path = ROOT / f"configs/{config['name']}.json"
        if path.exists() or evidence_dir.exists():
            raise FileExistsError("Fresh configuration and evidence names are required.")
        for key in source:
            if key not in {"name", "description", "layers"}:
                assert source[key] == config[key], key
        for old_layer, new_layer in zip(source["layers"], layers):
            for key in ("stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"):
                assert old_layer[key] == new_layer[key], key
        assert source["layers"][3] == layers[3]
        geology = load_geology(config, path)
        geology.assert_coverage(-122.25, 122.25, 1999.25, 2076.75)
        fields = geology.vector_fields(x, y)
        seed = x*x + y*y <= (original["initial_radius_m"] + 1.5)**2
        checks = {
            "original_residual_exact": bool(np.array_equal(fields["stress_residual_pa"], original_fields["stress_residual_pa"])),
            "original_toughness_multiplier_exact": bool(np.array_equal(fields["toughness_multiplier"], original_fields["toughness_multiplier"])),
            "original_depth_coordinates_exact": bool(np.array_equal(fields["depth_m"], original_fields["depth_m"])),
            "conservative_seed_stress_exact": bool(np.array_equal(fields["stress_pa"][seed], original_fields["stress_pa"][seed])),
            "conservative_seed_toughness_exact": bool(np.array_equal(fields["toughness_pa_sqrt_m"][seed], original_fields["toughness_pa_sqrt_m"][seed])),
            "nonlayer_physical_and_numerical_settings_unchanged": True,
            "layer_material_baselines_unchanged": True,
            "target_layer_unchanged": True,
        }
        if not all(checks.values()):
            raise ValueError("Full field/seed identity preflight failed")
        reports.append({"case": config["name"], "config_path": str(path),
                        "source_config_path": str(source_path),
                        "source_config_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                        "checks": checks, "mesh_center_count": int(x.size),
                        "declared_layer_boundary_changes": {
                            "upper_barrier_top_m": [2042, 2044],
                            "lower_barrier_bottom_m": [2062, 2060]},
                        "geology_metadata": geology.metadata()})
        configs.append((path, config))
    normalized = []
    for _, config in configs:
        copy = deepcopy(config)
        copy.pop("name")
        copy["layers"][2]["stress_pa"] = None
        copy["layers"][4]["stress_pa"] = None
        normalized.append(copy)
    assert normalized[0] == normalized[1], "Medium/strong differ beyond two barrier stresses"
    evidence_dir.mkdir(parents=True)
    for path, config in configs:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"passed": True, "scope": "2 m vs 4 m interlayer thickness physical comparison; no PDE outcome asserted",
              "medium_strong_only_barrier_stress_differs": True,
              "source_original_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
              "cases": reports}
    (evidence_dir / "input_identity_preflight.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({"passed": result["passed"],
                      "configs": [case["config_path"] for case in result["cases"]]},
                     ensure_ascii=False, indent=2))
