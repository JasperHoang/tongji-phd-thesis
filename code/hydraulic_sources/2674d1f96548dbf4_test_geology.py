"""Verify frozen field sampling and provenance, without running a PDE."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from geology import EXPECTED_ARCHIVE_HASHES, FrozenGeology


@pytest.fixture(scope="session")
def archive_dir() -> Path:
    candidates = [Path(__file__).parent/"data"/"notebook31",
                  Path("G:/thesis_code/控缝高P3D模拟器_归并版_2026-06-23/投稿打包_EFM_2026-07-14/EFM/31_Mechanical_Heterogeneity_2026-09-06/runs/primary_v1")]
    if os.environ.get("NOTEBOOK31_DATA_DIR"):
        candidates.insert(0, Path(os.environ["NOTEBOOK31_DATA_DIR"]))
    for path in candidates:
        if (path/"mother.npz").is_file() and (path/"fields_aligned.npz").is_file():
            return path.resolve()
    pytest.fail("Pinned Notebook31 data are required; set NOTEBOOK31_DATA_DIR")


def config_for(data: Path | None, mode: str = "stress_toughness_2d", mirror: bool = False) -> dict:
    tops = [1998.0, 2028.0, 2040.0, 2046.0, 2058.0, 2066.0, 2078.0]
    stresses = [34e6, 36e6, 33e6, 32e6, 33e6, 36e6]
    toughness = [0.6e6, 1.4e6, 0.6e6, 0.6e6, 0.6e6, 1.4e6]
    settings = {"mode": mode, "mirror_x": mirror}
    if data is not None:
        settings["data_dir"] = str(data)
    return {"injection_depth_m": 2052.0, "young_modulus_pa": 14.0625e9,
            "poisson_ratio": 0.25, "geology": settings,
            "layers": [{"name": f"layer_{index}", "top_depth_m": top,
                        "bottom_depth_m": bottom, "stress_pa": stress,
                        "toughness_pa_sqrt_m": k, "carter_m_sqrt_s": 0.0}
                       for index, (top, bottom, stress, k) in enumerate(
                           zip(tops[:-1], tops[1:], stresses, toughness))]}


@pytest.fixture(scope="module")
def frozen(archive_dir: Path) -> FrozenGeology:
    return FrozenGeology(config_for(archive_dir))


def test_pinned_source_hashes_and_json_metadata(frozen: FrozenGeology) -> None:
    metadata = frozen.metadata()
    hashes = {item["name"]: item["sha256"] for item in metadata["source_files"]}
    assert hashes["mother.npz"] == EXPECTED_ARCHIVE_HASHES["mother.npz"]
    assert hashes["fields_aligned.npz"] == EXPECTED_ARCHIVE_HASHES["fields_aligned.npz"]
    assert all(metadata["frozen_audit"]["checks"].values())
    assert metadata["archive_coordinates"]["shape_depth_x"] == [540, 560]
    assert metadata["uniform_elasticity"]["archived_E_nu_used_in_solver"] is False
    json.dumps(metadata, allow_nan=False)
    metadata["frozen_audit"]["checks"]["source_hashes_pinned"] = False
    assert frozen.metadata()["frozen_audit"]["checks"]["source_hashes_pinned"]


def test_vector_scalar_equality_and_broadcast(frozen: FrozenGeology) -> None:
    x = np.array([-21.5, 0.0, 25.25])
    y = np.array([0.0, 12.333])[:, None]
    values = frozen.vector_fields(x, y)
    assert values["stress_pa"].shape == (2, 3)
    for i, yi in enumerate(y[:, 0]):
        for j, xj in enumerate(x):
            assert frozen.stress(float(xj), float(yi)) == values["stress_pa"][i, j]
            assert frozen.toughness(float(xj), float(yi), 1.2) == values["toughness_pa_sqrt_m"][i, j]
            assert frozen.leakoff(float(xj), float(yi)) == values["carter_m_sqrt_s"][i, j]


def test_archive_node_values_preserve_si_units(frozen: FrozenGeology, archive_dir: Path) -> None:
    with np.load(archive_dir/"mother.npz", allow_pickle=False) as mother, np.load(archive_dir/"fields_aligned.npz", allow_pickle=False) as k:
        iz = np.array([0, 175, 240, 332, 405, 480, 539])
        ix = np.array([0, 113, 223, 280, 346, 402, 559])
        values = frozen.vector_fields(mother["x_m"][ix], 2052.0-mother["z_m"][iz])
        np.testing.assert_allclose(values["stress_pa"], mother["sigma_h_pa"][iz, ix], rtol=0, atol=1e-7)
        np.testing.assert_allclose(values["toughness_pa_sqrt_m"], k["k_pa_sqrt_m"][iz, ix], rtol=1e-14, atol=0)
        np.testing.assert_allclose(values["toughness_multiplier"], k["k_multiplier"][iz, ix], rtol=1e-14, atol=0)


def test_source_depth_and_exact_layer_jump(frozen: FrozenGeology) -> None:
    assert float(frozen.vector_fields(0.0, 0.0)["depth_m"]) == 2052.0
    epsilon = 1e-7
    y_above, y_below = 2052.0-(2028.0-epsilon), 2052.0-(2028.0+epsilon)
    assert abs(frozen.stress(0.0, y_below)-frozen.stress(0.0, y_above)-2e6) < 1.0
    assert np.isclose(frozen.toughness(0.0, y_below)/frozen.toughness(0.0, y_above), 1.4/0.6, rtol=1e-7)


def test_control_modes_use_same_fixed_realization(archive_dir: Path, frozen: FrozenGeology) -> None:
    layered = FrozenGeology(config_for(archive_dir, "layered"))
    stress_only = FrozenGeology(config_for(archive_dir, "stress_2d"))
    x = np.array([-24.0, 0.0, 24.0])
    y = np.array([0.0, 12.0, -11.0])
    a, b, c = [item.vector_fields(x, y) for item in (layered, stress_only, frozen)]
    np.testing.assert_array_equal(a["stress_residual_pa"], np.zeros(3))
    np.testing.assert_array_equal(a["toughness_multiplier"], np.ones(3))
    np.testing.assert_array_equal(b["toughness_pa_sqrt_m"], a["toughness_pa_sqrt_m"])
    np.testing.assert_array_equal(b["stress_pa"], c["stress_pa"])
    assert np.ptp(c["stress_residual_pa"]) > 1e5
    assert np.max(np.abs(c["toughness_multiplier"]-1)) > 0.01


def test_mirror_is_exact_coordinate_reflection(archive_dir: Path, frozen: FrozenGeology) -> None:
    mirrored = FrozenGeology(config_for(archive_dir, mirror=True))
    x = np.array([-32.1, 0.0, 12.3])
    y = np.array([0.0, 8.2, -14.0])
    actual, expected = mirrored.vector_fields(x, y), frozen.vector_fields(-x, y)
    for key in ("stress_pa", "toughness_pa_sqrt_m", "stress_residual_pa", "toughness_multiplier", "carter_m_sqrt_s", "depth_m"):
        np.testing.assert_array_equal(actual[key], expected[key])
    assert mirrored.metadata()["mirror_x"] is True


@pytest.mark.parametrize("x,y", [(251.0, 0.0), (-251.0, 0.0), (0.0, -26.001), (0.0, 54.001), (np.nan, 0.0)])
def test_queries_outside_archive_are_rejected(frozen: FrozenGeology, x: float, y: float) -> None:
    for function in (frozen.stress, frozen.toughness, frozen.leakoff):
        with pytest.raises(ValueError):
            function(x, y)


def test_coverage_includes_faces_but_never_extends(frozen: FrozenGeology) -> None:
    frozen.assert_coverage(-250.0, 250.0, 1998.0, 2078.0)
    for bounds in ((-251.0, 250.0, 1998.0, 2078.0), (-250.0, 250.0, 1998.0, 2078.01), (10.0, -10.0, 2000.0, 2070.0)):
        with pytest.raises(ValueError):
            frozen.assert_coverage(*bounds)


def test_altered_archive_bytes_are_rejected(archive_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_read = Path.read_bytes
    target = archive_dir/"mother.npz"

    def changed_bytes(path: Path) -> bytes:
        payload = original_read(path)
        return payload+b"tampered" if path == target else payload

    # Alter only the reader's returned bytes; never modify the frozen archive
    # or require a writable external pytest temporary directory.
    monkeypatch.setattr(Path, "read_bytes", changed_bytes)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        FrozenGeology(config_for(archive_dir))


def test_changed_baseline_or_units_are_rejected(archive_dir: Path) -> None:
    config = config_for(archive_dir)
    config["layers"][3]["stress_pa"] = 32.0  # MPa number passed into a Pa field.
    with pytest.raises(ValueError, match="decomposition"):
        FrozenGeology(config)


def test_legacy_layered_and_zero_toughness_are_supported() -> None:
    config = {"injection_depth_m": 4000.0, "layers": [
        {"name": "M_benchmark", "top_depth_m": 3990.0, "bottom_depth_m": 4010.0,
         "stress_pa": 29e6, "toughness_pa_sqrt_m": 0.0, "carter_m_sqrt_s": 1e-6}]}
    geology = FrozenGeology(config)
    assert geology.stress(10000.0, 0.0) == 29e6
    assert geology.toughness(10000.0, 0.0) == 0.0
    assert geology.leakoff(10000.0, 0.0) == 1e-6
    assert geology.metadata()["archive_coordinates"] is None
    with pytest.raises(ValueError, match="extrapolation"):
        geology.stress(0.0, -11.0)


def test_relative_data_dir_resolves_beside_config(archive_dir: Path) -> None:
    config_path = archive_dir/"virtual_configs"/"case.json"
    config = config_for(archive_dir)
    config["geology"]["data_dir"] = ".."
    assert FrozenGeology(config, config_path=config_path).data_dir == archive_dir


def test_caller_config_mutation_does_not_change_frozen_fields(frozen: FrozenGeology, archive_dir: Path) -> None:
    config = config_for(archive_dir)
    copied = FrozenGeology(config)
    original = copied.stress(0.0, 0.0)
    config["layers"][3]["stress_pa"] = 1.0
    config["geology"]["mirror_x"] = True
    assert copied.stress(0.0, 0.0) == original == frozen.stress(0.0, 0.0)
