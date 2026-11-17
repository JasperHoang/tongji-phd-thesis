"""Numerical regression against the independently archived B106 extraction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/"research/petrel_chang7_2d_20261007"))
from b106_geology import B106Geology
from geology_factory import load_geology


@pytest.fixture(scope="module")
def config():
    base = ROOT/"research/petrel_chang7_2d_20261007"
    het = ROOT/"research/petrel_chang7_heterogeneity_20261008"
    paths = {"geometry": base/"section_geometry.npz", "properties": base/"production_properties.json",
             "parent": het/"random_field_parent.npz", "field": het/"B106_stress_heterogeneous.npz"}
    settings = {"provider": "b106_native_frozen", "toughness_pa_sqrt_m": 600000.,
                "carter_m_sqrt_s": 0., "stress_residual_sd_pa": 800000.}
    for role, path in paths.items():
        settings[role+"_file"] = str(path)
        settings[role+"_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"geology": settings, "injection_depth_m": 50., "mesh": {"depth_reference_m": 50.},
            "young_modulus_pa": 33.7432e9, "poisson_ratio": .240491}


@pytest.fixture(scope="module")
def geology(config):
    return load_geology(config)


def test_all_105454_valid_archived_points(geology):
    f = geology._field
    xx, zz = np.meshgrid(f["x_m"], f["relative_depth_m"])
    mask = f["inside_model"]
    assert np.count_nonzero(mask) == 105454
    actual = geology.vector_fields(xx[mask], 50.-zz[mask])
    np.testing.assert_array_equal(actual["stress_pa"], f["stress_total_Pa"][mask])
    np.testing.assert_array_equal(actual["stress_baseline_pa"], f["stress_baseline_MPa"][mask]*1e6)
    np.testing.assert_array_equal(actual["native_global_id"], f["global_id"][mask])
    np.testing.assert_array_equal(actual["native_grid_k"], f["grid_k"][mask])
    np.testing.assert_array_equal(actual["toughness_pa_sqrt_m"], np.full(105454, 600000.))
    np.testing.assert_array_equal(actual["carter_m_sqrt_s"], np.zeros(105454))


def test_offgrid_native_cell_and_parent_independent_regression(geology):
    # Import the archived extraction only in the test, never in the provider.
    path = str(ROOT/"research/petrel_chang7_2d_20261007")
    sys.path.insert(0, path)
    from extract_b106_section import z_bounds
    g = geology._g
    indices = np.random.default_rng(810).choice(len(g["global_id"]), size=230, replace=False)
    xs, depths, expected_ids, expected_baseline = [], [], [], []
    for idx in indices:
        lo, hi = g["interval_x_m"][idx]
        x = lo+.37193*(hi-lo)
        top, bottom = z_bounds(g["corners_xyz_m"][idx], geology.origin+x*geology.direction)
        depth = float((.61921*top+.38079*bottom)[0]-geology.z_reference)
        xs.append(x); depths.append(depth); expected_ids.append(g["global_id"][idx])
        expected_baseline.append(geology._baseline_mpa[idx])
    xs, depths = np.asarray(xs), np.asarray(depths)
    actual = geology.vector_fields(xs, 50.-depths)
    np.testing.assert_array_equal(actual["native_global_id"], expected_ids)
    # Explicit archived float32 bilinear sampling; never interpolates total stress.
    coords = np.array([(depths-geology.pz[0])/(geology.pz[1]-geology.pz[0]),
                       (xs-geology.px[0])/(geology.px[1]-geology.px[0])])
    eta = map_coordinates(geology._parent, coords, order=1, mode="nearest", prefilter=False).astype(float)
    expected = (np.asarray(expected_baseline)+.8*eta)*1e6
    np.testing.assert_allclose(actual["stress_pa"], expected, rtol=0, atol=1e-7)


def test_native_layer_jump_not_blurred(geology):
    from extract_b106_section import z_bounds
    col = next(indices for indices, interval in zip(geology._columns, geology._intervals)
               if interval[0] <= 0 < interval[1])
    # Largest adjacent property jump away from outer limits.
    position = int(np.argmax(np.abs(np.diff(geology._baseline_mpa[col]))))
    before, after = col[position:position+2]
    _, bottom = z_bounds(geology._g["corners_xyz_m"][before], geology.origin)
    boundary = float(bottom[0]-geology.z_reference)
    values = geology.vector_fields([0., 0.], 50.-np.array([boundary-1e-5, boundary+1e-5]))
    np.testing.assert_array_equal(values["native_global_id"], geology._g["global_id"][[before, after]])
    np.testing.assert_array_equal(values["stress_baseline_pa"], geology._baseline_mpa[[before, after]]*1e6)
    assert abs(np.diff(values["stress_baseline_pa"])[0]) > 1e6
    assert abs(np.diff(values["stress_residual_pa"])[0]) < 100.


def test_source_moving_does_not_move_geology(config, geology):
    other = deepcopy(config)
    other["injection_depth_m"] = 73.
    other["mesh"]["depth_reference_m"] = 102.
    moved = B106Geology(other)
    np.testing.assert_array_equal(moved.vector_fields([0., 7.5], [102.-73., 102.-27.3])["stress_pa"],
                                  geology.vector_fields([0., 7.5], [50.-73., 50.-27.3])["stress_pa"])


def test_broadcast_scalar_empty_and_nonfinite(geology):
    assert np.asarray(geology.stress(0, 0)).shape == ()
    result = geology.vector_fields(np.array([0., 1., 2.]), np.array([[0.], [1.]]))
    assert all(np.asarray(v).shape == (2, 3) for v in result.values())
    assert geology.vector_fields([], [])["stress_pa"].shape == (0,)
    with pytest.raises(ValueError, match="finite"):
        geology.vector_fields(np.nan, 0.)
    with pytest.raises(ValueError):
        geology.vector_fields(np.ones(2), np.ones(3))


@pytest.mark.parametrize("x,depth", [(120.001, 50.), (-120.001, 50.), (0., 143.5), (0., -77.)])
def test_no_native_extrapolation(geology, x, depth):
    with pytest.raises(ValueError):
        geology.vector_fields(x, 50.-depth)


def test_full_rectangle_coverage_and_shifted_window(geology):
    geology.assert_coverage(-41.5, 41.5, -20.75, 40.75)
    geology.assert_coverage(-41.5, 41.5, 81.25, 142.75)
    with pytest.raises(ValueError, match="complete native strip"):
        geology.assert_coverage(-41.5, 41.5, 100., 143.30)
    # Center x=0 alone has deeper coverage than the complete horizontal strip.
    assert geology.vector_fields(0., 50.-143.30)["stress_pa"] > 0
    with pytest.raises(ValueError, match="horizontal"):
        geology.assert_coverage(-121.5, 121.5, 10., 50.)
    with pytest.raises(ValueError, match="Invalid"):
        geology.assert_coverage(1, -1, 20, 30)


@pytest.mark.parametrize("role", ["geometry", "properties", "parent", "field"])
def test_hash_gate_all_runtime_sources(config, role):
    altered = deepcopy(config)
    altered["geology"][role+"_sha256"] = "0"*64
    with pytest.raises(ValueError, match="SHA256"):
        B106Geology(altered)


def test_metadata_and_settings_remain_frozen(config, geology):
    metadata = geology.metadata()
    assert len(metadata["source_files"]) == 4
    assert metadata["correlation_1e_m"] == {"horizontal": 8., "vertical": 1.5}
    json.dumps(metadata, allow_nan=False)
    assert not geology._parent.flags.writeable
    assert not geology._g["corners_xyz_m"].flags.writeable
    with pytest.raises(ValueError, match="archived residual"):
        altered = deepcopy(config)
        altered["geology"]["stress_residual_sd_pa"] = 1e6
        B106Geology(altered)


def test_real_material_checkpoint_refresh_preserves_b106_fields(geology):
    from bootstrap import load_solver
    from cellwise_material_adapter import install_cellwise_material_adapter
    load_solver()
    from pyfrac.solid.solid_prop import MaterialProperties
    coordinates = np.array([[0., 0.], [-9.5, 3.5], [11., -1.5]])
    mesh = SimpleNamespace(NumberOfElts=3, CenterCoor=coordinates)
    fields = geology.vector_fields(coordinates[:, 0], coordinates[:, 1])
    material = MaterialProperties(mesh, 35e9, toughness=fields["toughness_pa_sqrt_m"],
                                  confining_stress=fields["stress_pa"],
                                  Carters_coef=fields["carter_m_sqrt_s"])
    adapter = install_cellwise_material_adapter(material, geology)
    try:
        for _ in range(2):
            material.remesh(mesh)
            np.testing.assert_array_equal(material.SigmaO, fields["stress_pa"])
            np.testing.assert_array_equal(material.Kprime, np.sqrt(32/np.pi)*fields["toughness_pa_sqrt_m"])
            np.testing.assert_array_equal(material.Cprime, 2*fields["carter_m_sqrt_s"])
        original = material.SigmaO.copy()
        with pytest.raises(ValueError):
            material.remesh(SimpleNamespace(NumberOfElts=1, CenterCoor=np.array([[0., 50.-144.]])))
        np.testing.assert_array_equal(material.SigmaO, original)
    finally:
        adapter.uninstall()
