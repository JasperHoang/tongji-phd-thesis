"""Regression and solver/export integration for explicit vertical B106 extension."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research/b106_upper_extension_20261011"
sys.path.insert(0, str(ROOT / "single_fracture"))
sys.path.insert(0, str(RESEARCH))
from geology_factory import load_geology
from prepare_upward_case import prepare


@pytest.fixture(scope="module")
def config():
    source = ROOT / "research/b106_shallow_extension_20261011/configs/u000.json"
    value = json.loads(source.read_text(encoding="utf-8"))
    parent = RESEARCH / "random_parent_vertical_extended.npz"
    value["geology"].update(provider="b106_vertical_hold_extended_parent", extension={
        "parent_file": str(parent), "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "depth_min_m": -124., "depth_max_m": 190.})
    return value


@pytest.fixture(scope="module")
def geology(config):
    return load_geology(config)


def test_every_archived_native_point_is_unchanged(config, geology):
    original = deepcopy(config)
    original["geology"]["provider"] = "b106_native_frozen"
    native = load_geology(original)
    f = native._field
    x, u = np.meshgrid(f["x_m"], f["relative_depth_m"])
    inside = f["inside_model"]
    assert int(inside.sum()) == 105454
    actual = geology.vector_fields(x[inside], -u[inside])
    expected = native.vector_fields(x[inside], -u[inside])
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(actual["stress_pa"], f["stress_total_Pa"][inside])
    assert not actual["synthetic_extension"].any()


def test_offgrid_native_and_terminal_donors(config, geology):
    native_config = deepcopy(config)
    native_config["geology"]["provider"] = "b106_native_frozen"
    native = load_geology(native_config)
    xs = np.linspace(-60.13, 60.13, 137)
    u = np.linspace(-72.137, 140.137, 137)
    result = geology.vector_fields(xs, -u)
    for key, value in native.vector_fields(xs, -u).items():
        np.testing.assert_array_equal(result[key], value)
    # Known terminal geometry is independently identified by I/J column and K.
    for x in (-50.17, 0.13, 50.23):
        col = next(ii for ii, interval in zip(native._columns, native._intervals)
                   if interval[0] <= x < interval[1])
        values = geology.vector_fields(x, -np.array([-100.17, -100.29, 170.13]))
        np.testing.assert_array_equal(values["synthetic_extension_side"], [-1, -1, 1])
        np.testing.assert_array_equal(values["native_global_id"], [-1, -1, -1])
        np.testing.assert_array_equal(values["baseline_donor_global_id"],
                                      native._g["global_id"][[col[0], col[0], col[-1]]])
        np.testing.assert_array_equal(values["stress_baseline_pa"],
                                      native._baseline_mpa[[col[0], col[0], col[-1]]]*1e6)
        assert values["stress_residual_pa"][0] != values["stress_residual_pa"][1]


def test_parent_join_continuity_and_shapes(geology):
    for u in (-83., 149.5, *geology._protected_depth_bounds):
        values = geology.vector_fields([0., 0.], -np.array([u-1e-7, u+1e-7]))
        assert abs(np.diff(values["stress_residual_pa"])[0]) < 2.
    assert geology.vector_fields([], [])["stress_pa"].shape == (0,)
    assert geology.vector_fields(0., 100.)["stress_pa"].shape == ()
    values = geology.vector_fields(np.array([0., 1.]), np.array([[100.], [0.], [-170.]]))
    assert all(v.shape == (3, 2) for v in values.values())


@pytest.mark.parametrize("x,u", [(0., -124.01), (0., 190.01), (121., 0.),
                                (-121., -100.), (np.nan, 0.), (0., np.inf)])
def test_no_implicit_extension(geology, x, u):
    with pytest.raises(ValueError):
        geology.vector_fields(x, -u)


def test_declared_full_rectangle_and_computational_top_margin(geology):
    from mesh_config import boundary_clear
    geology.assert_coverage(-61.5, 61.5, -110.75, 180.75)
    for bounds in [(-61., 61., -125., 180.), (-121., 61., -110., 180.),
                   (-61., 61., -110., 191.)]:
        with pytest.raises(ValueError):
            geology.assert_coverage(*bounds)
    mesh = SimpleNamespace(domainLimits=[-40.25, 110.25, -60.5, 60.5], hx=1., hy=.5)
    assert boundary_clear(np.array([[-1., 108., 1., 108.]]), mesh)
    assert not boundary_clear(np.array([[-1., 110., 1., 110.]]), mesh)


def test_wrong_hash_and_modified_native_parent_fail(config, tmp_path):
    bad = deepcopy(config)
    bad["geology"]["extension"]["parent_sha256"] = "0"*64
    with pytest.raises(ValueError, match="SHA256"):
        load_geology(bad)
    with np.load(config["geology"]["extension"]["parent_file"]) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["eta_stress"][1300, 300] += 1.
    altered = tmp_path / "altered.npz"
    np.savez_compressed(altered, **arrays)
    bad["geology"]["extension"].update(parent_file=str(altered),
                                     parent_sha256=hashlib.sha256(altered.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="native geology"):
        load_geology(bad)


def test_real_material_refresh_in_upper_and_lower_extension(geology):
    from bootstrap import load_solver
    from cellwise_material_adapter import install_cellwise_material_adapter
    load_solver()
    from pyfrac.solid.solid_prop import MaterialProperties
    mesh = SimpleNamespace(NumberOfElts=3, CenterCoor=np.array([[0., 100.], [1., 0.], [2., -170.]]))
    fields = geology.vector_fields(*mesh.CenterCoor.T)
    material = MaterialProperties(mesh, 35e9, toughness=fields["toughness_pa_sqrt_m"],
                                  confining_stress=fields["stress_pa"], Carters_coef=fields["carter_m_sqrt_s"])
    adapter = install_cellwise_material_adapter(material, geology)
    try:
        material.remesh(mesh)
        np.testing.assert_array_equal(material.SigmaO, fields["stress_pa"])
        before = material.SigmaO.copy()
        with pytest.raises(ValueError):
            material.remesh(SimpleNamespace(NumberOfElts=1, CenterCoor=np.array([[0., 125.]])))
        np.testing.assert_array_equal(material.SigmaO, before)
    finally:
        adapter.uninstall()


def test_preparation_enlarges_grid_without_changing_physics(tmp_path):
    source = ROOT / "research/b106_shallow_extension_20261011/configs/u000.json"
    output = tmp_path / "larger.json"
    info = prepare(source, output, -110., RESEARCH / "random_parent_vertical_extended.npz")
    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in (source, output))
    assert new["mesh"]["ny"] == 301 and new["mesh"]["y_bounds_m"] == [-40., 110.]
    for key in ("injection_depth_m", "injection_rate_m3_s", "viscosity_pa_s", "young_modulus_pa",
                "poisson_ratio", "initial_radius_m", "final_time_s", "snapshot_times_s"):
        assert old[key] == new[key]
    assert info["coverage_with_sampling_halo_pass"] and not info["pde_run"]
    with pytest.raises(FileExistsError):
        prepare(source, output, -110., RESEARCH / "random_parent_vertical_extended.npz")


def test_saved_provenance_is_required_and_audited(geology):
    from validate_results import geology_state_checks
    mesh = SimpleNamespace(NumberOfElts=3, CenterCoor=np.array([[0., 100.], [1., 0.], [2., -170.]]))
    saved = geology.vector_fields(*mesh.CenterCoor.T)
    saved.update(active=np.ones(3, dtype=bool), net_pressure_pa=np.arange(3, dtype=float),
                 fluid_pressure_pa=saved["stress_pa"]+np.arange(3))
    assert all(geology_state_checks(saved, mesh, geology).values())
    wrong = deepcopy(saved)
    wrong["synthetic_extension_side"][0] = 1
    assert not geology_state_checks(wrong, mesh, geology)["frozen_synthetic_extension_side_matches_source"]
    wrong = deepcopy(saved)
    del wrong["baseline_donor_global_id"]
    with pytest.raises(ValueError, match="baseline_donor_global_id"):
        geology_state_checks(wrong, mesh, geology)


def test_parent_builder_refuses_existing_frozen_output():
    from build_extended_parent import build_parent
    with pytest.raises(FileExistsError):
        build_parent(output=RESEARCH / "random_parent_vertical_extended.npz")


def test_repeated_enlargement_checks_old_synthetic_geology(tmp_path):
    source = ROOT / "research/b106_shallow_extension_20261011/configs/u000.json"
    parent = RESEARCH / "random_parent_vertical_extended.npz"
    first, second = tmp_path/"first.json", tmp_path/"second.json"
    prepare(source, first, -110., parent)
    info = prepare(first, second, -120., parent)
    assert info["previous_extended_domain_and_halo_unchanged"]
    with np.load(parent) as data:
        arrays = {k: data[k] for k in data.files}
    # Alter only a synthetic upper point, keeping ALL native rows untouched.
    row = int(np.argmin(abs(arrays["relative_depth_m"]+100.)))
    arrays["eta_stress"][row, 304] += 1.
    altered = tmp_path/"altered_synthetic.npz"
    np.savez_compressed(altered, **arrays)
    with pytest.raises(ValueError, match="existing extended grid/halo"):
        prepare(first, tmp_path/"must_not_exist.json", -120., altered)
    assert not (tmp_path/"must_not_exist.json").exists()
    bad = json.loads(first.read_text(encoding="utf-8"))
    bad["geology"]["extension"]["parent_sha256"] = "0"*64
    invalid_source = tmp_path/"invalid_source.json"
    invalid_source.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        prepare(invalid_source, tmp_path/"also_absent.json", -120., parent)
