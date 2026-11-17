from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from mapped_geology import MappedLayerGeology


HERE = Path(__file__).resolve().parent


def config() -> dict:
    c = json.loads((HERE/"configs/morphology_medium_vertical_fine.json").read_text(encoding="utf-8"))
    c["layers"][0]["top_depth_m"] = 3943.0
    c["layers"][-1]["bottom_depth_m"] = 4057.0
    c["geology"] = {
        "provider": "mapped_notebook31", "source_config": str(HERE/"configs/notebook31_cell_A2.json"),
        "depth_reference_m": 4000, "source_depth_reference_m": 2038,
        "depth_scale": .5, "x_scale": 1,
        "stress_residual_scale": .5, "toughness_multiplier_exponent": .5,
    }
    return c


def test_mapped_field_matches_independent_archive_interpolation():
    c = config()
    g = MappedLayerGeology(c)
    x, y = np.array([-12., 0., 15.]), np.array([4., 0., -10.])
    f = g.vector_fields(x,y)
    with np.load(HERE/"data/notebook31/mother.npz") as mother:
        eta = RegularGridInterpolator((mother["z_m"],mother["x_m"]),mother["eta_stress"])
        nodes = np.column_stack((2038-.5*y,x))
        expected = .4e6*eta(nodes)
    np.testing.assert_allclose(f["stress_residual_pa"],expected,rtol=1e-13,atol=1e-8)
    np.testing.assert_array_equal(f["archive_query_depth_m"],2038-.5*y)
    assert np.all(f["toughness_pa_sqrt_m"] > 0)


def test_zero_contrast_restores_exact_new_layers():
    c = config()
    c["geology"].update(stress_residual_scale=0,toughness_multiplier_exponent=0)
    g = MappedLayerGeology(c)
    x, y = np.array([0.,5.,-7.]), np.array([0.,11.,-20.])
    f,b = g.vector_fields(x,y),g.baseline.vector_fields(x,y)
    np.testing.assert_array_equal(f["stress_pa"],b["stress_pa"])
    np.testing.assert_array_equal(f["toughness_pa_sqrt_m"],b["toughness_pa_sqrt_m"])


def test_exact_layer_jump_and_common_field_in_barrier_pair():
    c = config()
    other = deepcopy(c)
    other["layers"][2]["stress_pa"] += .7e6
    a,b = MappedLayerGeology(c),MappedLayerGeology(other)
    y = np.array([11.,10.,9.])
    fa,fb = a.vector_fields([2.,2.,2.],y),b.vector_fields([2.,2.,2.],y)
    np.testing.assert_array_equal(fa["stress_residual_pa"],fb["stress_residual_pa"])
    np.testing.assert_allclose(fb["stress_pa"]-fa["stress_pa"],.7e6,atol=1e-8)
    f = a.vector_fields([0,0],4000-np.array([3986.-1e-7,3986.]))
    assert abs((f["stress_pa"][1]-f["stress_pa"][0])-2.6e6) < 1


def test_mirror_is_exact_coordinate_reflection():
    c = config()
    original = MappedLayerGeology(c)
    c["geology"]["mirror_x"] = True
    mirrored = MappedLayerGeology(c)
    np.testing.assert_array_equal(mirrored.vector_fields([3.,-8.],[0.,2.])["stress_pa"],
                                  original.vector_fields([-3.,8.],[0.,2.])["stress_pa"])


@pytest.mark.parametrize("x,y", [(251.,0.),(0.,100.),(np.nan,0.)])
def test_queries_outside_declared_or_original_coverage_raise(x,y):
    with pytest.raises(ValueError):
        MappedLayerGeology(config()).vector_fields(x,y)


def test_coverage_and_metadata_disclose_new_geology():
    g = MappedLayerGeology(config())
    g.assert_coverage(-93,93,3944,4056)
    m = g.metadata()
    assert m["latent_correlation_scales_m"] == {"horizontal":8.,"vertical":3.}
    assert "not original Notebook31" in m["scope"]
    assert len(m["source_files"]) == 4
