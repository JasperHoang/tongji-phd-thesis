"""Guard fixed-grid spatial material arrays; never initialize or advance a PDE."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from bootstrap import load_solver

load_solver()
from pyfrac.solid.solid_prop import MaterialProperties


def test_full_array_constructor_preserves_spatial_toughness_and_materials() -> None:
    mesh = SimpleNamespace(NumberOfElts=3)
    toughness = np.array([0.6e6, 1.4e6, 0.85e6])
    stress = np.array([32e6, 36e6, 33e6])
    carter = np.array([0.0, 1e-6, 2e-6])
    material = MaterialProperties(mesh, 15e9, toughness=toughness,
                                  confining_stress=stress, Carters_coef=carter)
    np.testing.assert_array_equal(material.K1c, toughness)
    np.testing.assert_allclose(material.Kprime, np.sqrt(32/np.pi)*toughness, rtol=1e-14)
    np.testing.assert_array_equal(material.SigmaO, stress)
    np.testing.assert_array_equal(material.Cprime, 2*carter)
    assert material.K1cFunc is material.SigmaOFunc is material.ClFunc is None
    assert not material.inv_with_heter_K1c and not material.anisotropic_K1c


def test_runner_cellwise_branch_never_mixes_array_toughness_with_callbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # A stress/CL callback would invoke upstream remesh and silently flatten
    # Kprime. Exercise the runner's actual construction, stopping before seed
    # initialization, so this guards the application against that regression.
    import geology
    import run

    mesh = SimpleNamespace(NumberOfElts=3, CenterCoor=np.array([[0., 0.], [1., 1.], [-1., -1.]]),
                           hx=1., hy=1., physDomainLimits=[-2., 2., -2., 2.])
    fields = {"toughness_pa_sqrt_m": np.array([0.6e6, 1.4e6, 0.85e6]),
              "stress_pa": np.array([32e6, 36e6, 33e6]),
              "carter_m_sqrt_s": np.array([0., 1e-6, 2e-6])}
    config = {"mesh": {}, "young_modulus_pa": 14.0625e9, "poisson_ratio": 0.25,
              "injection_depth_m": 2052., "injection_rate_m3_s": 0.02,
              "material_sampling": "cellwise", "geology": {"mode": "stress_toughness_2d"}}
    captured = {}

    class Provider:
        def __init__(self, *args):
            pass

        def assert_coverage(self, *args):
            pass

        def vector_fields(self, x, y):
            np.testing.assert_array_equal(x, mesh.CenterCoor[:, 0])
            np.testing.assert_array_equal(y, mesh.CenterCoor[:, 1])
            return fields

        def metadata(self):
            return {}

        def stress(self, *args):
            pytest.fail("A cellwise run must not invoke the stress callback")

        toughness = stress
        leakoff = stress

    def construct_material(*args, **kwargs):
        captured["kwargs"] = kwargs
        captured["material"] = MaterialProperties(*args, **kwargs)
        return captured["material"]

    class StopBeforeSeed(Exception):
        pass

    def stop_before_seed(*args, **kwargs):
        raise StopBeforeSeed

    monkeypatch.setattr(run, "read_config", lambda _: config)
    monkeypatch.setattr(run, "make_mesh", lambda _: mesh)
    monkeypatch.setattr(geology, "FrozenGeology", Provider)
    monkeypatch.setattr(run, "MaterialProperties", construct_material)
    monkeypatch.setattr(run, "InjectionProperties", stop_before_seed)
    (tmp_path/"config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(StopBeforeSeed):
        run._run_case(tmp_path/"config.json", tmp_path/"output")
    kwargs = captured["kwargs"]
    assert all(kwargs.get(key) is None for key in
               ("K1c_func", "confining_stress_func", "Carters_coef_func"))
    material = captured["material"]
    np.testing.assert_allclose(material.Kprime, np.sqrt(32/np.pi)*fields["toughness_pa_sqrt_m"], rtol=1e-14)
    assert np.ptp(material.Kprime) > 0
    np.testing.assert_array_equal(material.SigmaO, fields["stress_pa"])
    np.testing.assert_array_equal(material.Cprime, 2*fields["carter_m_sqrt_s"])
