"""Real stock material-refresh regression checks, without a fracture or PDE."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bootstrap import load_solver
from cellwise_material_adapter import KPRIME_FACTOR, install_cellwise_material_adapter

load_solver()
from pyfrac.solid.solid_prop import MaterialProperties


def _mesh(x, y):
    return SimpleNamespace(NumberOfElts=len(x), CenterCoor=np.column_stack((x, y)))


class Provider:
    def __init__(self):
        self.calls = []

    def vector_fields(self, x, y):
        self.calls.append((np.array(x, copy=True), np.array(y, copy=True)))
        if np.any(np.abs(x) > 5) or np.any(np.abs(y) > 5):
            raise ValueError("outside frozen provider coverage")
        return {"stress_pa": 30e6+1e5*x+2e5*y,
                "toughness_pa_sqrt_m": 0.6e6+2e4*x+1e4*y,
                "carter_m_sqrt_s": (x+2*y+15)*1e-7}


def _material(provider, mesh):
    fields = provider.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
    return MaterialProperties(mesh, 15e9, toughness=fields["toughness_pa_sqrt_m"],
                              confining_stress=fields["stress_pa"],
                              Carters_coef=fields["carter_m_sqrt_s"])


def _assert_provider_fields(material, provider, mesh):
    fields = provider.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
    np.testing.assert_array_equal(material.SigmaO, fields["stress_pa"])
    np.testing.assert_array_equal(material.K1c, fields["toughness_pa_sqrt_m"])
    np.testing.assert_array_equal(material.Kprime, KPRIME_FACTOR*fields["toughness_pa_sqrt_m"])
    np.testing.assert_array_equal(material.Cl, fields["carter_m_sqrt_s"])
    np.testing.assert_array_equal(material.Cprime, 2*fields["carter_m_sqrt_s"])
    assert material.K1cFunc is material.SigmaOFunc is material.ClFunc is None
    assert not material.inv_with_heter_K1c and not material.anisotropic_K1c


def test_unadapted_stock_refresh_reproduces_homogenization_and_stale_K1c() -> None:
    mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    provider = Provider()
    material = _material(provider, mesh)
    stress, K1c, Kprime, Cprime = [getattr(material, key).copy() for key in ("SigmaO", "K1c", "Kprime", "Cprime")]
    material.remesh(mesh)
    np.testing.assert_array_equal(material.SigmaO, np.full(3, stress[0]))
    np.testing.assert_array_equal(material.Kprime, np.full(3, Kprime[0]))
    np.testing.assert_array_equal(material.Cprime, np.full(3, Cprime[0]))
    np.testing.assert_array_equal(material.K1c, K1c)
    assert not np.array_equal(material.Kprime, KPRIME_FACTOR*material.K1c)


def test_repeated_same_mesh_refresh_preserves_fields_flags_return_and_restoration() -> None:
    mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    provider = Provider()
    material = _material(provider, mesh)
    adapter = install_cellwise_material_adapter(material, provider)
    try:
        for _ in range(3):
            assert material.remesh(mesh) is None
            _assert_provider_fields(material, provider, mesh)
        counts = adapter.report()["counts"]
        assert counts["refresh_attempts"] == counts["completed_refreshes"] == 3
        assert counts["stock_refresh_calls"] == 3 and counts["failed_refreshes"] == 0
        assert all(event["post_stock_field_audit"]["SigmaO"]["mismatched_cell_count"] == 2
                   for event in adapter.report()["events"])
        assert material.Eprime == 15e9
    finally:
        adapter.uninstall()
    assert "remesh" not in vars(material)
    assert material.remesh.__func__ is MaterialProperties.remesh


def test_new_mesh_and_checkpoint_return_rebuild_all_material_array_shapes() -> None:
    old_mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    new_mesh = _mesh([-2., -1., 0., 1., 2.], [2., 1., 0., -1., -2.])
    provider = Provider()
    material = _material(provider, old_mesh)
    adapter = install_cellwise_material_adapter(material, provider)
    try:
        material.remesh(new_mesh)
        _assert_provider_fields(material, provider, new_mesh)
        assert material.density.shape == (5,)
        material.remesh(old_mesh)
        _assert_provider_fields(material, provider, old_mesh)
        assert material.density.shape == (3,)
        assert adapter.report()["events"][0]["post_stock_field_audit"]["K1c"]["shape_matches_requested_mesh"] is False
    finally:
        adapter.uninstall()


def test_outside_provider_refresh_fails_before_stock_and_preserves_arrays() -> None:
    mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    provider = Provider()
    material = _material(provider, mesh)
    original_arrays = [getattr(material, key).copy() for key in ("SigmaO", "K1c", "Kprime", "Cl", "Cprime")]
    adapter = install_cellwise_material_adapter(material, provider)
    try:
        with pytest.raises(ValueError, match="outside frozen provider coverage"):
            material.remesh(_mesh([6., 7.], [0., 1.]))
        for key, expected in zip(("SigmaO", "K1c", "Kprime", "Cl", "Cprime"), original_arrays):
            np.testing.assert_array_equal(getattr(material, key), expected)
        assert adapter.report()["counts"]["failed_refreshes"] == 1
        assert adapter.report()["counts"]["stock_refresh_calls"] == 0
    finally:
        adapter.uninstall()


def test_callback_toughness_path_is_rejected_without_attaching_wrapper() -> None:
    mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    material = _material(Provider(), mesh)
    material.K1cFunc = lambda x, y, angle: 0.6e6
    with pytest.raises(ValueError, match="callbacks"):
        install_cellwise_material_adapter(material, Provider())
    assert "remesh" not in vars(material)


def test_preexisting_refresh_return_value_and_hook_are_preserved() -> None:
    mesh = _mesh([-1., 0., 1.], [0., 1., 2.])
    provider = Provider()
    material = _material(provider, mesh)
    original = material.remesh
    token = object()

    def existing_hook(requested_mesh):
        original(requested_mesh)
        return token

    material.remesh = existing_hook
    adapter = install_cellwise_material_adapter(material, provider)
    try:
        assert material.remesh(mesh) is token
        _assert_provider_fields(material, provider, mesh)
    finally:
        adapter.uninstall()
    assert material.remesh is existing_hook
