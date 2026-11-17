"""Regression checks for fracture-ID ordering and asymmetric domains; no PDE."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mesh_config import boundary_clear, make_mesh
from validate_results import m_seed_reference, seed_traction_r0
from pyfrac.HF_reference_solutions import M_vertex_solution


def test_seed_traction_is_invariant_to_crack_and_tip_id_order() -> None:
    # EltCrack is channel+tip, not sorted cell IDs. Pressure must stay attached
    # to each cell when the upstream lists and FillF order are permuted.
    x, y = np.meshgrid([-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0])
    mesh = SimpleNamespace(CenterCoor=np.column_stack((x.ravel(), y.ravel())),
                           hx=2.0, hy=1.0, NumberOfElts=9)
    width = np.arange(1, 10, dtype=float)*1e-4
    ordered = np.array([1, 3, 4, 5, 7])
    tip = np.array([1, 7])
    fill = np.array([0.35, 0.85])
    expected = seed_traction_r0(mesh, 15e9, width, ordered, tip, fill)
    unsorted = np.array([4, 3, 5, 7, 1])
    actual = seed_traction_r0(mesh, 15e9, width, unsorted, tip[::-1], fill[::-1])
    expected_by_id = dict(zip(ordered, expected))
    np.testing.assert_allclose(actual, [expected_by_id[cell] for cell in unsorted], rtol=1e-14)


def test_seed_traction_rejects_tip_outside_footprint() -> None:
    mesh = SimpleNamespace(NumberOfElts=9)
    with pytest.raises(ValueError, match="outside the fractured footprint"):
        seed_traction_r0(mesh, 15e9, np.ones(9), np.array([4, 3, 5]),
                         np.array([7]), np.array([0.5]))


def test_asymmetric_domain_preserves_origin_and_accepts_upper_interior() -> None:
    mesh = make_mesh({"x_bounds_m": [-6.0, 6.0], "y_bounds_m": [-4.0, 12.0],
                      "nx": 7, "ny": 9})
    np.testing.assert_allclose(mesh.domainLimits, [-4.0, 12.0, -6.0, 6.0])
    assert np.any(np.all(mesh.CenterCoor == [0.0, 0.0], axis=1))
    # y=9 is beyond the old symmetric half-height interpretation (8), but is
    # safely inside the actual upper boundary's one-spacing margin (10).
    assert boundary_clear(np.array([[-1.0, 9.0, 1.0, 9.0]]), mesh)
    assert not boundary_clear(np.array([[-1.0, 10.0, 1.0, 10.0]]), mesh)
    assert not boundary_clear(np.array([[-1.0, -2.0, 1.0, -2.0]]), mesh)


def test_M_seed_reference_uses_snapped_source_at_radius_boundary() -> None:
    # This y grid puts the nominal origin at +1.776e-15 m. A center exactly
    # one radius below it changes its near-zero analytical opening if the
    # initializer's located source is replaced with ideal [0, 0].
    mesh = make_mesh({"x_bounds_m": [-6.0, 6.0], "y_bounds_m": [-24.0, 52.0],
                      "nx": 11, "ny": 191})
    config = {"injection_rate_m3_s": 0.02, "viscosity_pa_s": 0.03, "initial_radius_m": 4.0}
    _, width, source = m_seed_reference(mesh, 15e9, config)
    center = mesh.CenterCoor[np.argmin(np.linalg.norm(mesh.CenterCoor, axis=1))]
    assert center[1] != 0 and abs(center[1]) < 1e-12
    np.testing.assert_array_equal(source, center)
    expected = M_vertex_solution(15e9, 0.02, 0.36, mesh, inj_point=center,
                                 R=4.0, required="110100")[3]
    nominal = M_vertex_solution(15e9, 0.02, 0.36, mesh, inj_point=np.array([0., 0.]),
                                R=4.0, required="110100")[3]
    np.testing.assert_array_equal(width, expected)
    assert not np.allclose(nominal, expected, rtol=1e-13, atol=1e-15)
