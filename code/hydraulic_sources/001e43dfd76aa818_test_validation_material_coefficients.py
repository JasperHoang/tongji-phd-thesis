"""Catch solver-coefficient drift hidden by unchanged exported KIC/CL."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from validate_results import cellwise_solver_export_status, geology_state_checks


class Provider:
    def vector_fields(self, x, y):
        return {"stress_pa": np.array([30e6, 32e6, 31e6]),
                "toughness_pa_sqrt_m": np.array([0.6e6, 1.4e6, 0.85e6]),
                "carter_m_sqrt_s": np.array([0., 1e-6, 2e-6])}


def _state(*, actual_coefficients=True):
    provider = Provider()
    mesh = SimpleNamespace(NumberOfElts=3, CenterCoor=np.array([[-1., 0.], [0., 1.], [1., 2.]]))
    fields = provider.vector_fields(None, None)
    state = {**fields, "active": np.array([True, False, True]),
             "net_pressure_pa": np.array([1e6, 0., 1.2e6])}
    state["fluid_pressure_pa"] = state["stress_pa"]+state["net_pressure_pa"]
    if actual_coefficients:
        state.update(solver_kprime_pa_sqrt_m=np.sqrt(32/np.pi)*fields["toughness_pa_sqrt_m"],
                     solver_kprime_from_function=np.array(False),
                     solver_cprime_m_sqrt_s=2*fields["carter_m_sqrt_s"])
    return state, mesh, provider


def test_cellwise_actual_coefficients_match_independent_source() -> None:
    state, mesh, provider = _state()
    checks = geology_state_checks(state, mesh, provider, cellwise=True)
    assert all(checks.values())
    assert checks["solver_cellwise_kprime_matches_frozen_source"]
    assert checks["solver_cellwise_cprime_matches_frozen_source"]
    assert checks["solver_cellwise_kprime_function_disabled"]
    assert cellwise_solver_export_status(state)["actual_coefficients_checked"]


@pytest.mark.parametrize("field,failed_check", [
    ("solver_kprime_pa_sqrt_m", "solver_cellwise_kprime_matches_frozen_source"),
    ("solver_cprime_m_sqrt_s", "solver_cellwise_cprime_matches_frozen_source"),
    ("solver_kprime_from_function", "solver_cellwise_kprime_function_disabled"),
])
def test_actual_solver_drift_fails_even_when_KIC_and_CL_exports_match(field, failed_check: str) -> None:
    state, mesh, provider = _state()
    if field.endswith("from_function"):
        state[field] = np.array(True)
    else:
        state[field][:] = state[field][0]
    checks = geology_state_checks(state, mesh, provider, cellwise=True)
    assert not checks[failed_check]
    assert checks["frozen_toughness_matches_source"]
    assert checks["frozen_leakoff_matches_source"]


def test_legacy_missing_coefficients_keep_original_checks_and_explicit_scope() -> None:
    state, mesh, provider = _state(actual_coefficients=False)
    original = geology_state_checks(state, mesh, provider)
    legacy = geology_state_checks(state, mesh, provider, cellwise=True)
    assert legacy == original and all(legacy.values())
    assert not any(key.startswith("solver_cellwise") for key in legacy)
    status = cellwise_solver_export_status(state)
    assert not status["actual_coefficients_exported"]
    assert not status["actual_coefficients_checked"]
    assert "未验证" in status["scope"]
    assert len(status["missing_fields"]) == 3


def test_partial_new_export_does_not_silently_downgrade_to_legacy() -> None:
    state, mesh, provider = _state()
    del state["solver_cprime_m_sqrt_s"]
    with pytest.raises(ValueError, match="partial.*solver_cprime_m_sqrt_s"):
        geology_state_checks(state, mesh, provider, cellwise=True)
