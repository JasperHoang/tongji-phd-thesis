"""Fixed-grid audit and stock retry hook regressions; no PDE is solved."""
from __future__ import annotations

import json
import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from front_state_consistency import (
    FrontStateGuard,
    RETRY_STATUS,
    audit_front_transition,
    install_front_state_guard,
)


def _state(*, width=None, crack=(0, 1), closed=(1,), time=5.0):
    mesh = SimpleNamespace(NumberOfElts=4, nx=2, ny=2, hx=1.0, hy=1.0,
                           EltArea=1.0, CenterCoor=np.array([[0., 0.], [1., 0.],
                                                          [0., 1.], [1., 1.]]))
    return SimpleNamespace(mesh=mesh,
                           w=np.array([1e-3, 0., 0., 0.] if width is None else width),
                           EltCrack=np.array(crack, dtype=int),
                           closed=np.array(closed, dtype=int), time=time)


def test_baseline_growth_and_reopening_preserve_footprint_without_modification() -> None:
    previous = _state()
    candidate = _state(width=[1e-3, 2e-4, 1e-4, 0.], crack=(0, 1, 2), closed=(), time=6.)
    arrays = [array.copy() for array in (candidate.w, candidate.EltCrack, candidate.closed)]
    audit = audit_front_transition(previous, candidate)
    assert audit["passed"] and all(audit["checks"].values())
    for array, expected in zip((candidate.w, candidate.EltCrack, candidate.closed), arrays):
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("width,closed,failed_check", [
    ([1e-3, 1e-15, 0., 0.], (), "no_lost_nonzero_storage_cells"),
    ([1e-3, 0., 0., 0.], (1,), "no_lost_closed_footprint_cells"),
])
def test_lost_stored_or_closed_cell_is_rejected(width, closed, failed_check: str) -> None:
    # Even an old stored opening below the outside-residue tolerance is
    # protected. A zero-width closed cell cannot silently leave the footprint.
    previous = _state(width=width, closed=closed)
    candidate = _state(width=[1e-3, 0., 0., 0.], crack=(0,), closed=(), time=6.)
    guard = FrontStateGuard()
    assert guard.wrap_attempt(lambda *args, **kwargs: (1, candidate))(
        previous, None, None, None, None, None, None, 1.) == (RETRY_STATUS, None)
    assert guard.report()["failed_check_counts"][failed_check] == 1
    assert not guard.rejections[0]["audit"]["passed"]


@pytest.mark.parametrize("width,closed,failed_check", [
    ([1e-3, 0., 1e-4, 2e-10], (1,), "candidate_no_opening_outside_crack"),
    ([1e-3, 0., 1e-4, 0.], (1, 3), "candidate_closed_inside_crack"),
])
def test_candidate_nonactive_opening_or_closed_id_is_rejected(width, closed, failed_check: str) -> None:
    candidate = _state(width=width, crack=(0, 1, 2), closed=closed, time=6.)
    guard = FrontStateGuard()
    result = guard.wrap_attempt(lambda *args, **kwargs: (1, candidate))(_state(), timeStep=1.)
    assert result == (RETRY_STATUS, None)
    assert guard.report()["failed_check_counts"][failed_check] == 1
    assert guard.rejections[0]["audit"]["candidate_nonactive_cells"][0]["cell_id"] == 3


def test_valid_success_preserves_original_tuple_identity() -> None:
    candidate = _state(crack=(0, 1, 2), time=6.)
    original_result = (1, candidate)
    guard = FrontStateGuard()
    result = guard.wrap_attempt(lambda *args, **kwargs: original_result)(_state(), timeStep=1.)
    assert result is original_result
    assert guard.report()["counts"]["accepted_candidates"] == 1
    assert guard.report()["counts"]["rejected_candidates"] == 0


def test_original_failure_preserves_tuple_identity_and_status() -> None:
    original_result = (12, _state())
    guard = FrontStateGuard()
    result = guard.wrap_attempt(lambda *args, **kwargs: original_result)(_state(), timeStep=1.)
    assert result is original_result
    assert guard.report()["counts"]["upstream_non_success_returns"] == 1
    assert guard.report()["counts"]["successful_candidates"] == 0


def test_real_controller_retries_guard_rejection_and_restores_original_hook(monkeypatch) -> None:
    from bootstrap import load_solver

    load_solver()
    import pyfrac.controller as controller_module

    attempted_steps = []
    valid_candidate = _state(crack=(0, 1, 2), time=5.8)

    def fake_attempt(previous, C, boundary, solid, fluid, simulation, injection, dt, performance):
        attempted_steps.append(dt)
        if len(attempted_steps) == 1:
            return 1, _state(crack=(0,), closed=(), time=previous.time+dt)
        return 1, valid_candidate

    monkeypatch.setattr(controller_module, "attempt_time_step", fake_attempt)
    simulation = SimpleNamespace(maxReattempts=8, reAttemptFactor=0.8, finalTime=100.,
                                 frontAdvancing="explicit", projMethod="LS_continousfront")
    controller = SimpleNamespace(sim_prop=simulation, Boundary=None, solid_prop=None,
                                 fluid_prop=None, injection_prop=None,
                                 errorMessages=controller_module.Controller.errorMessages)
    guard = install_front_state_guard()
    try:
        status, result = controller_module.Controller.advance_time_step(controller, _state(), None, 1.)
        assert status == 1 and result is valid_candidate
        np.testing.assert_allclose(attempted_steps, [1., 0.8], rtol=0, atol=0)
        assert simulation.projMethod == "LS_continousfront"
        assert simulation.frontAdvancing == "explicit"
        assert guard.report()["counts"]["attempt_calls"] == 2
        assert guard.report()["counts"]["rejected_candidates"] == 1
        assert guard.report()["counts"]["accepted_candidates"] == 1
    finally:
        guard.uninstall()
    assert controller_module.attempt_time_step is fake_attempt


def test_evidence_export_retains_rejected_cells_and_stock_status(tmp_path: Path) -> None:
    guard = FrontStateGuard()
    candidate = _state(crack=(0,), closed=(), time=6.)
    guard.wrap_attempt(lambda *args, **kwargs: (1, candidate))(_state(), timeStep=1.)
    output = tmp_path/"front_state_audit.json"
    guard.export(output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["counts"]["rejected_candidates"] == 1
    assert report["rejections"][0]["returned_stock_status"] == RETRY_STATUS
    assert report["rejections"][0]["audit"]["lost_closed_cells"][0]["cell_id"] == 1
    assert report["rejections"][0]["time_step_s"] == 1.


@pytest.mark.parametrize("keyword_call", [False, True])
@pytest.mark.parametrize("outcome", ["status6", "guard_rejection", "valid_success", "exception"])
def test_attempt_isolates_input_mutations_and_preserves_result_identity(keyword_call, outcome) -> None:
    previous = _state()
    previous.EltTip = np.array([1])
    previous.pNet = np.array([3., 4., 0., 0.])
    expected = copy.deepcopy(previous)
    material = object()
    seen = []
    returned = []

    def mutating_attempt(*args, **kwargs):
        attempted = args[0] if args else kwargs["Frac"]
        seen.append(attempted)
        assert attempted is not previous
        assert (args[3] if args else kwargs["mat_properties"]) is material
        np.testing.assert_array_equal(attempted.w, expected.w)
        np.testing.assert_array_equal(attempted.closed, expected.closed)
        # Actual stock mutation families: closed replacement, old tip edits,
        # and arbitrary nested data writes must all stay in this attempt.
        attempted.closed = np.array([], dtype=int)
        attempted.EltTip[0] = 0
        attempted.mesh.CenterCoor[0, 0] = 99.
        attempted.pNet[0] = -5.
        if outcome == "exception":
            raise RuntimeError("attempt failed")
        candidate = _state(crack=(0,) if outcome == "guard_rejection" else (0, 1, 2),
                           closed=(), time=6.)
        result = (6 if outcome == "status6" else 1, candidate)
        returned.append(result)
        return result

    guard = FrontStateGuard()
    wrapped = guard.wrap_attempt(mutating_attempt)
    arguments = dict(Frac=previous, C=None, Boundary=None, mat_properties=material,
                     fluid_properties=None, sim_properties=None, inj_properties=None,
                     timeStep=1., perfNode=None)

    def call():
        return wrapped(**arguments) if keyword_call else wrapped(
            previous, None, None, material, None, None, None, 1., None)

    for _ in range(2):
        if outcome == "exception":
            with pytest.raises(RuntimeError, match="attempt failed"):
                call()
        else:
            result = call()
            if outcome == "guard_rejection":
                assert result == (RETRY_STATUS, None)
            else:
                assert result is returned[-1] and result[1] is returned[-1][1]
        for key in ("w", "closed", "EltTip", "pNet"):
            np.testing.assert_array_equal(getattr(previous, key), getattr(expected, key))
        np.testing.assert_array_equal(previous.mesh.CenterCoor, expected.mesh.CenterCoor)
        assert previous.time == expected.time
    assert seen[0] is not seen[1]
    assert guard.report()["counts"]["isolated_attempt_inputs"] == 2


def _stock_same_footprint_fixture(monkeypatch):
    """Execute the real stock update through its input.closed mutation.

    Only the expensive EHL solve is replaced with deterministic width/pressure;
    no PDE is solved and no stock mutation/update code is substituted.
    """
    from bootstrap import load_solver

    load_solver()
    module = importlib.import_module("pyfrac.time_step.ts_implicit_front.inj_same_footprint")
    previous = _state()
    previous.EltTip = np.array([1], dtype=int)
    previous.EltChannel = np.array([0], dtype=int)
    previous.InCrack = np.array([1, 1, 0, 0], dtype=int)
    previous.FillF = np.ones(4)
    previous.pFluid = np.full(4, 31e6)
    previous.pNet = np.full(4, 1e6)
    previous.LkOffTotal = 0.
    previous.injectedVol = 1.
    previous.fronts_dictionary = {"number_of_fronts": 1}
    simulation = SimpleNamespace(maxElementIn=100, meshReductionPossible=False,
                                 doublefracture=False, projMethod="LS_continousfront",
                                 saveFluidFlux=False, saveFluidVel=False, saveReynNumb=False,
                                 saveFluidFluxAsVector=False, saveFluidVelAsVector=False)
    material = SimpleNamespace(Cprime=np.zeros(4), porePressure=0., SigmaO=np.full(4, 30e6))
    fluid = SimpleNamespace(turbulence=False)
    solved_width = np.array([1e-3, 2e-4, 0., 0.])
    solved_closed = np.array([0], dtype=int)
    monkeypatch.setattr(module, "solve_width_pressure", lambda *args, **kwargs: (
        solved_width.copy(), np.full(4, 31e6), (None, solved_closed.copy(), False)))
    return module, previous, material, fluid, simulation, solved_closed


@pytest.mark.parametrize("outcome", ["status6", "guard_rejection", "valid_success"])
def test_real_stock_same_footprint_closed_mutation_is_attempt_local(monkeypatch, outcome) -> None:
    module, previous, material, fluid, simulation, solved_closed = _stock_same_footprint_fixture(monkeypatch)
    # Prove the original routine really has the old-input mutation at this pin.
    direct_input = copy.deepcopy(previous)
    status, direct_candidate = module.injection_same_footprint(
        direct_input, None, None, 1., np.array([.01, 0., 0., 0.]),
        material, fluid, None, simulation)
    assert status == 1 and direct_candidate is not direct_input
    np.testing.assert_array_equal(direct_input.closed, solved_closed)
    assert not np.array_equal(direct_input.closed, previous.closed)
    original = copy.deepcopy(previous)
    returned = []

    def full_attempt(Frac, C, Boundary, mat_properties, fluid_properties,
                     sim_properties, inj_properties, timeStep, perfNode=None):
        same_status, candidate = module.injection_same_footprint(
            Frac, C, Boundary, timeStep, np.array([.01, 0., 0., 0.]),
            mat_properties, fluid_properties, inj_properties, sim_properties)
        assert same_status == 1
        np.testing.assert_array_equal(Frac.closed, solved_closed)
        if outcome == "status6":
            # The extended-front stage can fail after the same-footprint update.
            result = (6, None)
        else:
            if outcome == "guard_rejection":
                candidate.EltCrack = np.array([0], dtype=int)
            result = (1, candidate)
        returned.append(result)
        return result

    guard = FrontStateGuard()
    result = guard.wrap_attempt(full_attempt)(
        Frac=previous, C=None, Boundary=None, mat_properties=material,
        fluid_properties=fluid, sim_properties=simulation, inj_properties=None,
        timeStep=1., perfNode=None)
    np.testing.assert_array_equal(previous.closed, original.closed)
    np.testing.assert_array_equal(previous.w, original.w)
    np.testing.assert_array_equal(previous.EltTip, original.EltTip)
    assert previous.time == original.time and previous.injectedVol == original.injectedVol
    if outcome == "guard_rejection":
        assert result == (RETRY_STATUS, None)
    else:
        assert result is returned[0]
        if outcome == "valid_success":
            assert result[1].time == original.time+1.
            np.testing.assert_array_equal(result[1].closed, solved_closed)
    assert guard.report()["counts"]["isolated_attempt_inputs"] == 1
