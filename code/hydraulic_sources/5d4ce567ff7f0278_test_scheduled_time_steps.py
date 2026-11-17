"""Actual controller retries with a substituted PDE, never a simulation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bootstrap import load_solver
from front_state_consistency import install_front_state_guard
from scheduled_time_steps import ScheduledTimeSteps, install_scheduled_time_steps

load_solver()
import pyfrac.controller as controller_module


def _arguments(previous, dt):
    return (previous, None, None, None, None, None, None, dt, None)


def test_smaller_adaptive_dt_and_original_success_tuple_are_unchanged() -> None:
    old = SimpleNamespace(time=149.)
    dt = np.float64(0.125)
    result = (1, SimpleNamespace(time=149.125))
    seen = []

    def original(*args):
        seen.append(args)
        return result

    scheduler = ScheduledTimeSteps([150.], 300.)
    assert scheduler.wrap_attempt(original)(*_arguments(old, dt)) is result
    assert seen[0][7] is dt and old.time == 149.
    assert scheduler.report()["counts"]["capped_attempt_calls"] == 0


@pytest.mark.parametrize("keyword_call", [False, True])
def test_positional_and_keyword_dt_are_capped_without_state_time_edit(keyword_call: bool) -> None:
    old = SimpleNamespace(time=149.)
    result = (1, SimpleNamespace(time=150.))
    seen = []

    def original(*args, **kwargs):
        seen.append(args[7] if len(args) > 7 else kwargs["timeStep"])
        return result

    scheduler = ScheduledTimeSteps([150.], 300.)
    attempt = scheduler.wrap_attempt(original)
    if keyword_call:
        actual = attempt(Frac=old, C=None, Boundary=None, mat_properties=None,
                         fluid_properties=None, sim_properties=None, inj_properties=None,
                         timeStep=4., perfNode=None)
    else:
        actual = attempt(*_arguments(old, 4.))
    assert actual is result and seen == [1.] and old.time == 149.
    assert scheduler.report()["cap_events"][0]["target_time_s"] == 150.


def test_rollback_reencounters_target_without_a_consumed_target_cursor() -> None:
    seen = []

    def original(*args):
        seen.append((args[0].time, args[7]))
        return 1, SimpleNamespace(time=args[0].time+args[7])

    scheduler = ScheduledTimeSteps([150.], 300.)
    attempt = scheduler.wrap_attempt(original)
    assert attempt(*_arguments(SimpleNamespace(time=149.), 4.))[1].time == 150.
    assert attempt(*_arguments(SimpleNamespace(time=148.), 4.))[1].time == 150.
    assert seen == [(149., 1.), (148., 2.)]


@pytest.mark.parametrize("old_time,target,final", [(149., 150., 300.), (99., 100., 100.)])
def test_real_controller_larger_retry_still_solves_exact_target(monkeypatch, old_time, target, final) -> None:
    seen = []

    def substituted_pde(previous, C, boundary, solid, fluid, sim, injection, dt, performance):
        seen.append(dt)
        if len(seen) < 5:
            return 3, None
        return 1, SimpleNamespace(time=previous.time+dt)

    monkeypatch.setattr(controller_module, "attempt_time_step", substituted_pde)
    sim = SimpleNamespace(maxReattempts=8, reAttemptFactor=0.8, finalTime=final,
                          frontAdvancing="explicit", projMethod="LS_continousfront")
    controller = SimpleNamespace(sim_prop=sim, Boundary=None, solid_prop=None,
                                 fluid_prop=None, injection_prop=None,
                                 errorMessages=controller_module.Controller.errorMessages)
    scheduler = install_scheduled_time_steps([target], final)
    try:
        status, result = controller_module.Controller.advance_time_step(
            controller, SimpleNamespace(time=old_time), None, 1.)
        assert status == 1 and result.time == target
        np.testing.assert_allclose(seen, [1., 0.8, 0.64, 0.512, 1.], rtol=1e-15, atol=0)
        assert scheduler.report()["counts"]["capped_attempt_calls"] == 1
        assert scheduler.report()["cap_events"][0]["proposed_time_step_s"] == 1.25
        # This stock attribute is only assigned, never read in physical code.
        assert controller.attmptedTimeStep == 1.25
    finally:
        scheduler.uninstall()
    assert controller_module.attempt_time_step is substituted_pde


def test_capped_attempt_is_still_audited_by_guard_and_hooks_restore_in_reverse_order(monkeypatch) -> None:
    mesh = SimpleNamespace(NumberOfElts=3, nx=3, ny=1, hx=1., hy=1., EltArea=1.,
                           CenterCoor=np.array([[-1., 0.], [0., 0.], [1., 0.]]))
    old = SimpleNamespace(time=148., mesh=mesh, w=np.array([1e-3, 0., 0.]),
                          EltCrack=np.array([0, 1]), closed=np.array([], dtype=int))
    seen = []

    def substituted_pde(*args):
        seen.append(args[7])
        return 1, SimpleNamespace(time=old.time+args[7], mesh=mesh, w=old.w.copy(),
                                  EltCrack=np.array([1]), closed=np.array([], dtype=int))

    monkeypatch.setattr(controller_module, "attempt_time_step", substituted_pde)
    guard = install_front_state_guard()
    scheduler = install_scheduled_time_steps([150.], 300.)
    try:
        assert controller_module.attempt_time_step(*_arguments(old, 4.)) == (3, None)
        assert seen == [2.]
        assert guard.report()["counts"]["rejected_candidates"] == 1
        assert guard.report()["rejections"][0]["time_step_s"] == 2.
        assert not guard.report()["rejections"][0]["audit"]["checks"]["no_lost_nonzero_storage_cells"]
    finally:
        scheduler.uninstall()
        guard.uninstall()
    assert controller_module.attempt_time_step is substituted_pde


def test_wrapped_failure_tuple_identity_and_status_are_unchanged() -> None:
    result = (6, None)
    scheduler = ScheduledTimeSteps([150.], 300.)
    actual = scheduler.wrap_attempt(lambda *args: result)(*_arguments(SimpleNamespace(time=149.), 4.))
    assert actual is result
    assert scheduler.report()["cap_events"][0]["wrapped_return_status"] == "6"
