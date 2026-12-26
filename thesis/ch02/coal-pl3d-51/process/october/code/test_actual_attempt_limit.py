"""Meaningful boundary and retry tests for the isolated actual-time limiter."""
from types import SimpleNamespace

import pytest

from actual_attempt_limit import ActualAttemptLimit


@pytest.mark.parametrize("start", [90., 60.])
def test_every_native_retry_including_growth_is_limited(start):
    seen = []
    returned = []
    old = SimpleNamespace(time=start)

    def solver(*args):
        dt = args[7]
        seen.append(dt)
        result = (3, None)
        returned.append(result)
        return result

    limiter = ActualAttemptLimit(.25)
    wrapped = limiter.wrap(solver)
    for index in range(24):
        # Exact retry sequence in the pinned native Controller.advance_time_step.
        dt = .25 * (.8 ** index if index < 12 else (1 / .8) ** (index + 1 - 12))
        result = wrapped(old, None, None, None, None, None, None, dt)
        assert result is returned[-1]
    assert max(seen) == .25
    assert max(event["native_proposed_dt_s"] for event in limiter.events) > 3.6
    assert seen[:12] == [.25 * .8 ** i for i in range(12)]
    assert seen[12:] == [.25] * 12


def test_scheduled_endpoint_after_checkpoint_rollback_and_exact_identity():
    old = SimpleNamespace(time=119.9)
    result = None

    def scheduler(**kwargs):
        nonlocal result
        dt = min(kwargs["timeStep"], 120. - kwargs["Frac"].time)
        result = (1, SimpleNamespace(time=kwargs["Frac"].time + dt))
        return result

    limiter = ActualAttemptLimit(.25)
    wrapped = limiter.wrap(scheduler)
    assert wrapped(Frac=old, timeStep=3.) is result
    assert result[1].time == 120.
    old.time = 89.5
    assert wrapped(Frac=old, timeStep=3.) is result
    assert result[1].time == 89.75


def test_original_error_preserved_and_input_dictionary_unchanged():
    failure = ValueError("original failure")
    kwargs = {"Frac": SimpleNamespace(time=90.), "timeStep": 4.}

    def solver(**given):
        assert given["timeStep"] == .25
        raise failure

    with pytest.raises(ValueError) as raised:
        ActualAttemptLimit(.25).wrap(solver)(**kwargs)
    assert raised.value is failure
    assert kwargs["timeStep"] == 4.


@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_invalid_limit_rejected(value):
    with pytest.raises(ValueError):
        ActualAttemptLimit(value)


def test_foreign_hook_not_silently_replaced():
    original = lambda *a, **k: (3, None)
    module = SimpleNamespace(attempt_time_step=original)
    limiter = ActualAttemptLimit(.25).install(module)
    foreign = lambda *a, **k: (5, None)
    module.attempt_time_step = foreign
    with pytest.raises(RuntimeError):
        limiter.uninstall()
    assert module.attempt_time_step is foreign


def test_normal_uninstall_restores_exact_original_function():
    original = lambda *a, **k: (3, None)
    module = SimpleNamespace(attempt_time_step=original)
    limiter = ActualAttemptLimit(.25).install(module)
    limiter.uninstall()
    assert module.attempt_time_step is original
