"""Declared extension of the unchanged full delivery verifier for supply modes."""
from pathlib import Path
import verify_delivery as original
import supply_audit
import ordered_audit
import ssd_audit

AUDITORS={m.MODE:m for m in (supply_audit,ordered_audit,ssd_audit)}
LEGACY_IDENTITY=original.audit_solver_identity


def audit_solver_identity(run,entry,identity,audit,scope):
    mode=identity.get('mode')
    if mode not in AUDITORS:
        return LEGACY_IDENTITY(run,entry,identity,audit,scope)
    audit.check(identity.get('front_scheme')=='implicit'
                and identity.get('physical_parameters_changed') is True
                and identity.get('layer_Carter_coefficients_changed') is False
                and identity.get('user_authorized_supply_and_pressure_constraints') is True
                and identity.get('source_project_mutated') is False,
                scope,'solver:declared_user_authorized_supply_constraints')
    settings=entry.get('declared_retry_settings',{})
    audit.check(settings.get('maxReattempts')==24 and settings.get('reAttemptFactor')==.8,
                scope,'solver:explicit_retry_settings')
    module=AUDITORS[mode]
    evidence=module.identity(run,audit,scope)
    evidence.update(module.accepted_pressure(run,audit,scope))
    evidence.update(module.accepted_supply(run,audit,scope))
    path=run/'actual_retry_settings.json'
    controls=module.read(path)
    audit.check(controls.get('actual_child_controls_observed') is True
                and controls.get('observed_advance_calls',0)>0,
                scope,'solver:supply_real_child_controls_observed')
    for moment in ('first_call','last_call'):
        row=controls.get(moment,{})
        audit.check(row.get('actual_maxReattempts')==24 and row.get('actual_reAttemptFactor')==.8,
                    scope,'solver:supply_retry:'+moment)
    audit.check(controls.get('original_method_called_unchanged') is True
                and all(controls.get(k) is False for k in ('guard_changed','scheduler_changed',
                    'pressure_or_width_tolerance_changed','stock_rollback_counters_changed')),
                scope,'solver:supply_native_controller_and_tolerances_unchanged')
    return {'mode':mode,'supply_evidence':evidence,'actual_controls':controls}


def main():
    original.audit_solver_identity=audit_solver_identity
    return original.main()


if __name__=='__main__':
    raise SystemExit(main())
