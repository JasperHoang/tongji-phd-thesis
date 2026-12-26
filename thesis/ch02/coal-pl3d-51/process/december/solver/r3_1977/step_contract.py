"""Exact dt/schedule and independent seed-to-candidate volume evidence only."""
from pathlib import Path
import csv,json,math
import numpy as np
from volume_schedule import pumped,rate_at


def scalar(value):
    a=np.asarray(value)
    if a.shape!=() or not np.isfinite(a).item():raise ValueError('One finite scalar total required')
    return float(a)


def scalar_contract(source,old,requested_dt,original_dt,rate):
    source=Path(source);cfg=json.loads((source/'config.json').read_text('utf-8-sig'))
    summary=json.loads((source/'results/summary.json').read_text('utf-8-sig'))
    with (source/'results/history.csv').open(encoding='utf-8-sig',newline='') as handle:history=list(csv.DictReader(handle))
    if len(history)!=572 or float(history[-1]['time_s'])!=old.time:raise ValueError('Exact independently verified572 history required')
    if original_dt!=old.timeStep_last or not math.isfinite(requested_dt) or requested_dt<=0:
        raise ValueError('Positive finite request and unchanged actual predecessor time step required')
    times=np.array([float(row['time_s']) for row in history])
    if np.any(np.diff(times)<=0):raise ValueError('History must be strictly increasing')
    seed=float(summary['seed_time_s']);seed_volume=float(summary['seed_volume_m3'])
    errors=[];schedule_errors=[]
    for row in history:
        actual_added=pumped(cfg,float(row['time_s']),seed)
        schedule_errors.append(abs(actual_added-float(row['pumped_since_seed_m3'])))
        total=float(row['volume_m3'])+float(row['leakoff_m3'])
        errors.append(abs(total-seed_volume-actual_added)/max(seed_volume+actual_added,1.e-15))
    if max(schedule_errors)>1.e-10 or max(errors)>1.e-6:raise ValueError('Original full history/schedule cumulative audit failed')
    old_volume=float(np.sum(old.w)*old.mesh.EltArea);old_leakoff=scalar(old.LkOffTotal)
    if (abs(old_volume-float(history[-1]['volume_m3']))>1.e-10
            or abs(old_leakoff-float(history[-1]['leakoff_m3']))>1.e-10):
        raise ValueError('Restored old fields differ from original accepted history')
    targets=np.unique(np.r_[cfg['snapshot_times_s'],cfg['final_time_s']]);future=targets[targets>old.time]
    if not future.size:raise ValueError('No original scheduled target remains')
    target=float(future[0]);expected_dt=min(requested_dt,target-old.time);end=old.time+expected_dt
    if any(old.time<float(row['start_time_s'])<=end for row in cfg['injection_schedule']):
        raise ValueError('This constant-rate diagnostic cannot cross an injection switch')
    if rate_at(cfg,old.time)!=rate or rate_at(cfg,end)!=rate:raise ValueError('Original rate changed across actual step')
    added_old=pumped(cfg,old.time,seed);added_end=pumped(cfg,end,seed);goal=float(cfg['target_added_volume_m3'])
    if added_end>goal+1.e-10:raise ValueError('Prospective step exceeds original total injection')
    return dict(original_captured_dt_s=original_dt,original_captured_dt_hex=float(original_dt).hex(),
        requested_dt_s=requested_dt,requested_dt_hex=float(requested_dt).hex(),requested_factor=requested_dt/original_dt,
        expected_scheduled_dt_s=expected_dt,expected_scheduled_dt_hex=float(expected_dt).hex(),
        old_time_s=old.time,expected_end_time_s=end,next_original_target_s=target,
        expected_original_scheduler_cap=expected_dt!=requested_dt,original_rate_m3_s=rate,
        seed_time_s=seed,seed_volume_m3=seed_volume,source_history_rows=len(history),
        maximum_source_history_cumulative_relative_error=max(errors),maximum_recorded_schedule_error_m3=max(schedule_errors),
        original_added_m3=added_old,prospective_added_m3=added_end,original_added_target_m3=goal,
        prospective_remaining_m3=goal-added_end,old_volume_m3=old_volume,old_cumulative_leakoff_m3=old_leakoff,
        no_frozen_F_width_pressure_or_velocity_scaling=True)


def inspect_cumulative(candidate,cfg,contract):
    """Extra audit from original seed/schedule, independent of the last old total."""
    area=float(candidate.mesh.EltArea)
    volume=float(np.sum(candidate.component_authority.w)*area)
    parent_volume=float(np.sum(candidate.w)*area)
    leakoff=scalar(candidate.LkOffTotal)
    injected=pumped(cfg,float(candidate.time),contract['seed_time_s'])
    expected=contract['seed_volume_m3']+injected
    relative=abs(volume+leakoff-expected)/max(abs(expected),1.e-15)
    checks=dict(finite_nonnegative_totals=all(math.isfinite(v) and v>=0 for v in (volume,leakoff,injected)),
        independent_seed_schedule_balance=relative<=1.e-6,
        original_total_injection_not_exceeded=injected<=contract['original_added_target_m3']+1.e-10,
        independent_component_and_parent_storage_agree=abs(volume-parent_volume)<=1.e-10,
        returned_original_endpoint=candidate.time==contract['expected_end_time_s'])
    return dict(passed=all(checks.values()),checks=checks,volume_m3=volume,leakoff_m3=leakoff,
        added_from_original_schedule_m3=injected,seed_volume_m3=contract['seed_volume_m3'],
        expected_total_m3=expected,independent_cumulative_relative_error=relative,
        threshold=1.e-6,original_nine_unchanged=True,accepted_steps=0)

def prepare_contract(source,old,requested_dt,original_dt,rate,manifest_sha256,*,tail_config,expected_history_rows,maximum_requested_dt):
    source=Path(source)
    if not hasattr(old,'component_authority'):
        assert expected_history_rows==572 and requested_dt==min(maximum_requested_dt,tail_config['final_time_s']-old.time)
        assert json.loads((source/'config.json').read_text('utf-8-sig'))==tail_config
        import hashlib
        s=source/'source_sha256.json'
        assert hashlib.sha256(s.read_bytes()).hexdigest()==manifest_sha256
        assert all(hashlib.sha256((source/f).read_bytes()).hexdigest()==h for f,h in json.loads(s.read_text('utf8')).items())
        return scalar_contract(source,old,requested_dt,original_dt,rate)
    from make_branch import R
    from load_saved_input import module
    import sys
    dep=sys.modules.get('original_split_contract') or module('original_split_contract',R/'code/step_contract.py')
    return dep.prepare_contract(source,old,requested_dt,original_dt,rate,manifest_sha256,tail_config=tail_config,expected_history_rows=expected_history_rows,maximum_requested_dt=maximum_requested_dt)

