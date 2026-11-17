"""Exact integration of explicitly recorded post-seed injection schedules."""
from __future__ import annotations
import math

def pumped(config: dict, time_s: float, seed_time_s: float) -> float:
    """Added fluid since the unchanged original seed, excluding seed volume."""
    if time_s < seed_time_s - 1.e-9:
        raise ValueError('Time precedes original seed')
    schedule = config.get('injection_schedule', [
        {'start_time_s': seed_time_s, 'rate_m3_s': config['injection_rate_m3_s']}])
    if not schedule or abs(schedule[0]['start_time_s']-seed_time_s) > 1.e-9:
        raise ValueError('Schedule must begin at original seed')
    total = 0.
    last = None
    for i, item in enumerate(schedule):
        start, rate = float(item['start_time_s']), float(item['rate_m3_s'])
        if not math.isfinite(start) or not math.isfinite(rate) or rate <= 0 or (last is not None and start <= last):
            raise ValueError('Invalid ordered positive-rate schedule')
        end = float(schedule[i+1]['start_time_s']) if i+1 < len(schedule) else time_s
        total += rate * max(0., min(time_s, end)-max(seed_time_s, start))
        last = start
    return total

def rate_at(config: dict, time_s: float) -> float:
    rate = float(config['injection_rate_m3_s'])
    for item in config.get('injection_schedule', []):
        if time_s >= item['start_time_s'] - 1.e-12:
            rate = float(item['rate_m3_s'])
    return rate

def schedule_from_checkpoint(config: dict, seed: float, checkpoint: float,
                             target_volume: float = 3.6) -> tuple[dict, float]:
    import copy
    result = copy.deepcopy(config)
    elapsed = checkpoint - seed
    if elapsed <= 0 or config.get('injection_schedule'):
        raise ValueError('Initial switch requires the actual unchanged 1.8 m3/min history')
    if abs(config['injection_rate_m3_s'] - .03) > 1.e-12:
        raise ValueError('Original rate differs from 1.8 m3/min')
    rate = .06 if abs(elapsed-60.) < abs(elapsed-90.) else .04
    already = pumped(config, checkpoint, seed)
    if already >= target_volume - 1.e-10:
        raise ValueError('Checkpoint already meets the requested fluid volume')
    final = checkpoint + (target_volume-already)/rate
    result.update(injection_schedule=[{'start_time_s': seed, 'rate_m3_s': .03},
                                      {'start_time_s': checkpoint, 'rate_m3_s': rate}],
                  continuation_rate_m3_s=rate, target_added_volume_m3=target_volume,
                  switch_time_s=checkpoint, switch_elapsed_s=elapsed,
                  added_volume_before_switch_m3=already,
                  original_seed_time_s=seed,
                  final_time_s=final)
    result['snapshot_times_s'] = sorted(set([t for t in config['snapshot_times_s']
                                           if t < final-1.e-8] + [final]))
    if abs(pumped(result, final, seed)-target_volume) > 1.e-12:
        raise ValueError('Schedule does not conserve the target injected volume')
    return result, final

def install_measure(native):
    original = native.measure
    def measure(fr, initial_volume, initial_time, config):
        row = original(fr, initial_volume, initial_time, config)
        added = pumped(config, float(fr.time), initial_time)
        expected = initial_volume + added - row['leakoff_m3']
        row.update(pumped_since_seed_m3=added, expected_volume_m3=expected,
                   mass_relative_error=abs(row['volume_m3']-expected)/max(initial_volume+added, 1.e-15))
        return row
    native.measure = measure
    return original
