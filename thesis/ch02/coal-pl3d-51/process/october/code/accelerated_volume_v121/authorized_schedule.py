"""Append an authorized high-rate tail; retain already pumped history exactly."""
from copy import deepcopy
import math
from volume_schedule import pumped


def retained_schedule(config, seed, checkpoint, tail_rate_m3_min):
    cfg = deepcopy(config)
    schedule = cfg.get('injection_schedule')
    if not schedule or (not math.isfinite(tail_rate_m3_min) or tail_rate_m3_min <= 0.):
        raise ValueError('Need recorded pumping history and a declared trial rate')
    already=pumped(cfg,checkpoint,seed)
    if not math.isfinite(already) or not 0 < already < 3.6-1.e-10:
        raise ValueError('Checkpoint has no remaining target volume')
    rate=tail_rate_m3_min/60.
    final=checkpoint+(3.6-already)/rate
    previous=deepcopy(schedule)
    cfg['injection_schedule']=[dict(s) for s in schedule if s['start_time_s'] < checkpoint-1.e-10]
    cfg['injection_schedule'].append(dict(start_time_s=checkpoint,rate_m3_s=rate))
    cfg.update(final_time_s=final,accelerated_tail_rate_m3_s=rate,
               accelerated_switch_time_s=checkpoint,accelerated_switch_elapsed_s=checkpoint-seed,
               accelerated_added_volume_before_switch_m3=already,
               accelerated_previous_schedule=previous,target_added_volume_m3=3.6)
    cfg['snapshot_times_s']=sorted(set([t for t in cfg['snapshot_times_s'] if t<final-1.e-8]+[final]))
    for t in [seed,checkpoint,*[s['start_time_s'] for s in previous if seed<=s['start_time_s']<=checkpoint]]:
        if abs(pumped(cfg,t,seed)-pumped(config,t,seed))>1.e-12:
            raise ValueError('Accepted prefix pumping history changed')
    if abs(pumped(cfg,final,seed)-3.6)>1.e-10:
        raise ValueError('Accelerated target does not match 3.6 m3')
    return cfg, final

