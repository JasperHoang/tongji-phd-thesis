"""Compare the complete shifted-variable pilot with the native 30-day run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs/pilot/coupled_G1/u020_s1_infinite'
NEW=ROOT/'outputs/pilot/shifted_infinite/u020_s1_infinite'

def relative(a,b):return float(np.max(np.abs(a-b)/np.maximum(np.abs(a),1e-20)))
def main():
    a=json.loads((OLD/'summary.json').read_text('utf-8'));b=json.loads((NEW/'summary.json').read_text('utf-8'))
    ta=pd.read_csv(OLD/'timeseries.csv');tb=pd.read_csv(NEW/'timeseries.csv')
    with np.load(OLD/'fields.npz') as fa,np.load(NEW/'fields.npz') as fb:
        pressure={k:float(np.max(np.abs(fa[k]-fb[k]))) for k in ['D_frac_Pa','D_matrix_y0_Pa']}
        qfm_err=relative(fa['Qfm_half_m3'],fb['Qfm_half_m3'])
    time_col='t_day' if 't_day' in ta else 't_days'
    if time_col not in ta:time_col=next(k for k in ta if k.lower().startswith('t_'))
    times_same=np.array_equal(ta[time_col],tb[time_col])
    np_err=abs(b['report']['30d']['Np_sc_m3']/a['report']['30d']['Np_sc_m3']-1)
    qerr=relative(ta.q_sc_m3d.to_numpy(),tb.q_sc_m3d.to_numpy())
    thresholds={'Np_relative':1e-8,'all_q_relative':1e-7,'shared_pressure_arrays_abs_Pa':.01,
                'mass_and_exchange':1e-6,'linear_residual':1e-8}
    checks={'same_times':times_same,'Np':np_err<=thresholds['Np_relative'],
            'q':qerr<=thresholds['all_q_relative'],'pressure':max(pressure.values())<=.01,
            'mass':b['checks']['mass_err']<=1e-6,'fm':b['checks']['fm_err']<=1e-6,
            'linear':b['checks']['max_lin_residual']<=1e-8}
    result={'passed':all(checks.values()),'thresholds':thresholds,'checks':checks,
            'Np_relative_error':np_err,'max_q_relative_error':qerr,'shared_pressure_max_abs_Pa':pressure,
            'Qfm_cell_max_relative_difference':qfm_err,'native_checks':a['checks'],'shifted_checks':b['checks'],
            'native_runtime_s':a['runtime_s'],'shifted_runtime_s':b['runtime_s'],
            'scope':'Shared saved fracture-pressure times, final near-fracture matrix plane and complete production time series; native full 3D matrix snapshots were not saved. Runtime is not a controlled performance benchmark.'}
    (ROOT/'evidence/shifted_equivalence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
