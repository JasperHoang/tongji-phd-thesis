from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
base=ROOT/'outputs/pilot/coupled_G1/u020_s1_actual'
bs=json.loads((base/'summary.json').read_text('utf-8'))
bt=pd.read_csv(base/'timeseries.csv')
bf=np.load(base/'fields.npz')
out=[]
for variant in ['fast_coupled_G1_v2','recycled_G1']:
    p=ROOT/'outputs/pilot'/variant/'u020_s1_actual'
    s=json.loads((p/'summary.json').read_text('utf-8'));t=pd.read_csv(p/'timeseries.csv');f=np.load(p/'fields.npz')
    assert s['config']==bs['config']
    assert {k:v for k,v in s['inputs'].items() if k.endswith('sha256')}=={k:v for k,v in bs['inputs'].items() if k.endswith('sha256')}
    assert Path(s['inputs']['proppant_file']).resolve()==Path(bs['inputs']['proppant_file']).resolve()
    assert np.array_equal(t.t_day,bt.t_day)
    record={'variant':variant,'native_runtime_s':bs['runtime_s'],'runtime_s':s['runtime_s'],
       'Np_relative_error':abs(s['report']['30d']['Np_sc_m3']/bs['report']['30d']['Np_sc_m3']-1),
       'max_q_relative_error':float(np.max(np.abs(t.q_sc_m3d/bt.q_sc_m3d-1))),
       'D_matrix_max_abs_error_Pa':float(np.max(np.abs(f['D_matrix_y0_Pa']-bf['D_matrix_y0_Pa']))),
       'D_frac_max_abs_error_Pa':float(np.max(np.abs(f['D_frac_Pa']-bf['D_frac_Pa']))),
       'mass_error':s['checks']['mass_err'],'fm_error':s['checks']['fm_err'],
       'max_linear_residual':s['checks']['max_lin_residual'],'same_timesteps':True}
    assert record['Np_relative_error']<1e-8
    assert record['max_q_relative_error']<1e-8
    assert record['D_matrix_max_abs_error_Pa']<.01
    assert record['D_frac_max_abs_error_Pa']<.01
    assert record['mass_error']<1e-8 and record['fm_error']<1e-8
    out.append(record)
dest=ROOT/'evidence/acceleration_equivalence.json'
dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
