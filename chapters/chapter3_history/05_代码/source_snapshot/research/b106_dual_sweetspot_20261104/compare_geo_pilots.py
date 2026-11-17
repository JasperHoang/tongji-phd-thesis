"""Report full standard-fracture comparisons; never grants approval automatically."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
criteria=json.loads((ROOT/'evidence/geo_shift_acceptance_criteria.json').read_text('utf-8'))
records=[]
for label,u in [('rich_u020',20),('bottom_u127',127),('long_u040',40)]:
    base=ROOT/'outputs/pilot/geo_equivalence'/label
    paths=[base/m for m in ['native','shifted']]
    meta=[json.loads((p/'comparison_provenance.json').read_text('utf-8')) for p in paths]
    summary=[json.loads((p/'layers'/f'u{u:+06.1f}_summary.json').read_text('utf-8')) for p in paths]
    ts=[pd.read_csv(p/'layers'/f'u{u:+06.1f}_timeseries.csv') for p in paths]
    arrays=[np.load(p/'full_pressure_reports.npz') for p in paths]
    times_equal=np.array_equal(arrays[0]['accepted_times_s'],arrays[1]['accepted_times_s'])
    assert meta[0]['dimensions']==meta[1]['dimensions']
    assert np.array_equal(arrays[0]['days'],arrays[1]['days'])
    delta=np.abs(arrays[1]['D_Pa']-arrays[0]['D_Pa'])
    n0=summary[0]['report']['30d']['Np_sc_m3'];n1=summary[1]['report']['30d']['Np_sc_m3']
    qerr=float(np.max(np.abs(ts[1].q_sc_m3d-ts[0].q_sc_m3d)/np.maximum(np.abs(ts[0].q_sc_m3d),1e-30))) if times_equal else None
    row={'label':label,'native_Np30_m3':n0,'shifted_Np30_m3':n1,'Np_relative_difference':abs(n1-n0)/n0,
         'all_q_relative_max':qerr,'pressure_all_report_abs_max_Pa':float(delta.max()),
         'accepted_times_exact':times_equal,'report_times_days':arrays[0]['days'].tolist(),
         'matrix_cells':meta[0]['dimensions']['matrix_cells'],
         'native_wall_s':meta[0]['wall_s'],'shifted_wall_s':meta[1]['wall_s'],
         'wall_ratio_native_over_shifted':meta[0]['wall_s']/meta[1]['wall_s'],
         'native_mass_error':summary[0]['mass_err'],'shifted_mass_error':summary[1]['mass_err'],
         'shifted_exchange_error':summary[1]['fm_err'],'shifted_linear_residual':summary[1]['max_lin_residual']}
    row['passed']=bool(times_equal and row['Np_relative_difference']<=criteria['Np30_relative_max']
                   and qerr<=criteria['all_q_relative_max'] and delta.max()<=criteria['all_pressure_reports_abs_max_Pa']
                   and max(summary[1]['mass_err'],summary[1]['fm_err'])<=criteria['mass_exchange_max']
                   and summary[1]['max_lin_residual']<=criteria['linear_residual_max'])
    records.append(row)
report={'cases':records,'all_equivalence_passed':all(r['passed'] for r in records),
        'formal_geo_approval':False,'runtime_scope':'Concurrent loaded workstation, not a controlled hardware benchmark.',
        'criteria':criteria}
(ROOT/'evidence/geo_shift_equivalence.json').write_text(json.dumps(report,indent=2,default=float),encoding='utf-8')
print(json.dumps(report,indent=2,default=float))
