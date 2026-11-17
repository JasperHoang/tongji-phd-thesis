from pathlib import Path
import sys,json,collections
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=Path('G:/thesis_code/可压性指数/deliverables/薄煤层工程响应型可压裂性综合交付包_2026-08-14')
CR=ROOT/'PL3D_研究方案_20261104';COAL=ROOT/'16_煤层PL3D_150m_3m_180s_20261027'
sys.path.insert(0,str(CR/'scripts'))
from interface_tests_v2 import build
from failure_cell_interface_test_v2 import merged_segments,percentile
ps,stats=build(CR/'events',merged_segments(COAL/'inputs/regional_context_layers_150m.csv'))
rows=[]
for p in ps:
 td=p['tip_dist_table'];cd=p['cell_dist_table_any']
 if len(td)<2 or len(cd)==0:continue
 rows.append({'case_depth_m':p['case'],'old_time_s':p['time'],'failure_cells':len(cd),'tip_cells':len(td),'median_percentile':float(np.median(percentile(cd,td)))})
d=pd.DataFrame(rows);a=d.groupby('case_depth_m').median_percentile.mean()
d.to_csv(HERE/'data/H1_parents_recomputed.csv',index=False,encoding='utf-8-sig')
a.rename('mean_percentile').to_csv(HERE/'data/H1_cases_recomputed.csv',encoding='utf-8-sig')
report={'counts':stats,'equal_case_mean_percentile':float(a.mean()),'below_half':int((a<.5).sum()),'above_half':int((a>.5).sum()),'state_n':len(d),'case_n':len(a),'analysis':'Failure-cell median percentile within the parent tip pool; first mean within case, then equal-case mean. No event-frequency weighting.'}
(HERE/'data/H1_recomputed.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(report)
