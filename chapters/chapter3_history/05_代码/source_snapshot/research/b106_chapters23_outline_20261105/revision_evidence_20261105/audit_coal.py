from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np,pandas as pd
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent
ROOT=Path('G:/thesis_code/可压性指数/deliverables/薄煤层工程响应型可压裂性综合交付包_2026-08-14')
CR=ROOT/'PL3D_研究方案_20261104';COAL=ROOT/'16_煤层PL3D_150m_3m_180s_20261027'
sys.path.insert(0,str(CR/'scripts'))
from interface_tests_v2 import load_full
from failure_cell_interface_test_v2 import merged_segments,table_interfaces

def main():
 out=HERE/'archive/coal';out.mkdir(parents=True,exist_ok=True)
 paths=[CR/'events/events.parquet',CR/'events/build_report.json',CR/'events/verification_summary.json',CR/'events/SCHEMA.md',CR/'events/log_files.csv',CR/'outputs/interface_test_events/results_v2.json',COAL/'inputs/regional_context_layers_150m.csv',COAL/'campaign.json']+list((CR/'scripts').glob('*interface*.py'))
 manifest=[]
 for p in paths:
  if not p.exists():continue
  q=out/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
  manifest.append({'source':str(p),'copy':str(q),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 df=pd.read_parquet(CR/'events/events.parquet')
 sub=df[(df.parent_match=='exact')&df.cell_in_mesh&df.event_type.isin(['infeasible','new_negative'])]
 groups=sub.groupby(['case_depth_m','old_time_s'],observed=True)
 mismatches=[];duplicates=0;extra=0
 for key,a in groups:
  paths=sorted(a.parent_npz.astype(str).unique())
  if len(paths)<2:continue
  duplicates+=1;extra+=len(paths)-1;p=load_full(Path(paths[0]))
  for other in paths[1:]:
   q=load_full(Path(other))
   for field in p:
    same=p[field].shape==q[field].shape and np.array_equal(p[field],q[field],equal_nan=True)
    if not same:mismatches.append({'case_time':list(key),'first':paths[0],'other':other,'field':field,'shapes':[list(p[field].shape),list(q[field].shape)]})
 rs=json.loads((CR/'outputs/interface_test_events/results_v2.json').read_text('utf-8'))
 selected={k:{a:b for a,b in v.items() if a!='per_case'} for k,v in rs['results'].items() if k in ['dist|any|table|k1','dist|first_any|table|k1','strat|any|orient_vel|k1','side|any']}
 segs=merged_segments(COAL/'inputs/regional_context_layers_150m.csv');bounds=table_interfaces(segs)
 summary={'event_rows':len(df),'event_counts':df.event_type.value_counts().to_dict(),'parent_match':df.parent_match.value_counts().to_dict(),'outside_mesh':int((~df.cell_in_mesh).sum()),'distinct_logged_cases':int(df.case_depth_m.nunique()),'selected_state_groups':len(groups),'duplicate_groups':duplicates,'extra_npz_copies':extra,'copy_field_mismatches':mismatches,'v2_counts':rs['counts'],'selected_results':selected,'sign_p_33_36_exact':float(binomtest(33,36,.5).pvalue),'effective_segments':len(segs),'internal_interfaces':len(bounds),'aligned_half_metre_interfaces':int(np.sum(np.abs(bounds/.5-np.rint(bounds/.5))<2e-8)),'interface_depths_m':bounds.tolist()}
 (HERE/'data/coal_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in summary.items() if k not in ['selected_results','copy_field_mismatches']},ensure_ascii=False,indent=2));print('Copy mismatches',len(mismatches))
if __name__=='__main__':main()
