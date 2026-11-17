from pathlib import Path
import sys,os,json,hashlib
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
os.environ['B106_PROJECT']=str(PROJECT)
os.environ['DSS_SWEETSPOT_CSV']=str(ROOT/'working_scripts/dss_scripts/data/B106_layers_sweetspot.csv')
sys.path[:0]=[str(ROOT/'working_scripts/dss_scripts'),str(PROJECT/'research/b106_productivity_20261027')]
import numpy as np
import pandas as pd
from case_input import load_case
import dss_common as c

df=pd.read_csv(ROOT/'outputs/main/tables/eng_134.csv',encoding='utf-8-sig')
lay=pd.read_csv(ROOT/'outputs/main/tables/eng_layers_134.csv',encoding='utf-8-sig')
assert len(df)==134 and df.case_id.nunique()==134
area_errors=[];raw_provenance=[]
for cid in c.CASES:
    p=load_case(cid,1,c.PROPPANT_DIR)
    old=pd.read_csv(PROJECT/f'research/b106_productivity_20261027/outputs/batch134_base/{cid}_s1_actual/layers.csv')
    a=lay[lay.case_id==cid].copy();a.loc[a.K<0,'K']=0
    a=a.groupby('K')[['A_f_m2','A_p_m2','A_part_m2','A_un_m2']].sum()
    b=old.groupby('K')[['contact_m2','有效支撑_m2','部分单层_m2','无支撑_m2']].sum()
    both=a.index.union(b.index);a=a.reindex(both,fill_value=0);b=b.reindex(both,fill_value=0)
    err=float(np.max(np.abs(a.values-b.values)))
    assert err<1e-7,(cid,err)
    area_errors.append(err)
    raw_provenance.append({'case':cid,'snapshot_sha256':p.snapshot_sha256,'proppant_sha256':p.proppant_sha256})
stats={'verified_cases':len(df),'max_layer_area_difference_m2':max(area_errors),
       'post_support_classes':df.propped_class.value_counts().to_dict(),
       'fracture_labels_available':int(df.frac_class.notna().sum()),
       'A_p_m2':df.A_p_m2.describe().to_dict(),'eta_p':df.eta_p.describe().to_dict(),
       'beyond_table_cases':int((df.A_beyond_table_m2>1e-6).sum()),
       'inj_in_I_II':int(df.inj_class.isin(['Ⅰ','Ⅱ']).sum()),
       'sweet_injection_body_sweet':int((df.inj_class.isin(['Ⅰ','Ⅱ'])&df.body_class.isin(['Ⅰ','Ⅱ'])).sum()),
       'sweet_injection_support_majority_sweet':int((df.inj_class.isin(['Ⅰ','Ⅱ'])&(df.R_GS_p>=.5)).sum()),
       'u020':df[df.case_id=='u020'].to_dict('records')[0]}
(ROOT/'evidence/engineering_audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'evidence/input_fingerprints_134.json').write_text(json.dumps(raw_provenance,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(stats,ensure_ascii=False,indent=2))
