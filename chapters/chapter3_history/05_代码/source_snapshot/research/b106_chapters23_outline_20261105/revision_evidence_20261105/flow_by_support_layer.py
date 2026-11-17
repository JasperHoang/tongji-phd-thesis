from pathlib import Path
import sys,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;P=HERE.parents[2];BASE=P/'research/b106_dual_sweetspot_20261104'
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
sys.path.insert(0,str(P/'research/b106_productivity_20261027'))
from layer_props import load_layer_table,row_properties
from config import Config
tab=load_layer_table(Config(),BASE/'outputs/geology_tables/layer_table_G1.csv')
ss=c.layers().set_index('K').ss_class;good=np.array([ss.get(k,'') in ['Ⅰ','Ⅱ'] for k in tab.K]);rows=[]
for i in range(134):
 cid=f'u{i:03d}';p=BASE/f'outputs/batch134_G1/{cid}_s1_actual';meta=json.loads((p/'summary.json').read_text('utf-8'))
 with np.load(p/'fields.npz') as z:
  rp=row_properties(tab,z['md_top'],z['md_bot']);kr=z['pl3d_row']+meta['model']['grid']['kz0'];q=z['Qfm_half_m3'];zone=z['zone'];wk=rp.w_kh[kr];goodshare=wk[:,good].sum(1)
  for zid,name in [(2,'effective'),(1,'partial'),(0,'unpropped')]:
   m=zone==zid;rows.append({'case_id':cid,'zone':name,'Q_half':float(q[m].sum()),'Q_I_II_half':float((q[m]*goodshare[m]).sum()),'Q_total_half':float(q.sum())})
  by=(wk*q[:,None]).sum(0)*2/meta['config']['fluid']['B_o'];l=pd.read_csv(p/'layers.csv');assert np.isclose(by.sum(),l.inflow_sc_m3.sum(),rtol=1e-12)
d=pd.DataFrame(rows);d.to_csv(HERE/'data/support_layer_flow.csv',index=False,encoding='utf-8-sig')
s=d[d.case_id<='u105'].groupby('zone')[['Q_half','Q_I_II_half']].sum();s['I_II_fraction_within_zone']=s.Q_I_II_half/s.Q_half;s['fraction_of_all_flow']=s.Q_half/s.Q_half.sum();s.to_csv(HERE/'data/support_layer_flow_primary.csv',encoding='utf-8-sig');print(s.to_string())
