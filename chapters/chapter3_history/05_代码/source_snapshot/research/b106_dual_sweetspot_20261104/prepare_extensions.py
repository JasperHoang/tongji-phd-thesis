"""Append the prespecified geometry, mobility, anisotropy and geological scenarios."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
D=ROOT/'outputs/geology_tables'
base=pd.read_csv(D/'layer_table_G1.csv',encoding='utf-8-sig')
raw=pd.read_csv(D/'layer_table_G0.csv',encoding='utf-8-sig')
jobs=json.loads((ROOT/'job_manifest.json').read_text('utf-8'))
known={j['id'] for j in jobs}
def add(j):
    if j['id'] not in known:jobs.append(j);known.add(j['id'])
depths=sorted(set(range(0,134,4))|set(range(-24,0,8))|set(range(135,158,8)))
def save(t,name):
    t.to_csv(D/f'layer_table_{name}.csv',index=False,encoding='utf-8-sig')
    return f'outputs/geology_tables/layer_table_{name}.csv'
variants=[]
for h,L in [(1,30),(4,30),(2,60)]:
    variants.append((f'G1_h{h}_L{L}','outputs/geology_tables/layer_table_G1.csv',h,L))
for ratio in [.01,.2]:
    t=base.copy();t['kv_over_kh']=ratio
    name=f'G1_kv{ratio:g}'
    variants.append((name,save(t,name),2,30))
for Sor,n in [(.10,2),(.20,2),(.15,1.5),(.15,3)]:
    t=base.copy();t['kro']=np.maximum(np.clip((t.So_used-Sor)/(1-.30-Sor),0,1)**n,1e-3)
    t['kh_mD']=raw.kh_mD*t.kro
    name=f'G1_Sor{Sor:g}_n{n:g}'
    variants.append((name,save(t,name),2,30))
for name,table,h,L in variants:
    for u in depths:
        add(dict(id=f'{name}_geo_{u:+04d}',kind='geo',batch=f'geo_ref_{name}',u=u,h=h,L=L,
                 table=table,priority=5))
# Scenario S1 permutes reservoir property bundles among K41--K132.
# Unequal layer thickness means thickness-weighted inventories are NOT preserved.
cols=['por_frac','kh_mD','kv_over_kh','gamma_k_per_MPa','So','So_used','kro']
sel=(base.K>=41)&(base.K<=132)
target=base[sel].sort_values('sigma_h_MPa').index
source=base[sel].sort_values(['por_frac','kh_mD'],ascending=False).index
s1=base.copy();s1.loc[target,cols]=base.loc[source,cols].to_numpy()
s2=base.copy();sel2=base.K>=41;weights=(base.bot_MD_m-base.top_MD_m)[sel2]
for col in cols:s2.loc[sel2,col]=np.average(base.loc[sel2,col],weights=weights)
scen_meta=[]
for name,t in [('G1_S1',s1),('G1_S2',s2)]:
    table=save(t,name)
    for u in sorted(set(range(134))|set(range(-24,0,2))|set(range(135,158,2))):
        add(dict(id=f'{name}_geo_{u:+04d}',kind='geo',batch=f'geo_ref_{name}',u=u,table=table,priority=6))
    for case in ['u020','u041','u043','u052','u062','u127']:
        for mode in ['actual','infinite']:
            add(dict(id=f'{name}_{case}_{mode}',kind='coupled',batch=f'coupled_{name}',case=case,
                     mode=mode,table=table,priority=4))
    scen_meta.append({'scenario':name,'mean_phi':float(np.average(t.loc[sel2,'por_frac'],weights=weights)),
                     'mean_effective_k_mD':float(np.average(t.loc[sel2,'kh_mD'],weights=weights)),
                     'mean_So':float(np.average(t.loc[sel2,'So_used'],weights=weights)),
                     'mechanical_properties':'unchanged; S2 is reservoir-flow-property homogenization, not a fully uniform poroelastic medium'})
for Cu in [1e-4,3e-2]:
    for case in ['u020','u041','u043','u052','u062','u127']:
        add(dict(id=f'Cu{Cu:g}_{case}',kind='coupled',batch=f'coupled_G1_Cu{Cu:g}',case=case,mode='actual',
                 table='outputs/geology_tables/layer_table_G1.csv',sets=[f'fracture.Cu0_um2cm={Cu}'],priority=7))
(ROOT/'job_manifest.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'evidence/scenario_definitions.json').write_text(json.dumps(scen_meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('Total queue',len(jobs),'sensitivity depths per variant',len(depths))
