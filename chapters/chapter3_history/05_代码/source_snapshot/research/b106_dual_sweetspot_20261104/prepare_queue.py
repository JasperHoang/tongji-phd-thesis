from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
jobs=[]
depths=sorted(set(range(134))|set(range(-24,0,2))|set(range(135,158,2)))
for u in depths:
    jobs.append(dict(id=f'G1_geo_{u:+04d}',kind='geo',batch='geo_ref_G1_h2_L30',u=u,
                     table='outputs/geology_tables/layer_table_G1.csv',priority=1))
for i in range(134):
    for mode in ['actual','infinite']:
        jobs.append(dict(id=f'G1_u{i:03d}_{mode}',kind='coupled',batch='batch134_G1',case=f'u{i:03d}',mode=mode,
                         table='outputs/geology_tables/layer_table_G1.csv',priority=2,
                         capture=(mode=='actual' and i in [20,41,43,52,62,127])))
for u in depths:
    jobs.append(dict(id=f'G0_geo_{u:+04d}',kind='geo',batch='geo_ref_G0_h2_L30',u=u,
                     table='outputs/geology_tables/layer_table_G0.csv',priority=3))
(ROOT/'job_manifest.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
print('Queued',len(jobs),'runs')
