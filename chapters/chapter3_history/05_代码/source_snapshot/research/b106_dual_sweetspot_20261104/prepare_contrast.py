from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
reg=json.loads((PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json').read_text('utf-8'))
out=ROOT/'outputs/contrast/configs';out.mkdir(parents=True,exist_ok=True)
with np.load(PROJECT/'research/petrel_chang7_heterogeneity_20261008/B106_stress_heterogeneous.npz') as z:
    ref=float(np.nanmean(z['stress_baseline_MPa'][z['inside_model'] & z['chang7_mask']]))
cases={c['case_id']:c for c in reg['cases']}
schemes={'u020':'explicit_distance_v6','u041':'explicit_native','u043':'explicit_native',
         'u052':'explicit_native','u062':'explicit_native','u127':'implicit'}
for cid in ['u020','u041','u043','u052','u062','u127']:
    snap=Path(cases[cid]['current_analysis']['source_snapshot'])
    config=snap.parent/'config.json'
    if not config.exists():
        config=PROJECT/'research/b106_integrated_report_20261010/delivery/Chang7_B106_124_Rainbow_Integrated_20261010/cases'/cid/'raw/config.json'
    for lam in [1,.5,0,-.5,-1]:
        c=json.loads(config.read_text('utf-8'))
        c['contrast_experiment']={'lambda':lam,'reference_MPa':ref,'original_config':str(config),
                                  'source_case':cid,'residual_policy':'unchanged',
                                  'numerical_scheme':schemes[cid],
                                  'scope':'controlled stress-contrast sensitivity; zero rock leakoff'}
        c['name']=f'{cid}_lambda{lam:+.1f}'
        if cid=='u020':
            c['snapshot_times_s']=[90.]
            c['contrast_experiment']['output_schedule']='Common final-only 90s schedule for all five lambda; original intermediate forced checkpoints archived after lambda=-1 failed the unchanged front-state guard.'
        (out/f"{c['name']}.json").write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created 30 configurations, reference MPa',ref)
