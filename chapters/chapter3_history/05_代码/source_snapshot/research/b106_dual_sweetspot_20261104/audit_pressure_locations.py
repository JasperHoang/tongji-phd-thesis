"""Locate the existing terminal pressure flags without redefining their criterion."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]

def main():
    reg=json.loads((PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json').read_text('utf-8'))['cases']
    old=pd.read_csv(PROJECT/'research/b106_chapter2_coupled_revision_20261102/evidence/all_134_verified.csv').set_index('case_id')
    rows=[]
    for rec in reg:
        cid=rec['case_id'];p=Path(rec['current_analysis']['source_snapshot'])
        digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==old.loc[cid,'snapshot_sha256']
        with np.load(p) as z:
            active=z['active'];bad=active&((z['fluid_pressure_pa']<0)|(np.abs(z['net_pressure_pa'])>1e8))
            source=int(z['source_element']);w=z['aperture_m']
            r={'case_id':cid,'pressure_flag':bool(bad.any()),'flagged_cells':int(bad.sum()),
               'flagged_channel_cells':int((bad&z['channel']).sum()),
               'flagged_open_channel_cells':int((bad&z['channel']&~z['closed']).sum()),
               'flagged_closed_channel_cells':int((bad&z['channel']&z['closed']).sum()),
               'flagged_partial_tip_cells':int((bad&(z['fill_fraction']<1-1e-9)).sum()),
               'flagged_closed_cells':int((bad&z['closed']).sum()),
               'flagged_production_cells':int((bad&(w>1e-5)).sum()),
               'source_cell_flagged':bool(bad[source]),
               'flagged_opening_volume_fraction':float(w[bad].sum()/w[active].sum()),
               'min_fluid_MPa':float(z['fluid_pressure_pa'][active].min()/1e6),
               'max_abs_net_MPa':float(np.abs(z['net_pressure_pa'][active]).max()/1e6),
               'snapshot_sha256':digest}
        assert r['pressure_flag']==bool(old.loc[cid,'pressure_flag'])
        rows.append(r)
    d=pd.DataFrame(rows);d.to_csv(ROOT/'evidence/main134_pressure_locations.csv',index=False,encoding='utf-8-sig')
    flag=d[d.pressure_flag]
    out={'cases':len(d),'flagged_cases':len(flag),'historical_flags_reproduced':True,
         'flagged_cells':int(d.flagged_cells.sum()),'flagged_channel_cells':int(d.flagged_channel_cells.sum()),
         'flagged_open_channel_cells':int(d.flagged_open_channel_cells.sum()),
         'flagged_closed_channel_cells':int(d.flagged_closed_channel_cells.sum()),
         'cases_with_flagged_open_channels':d.loc[d.flagged_open_channel_cells>0,'case_id'].tolist(),
         'flagged_partial_tip_cells':int(d.flagged_partial_tip_cells.sum()),
         'flagged_closed_cells':int(d.flagged_closed_cells.sum()),
         'flagged_production_cells':int(d.flagged_production_cells.sum()),
         'flagged_source_cells':int(d.source_cell_flagged.sum()),
         'flagged_volume_fraction_min':float(flag.flagged_opening_volume_fraction.min()),
         'flagged_volume_fraction_max':float(flag.flagged_opening_volume_fraction.max()),
         'scope':'Localization of the pre-existing heuristic screen; not a physical failure classification or convergence proof.'}
    (ROOT/'evidence/main134_pressure_locations.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
