"""Verified equal-added-volume fields for the existing width-violin algorithm."""
from pathlib import Path
import numpy as np
import build_composite_figure as base
import publish_equal_volume as publisher

LAST_VALUES=None

def collect_qualified(root,campaign,smoke=False):
    global LAST_VALUES
    document,accepted,states,layers,rejected=publisher.collect({})
    assert not rejected,repr(rejected)
    metrics=[];rows=[];columns=[];faces={};availability=[];identities=[];configs=[];qualified=[]
    data=root/'equal_volume_20261030/atlas/data';data.mkdir(parents=True,exist_ok=True)
    for row in accepted:
        valid=row['qualified_volume'];cid=row['case_id'];configs.append(row['config'])
        availability.append({'case_id':cid,'injection_depth_m':row['depth_m'],'eligible_target_state':valid})
        if not valid:continue
        assert abs(row['added_volume_m3']-3.6)<1.e-7
        path=data/(cid+'_'+row['source_sha256'][:12]+'.npz')
        # Exact plotting-field serialization from the verified full state. No PDE
        # rerun, interpolation, pressure editing or aperture rescaling occurs.
        if not path.exists():np.savez_compressed(path,**states[cid])
        state=base.load_state(path);before=base.hash_file(path)
        metric,r,c,face=base.analyse_state({'case_id':cid},state,path)
        metric.update(injection_duration_s=row['elapsed_s'],added_volume_m3=row['added_volume_m3'],
                      initial_rate_m3_min=1.8,continuation_rate_m3_min=row['continuation_rate_m3_min'],
                      switch_elapsed_s=row['switch_elapsed_s'])
        metrics.append(metric);rows.extend(r);columns.extend(c);faces[cid]=face;qualified.append(row)
        identities.append({'case_id':cid,'path':str(path),'sha256_before':before,'sha256_after':base.hash_file(path),
                           'unchanged':base.hash_file(path)==before,'original_source':row['source'],
                           'original_source_sha256':row['source_sha256']})
    LAST_VALUES={'metrics':metrics,'rows':rows,'columns':columns,'faces':faces,'availability':availability,
                'layers':base.load_layers(root,document['metadata']),'identities':identities,'configs':configs,
                'qualified_rows':qualified,'metadata':document['metadata'],'states':{r['case_id']:states[r['case_id']] for r in qualified}}
    return LAST_VALUES
