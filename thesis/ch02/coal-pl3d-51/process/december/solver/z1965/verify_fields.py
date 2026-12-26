"""Independent field and schedule verification of an explicitly selected z1965 branch."""
from make_branch import A,R,O,BASE,sha,read,write
from pathlib import Path
import numpy as np
import csv,json,hashlib,sys,math
def members(path,stem,attrs):
    with np.load(path/(stem+'.npz'),allow_pickle=False) as fields:
        schema=read(path/(stem+'_schema.json'))['attributes']
        result={}
        for name in attrs:
            rec=schema
            for part in name.split('.'):
                rec=rec[part]
                if rec['kind']=='object':rec=rec['attributes']
            if rec['kind']=='array':
                value=fields[rec['key']]
                assert list(value.shape)==rec['shape'] and value.dtype.str==rec['dtype']
                assert hashlib.sha256(value.tobytes()).hexdigest()==rec['sha256_bytes']
            elif rec['kind']=='float':value=float.fromhex(rec['hex'])
            else:raise ValueError(rec['kind'])
            result[name]=value
    return result
def verify_fields(path):
    path=Path(path)
    manifest=read(path/'manifest.json')
    assert sha(path/'manifest.json')==read(path/'COMMITTED.json')['manifest_sha256']
    assert all(sha(path/name)==h for name,h in manifest['files'].items())
    cfg=read(path/'config.json');orig=read(path/'original_summary.json')
    assert cfg==read(BASE/'config.json') and cfg['injection_depth_m']==1965.
    seed=orig['seed_time_s'];seed_v=orig['seed_volume_m3']
    assert seed==.344488330205279 and seed_v==.009851929462360718
    assert cfg['injection_schedule']==[dict(start_time_s=seed,rate_m3_s=.03),dict(start_time_s=90+seed,rate_m3_s=.8)]
    with (path/'accepted_history.csv').open('r',encoding='utf-8-sig',newline='') as f:history=list(csv.DictReader(f))
    times=np.array([float(row['time_s']) for row in history])
    assert times[0]==seed and np.all(np.diff(times)>0)
    post=times-seed
    added=np.minimum(post,90.)*.03 + np.maximum(post-90.,0.)*.8
    actual=np.array([float(row['pumped_since_seed_m3']) for row in history]);vs=np.array([float(row['volume_m3']) for row in history]);losses=np.array([float(row['leakoff_m3']) for row in history])
    max_add_diff=float(np.max(abs(actual-added)))
    max_rel_error=float(np.max(abs(vs+losses-seed_v-added)/(seed_v+added)))
    assert max_add_diff<=1.e-10 and max_rel_error<=1.e-6 and np.all(np.diff(losses)>=-1.e-13)
    fields=members(path,'actual_native_candidate',['mesh.CenterCoor','mesh.hx','mesh.hy','EltChannel','EltTip','EltCrack','FillF','w','pFluid','Ffront','LkOff','time','closed'])
    comp=members(path,'component_authority',['parent_ids','w','pFluid','LkOff','closed','spatial_nodes'])
    assert fields['mesh.CenterCoor'].shape==(161*161,2) and fields['mesh.hx']==1 and fields['mesh.hy']==.5
    assert fields['time']==times[-1]
    ids=comp['parent_ids']; parents,counts=np.unique(ids,return_counts=True);split=parents[counts>1]
    assert np.array_equal(parents,np.sort(fields['EltCrack']))
    assert np.all(np.isnan(fields['pFluid'][split]))
    assert np.all(np.isfinite(fields['pFluid'][parents[counts==1]]))
    assert np.all(np.isfinite(comp['pFluid'])) and np.all(comp['pFluid']>=0)
    for key in ['w','LkOff']:
        assert np.isfinite(comp[key]).all() and np.min(comp[key])>=0.
        aggregate=np.zeros_like(fields[key]);np.add.at(aggregate,ids,comp[key]);assert np.array_equal(aggregate,fields[key])
    volume_m3=float(np.sum(fields['w'])*.5)
    front=fields['Ffront'];row=history[-1]
    stats=dict(volume_m3=volume_m3,area_m2=float(.5*(len(fields['EltChannel'])+np.sum(fields['FillF']))),max_aperture_mm=float(np.max(fields['w'])*1000),length_m=float(np.ptp(front[:,[0,2]])),height_m=float(np.ptp(front[:,[1,3]])),top_depth_m=float(1965-front[:,[1,3]].max()),bottom_depth_m=float(1965-front[:,[1,3]].min()))
    for key,value in stats.items():assert abs(value-float(row[key]))<=1.e-10,key
    assert len(fields['closed'])==int(row['n_closed_cells'])
    balance=abs(volume_m3+losses[-1]-seed_v-actual[-1])/(seed_v+actual[-1])
    return dict(checkpoint=str(path),native_state=str(path/'actual_native_candidate.npz'),manifest_sha256=sha(path/'manifest.json'),native_sha256=sha(path/'actual_native_candidate.npz'),physical_component_sha256=sha(path/'component_authority.npz'),history_sha256=sha(path/'accepted_history.csv'),history_rows=len(history),raw_time_s=float(times[-1]),postseed_s=float(post[-1]),actual_added_m3=float(actual[-1]),seed_volume_m3=seed_v,leakoff_m3=float(losses[-1]),max_independent_schedule_difference_m3=max_add_diff,max_independent_mass_relative_error=max_rel_error,final_mass_relative_error=float(balance),split_parents=split.tolist(),split_pressures_pa={str(int(p)):comp['pFluid'][ids==p].tolist() for p in split},component_count=len(ids),closed_count=len(fields['closed']),lineages=len(comp['spatial_nodes']),minimum_fluid_pressure_pa=float(np.min(comp['pFluid'])),**stats)
if __name__=='__main__':
    for folder in sys.argv[1:]:
        path=Path(folder).resolve(); path.relative_to(A)
        result=verify_fields(path)
        dest=path.parent/(path.name+'_fields_check.json')
        if dest.exists():assert read(dest)==result
        else:write(dest,result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
