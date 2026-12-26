"""Independent numerical evidence for the only retained 2073 m branch (strict).
Run with Python -B, after audit73.py strict and chain73.py strict. No solver is run.
"""
from audit73 import W,D,S,P,read,write,sha,sys,decode,geometry_check,exact_geometry
from resume73 import V,lines,rows
import csv,hashlib
from collections import Counter
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize
from verify_delivery import independent_front_geometry
sys.path.insert(0,str(S/'code/ssd_v15/upstream_v11'))
import incremental_edge_front as edge
base=W/'strict'
initial=W/'initial'
q=read(W/'qualified.json')
assert q['branches']==['strict'] and q['passed'] and q['terminal_qualified'] and q['accepted_steps']==3
manifest=read(base/'continuation_manifest.json')
installed=manifest['sources_sha256']
assert all(sha(P(k))==d for k,d in installed.items())
assert installed[edge.__file__]==sha(P(edge.__file__))
assert manifest['mode']=='accelerated_volume_v67_current_mobility' and manifest['exact_ancillary_geometry_check_v121']
assert all(installed[str(p)]==sha(p) for p in [W/'halo73.py',W/'exact73.py',W/'sweep/probe_007.npz',P(geometry_check.__file__),P(exact_geometry.__file__)])
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def table(filename,rec):
    with (W/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rec[0]));writer.writeheader();writer.writerows(rec)
def as_front(fr):
    m=fr.mesh;fill=np.zeros(m.NumberOfElts);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
    return dict(front_segments_m=fr.Ffront,fill_fraction=fill,x_m=m.CenterCoor[:,0],depth_m=m.CenterCoor[:,1],hx_m=m.hx,hy_m=m.hy)
def segments(front):
    return Counter(tuple(sorted(pt.tobytes() for pt in e)) for e in front.reshape(-1,2,2))
def endpoint(fr):
    data=as_front(fr);front=fr.Ffront
    tol=max(float(np.ptp(front[:,(0,2)])),float(np.ptp(front[:,(1,3)])),1.)*1.e-9
    lens=np.linalg.norm(front[:,:2]-front[:,2:],axis=1)
    assert lens.min()>0.
    counts=Counter(pt.tobytes() for pt in front.reshape(-1,2))
    assert set(counts.values())=={2}
    try:_,legacy=independent_front_geometry(data)
    except ValueError as exc:legacy=dict(passed=False,error=str(exc))
    _,exact=exact_geometry.validator()(data)
    assert exact['passed']
    return dict(time_s=fr.time,segments=int(len(lens)),binary64_distinct_nodes=len(counts),every_endpoint_degree_two=True,
        shortest_segment_m=float(lens.min()),shortest_segment_endpoints=front[np.argmin(lens)].tolist(),legacy_merge_tolerance_m=tol,
        exact_graph=exact,legacy_graph=legacy,front_sha256=digest(front))
def review_support(row,old):
    k=row['map_index'];p=base/f'support_{k:03d}.npz'
    with np.load(p,allow_pickle=False) as z:data={key:z[key] for key in z.files}
    mesh=old.mesh;native=data['delta_before'];ext=data['delta_after']
    assert old.time==row['old_time_s'] and digest(old.Ffront)==digest(data['old_front'])
    assert digest(native)==digest(np.load(base/f'delta_{k:03d}.npy',allow_pickle=False))
    old_mask=np.isfinite(native);more=np.isfinite(ext)&~old_mask
    assert digest(native[old_mask])==digest(ext[old_mask])==row['prior_delta_sha256']==row['retained_delta_sha256']
    assert old_mask.sum()==row['prior_finite_cells'] and more.sum()==row['extra_cells']
    adjacent=np.unique(mesh.NeiElements[old_mask].ravel())
    adjacent=adjacent[(adjacent>=0)&(adjacent<len(native))]
    assert row['support_rings']==1 and np.array_equal(adjacent[~old_mask[adjacent]],np.flatnonzero(more))
    bound=float(np.max(abs(native[old_mask])))
    assert np.all(ext[more]<=0) and np.max(abs(ext[np.isfinite(ext)]))==bound
    pts=mesh.VertexCoor[mesh.Connectivityedgesnodes]
    poly,=polygonize([LineString(s.reshape(2,2)) for s in old.Ffront])
    assert poly.is_valid and not poly.interiors
    distances=shapely.distance(shapely.linestrings(pts),poly.boundary)
    tol=256*np.finfo(float).eps*max(mesh.hx,mesh.hy,np.max(np.abs(mesh.VertexCoor)),1.)
    ids=np.flatnonzero(distances<=bound+tol)
    assert np.array_equal(ids,np.flatnonzero(distances<=bound+2*tol))
    coords=np.stack([pts[ids,0],np.mean(pts[ids],axis=1),pts[ids,1]],axis=1)
    xx=np.unique(mesh.CenterCoor[:,0]);yy=np.unique(mesh.CenterCoor[:,1])
    assert np.array_equal(np.stack(np.meshgrid(xx,yy),axis=-1).reshape(-1,2),mesh.CenterCoor)
    def samples(arr):
        fn=RegularGridInterpolator((yy,xx),arr.reshape(len(yy),len(xx)),bounds_error=False,fill_value=np.nan)
        return fn(coords.reshape(-1,2)[:,::-1]).reshape(-1,3)
    i0=samples(native);i1=samples(ext);ok=np.isfinite(i0)
    assert np.isfinite(i1).all() and digest(i0[ok])==digest(i1[ok])
    missing=~ok.all(axis=1);extra_ids=ids[missing]
    assert np.array_equal(extra_ids,data['edge_ids']) and len(extra_ids)==row['extra_edges']
    assert digest(i1[missing])==digest(data['after_samples_m'])
    clearance=distances[extra_ids]-np.max(np.abs(i1[missing]),axis=1)
    assert np.array_equal(distances[extra_ids],data['distances_m'])
    assert np.min(clearance)==row['minimum_proven_crossing_clearance_m'] and np.min(clearance)>2*tol
    try:edge.reconstruct_from_increment(old,native)
    except edge.UnsupportedGeometry as exc:
        gap=str(exc);assert gap=='FMM increment not finite on possible-front edge'
    else:raise AssertionError('Original exception not reproduced')
    check=edge.reconstruct_from_increment(old,ext)
    di=check['diagnostics']
    assert di['candidate_edge_count']==len(ids) and di['no_multiple_edge_roots'] and di['no_multiple_segments_in_cell']
    return dict(**row,support_path=str(p),support_sha256=sha(p),legacy_detection_reproduced=gap,
        original_eligible_edges=len(ids),finite_edge_samples=int(ok.sum()),finite_edge_samples_sha256=digest(i0[ok]),
        original_and_expanded_eligible_edge_sets_identical=True,old_delta_bytes_identical=True,extra_edge_ids=extra_ids.tolist(),
        proven_clearance_by_extra_edge_m=clearance.tolist(),new_cell_max_delta_m=float(ext[more].max()),
        original_edge_solver_recomputed=True,original_crossed_edges=di['crossed_edge_count'])
# Bind the 27 snapshot and the subsequent certified original step to all 30 staged input files.
snap=V/'snapshot/comparison.json';sr=next(x for x in read(snap)['source_rows'] if int(x['depth_m'])==D)
resume=read(initial/'resume.json');folder=P(resume['parent']).parents[1]
files=read(initial/'source_sha256.json')
assert len(files)==30 and all(sha(folder/k)==sha(initial/k)==v for k,v in files.items())
prefix=read(initial/'independent_prefix_audit.json')
prior_audit=S/'a121/independent_first_candidate_audit.json'
prior=read(prior_audit)
assert prior['independent_accepted_states_passed'] and prior['accepted_steps']==1 and prefix['passed']
assert prefix['exact_four_field_supply_certificates'] and prefix['all_retained_independent_nine_checks_passed']
origin=prior['independent_steps'][0]
assert sha(P(sr['source']))==sr['source_sha256']==origin['parent_full_state_sha256']==sha(P(origin['parent_full_state']))
assert sha(P(origin['full_state']))==origin['full_state_sha256']==resume['parent_sha256']==sha(initial/'capture/checkpoint.npz')
assert sr['geometry_audit']['passed'] and sr['exact_supply_certificate']
archive=P(sr['source_run']); archive_manifest=read(archive/'continuation_manifest.json')
entry=S/'code/accelerated_volume_v67/high_rate_continue_full_state.py'
assert archive_manifest['sources_sha256'][str(entry)]==installed[str(entry)]==sha(entry)
assert (initial/'results/history.csv').read_bytes().startswith((archive/'results/history.csv').read_bytes())
assert len(rows(archive/'results/history.csv'))==1039 and len(rows(initial/'results/history.csv'))==1040
assert q['history_rows']==1043 and q['prefix_rows']==1040 and q['tail_rate_m3_min']==768.
cfg=read(initial/'config.json');hist=rows(base/'results/history.csv')
head=sr['config']['injection_schedule'];sched=cfg['injection_schedule'];app=read(base/'config.json')['injection_schedule']
assert sched[:len(head)]==head and app[:len(sched)]==sched and all(x['rate_m3_s']==12.8 for x in app[len(head)-1:])
assert abs(float(sr['added_volume_m3'])+origin['actual_dt_s']*12.8-q['starting_volume_m3'])<1.e-10
old=decode(initial/'capture/checkpoint.npz')
legacy=endpoint(old)
assert legacy['legacy_graph']['error']==read(W/'sweep/failure.json')['message']=='Degenerate front edge'
assert legacy['shortest_segment_m']<legacy['legacy_merge_tolerance_m']
endpoints=[legacy]
warm=lines(base/'warm_inputs.jsonl')
assert len(warm)==1 and warm[0]['only_initial_trial'] and warm[0]['timing_factor']==1.
with np.load(W/warm[0]['reference']) as guess, np.load(base/'probe_001.npz') as first:
    assert not guess['accepted'] and float(guess['old_time'])==float(first['old_time'])==old.time and guess['status']==1
    assert np.array_equal(guess['ids'],old.EltRibbon) and np.array_equal(guess['ids'],first['ids'])
    pred=old.w[old.EltRibbon]+(guess['out']-old.w[old.EltRibbon])
    assert np.array_equal(pred,first['w'])
srows=lines(base/'fmm_band.jsonl')
assert [s['map_index'] for s in srows]==[1,2]
supports=[review_support(s,old) for s in srows]
couplings=lines(base/'coupled_acceptance.jsonl')
assert [c['attempt'] for c in couplings]==[1,3,4]
probes=[]
for p in sorted(base.glob('probe_*.npz')):
    with np.load(p,allow_pickle=False) as z:
        assert not z['accepted']
        k=int(p.stem.split('_')[1]);attempt=int(z['attempt'])
        probes.append(dict(map_index=k,attempt=attempt,old_time_s=float(z['old_time']),dt_s=float(z['dt']),
            status=int(z['status']),min_pressure_pa=float(z['minimum_pressure_pa']) if np.isfinite(z['minimum_pressure_pa']) else '',
            fmm_support_expanded=k in (1,2),accepted_state_binding='',trial_file=str(p),trial_sha256=sha(p)))
assert len(probes)==29
replays=[]
for cc,st in zip(couplings,q['steps'],strict=True):
    fr=decode(P(st['raw']))
    assert digest(fr.Ffront)==cc['front_sha256'] and sha(P(st['raw']))==st['sha256']
    e=endpoint(fr);assert e['legacy_graph']['passed'] and e['legacy_graph']==cc['independent_geometry']['original_candidate_geometry']
    assert geometry_check.inspect(old,fr)==cc['independent_geometry']
    endpoints.append(e)
    matches=[]
    for t in probes:
        if t['attempt']!=cc['attempt'] or t['status']!=1:continue
        with np.load(t['trial_file'],allow_pickle=False) as z:
            if (np.array_equal(z['ids'],old.EltRibbon) and np.array_equal(z['w'],cc['trial_ribbon_width_m'])
                and np.array_equal(z['out'],fr.w[old.EltRibbon])):matches.append(t)
    t,=matches;k=t['map_index'];t['accepted_state_binding']=st['sha256']
    delta=base/f'delta_{k:03d}.npy'
    if t['fmm_support_expanded']:
        with np.load(base/f'support_{k:03d}.npz',allow_pickle=False) as z:x=z['delta_after']
    else:x=np.load(delta,allow_pickle=False)
    replay=edge.reconstruct_from_increment(old,x)
    assert segments(replay['Ffront'])==segments(fr.Ffront)
    di=replay['diagnostics'];assert di['no_multiple_edge_roots'] and di['no_multiple_segments_in_cell']
    assert di['one_simple_closed_loop'] and di['old_minus_new_area_m2']<=1.e-8
    replays.append(dict(map_index=k,state_sha256=st['sha256'],old_time_s=old.time,time_s=fr.time,
        original_delta_file=str(delta),original_delta_sha256=sha(delta),used_extra_support=t['fmm_support_expanded'],
        original_edge_solver_replayed=True,all_unordered_unoriented_segments_identical_binary64=True,
        segment_count=len(fr.Ffront),candidate_edges=di['candidate_edge_count'],crossed_edges=di['crossed_edge_count'],
        no_multiple_edge_roots=True,no_multiple_segments_in_cell=True,original_candidate_geometry_passed=True))
    old=fr
assert [e['map_index'] for e in replays]==[2,20,29]
assert np.isfinite(old.pFluid[old.EltCrack]).all() and np.isfinite(old.w).all()
assert abs(float(old.w.max())*1000-float(hist[-1]['max_aperture_mm']))<1e-10
assert sha(P(q['full_state']['path']))==q['full_state']['sha256']==sha(base/'capture/last_accepted_full.npz')
table('accepted_steps.csv',q['steps']);table('trial_diagnostics.csv',probes)
evidence=dict(passed=True,branch='strict',depth_m=D,mode=manifest['mode'],
   input_files_verified_against_a121=len(files),accepted_states_checked=len(replays),trial_maps_observed=len(probes),other_branches_accepted_as_input=False,
   accepted_attempts=[c['attempt'] for c in couplings],reference_initial_ribbon_only=warm,initial_guess_matches_unaccepted_probe=True,
   numerical_search=dict(initial_dt_s=manifest['requested_dt_s'],initial_relaxation=manifest['effective_initial_relaxation'],
       anderson=read(base/'trial_controls.json'),allow_nonmonotone_trials=True,backtracks=manifest['outer_backtracks'],
       final_residual_limit=1.,width_atol_m=1.e-10,width_rtol=.001),
   exact_geometry_only_replaces_node_id=True,legacy_initial_rejection_reproduced=True,
   legacy_candidates_passed=len(endpoints)-1,endpoint_checks=endpoints,
   expanded_trial_map_count=len(supports),accepted_steps_with_expanded_support=sum(x['used_extra_support'] for x in replays),
   extra_edge_clearance_method='Distance of whole edge to prior polygon boundary minus max absolute increment across both endpoints and midpoint. The native interpolant is linear on each half-edge.',
   maximum_absolute_old_sample_change_m=max(c['old_samples_max_change_m'] for c in supports),
   minimum_new_edge_root_exclusion_margin_m=min(c['minimum_proven_crossing_clearance_m'] for c in supports),
   fmm_band_replay=supports,accepted_front_reconstruction=replays,
   bound_files={str(p):sha(p) for p in [P(__file__),W/'audit73.py',W/'chain73.py',W/'accepted_steps.csv',W/'trial_diagnostics.csv',
      W/'strict_verified.json',base/'fmm_band.jsonl',base/'continuation_manifest.json',base/'coupled_acceptance.jsonl',base/'results/history.csv',
      base/'results/validation.json',base/'independent_continuation_audit.json',initial/'source_sha256.json',P(edge.__file__),P(exact_geometry.__file__),P(geometry_check.__file__)]})
proof=W/'strict_geometry_and_fmm_audit.json'
write(proof,evidence)
trace=dict(passed=True,depth_m=D,source_snapshot=str(snap),source_sha256=sr['source_sha256'],snapshot_rows=1039,
    source_frame=str(sr['source']),accepted_original_a121_step=origin['actual_dt_s'],original_a121_audit=str(prior_audit),
    original_a121_audit_sha256=sha(prior_audit),source_full_checkpoint=resume['parent'],source_full_checkpoint_sha256=resume['parent_sha256'],
    original_entry=manifest['mode'],original_entry_file=str(entry),original_entry_sha256=sha(entry),historical_schedule=sched,
    raw_checkpoint_time_s=resume['t'],starting_volume_m3=q['starting_volume_m3'],full_history_prefix_unchanged=True,
    seed_volume_m3=q['seed_volume_m3'],terminal_hash=q['full_state']['sha256'],independent_terminal_audit_passed=True,
    native_validation_passed=True,terminal_time_s=old.time,terminal_volume_m3=float(old.w.sum()*old.mesh.EltArea),
    terminal_leakoff_m3=float(old.LkOffTotal),actual_added_volume_m3=q['added_volume_m3'],max_aperture_mm=float(old.w.max()*1000),
    accepted_steps=len(q['steps']),history_rows=len(hist),x_grid_spacing_m=old.mesh.hx,y_grid_spacing_m=old.mesh.hy,
    exact_geometry_fmm_audit=str(proof),exact_geometry_fmm_sha256=sha(proof))
write(W/'source_to_endpoint.json',trace)
q.update(exact_geometry_fmm_audit=str(proof),exact_geometry_fmm_sha256=sha(proof),source_to_endpoint=str(W/'source_to_endpoint.json'),
         full_accepted_front_reconstructions_verified=True,geometry_endpoint_identity='v121 exact binary64',extended_fmm_support_steps=1,
         all_new_states_pass_legacy_candidate_geometry=True,stage_provenance_sha256=sha(W/'source_to_endpoint.json'))
write(W/'qualified.json',q)
print('QUALIFIED',D,q['added_volume_m3'],q['full_state']['sha256'],sha(proof))
