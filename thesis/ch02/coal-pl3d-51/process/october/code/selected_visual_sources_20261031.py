"""Read-only publication selection: audited endpoints plus one user-retained prefix.

Display success is separate from physical terminal qualification. No saved
field, injection history, terminal audit, or original website is changed.
"""
from pathlib import Path
import copy
import csv
import hashlib
import json
import final_visual_sources_v49 as original
import equal_volume_plot_core as core
import build_composite_figure as base
from current_publication_sources_v50 import publication_metrics
from accepted_component_terminal import same_saved_field

ROOT = core.ROOT
OUTPUT = ROOT/'selected_visuals_20261031'
ABANDONED = {f'z{depth}' for depth in (1977,2013,2025,2031,2046,2073)}
RETAINED = ROOT/'a135/sources/z1998_current_valid_b1'
POLICY = dict(excluded_case_ids=sorted(ABANDONED), retained_prefix_case_ids=['z1998'],
              no_special_visual_marker=True, uniform_volume_claim=False,
              preserved_source_data=True, pending_cases_omitted_from_summary_frames=True)


def snapshot_signature():
    paths=[RETAINED/'source_sha256.json',RETAINED/'independent_prefix_audit.json',
           RETAINED/'capture/checkpoint.npz',ROOT/'a135/quiesce_receipt.json']
    return hashlib.sha256(json.dumps([original.snapshot_signature(),POLICY,
        [(str(p),core.sha(p)) for p in paths]],sort_keys=True).encode()).hexdigest()


def retained_state(campaign,layers):
    manifest=core.read(RETAINED/'source_sha256.json')
    assert all(core.sha(RETAINED/p)==h for p,h in manifest.items())
    audit=core.read(RETAINED/'independent_prefix_audit.json')
    receipt=core.read(ROOT/'a135/quiesce_receipt.json')
    assert audit['passed'] and audit['prefix_rows']==655
    tails=audit['retained_tail_steps']
    assert len(tails)==247 and all(len(s['checks'])==9 and all(s['checks'].values()) for s in tails)
    assert all(s['independent_geometry']['passed'] for s in tails)
    assert receipt.get('terminated_after_full_seal_utc')
    checkpoint=RETAINED/'capture/checkpoint.npz'
    digest=core.sha(checkpoint)
    assert digest==receipt['sealed']['checkpoint_sha256']==tails[-1]['full_state']['sha256']
    fr=core.decode(checkpoint);cfg=core.read(RETAINED/'config.json')
    history=list(csv.DictReader((RETAINED/'results/history.csv').open(encoding='utf-8-sig')))
    assert len(history)==655 and float(history[-1]['time_s'])==fr.time==receipt['sealed']['raw_time_s']
    n=fr.mesh.NumberOfElts;fill=core.np.zeros(n);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
    active=core.np.zeros(n,dtype=bool);active[fr.EltCrack]=True
    depth=cfg['injection_depth_m'];front=fr.Ffront.copy();front[:,[1,3]]=depth-front[:,[1,3]]
    state=dict(nx=fr.mesh.nx,ny=fr.mesh.ny,hx_m=fr.mesh.hx,hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:,0],depth_m=depth-fr.mesh.CenterCoor[:,1],fill_fraction=fill,
        active=active,aperture_m=fr.w,net_pressure_pa=fr.pNet,fluid_pressure_pa=fr.pFluid,
        front_segments_m=front,time_s=fr.time,source_actual_x_m=0.,source_actual_depth_m=depth)
    seed=core.render.read_snapshot(RETAINED/'results/seed_state.npz')
    case=copy.deepcopy(next(c for c in campaign['cases'] if c['case_id']=='z1998'));case['status']='partial'
    info=dict(seed_time_s=case['seed_time_s'],
        seed_volume_m3=float(seed['aperture_m'].sum()*seed['hx_m']*seed['hy_m']),
        leakoff_m3=float(core.np.sum(fr.LkOffTotal)),source=str(checkpoint),source_sha256=digest,
        source_run=str(RETAINED),config=cfg,numerical_variant='user_retained_independently_audited_prefix',
        exact_supply_certificate=True)
    row=publication_metrics(state,info,case,layers)
    assert row['qualified_volume'] is False
    assert abs(row['added_volume_m3']-float(history[-1]['pumped_since_seed_m3']))<1e-10
    assert abs(row['added_volume_m3']-receipt['sealed']['actual_added_volume_m3'])<1e-10
    assert abs(row['elapsed_s']-float(history[-1]['elapsed_from_seed_s']))<1e-10
    mask=active & (fill>0)
    schedule=cfg['injection_schedule']
    row.update(case_id='z1998',injection_depth_m=depth,original_completed=False,
        mean_aperture_footprint_mm=1000*row['volume_m3']/row['area_m2'],
        mean_saved_cell_aperture_mm=float(core.np.mean(fr.w[mask])*1000),
        planned_final_elapsed_s=row['elapsed_s'],continuation_rate_m3_min=schedule[-1]['rate_m3_s']*60,
        switch_elapsed_s=schedule[-1]['start_time_s']-row['seed_time_s'],
        rate_history_m3_min=' → '.join(f"{s['rate_m3_s']*60:g}" for s in schedule),
        planned_schedule=schedule,rate_switch_elapsed_s=[s['start_time_s']-row['seed_time_s'] for s in schedule[1:]],
        run_state='successfully retained result',ledger_status='用户指定成功保留',
        publication_success=True,terminal_qualified=False)
    return row,state,{str(RETAINED/p):h for p,h in manifest.items()}


def collect(output=OUTPUT):
    # This unchanged adapter still performs every original terminal audit.
    values,campaign=original.collect(output)
    terminal_rows=values.pop('qualified_rows')
    terminal_rows=[r for r in terminal_rows if r['case_id'] not in ABANDONED]
    for r in terminal_rows:r.update(publication_success=True,terminal_qualified=True)
    row,state,audits=retained_state(campaign,values['layers'])
    rows=sorted([*terminal_rows,row],key=lambda r:r['depth_m'])
    assert len({r['case_id'] for r in rows})==len(rows)
    selected={r['case_id'] for r in rows}
    values['states']={k:v for k,v in values['states'].items() if k in selected}
    values['states']['z1998']=state
    values['published_rows']=rows
    values['availability']=[dict(case_id=r['case_id'],injection_depth_m=r['depth_m'],eligible_target_state=True) for r in rows]
    # Rebuild the exact same row/column analysis for the selected saved fields.
    values.update(metrics=[],rows=[],columns=[],faces={},identities=[],configs=[])
    data_dir=Path(output)/'data';data_dir.mkdir(parents=True,exist_ok=True)
    for r in rows:
        cid=r['case_id'];path=data_dir/(cid+'_'+r['source_sha256'][:12]+'.npz')
        if not path.exists():core.np.savez_compressed(path,**values['states'][cid])
        saved=base.load_state(path)
        assert set(saved)==set(values['states'][cid])
        for key,arr in saved.items():assert same_saved_field(arr,values['states'][cid][key]),key
        metric,rr,cc,face=base.analyse_state({'case_id':cid},saved,path)
        metric.update(injection_duration_s=r['elapsed_s'],added_volume_m3=r['added_volume_m3'],
            initial_rate_m3_min=1.8,continuation_rate_m3_min=r['continuation_rate_m3_min'],
            switch_elapsed_s=r['switch_elapsed_s'],rate_history_m3_min=r['rate_history_m3_min'],
            terminal_qualified=r['terminal_qualified'],publication_success=True)
        values['metrics'].append(metric);values['rows'].extend(rr);values['columns'].extend(cc)
        values['faces'][cid]=face;values['configs'].append(r['config'])
        values['identities'].append(dict(case_id=cid,path=str(path),sha256_before=core.sha(path),sha256_after=core.sha(path),
            unchanged=True,original_source=r['source'],original_source_sha256=r['source_sha256']))
    values['audit_file_hashes'].update(audits)
    values.update(publication_policy=POLICY,terminal_qualified_count=len(terminal_rows),publication_success_count=len(rows),
        explicit_abandoned_case_ids=sorted(ABANDONED),excluded=[r for r in values['excluded'] if r['case_id'] not in selected])
    return values,campaign
