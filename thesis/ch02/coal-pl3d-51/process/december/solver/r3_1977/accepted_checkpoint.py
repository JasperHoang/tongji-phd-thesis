"""Original full-state/history atomic commit after actual nine + cumulative gates."""
from pathlib import Path
import csv,io,json
import numpy as np
from component_restart import restore_components
from finalize_step import commit_verified
from mesh_config import depth_reference,boundary_clear

def commit_actual(path,*,outer,candidate,nine,primitives,cumulative,contract,cfg,source,predecessor_sha256,serializer,archive,run,plan_sha256,unsupported):
    if not nine.get('passed') or not cumulative.get('passed'):raise ValueError('Actual nine and independent cumulative success required before commit')
    source=Path(source);run=Path(run);path=Path(path)
    authority=candidate.component_authority;area=float(candidate.mesh.EltArea)
    _,ledgers=restore_components(authority);scalar=not hasattr(outer.runtime.old,'component_authority')
    old_ledgers=() if scalar else restore_components(outer.runtime.old.component_authority)[1]
    history_bytes=(source/('results/history.csv' if scalar else 'accepted_history.csv')).read_bytes()
    reader=csv.DictReader(io.StringIO(history_bytes.decode('utf-8-sig')));rows=list(reader);names=reader.fieldnames
    if not rows or not history_bytes.endswith(b'\n') or float(rows[-1]['time_s'])!=outer.runtime.old.time:raise ValueError('Exact immediate source history required')
    candidate_npz=Path(archive['path']);schema_path=candidate_npz.with_name(candidate_npz.stem+'_schema.json')
    # All scalar geometry/storage statistics retain the original measure meaning.
    # Split pressure finiteness is evaluated on its explicit independent authority;
    # legacy split scalar pNet is undefined and is never used as physical pressure.
    ff=np.asarray(candidate.Ffront);xp=ff[:,[0,2]];yp=ff[:,[1,3]]
    pumped=cumulative['added_from_original_schedule_m3'];expected=contract['seed_volume_m3']+pumped-candidate.LkOffTotal
    newrow=dict(time_s=float(candidate.time),elapsed_from_seed_s=float(candidate.time-contract['seed_time_s']),
        length_m=float(xp.max()-xp.min()),height_m=float(yp.max()-yp.min()),
        top_depth_m=float(depth_reference(cfg)-yp.max()),bottom_depth_m=float(depth_reference(cfg)-yp.min()),
        area_m2=float(area*(len(candidate.EltChannel)+np.sum(candidate.FillF))),volume_m3=float(candidate.FractureVolume),
        leakoff_m3=float(candidate.LkOffTotal),pumped_since_seed_m3=pumped,expected_volume_m3=float(expected),
        mass_relative_error=float(abs(candidate.FractureVolume-expected)/max(contract['seed_volume_m3']+pumped,1.e-15)),
        max_aperture_mm=float(np.max(candidate.w)*1000),source_net_pressure_mpa=float(np.mean(candidate.pNet[candidate.source])*1.e-6),
        n_crack_cells=int(len(candidate.EltCrack)),n_closed_cells=int(len(candidate.closed)),
        last_step_closed_leakoff_m3=float(np.sum(candidate.LkOff[np.asarray(candidate.closed,dtype=int)])),
        finite_fields=bool(np.isfinite(authority.w).all() and np.isfinite(authority.pNet).all()),
        nonnegative_aperture=bool(np.min(authority.w)>=-1.e-10),boundary_clear=bool(boundary_clear(ff,candidate.mesh)))
    assert set(newrow)==set(names) and newrow['finite_fields'] and newrow['nonnegative_aperture'] and newrow['boundary_clear']
    line=io.StringIO(newline='');writer=csv.DictWriter(line,fieldnames=names);writer.writerow(newrow)
    next_history=history_bytes+line.getvalue().encode('utf-8');assert next_history.startswith(history_bytes)
    bundle={'original_full_state.npz':(source/('capture/checkpoint.npz' if scalar else 'actual_native_candidate.npz')).read_bytes(),
        'original_full_state_schema.json':(source/('capture/checkpoint_schema.json' if scalar else 'actual_native_candidate_schema.json')).read_bytes(),
        'original_accepted_history.csv':history_bytes,'accepted_history.csv':next_history,'config.json':(json.dumps(cfg,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'),
        'original_summary.json':(source/('results/summary.json' if scalar else 'original_summary.json')).read_bytes(),
        'actual_native_candidate.npz':candidate_npz.read_bytes(),'actual_native_candidate_schema.json':schema_path.read_bytes(),
        'independent_cumulative_check.json':(run/'independent_cumulative_check.json').read_bytes()}
    # Preserve the complete predecessor transaction, including its complete
    # ancestry and immutable component authority/ledger files, verbatim under
    # namespaced keys. Current original_* points to the exact immediate predecessor.
    for previous_file in source.iterdir():
        if previous_file.is_file():bundle['predecessor_'+previous_file.name]=previous_file.read_bytes()
    new_by_lineage={v.lineage_id:v for v in ledgers}
    assert len(new_by_lineage)==len(ledgers)
    for previous in old_ledgers:
        new=new_by_lineage[previous.lineage_id]
        assert previous.lineage_id==new.lineage_id and new.previous_state_sha256==predecessor_sha256
        assert [v.payload() for v in new.slabs[:len(previous.slabs)]]==[v.payload() for v in previous.slabs]
        assert len({v.slab_id for v in new.slabs})==len(new.slabs)
    metadata=dict(case_id='z1977',original_history_rows=len(rows),proposed_history_rows=len(rows)+1,actual_plan_sha256=plan_sha256,source_manifest_sha256=predecessor_sha256,numeric_new_row=newrow,legacy_scalar_restart_supported=False,unsupported=unsupported)
    restored=commit_verified(path,outer=outer,candidate=candidate,nine_report=nine,primitives=primitives,serializer=serializer,source_bundle=bundle,predecessor_sha256=predecessor_sha256,history_row={k:str(v) for k,v in newrow.items()},metadata=metadata)
    return restored,newrow
