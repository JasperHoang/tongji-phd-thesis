"""Isolated independent audit of committed bounded component endpoints. Zero PDE.

This creates evidence, never adopts a result, alters physics or publishes files.
Every binding is explicit; no directory search chooses a highest-time branch.
"""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
import ast,copy,csv,importlib,io,json,math
import numpy as np
from shapely.geometry import Polygon
from validated_component_prefix import read,sha,array_sha,inside,original_loader,check_fields
from volume_schedule import pumped

NINE={'actual_step_duration','nonnegative_finite_pressure','step_mass_balance','cumulative_balance',
      'exact_leakoff_certificate','original_Carter_cap','pressure_complementarity',
      'coupling_unrelaxed_residual','independent_geometry_and_nonrecession'}


def require(ok,reason):
    if not ok:raise ValueError('Component endpoint audit rejected: '+reason)


def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Unsupported audit JSON value: '+type(value).__name__)


def plain(value):
    return json.loads(json.dumps(value,default=json_scalar,allow_nan=False))


def endpoint_reference(root):
    """Execute the actual already-adopted terminal expression, not a new tolerance."""
    path=Path(root)/'code/accepted_diagnostic_terminal.py';tree=ast.parse(path.read_text('utf8'))
    expected=ast.parse('abs(added-3.6)<=1.e-10 and abs(raw-cfg["final_time_s"])<=1.e-7',mode='eval').body
    candidates=[n.args[0] for n in ast.walk(tree) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Name) and n.func.id=='_check' and n.args
                and ast.dump(n.args[0])==ast.dump(expected)]
    require(len(candidates)==1,'reviewed original terminal expression missing/changed')
    code=compile(ast.Expression(candidates[0]),str(path),'eval')
    def gate(cfg,raw,added):
        require(all(math.isfinite(v) for v in (raw,added,cfg['final_time_s'])),'nonfinite endpoint')
        require(eval(code,{'abs':abs},{'cfg':cfg,'raw':raw,'added':added}),'original actual terminal time and injection')
    return gate,dict(path=str(path),sha256=sha(path),expression=ast.unparse(candidates[0]))


def verify_source(root,source,manifest_sha,loader):
    source=inside(source,root);require(sha(source/'manifest.json')==manifest_sha,'source manifest')
    manifest=read(source/'manifest.json')
    require(read(source/'COMMITTED.json')=={'manifest_sha256':manifest_sha},'not atomically committed')
    hashes={str(source/'manifest.json'):manifest_sha,str(source/'COMMITTED.json'):sha(source/'COMMITTED.json')}
    for name,digest in manifest['files'].items():
        require(Path(name).name==name,'unsafe manifest member')
        p=inside(source/name,source);require(sha(p)==digest,'source member '+name);hashes[str(p)]=digest
    for name,digest in loader['loader_sha256'].items():
        require(sha(name)==digest,'original restoration dependency');hashes[name]=digest
    require(loader['serializer'] in loader['loader_sha256'],'pinned serializer')
    for directory in loader['loader_directories']:
        for path in inside(directory,root).glob('*.py'):
            require(str(path) in loader['loader_sha256'],'unreviewed restoration module')
    with original_loader(root,loader) as (serializer,restore,restore_components):
        restored=restore(source,serializer,manifest_sha);fr=restored['parent'];a=restored['authority']
        components,ledgers=restore_components(a);fill,split=check_fields(fr,a,components,restored['nine_checks'])
        parent_loss=np.zeros(fr.mesh.NumberOfElts,dtype=a.LkOff.dtype)
        np.add.at(parent_loss,a.parent_ids,a.LkOff)
        require(parent_loss.tobytes()==np.asarray(fr.LkOff).tobytes(),'exact component/parent current Carter aggregate')
        with np.load(source/'actual_native_candidate.npz',allow_pickle=False) as z:
            actual=serializer.thaw_object(dict(z),read(source/'actual_native_candidate_schema.json'))
        original=copy.deepcopy(fr);original.component_authority.accepted=False
        del original.component_authority.committed_manifest_sha256
        digest=importlib.import_module('exploration_input').state_digest
        require(digest(actual)==digest(original),'complete original native/committed named state')
    cfg=read(source/'config.json');summary=read(source/'original_summary.json')
    history=(source/'accepted_history.csv').read_bytes();prior=(source/'original_accepted_history.csv').read_bytes()
    require(history.startswith(prior),'immediate byte history prefix')
    rows=list(csv.DictReader(io.StringIO(history.decode('utf-8-sig'))))
    previous=list(csv.DictReader(io.StringIO(prior.decode('utf-8-sig'))))
    require(len(rows)==len(previous)+1 and float(rows[-1]['time_s'])==fr.time,'committed one-step history')
    return dict(source=source,manifest=manifest,fr=fr,authority=a,components=components,ledgers=ledgers,
                fill=fill,split=split,nine=restored['nine_checks'],cfg=cfg,summary=summary,rows=rows,
                history=history,hashes=hashes)


def full_history(record):
    cfg,summary,fr=record['cfg'],record['summary'],record['fr'];seed=summary['seed_time_s'];seedv=summary['seed_volume_m3']
    previous=-math.inf;maximum=0.
    for row in record['rows']:
        t=float(row['time_s']);require(t>previous,'history time order');previous=t
        volume=float(row['volume_m3']);loss=float(row['leakoff_m3']);added=pumped(cfg,t,seed)
        require(all(math.isfinite(v) and v>=0 for v in (volume,loss,added)),'history finite nonnegative totals')
        require(abs(added-float(row['pumped_since_seed_m3']))<=1.e-10,'history actual schedule')
        error=abs(volume+loss-seedv-added)/max(seedv+added,1.e-15)
        # Same original-seed gate as accepted_diagnostic_terminal._verify_entry.
        require(error<=1.e-6,'original-seed whole-history cumulative mass')
        require(abs(error-float(row['mass_relative_error']))<=1.e-10+1.e-6*abs(error),'original recorded history mass field')
        maximum=max(maximum,error)
    actual_volume=float(np.sum(fr.w)*fr.mesh.EltArea);actual_loss=float(np.sum(fr.LkOffTotal))
    require(abs(actual_volume-float(record['rows'][-1]['volume_m3']))<=1.e-12,'last volume/full state')
    require(abs(actual_loss-float(record['rows'][-1]['leakoff_m3']))<=1.e-12,'last Carter/full state')
    return dict(prefix_rows=len(record['rows']),seed_time_s=seed,seed_volume_m3=seedv,
        actual_added_volume_m3=pumped(cfg,fr.time,seed),raw_time_s=float(fr.time),postseed_elapsed_s=float(fr.time-seed),
        maximum_all_history_cumulative_relative_error=maximum,volume_m3=actual_volume,leakoff_m3=actual_loss)


def inspect_actual_step(root,current,parent,paths,loader,requested_dt,outer_complete):
    """Replay original nine checks from actual captured fields; no physical solve."""
    mr=inside(paths['map_result'],root);mapping=read(mr)
    snap=inside(mapping['observed_snapshot'],root);meta=read(snap)
    geompath=snap.parent/'component_geometry_history.json';geom=read(geompath)
    require(meta['phase']=='certificate' and meta['finite_native_return'],'actual fresh certificate phase')
    cert=mapping['original_supply_certificate']
    require(cert is not None and meta['actual_certificate']==cert,'actual map/fresh certificate identity')
    require(sha(snap.with_suffix('.npz'))==meta['npz_sha256'],'actual snapshot arrays SHA')
    require(sha(geompath)==meta['source_geometry_history_sha256'],'actual geometry/history SHA')
    for name in ('manifest.json','actual_native_candidate.npz','accepted_history.csv'):
        path=parent['source']/name
        require(geom['source_sha256'].get(str(path))==sha(path),'actual map fixed accepted source '+name)
    with np.load(snap.with_suffix('.npz'),allow_pickle=False) as z:f={k:z[k].copy() for k in z.files}
    inputpath=inside(paths['input_arrays'],root)
    with np.load(inputpath,allow_pickle=False) as z:trial=z['trial_input_width'].copy()
    a=current['authority'];old=parent['fr'];fr=current['fr'];dt=float.fromhex(current['nine']['dt_hex'])
    require(fr.time==old.time+dt and cert['old_time_s']==old.time and cert['time_s']==fr.time and cert['dt_s']==dt,'same actual old/dt/new')
    require(meta['old_time_s']==old.time and meta['dt_s']==dt and meta['area_m2']==old.mesh.EltArea,'same actual snapshot coordinates')
    for k,v in [('w',a.w),('p',a.pFluid),('actual_leakoff',a.LkOff),('parent_ids',a.parent_ids)]:
        require(f[k].dtype==v.dtype and f[k].shape==v.shape and f[k].tobytes()==v.tobytes(),'actual tuple/committed '+k)
    require(array_sha(f['Q'])==current['nine']['primitive_arrays_sha256']['physical_Q'],'actual physical Q')
    seed=current['summary']['seed_time_s']
    injected=pumped(current['cfg'],fr.time,seed)-pumped(current['cfg'],old.time,seed)
    require(abs(dt*float(np.sum(f['Q']))-injected)<=1.e-10,'actual Q and accepted injection history')
    require(array_sha(trial)==current['nine']['primitive_arrays_sha256']['front_input_width'],'actual front input')
    require(array_sha(f['old_global_Carter'])==current['nine']['primitive_arrays_sha256']['old_global_Carter'],'old global Carter')
    require(float(f['old_global_Carter'])==float(np.sum(old.LkOffTotal)),'immediate predecessor Carter')
    require(abs(float(np.sum(fr.LkOffTotal))-float(np.sum(old.LkOffTotal))-float(np.sum(a.LkOff)))<=1.e-12,'global Carter continuity')
    require(current['history'].startswith(parent['history']),'exact immediate actual history prefix')
    require(current['manifest']['predecessor_sha256']==sha(parent['source']/'manifest.json'),'exact immediate committed predecessor')
    require((current['source']/'original_full_state.npz').read_bytes()==(parent['source']/'actual_native_candidate.npz').read_bytes(),'complete predecessor byte identity')
    require(current['summary']['seed_time_s']==parent['summary']['seed_time_s'] and current['summary']['seed_volume_m3']==parent['summary']['seed_volume_m3'],'original seed retained')
    for row in parent['rows']:
        t=float(row['time_s']);seed=parent['summary']['seed_time_s']
        require(pumped(current['cfg'],t,seed)==pumped(parent['cfg'],t,seed),'historical injection unchanged')
    with original_loader(root,loader) as (_,__,___):
        from component_acceptance import inspect_component_step
        from component_restart import inherited_mapping
        from passive_supply_capture import replay_snapshot
        from verify_delivery import independent_front_geometry
        replay=replay_snapshot(snap)
        predecessors=inherited_mapping(parent['authority'],current['components']);exists=predecessors>=0
        require(np.array_equal(predecessors,np.asarray(geom['predecessors'])),'actual component predecessor identity')
        for field,oldname in [('old_w','w'),('old_p','pFluid'),('old_wHist','wHist'),('old_last_leakoff','LkOff')]:
            expected=np.zeros(len(predecessors),dtype=getattr(parent['authority'],oldname).dtype)
            expected[exists]=getattr(parent['authority'],oldname)[predecessors[exists]]
            require(expected.tobytes()==f[field].tobytes(),'original predecessor mapping '+field)
        for field,oldname in [('old_Tarrival','Tarrival'),('old_TarrvlZrVrtx','TarrvlZrVrtx')]:
            expected=np.full(len(predecessors),np.nan)
            expected[exists]=getattr(parent['authority'],oldname)[predecessors[exists]]
            require(expected.tobytes()==f[field].tobytes(),'original arrival mapping '+field)
        require(np.array_equal(exists,f['old_physical_pressure_defined']),'original physical old-pressure flags')
        ledger_by_lineage={v.lineage_id:v for v in current['ledgers']}
        require(len(ledger_by_lineage)==len(current['ledgers']),'unique component spatial histories')
        for previous in parent['ledgers']:
            require(previous.lineage_id in ledger_by_lineage,'lost inherited spatial history')
            new=ledger_by_lineage[previous.lineage_id]
            require(new.previous_state_sha256==sha(parent['source']/'manifest.json'),'exact spatial predecessor source')
            require([s.payload() for s in new.slabs[:len(previous.slabs)]]==[s.payload() for s in previous.slabs],'original full arrival/history retained')
        rpath=Path(root)/'code/accelerated_volume_v35/globalized_front.py'
        tree=ast.parse(rpath.read_text('utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='residual')
        namespace={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(rpath),'exec'),namespace)
        layout=SimpleNamespace(components=current['components'],parent_ids=a.parent_ids,new_polygon=Polygon(geom['current_polygon']))
        saved_polygon,saved_geometry=independent_front_geometry(dict(front_segments_m=fr.Ffront,
            fill_fraction=current['fill'],x_m=fr.mesh.CenterCoor[:,0],depth_m=fr.mesh.CenterCoor[:,1],
            hx_m=fr.mesh.hx,hy_m=fr.mesh.hy))
        require(saved_geometry['passed'] and saved_polygon.equals(layout.new_polygon),'actual saved front and guard polygon geometry identity')
        report=inspect_component_step(old=old,layout=layout,component_width=f['w'],component_pressure=f['p'],
            component_leakoff=f['actual_leakoff'],old_component_width=f['old_w'],old_global_Carter=float(np.sum(old.LkOffTotal)),
            new_global_Carter=float(np.sum(fr.LkOffTotal)),certificate=cert,dt=dt,requested_dt=requested_dt,
            final_time=current['cfg']['final_time_s'],physical_Q=f['Q'],front_input_width=trial,
            original_residual=namespace['residual'],original_independent_geometry=independent_front_geometry,
            original_native_outer_stopping_satisfied=outer_complete)
    saved=current['nine']
    require(report['passed'] and set(report['checks'])==NINE and report['checks']==saved['checks'],'all original nine independently replayed')
    require(report['exact_result_field_identity']==saved['exact_result_field_identity'],'all original primitive coordinates SHA')
    require(report['unrelaxed_residual']==saved['unrelaxed_residual']==mapping['unrelaxed_ribbon_R'],'same original unrelaxed residual')
    require(report['primitive_arrays_sha256']==saved['primitive_arrays_sha256'],'all actual original primitive arrays')
    evidence={str(p):sha(p) for p in [mr,snap,snap.with_suffix('.npz'),geompath,inputpath,rpath]}
    return plain(dict(independent_original_nine=report,actual_saved_front_geometry=saved_geometry,
                supply_certificate=cert,saved_matrix_replayed=replay,
                evidence_sha256=evidence,actual_dt_s=dt,physical_Q_m3_s=float(np.sum(f['Q']))))


def verify_execution(plan,execution,report,identity,host_receipt):
    require(execution['return_code']==0 and execution['sources_unchanged'] and execution['exact_Popen_child_reaped'],'completed bounded execution')
    require(execution['formal'] is False and execution['formal_completion_claimed'] is False,'truthful bounded-step provenance')
    require({k:execution[k] for k in ('pid','created','command')}==identity and identity['command']==plan['command'],'actual full executed identity')
    def identities(value):
        if isinstance(value,dict):
            if all(k in value for k in ('pid','created','command')):yield {k:value[k] for k in ('pid','created','command')}
            for v in value.values():yield from identities(v)
        elif isinstance(value,list):
            for v in value:yield from identities(v)
    require(identity in list(identities(host_receipt)),'independent host PID/create/full command receipt')
    require(execution['report']==report and report['protected_sources_unchanged'] and not report['cleanup_errors'],'same finalized actual report')
    require(report['automatic_formal_launch'] is False and report['accepted_steps']==report['checkpoint_commits']>0,'real committed bounded steps')


def audit_component_terminal(root,binding):
    root=Path(root).resolve();require(binding['kind']=='component_terminal_binding_v1','binding kind')
    require(binding['case_id']=='z2049','reviewed component case only')
    evidence={}
    for name,digest in binding['evidence_sha256'].items():
        p=inside(name,root);require(sha(p)==digest,'bound evidence '+name);evidence[str(p)]=digest
    for field in ('plan','approval','execution','report','host_identity_receipt'):
        require(str(inside(binding[field],root)) in evidence,'missing binding '+field)
    plan,approval,execution,report,host=[read(binding[k]) for k in ('plan','approval','execution','report','host_identity_receipt')]
    require(approval['approved'] and approval['approved_case']=='z2049' and approval['plan_sha256']==sha(binding['plan']),'actual exact-plan approval')
    for name,digest in plan['protected_sha256'].items():
        require(sha(name)==digest,'frozen original execution source');evidence[name]=digest
    verify_execution(plan,execution,report,binding['native_child_identity'],host)
    require(Path(execution['source']).resolve()==Path(plan['source']).resolve() and Path(execution['output']).resolve()==Path(plan['output']).resolve(),'actual source/output execution identity')
    require(len(binding['steps'])==report['accepted_steps'],'all actual committed steps bound')
    parent=verify_source(root,plan['source'],plan['source_manifest_sha256'],binding['loader'])
    evidence.update(parent['hashes']);steps=[]
    for index,s in enumerate(binding['steps']):
        actual=report['steps'][index]
        require(actual['committed'] and actual['native_status']==1 and actual['native_outer_complete'],'actual complete native committed step')
        require(actual['all_original_nine_passed'] and actual['independent_cumulative_passed'],'actual native original gates')
        require(Path(actual['source']).resolve()==parent['source'] and actual['source_manifest_sha256']==sha(parent['source']/'manifest.json'),'execution immediate predecessor')
        require(Path(actual['proposed_checkpoint']).resolve()==Path(s['source']).resolve() and actual['manifest_sha256']==s['manifest_sha256'],'execution current commit')
        current=verify_source(root,s['source'],s['manifest_sha256'],binding['loader']);evidence.update(current['hashes'])
        require(current['cfg']==read(plan['tail_config']),'exact frozen runtime tail configuration')
        expected_map=Path(plan['output'])/('step_%03d'%actual['step'])/'native_outer'/('map_%03d'%actual['actual_extended_maps'])
        require(Path(s['map_result']).resolve()==(expected_map/'map_result.json').resolve(),'last actual map path')
        require(Path(s['input_arrays']).resolve()==(expected_map/'fresh_map_inputs.npz').resolve(),'last actual numerical input path')
        archive=actual['unaccepted_candidate'];raw=inside(archive['path'],root)
        require(actual['native_complete_candidate_archived_before_audits'] and archive['roundtrip_passed'],'real archived complete candidate')
        require(sha(raw)==archive['sha256']==sha(current['source']/'actual_native_candidate.npz'),'actual native archive/committed state')
        raw_schema=raw.with_name(raw.stem+'_schema.json')
        require(sha(raw_schema)==archive['schema_sha256']==sha(current['source']/'actual_native_candidate_schema.json'),'actual native archive schema')
        evidence[str(raw)]=sha(raw);evidence[str(raw_schema)]=sha(raw_schema)
        require(current['manifest']['metadata']['actual_plan_sha256']==sha(binding['plan']),'actual commit plan binding')
        replay=inspect_actual_step(root,current,parent,s,binding['loader'],actual['step_contract']['requested_dt_s'],True)
        history=full_history(current);evidence.update(replay['evidence_sha256'])
        require(set(actual['history_row'])==set(current['rows'][-1]) and all(str(v)==current['rows'][-1][k] for k,v in actual['history_row'].items()),'actual report history row')
        steps.append(dict(source=str(current['source']),manifest_sha256=s['manifest_sha256'],**history,**replay));parent=current
    final=parent;gate,reference=endpoint_reference(root)
    history=full_history(final);gate(final['cfg'],final['fr'].time,history['actual_added_volume_m3'])
    require(report['terminal_reached'] is True and Path(report['latest_committed_source']).resolve()==final['source'],'actual endpoint report')
    require(report['latest_committed_manifest_sha256']==sha(final['source']/'manifest.json'),'actual endpoint manifest')
    evidence[reference['path']]=reference['sha256']
    return plain(dict(kind='accepted_component_terminal',schema_version=1,case_id='z2049',passed=True,
        audited_utc=datetime.now(timezone.utc).isoformat(),require_terminal=True,terminal_qualified=True,
        qualified_for_publication=False,publication_review_pending=True,formal_run_claimed=False,new_PDE_calls=0,
        actual_execution_kind='bounded complete native physical steps with atomic component commits',
        binding_specification=copy.deepcopy(binding),
        native_child_identity=binding['native_child_identity'],original_execution=binding['execution'],original_report=binding['report'],
        source=str(final['source']),checkpoint=str(final['source']/'actual_native_candidate.npz'),
        checkpoint_sha256=sha(final['source']/'actual_native_candidate.npz'),schema_sha256=sha(final['source']/'actual_native_candidate_schema.json'),
        source_manifest_sha256=sha(final['source']/'manifest.json'),terminal_threshold_reference=reference,
        native_nine_checks=steps[-1]['independent_original_nine']['checks'],independent_geometry=steps[-1]['independent_original_nine']['independent_geometry'],
        actual_steps=steps,evidence_sha256=evidence,**history))


def registry_candidate(audit,audit_path):
    require(audit.get('passed') is True and audit.get('require_terminal') is True and audit.get('terminal_qualified') is True,'no terminal audit')
    require(audit.get('kind')=='accepted_component_terminal' and audit.get('publication_review_pending') is True,'independent audit provenance')
    return dict(schema_version=1,kind='component_terminal_registry_candidate',publication_authorized=False,
        terminals={},pending=dict(case_id=audit['case_id'],audit_path=str(audit_path),audit_sha256=sha(audit_path),
        source_dir=audit['source'],source_manifest_sha256=audit['source_manifest_sha256'],checkpoint_sha256=audit['checkpoint_sha256'],
        schema_sha256=audit['schema_sha256'],adoption_receipt=None,adoption_receipt_sha256=None,
        requires='Root explicit adoption plus exact superseded formal/ancestor and nonlive branch selection; no deployment by this tool'))
