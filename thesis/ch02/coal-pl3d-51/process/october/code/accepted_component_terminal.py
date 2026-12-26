"""Read only explicitly root-adopted component endpoints. No registration/PDE."""
from pathlib import Path
import ast,copy,inspect,json,textwrap
import numpy as np
import component_terminal_audit as independent
from validated_component_prefix import read,sha,inside

_CACHE={}


def select_component_terminal(root,case_id,current_hash,current_formal,is_live,cache=None,registry_path=None):
    root=Path(root).resolve()
    registry=Path(registry_path) if registry_path else root/'verification/accepted_component_terminals.json'
    if is_live or not registry.exists():return None
    document=read(registry);independent.require(document.get('schema_version')==1,'component registry schema')
    entry=document.get('terminals',{}).get(case_id)
    if entry is None:return None
    independent.require(document.get('publication_authorized') is True,'registry has not been adopted')
    audit_path=inside(entry['audit_path'],root);receipt_path=inside(entry['adoption_receipt'],root)
    independent.require(sha(audit_path)==entry['audit_sha256'] and sha(receipt_path)==entry['adoption_receipt_sha256'],'audit/adoption exact SHA')
    audit=read(audit_path);adoption=read(receipt_path)
    independent.require(adoption.get('kind')=='accepted_component_terminal_adoption' and adoption.get('approved') is True,'explicit component publication adoption')
    independent.require(case_id==adoption['case_id']==audit['case_id'],'adopted case')
    for key in ('audit_sha256','checkpoint_sha256','source_manifest_sha256','source_dir'):
        independent.require(adoption[key]==entry[key],'root adoption '+key)
    identity={k:current_formal.get(k) for k in ('output','pid','created','command')} if current_formal else None
    if identity!=adoption['superseded_formal_identity']:return None
    allowed=adoption['superseded_checkpoint_sha256']
    independent.require(isinstance(allowed,list) and allowed,'explicit allowed ancestor hashes')
    if current_hash not in [*allowed,entry['checkpoint_sha256']]:return None
    independent.require(audit['kind']=='accepted_component_terminal' and audit['passed'] and audit['require_terminal'] and audit['terminal_qualified'],'independent component terminal qualification')
    independent.require(not audit['formal_run_claimed'] and audit['new_PDE_calls']==0,'truthful bounded-step provenance')
    independent.require(audit['publication_review_pending'] and not audit['qualified_for_publication'],'separate immutable audit/adoption')
    independent.require(audit['checkpoint_sha256']==entry['checkpoint_sha256'] and audit['source_manifest_sha256']==entry['source_manifest_sha256'],'adopted exact source')
    independent.require(Path(audit['source']).resolve()==Path(entry['source_dir']).resolve(),'adopted source directory')
    evidence={str(audit_path):entry['audit_sha256'],str(receipt_path):entry['adoption_receipt_sha256']}
    for name,digest in audit['evidence_sha256'].items():
        independent.require(sha(name)==digest,'immutable terminal evidence '+name);evidence[name]=digest
    independent.require(sha(Path(independent.__file__))==entry['audit_engine_sha256'],'deployed reviewed audit engine')
    independent.require(audit['evidence_sha256'].get(entry['audit_engine_reference'])==entry['audit_engine_sha256'],'original independent audit code binding')
    key=('adopted-component-terminal',case_id,json.dumps(entry,sort_keys=True),tuple(sorted(evidence.items())))
    cache=_CACHE if cache is None else cache
    if key in cache:return cache[key]
    actual=independent.audit_component_terminal(root,audit['binding_specification'])
    for name in ('kind','case_id','passed','require_terminal','terminal_qualified','checkpoint_sha256',
                 'schema_sha256','source_manifest_sha256','source','native_child_identity','native_nine_checks',
                 'raw_time_s','postseed_elapsed_s','actual_added_volume_m3','prefix_rows','seed_time_s','seed_volume_m3',
                 'maximum_all_history_cumulative_relative_error'):
        independent.require(actual[name]==audit[name],'independently rechecked '+name)
    source=Path(audit['source']);record=independent.verify_source(root,source,entry['source_manifest_sha256'],audit['binding_specification']['loader'])
    fr=record['fr'];authority=record['authority'];cfg=record['cfg'];depth=cfg['injection_depth_m']
    front=fr.Ffront.copy();front[:,[1,3]]=depth-front[:,[1,3]]
    active=np.zeros(fr.mesh.NumberOfElts,dtype=bool);active[fr.EltCrack]=True
    state=dict(nx=fr.mesh.nx,ny=fr.mesh.ny,hx_m=fr.mesh.hx,hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:,0],depth_m=depth-fr.mesh.CenterCoor[:,1],fill_fraction=record['fill'],active=active,
        aperture_m=fr.w,fluid_pressure_pa=fr.pFluid,net_pressure_pa=fr.pNet,front_segments_m=front,time_s=fr.time,
        source_actual_x_m=0.,source_actual_depth_m=depth,component_fluid_pressure_pa=authority.pFluid,
        component_net_pressure_pa=authority.pNet,component_parent_ids=authority.parent_ids)
    info=dict(seed_time_s=audit['seed_time_s'],seed_volume_m3=audit['seed_volume_m3'],leakoff_m3=audit['leakoff_m3'],
        source=audit['checkpoint'],source_sha256=entry['checkpoint_sha256'],source_run=str(source),config=cfg,
        numerical_variant='accepted_component_terminal',exact_supply_certificate=True,formal_run_claimed=False,
        terminal_component_audit=str(audit_path),terminal_component_audit_sha256=entry['audit_sha256'],
        pressure_coordinate='independent components; split parent pressure remains NaN')
    execution=read(audit['original_execution'])
    result=dict(cfg=cfg,seed=audit['seed_time_s'],elapsed=audit['postseed_elapsed_s'],added=audit['actual_added_volume_m3'],
        source=Path(audit['checkpoint']),source_hash=entry['checkpoint_sha256'],last_accepted=execution['finished_utc'],
        last_accepted_provenance='actual bounded execution finished_utc',last_history=record['rows'][-1],
        fr=fr,state=state,info=info,audit=audit,audit_path=str(audit_path),adoption=adoption,evidence_hashes=evidence)
    cache[key]=result
    return result


def terminal_component_metrics(original_metrics,state,info,case,layers,geometry_validator):
    independent.require(info['numerical_variant']=='accepted_component_terminal' and case['status']=='completed','verified component terminal metric route')
    independent.require(len(info['terminal_component_audit_sha256'])==64,'independent terminal audit identity')
    tree=ast.parse(textwrap.dedent(inspect.getsource(original_metrics)));function=tree.body[0]
    original=ast.dump(tree,include_attributes=False);changed=[]
    for node in ast.walk(function):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('pf','pn'):
                key='fluid_pressure_pa' if name=='pf' else 'net_pressure_pa'
                expected=ast.parse(f'np.asarray(state["{key}"])[active]',mode='eval').body
                independent.require(ast.dump(node.value)==ast.dump(expected),'original metric pressure coordinate changed')
                changed.append((node,node.value));node.value=ast.parse(f'np.asarray(state["component_{key}"])',mode='eval').body
    independent.require(len(changed)==2,'exactly two pressure coordinate selections')
    namespace=dict(original_metrics.__globals__,independent_front_geometry=geometry_validator)
    ast.fix_missing_locations(tree);exec(compile(tree,'<original terminal metrics: component pressure only>','exec'),namespace)
    for node,value in changed:node.value=value
    independent.require(ast.dump(tree,include_attributes=False)==original,'no other original metric changes')
    row=namespace[function.name](state,info,case,layers)
    independent.require(row['qualified_volume'] is True,'original metric terminal gate retained')
    return row


def same_saved_field(a,b):
    """Byte-exact NPZ roundtrip, including deliberately diagnostic parent NaNs."""
    a=np.asarray(a);b=np.asarray(b)
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
