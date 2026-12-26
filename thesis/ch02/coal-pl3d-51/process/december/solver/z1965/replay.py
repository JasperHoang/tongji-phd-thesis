"""Verify actual accepted snapshots against archived original numerical checks, without PDE calls."""
from make_branch import A,R,O,BASE,sha,read,write
from pathlib import Path
import sys,json,inspect,datetime
sys.path[:0]=[str(O/'a221/terminal_review'),str(O/'code')]
import component_terminal_audit as ca
from component_terminal_audit import verify_source,full_history,require,endpoint_reference
# The archive and this branch have a common workspace root. Preserve the original residual source
# and every expression in the archived replay. Resolve only the path to that original function.
ROOT=A.parents[2]
def inspect_step(*args):
    code=inspect.getsource(ca.inspect_actual_step)
    assert code.count('rpath=Path(root)')==1
    ns=dict(vars(ca),O=O)
    exec(compile(code.replace('rpath=Path(root)','rpath=O'),ca.__file__,'exec'),ns)
    return ns['inspect_actual_step'](*args)
def audit(run,number=1,terminal=False):
    run=Path(run).resolve();run.relative_to(A)
    plan=read(run/'plan.json');rep=read(run/'report.json'); loader=read(R/'actual_committed_step_001_review.json')['loader']
    require(plan['case_id']==rep['case_id']=='z1965' and Path(plan['output'])==run,'isolated case identity')
    require(all(sha(f)==h for f,h in plan['protected_sha256'].items()),'protected evidence')
    step=next(s for s in rep['steps'] if s['step']==number)
    require(step['committed'] and step['native_status']==1 and step['native_outer_complete'],'committed native outer')
    require(step['all_original_nine_passed'] and step['independent_cumulative_passed'],'physical checks')
    source=Path(step['source']);checkpoint=Path(step['proposed_checkpoint']);checkpoint.relative_to(run)
    if source!=BASE:source.relative_to(A)
    require(checkpoint==run/('accepted_step_%03d'%number),'actual output binding')
    parent=verify_source(ROOT,source,step['source_manifest_sha256'],loader)
    current=verify_source(ROOT,checkpoint,step['manifest_sha256'],loader)
    require(current['cfg']==parent['cfg']==read(BASE/'config.json'),'full unchanged configuration and rate')
    d=run/('step_%03d'%number)/'native_outer'/('map_%03d'%step['actual_extended_maps'])
    paths=dict(map_result=d/'map_result.json',input_arrays=d/'fresh_map_inputs.npz')
    replay=inspect_step(ROOT,current,parent,paths,loader,step['step_contract']['requested_dt_s'],True)
    history=full_history(current)
    require(history['prefix_rows']==len(parent['rows'])+1,'exact row increment')
    archive=step['unaccepted_candidate'];actual=checkpoint/'actual_native_candidate.npz';schema=actual.with_name(actual.stem+'_schema.json')
    require(step['native_complete_candidate_archived_before_audits'] and archive['roundtrip_passed'],'pre-audit archive')
    require(sha(archive['path'])==archive['sha256']==sha(actual),'full state bytes')
    require(sha(Path(archive['path']).with_name(Path(archive['path']).stem+'_schema.json'))==archive['schema_sha256']==sha(schema),'full schema bytes')
    require(current['manifest']['metadata']['actual_plan_sha256']==sha(run/'plan.json'),'exact plan')
    for f in source.iterdir():
        if f.is_file():require((checkpoint/('predecessor_'+f.name)).read_bytes()==f.read_bytes(),'predecessor bytes '+f.name)
    require({k:str(v) for k,v in step['history_row'].items()}==current['rows'][-1],'history and report')
    gate,ref=endpoint_reference(O)
    if terminal:
        gate(current['cfg'],current['fr'].time,history['actual_added_volume_m3'])
        require(rep['terminal_reached'] and rep['latest_committed_source']==str(checkpoint),'terminal report')
    evidence={**parent['hashes'],**current['hashes'],**replay['evidence_sha256']}
    for p in [run/'plan.json',Path(ca.__file__),Path(__file__),O/'code/validated_component_prefix.py',O/'code/volume_schedule.py',O/'code/verify_delivery.py',Path(ref['path'])]:
        evidence[str(p)]=sha(p)
    result=dict(passed=True,adopted=False,publication=False,require_terminal=terminal,terminal_qualified=terminal,case_id='z1965',step_number=number,source=str(checkpoint),manifest_sha256=step['manifest_sha256'],schema_sha256=sha(schema),checkpoint_sha256=sha(actual),committed_marker_sha256=sha(checkpoint/'COMMITTED.json'),accepted_history_sha256=sha(checkpoint/'accepted_history.csv'),component_count=len(current['components']),split_parent_ids=current['split'].tolist(),spatial_ledger_count=len(current['ledgers']),all_predecessor_files_byte_identical=True,original_nine_independently_replayed=True,seed_whole_history_independently_replayed=True,complete_original_native_archive_identical=True,actual_step_snapshot=step,evidence_sha256=evidence,independent_replay=replay,terminal_threshold_reference=ref,new_PDE_calls=0,**history)
    target=run/('audit_%03d%s.json'%(number,'_terminal' if terminal else ''))
    require(not target.exists(),'preserve earlier audit')
    write(target,result)
    print(json.dumps({k:result[k] for k in ('passed','manifest_sha256','prefix_rows','actual_added_volume_m3','postseed_elapsed_s','maximum_all_history_cumulative_relative_error','component_count','spatial_ledger_count','split_parent_ids','terminal_qualified')},ensure_ascii=False),flush=True)
if __name__=='__main__':audit(sys.argv[1],int(sys.argv[2]),'--terminal' in sys.argv)
