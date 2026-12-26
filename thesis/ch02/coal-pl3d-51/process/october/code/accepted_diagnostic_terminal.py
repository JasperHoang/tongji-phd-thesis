"""Read an explicitly adopted, fully audited diagnostic endpoint.

No registration, solver, state editing or publication occurs here. The root-owned
adoption receipt supplies authorization independently of the immutable audit.
Callers must enforce its superseded formal identity/ancestor selection before
replacing a current branch; this helper never chooses between active branches.
"""
from __future__ import annotations
import copy, csv, hashlib, io, json, math
from pathlib import Path
import numpy as np
from equal_volume_plot_core import decode, array_sha
from volume_schedule import pumped

NINE = {'actual_step_duration','nonnegative_finite_pressure','step_mass_balance',
        'cumulative_balance','exact_leakoff_certificate','original_Carter_cap',
        'pressure_complementarity','coupling_unrelaxed_residual',
        'independent_geometry_and_nonrecession'}

def _read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _check(ok, message):
    if not ok: raise ValueError('Diagnostic terminal rejected: '+message)
def _inside(root,p):
    p=Path(p).resolve();p.relative_to(root);return p
def _lines(p): return [json.loads(s) for s in Path(p).read_text('utf-8-sig').splitlines() if s.strip()]

def verify_terminal(root, case_id, cache=None):
    root=Path(root).resolve();registry=root/'verification/accepted_diagnostic_terminals.json'
    if not registry.exists(): return None
    document=_read(registry)
    _check(document.get('schema_version')==1,'registry schema')
    entry=document.get('terminals',{}).get(case_id)
    if entry is None:return None
    return _verify_entry(root,case_id,entry,cache)

def _verify_entry(root,case_id,entry,cache=None):
    root=Path(root).resolve();entry=copy.deepcopy(entry)
    audit_path=_inside(root,entry['audit_path']);adopt_path=_inside(root,entry['adoption_receipt'])
    _check(_sha(audit_path)==entry['audit_sha256'],'independent audit SHA')
    _check(_sha(adopt_path)==entry['adoption_receipt_sha256'],'root adoption SHA')
    audit=_read(audit_path);adoption=_read(adopt_path)
    _check(adoption.get('kind')=='accepted_diagnostic_terminal_adoption' and adoption.get('approved') is True,'explicit root adoption')
    _check(adoption.get('case_id')==case_id==audit.get('case_id'),'case identity')
    for name in ('audit_sha256','checkpoint_sha256','parent_checkpoint_sha256','source_dir'):
        _check(adoption.get(name)==entry[name],'adoption '+name)
    _check(isinstance(adoption.get('superseded_checkpoint_sha256'),list) and entry['parent_checkpoint_sha256'] in adoption['superseded_checkpoint_sha256'],'explicit superseded ancestors')
    _check(isinstance(adoption.get('superseded_formal_identity'),dict),'explicit superseded formal identity')
    _check(audit.get('kind')=='accepted_diagnostic_terminal' and audit.get('schema_version')==1,'audit kind')
    _check(audit.get('passed') is True and audit.get('require_terminal') is True and audit.get('terminal_qualified') is True,'independent terminal gate')
    _check(audit.get('formal_run_claimed') is False and audit.get('new_PDE_calls')==0,'truthful diagnostic provenance')
    _check(set(audit['native_nine_checks'])==NINE and all(v is True for v in audit['native_nine_checks'].values()),'original nine checks')
    _check(audit['independent_geometry']['passed'] is True,'independent geometry')
    source=_inside(root,entry['source_dir']);cp=source/'capture/checkpoint.npz';schema=source/'capture/checkpoint_schema.json'
    _check(str(source)==audit['source'] and str(cp)==audit['checkpoint'],'sealed source identity')
    _check(entry['checkpoint_sha256']==audit['checkpoint_sha256'] and entry['schema_sha256']==audit['schema_sha256'],'sealed state digests')
    _check(entry['parent_checkpoint_sha256']==audit['parent_checkpoint_sha256'],'parent digest')
    bindings={str(audit_path):entry['audit_sha256'],str(adopt_path):entry['adoption_receipt_sha256']}
    for p,h in audit['evidence_sha256'].items():
        path=_inside(root,p);_check(_sha(path)==h,'audit evidence '+str(path));bindings[str(path)]=h
    required=[cp,schema,source/'config.json',source/'results/history.csv',source/'results/summary.json',source/'source_sha256.json',source/'independent_prefix_audit.json']
    _check(all(str(p) in bindings for p in required),'all sealed metadata explicitly bound')
    manifest=_read(source/'source_sha256.json')
    for rel,h in manifest.items():
        path=(source/rel).resolve();path.relative_to(source)
        _check(_sha(path)==h,'sealed bundle '+rel);bindings[str(path)]=h
    # Original immutable ancestry is still verified on cached calls. Changes
    # to source/config/history or any bound evidence cannot be hidden by cache.
    parent=_inside(root,audit['parent_source']);plan_path=audit_path.parent/'candidate_plan.json'
    _check(str(plan_path) in bindings,'approved plan binding')
    plan=_read(plan_path)
    for rel,key in [('capture/checkpoint.npz','checkpoint_sha256'),('capture/checkpoint_schema.json',None),('config.json','config_sha256'),('results/history.csv','original_history_sha256'),('results/summary.json','original_summary_sha256')]:
        p=parent/rel;expected=plan[key] if key else plan['protected_sha256'][str(p)]
        _check(_sha(p)==expected,'original parent '+rel);bindings[str(p)]=expected
    key=('accepted-diagnostic-terminal',case_id,json.dumps(entry,sort_keys=True),tuple(sorted(bindings.items())))
    if cache is not None and key in cache:return copy.deepcopy(cache[key])
    cfg=_read(source/'config.json');summary=_read(source/'results/summary.json')
    _check(f"z{int(cfg['injection_depth_m'])}"==case_id,'config depth')
    _check(cfg==plan['expected_runtime_config'],'frozen runtime config')
    fr=decode(cp);old=decode(parent/'capture/checkpoint.npz');seed=float(summary['seed_time_s']);seedv=float(summary['seed_volume_m3'])
    _check(seed==audit['seed_time_s'] and seedv==audit['seed_volume_m3'],'original seed')
    raw=float(fr.time);elapsed=raw-seed;added=pumped(cfg,raw,seed)
    _check(abs(added-3.6)<=1.e-10 and abs(raw-cfg['final_time_s'])<=1.e-7,'actual terminal time and injection')
    _check(raw==audit['raw_time_s'] and elapsed==audit['postseed_elapsed_s'] and added==audit['actual_added_volume_m3'],'audited actual values')
    report_path=_inside(root,audit['original_native_report']);exe_path=_inside(root,audit['original_execution'])
    _check(str(report_path) in bindings and str(exe_path) in bindings,'native evidence binding')
    report=_read(report_path);exe=_read(exe_path);step=report['step_reports'][0]
    _check(exe['return_code']==0 and exe['sources_unchanged'] and exe['exact_Popen_child_reaped'] and exe['formal'] is False,'native diagnostic execution')
    identity=audit['native_child_identity']
    _check(exe['pid']==report['pid']==identity['pid'] and exe['created']==identity['created'] and exe['command']==identity['command'],'full executed identity')
    _check(report['source']==str(parent) and report['accepted_steps']==1 and len(report['step_reports'])==1 and report['all_steps_passed'] and report['sources_unchanged'],'actual single accepted step')
    _check(report['returned_status']==1 and step['returned_status']==1 and step['passed_one_step'] and report['target_reached_in_diagnostic'],'actual native acceptance')
    _check(step['checks']==audit['native_nine_checks'] and step['independent_geometry']['passed'],'native checks binding')
    _check(report['injection_schedule']==cfg['injection_schedule'] and report['planned_target_time_s']==cfg['final_time_s'],'actual schedule')
    actual_candidate=report_path.parent/'candidate_full_000.npz'
    _check(str(actual_candidate) in bindings and _sha(actual_candidate)==entry['checkpoint_sha256'],'byte-identical actual candidate')
    cert=step['supply_certificate'];_check(cert==audit['supply_certificate'],'exact supply certificate')
    _check(cert['time_s']==raw and cert['old_time_s']==old.time and cert['dt_s']==raw-old.time,'certificate time')
    _check(array_sha(fr.LkOff)==cert['actual_leakoff_sha256'],'actual leakoff')
    _check(cert['maximum_leakoff_bound_excess_m3']<=1.e-13 and cert['maximum_limited_pressure_error_pa']<=.01,'original Carter and pressure gate')
    _check(np.all(np.isfinite(fr.w)) and np.min(fr.w)>=-1.e-10,'finite nonnegative width')
    pressure=fr.pFluid[np.asarray(fr.EltCrack,dtype=int)]
    _check(np.all(np.isfinite(pressure)) and np.min(pressure)>=0,'finite nonnegative actual pressure')
    volume=float(np.sum(fr.w)*fr.mesh.EltArea);loss=float(np.sum(fr.LkOffTotal));expected=seedv+added
    _check(abs(volume+loss-expected)/max(expected,1.e-15)<=1.e-6,'original-seed terminal mass')
    _check(abs(loss-float(np.sum(old.LkOffTotal))-float(np.sum(fr.LkOff)))<=1.e-12,'Carter cumulative continuity')
    _check(abs(volume-cert['expected_volume_m3'])/max(abs(cert['expected_volume_m3']),1.e-12)<=1.e-6,'actual step certificate mass')
    mapping={'width':'w','pressure':'pFluid','leakoff':'LkOff','front':'Ffront','crack_ids':'EltCrack'}
    for name,h in audit['candidate_fingerprint'].items():
        _check(h==raw if name=='time_s' else h==array_sha(getattr(fr,mapping.get(name,name))),'actual accepted fingerprint '+name)
    _check(audit['original_coupling_R']<=1,'original unrelaxed coupling')
    history=(source/'results/history.csv').read_bytes();parent_history=(parent/'results/history.csv').read_bytes()
    _check(history.startswith(parent_history),'exact parent history byte prefix')
    rows=list(csv.DictReader(io.StringIO(history.decode('utf-8-sig'))));parent_rows=list(csv.DictReader(io.StringIO(parent_history.decode('utf-8-sig'))))
    _check(len(rows)==audit['prefix_rows']==len(parent_rows)+1 and len(parent_rows)==plan['prefix_rows'],'complete history length')
    parentcfg=_read(parent/'config.json');prior=-math.inf
    for i,r in enumerate(rows):
        t=float(r['time_s']);_check(t>prior,'monotone actual history');prior=t
        av=pumped(cfg,t,seed);ex=seedv+av;actual=float(r['volume_m3'])+float(r['leakoff_m3'])
        error=abs(actual-ex)/max(ex,1.e-15)
        _check(math.isfinite(error) and error<=1.e-6,'all history cumulative mass')
        _check(abs(error-float(r['mass_relative_error']))<=1.e-10+1.e-6*abs(error),'history mass field')
        if i<len(parent_rows):_check(av==pumped(parentcfg,t,seed),'historical injection unchanged')
    last=dict(rows[-1])  # Preserve original CSV booleans/text alongside numbers.
    _check(float(last['time_s'])==raw and abs(float(last['volume_m3'])-volume)<=1.e-12 and abs(float(last['leakoff_m3'])-loss)<=1.e-12,'last history and full state')
    n=fr.mesh.NumberOfElts;fill=np.zeros(n);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
    active=np.zeros(n,dtype=bool);active[fr.EltCrack]=True
    front=fr.Ffront.copy();depth=cfg['injection_depth_m'];front[:,[1,3]]=depth-front[:,[1,3]]
    state=dict(nx=fr.mesh.nx,ny=fr.mesh.ny,hx_m=fr.mesh.hx,hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:,0],depth_m=depth-fr.mesh.CenterCoor[:,1],fill_fraction=fill,active=active,
        aperture_m=fr.w,net_pressure_pa=fr.pNet,fluid_pressure_pa=fr.pFluid,front_segments_m=front,
        time_s=fr.time,source_actual_x_m=0.,source_actual_depth_m=depth)
    info=dict(seed_time_s=seed,seed_volume_m3=seedv,leakoff_m3=loss,source=str(cp),source_sha256=entry['checkpoint_sha256'],
        source_schema_sha256=entry['schema_sha256'],source_run=str(source),config=cfg,
        numerical_variant='independently_accepted_diagnostic_terminal',exact_supply_certificate=True,
        actual_dt_s=cert['dt_s'],kind=audit['kind'],parent_checkpoint_sha256=entry['parent_checkpoint_sha256'],
        terminal_audit=str(audit_path),terminal_audit_sha256=entry['audit_sha256'],adoption_receipt=str(adopt_path),
        last_raw_time_s=raw,formal_run_claimed=False)
    result=dict(cfg=cfg,seed=seed,elapsed=elapsed,added=added,source=cp,source_hash=entry['checkpoint_sha256'],
        last_accepted=report['finished_utc'],last_accepted_provenance='actual native diagnostic report finished_utc',
        last_history=last,fr=fr,state=state,audit=audit,audit_path=str(audit_path),evidence_hashes=bindings,info=info,adoption=adoption)
    if cache is not None:cache[key]=copy.deepcopy(result)
    return result
