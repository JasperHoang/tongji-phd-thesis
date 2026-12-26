"""End-to-end check of accepted lineage and added-volume endpoint for the 2064 m run."""
import json,subprocess,os,sys,hashlib,importlib.metadata as md
from pathlib import Path
from seal import W,ROOT,A,R,s
from audit import audit
import numpy as np
import scipy

def check(labels):
    run=W/labels[-1]/'run'
    exe=s.read(run/'execution.json')
    assert exe['sources_unchanged'] and exe['native_reached_target'] and exe['native_validation_passed'],exe
    original=A/'code/audit_full_continuation.py'
    assert s.sha(original)==s.sha(run.parent/'code/audit_full_continuation.py')
    cmd=[sys.executable,'-B',str(original),'--run',str(run),'--require-terminal']
    env=dict(os.environ,PYTHONPATH=str(ROOT/'code'),PYTHONDONTWRITEBYTECODE='1',NUMBA_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',
             MPLCONFIGDIR=str(W/'mpl'),NUMBA_CACHE_DIR=str(W/'numba'))
    terminal=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=W)
    print(terminal.stdout.decode('utf8','replace'))
    assert terminal.returncode==0
    final_audit=s.read(run/'independent_continuation_audit.json')
    native=s.read(run/'results/validation.json')
    assert final_audit['passed'] and native['passed'] and final_audit['require_terminal']
    if not (run.parent/'final_audit/independent_audit.json').exists():audit(labels[-1],'final_audit')
    tail=s.read(run.parent/'final_audit/independent_audit.json')
    base=s.read(W/'baseline/audit/independent_audit.json')
    branches=['baseline']+labels
    chain=[base]
    for branch,nxt in zip(labels,labels[1:]):
        child=s.read(W/nxt/'run/continuation_manifest.json')
        parent_record=s.read(Path(child['source'])/'independent_prefix_audit.json')
        assert parent_record['passed'] and parent_record['retained_capture_count']>0
        recs=parent_record['retained_tail_steps']
        assert all(Path(x['full_state']['path']).is_relative_to(W/branch/'run') for x in recs)
        assert recs[-1]['full_state']['sha256']==s.sha(Path(child['checkpoint']))
        s.verify_hashes(s.read(W/branch/'run/continuation_manifest.json')['sources_sha256'])
        chain.append(dict(records=recs))
    chain.append(tail)
    all_records=[v for item in chain for v in item['records']]
    prefix=s.read(W/'source/independent_prefix_audit.json')
    assert base['passed'] and tail['passed'] and prefix['passed']
    assert prefix['prefix_rows']==674 and prefix['retained_capture_count']==74
    parent=prefix['retained_tail_steps'][-1]['full_state']
    assert parent['path']==str(R/'capture/accepted_states/output_000074.npz')
    assert parent['sha256']==s.sha(W/'source/capture/checkpoint.npz')==s.sha(Path(parent['path']))
    assert len(base['records'])==1 and base['records'][0]['full_state']['sha256']==s.sha(W/'first_source/capture/checkpoint.npz')
    assert s.sha(run/'capture/last_accepted_full.npz')==tail['last_state']['sha256']
    rows=s.history((run/'results/history.csv').read_bytes())
    original_rows=s.history((R/'results/history.csv').read_bytes())
    assert rows[:674]==original_rows
    assert len(rows)==674+len(all_records)
    assert len(tail['records'])==final_audit['accepted_tail_steps_independently_checked']
    manifest=s.read(run/'continuation_manifest.json')
    orig_manifest=s.read(R/'continuation_manifest.json')
    s.verify_hashes(orig_manifest['sources_sha256'])
    s.verify_hashes(manifest['sources_sha256'])
    cfg=s.read(run/'config.json')
    old=s.read(R/'config.json')
    summary=s.read(run/'results/summary.json')
    seed,seed_vol=summary['seed_time_s'],summary['seed_volume_m3']
    assert cfg['injection_schedule'][:len(old['injection_schedule'])]==old['injection_schedule']
    assert all(a['rate_m3_s']==.8 for a in cfg['injection_schedule'][1:])
    assert cfg['injection_schedule'][0]['rate_m3_s']==.03 and cfg['injection_schedule'][0]['start_time_s']==seed
    for key in ['mesh','geology','layers','injection_depth_m','young_modulus_pa','poisson_ratio','viscosity_pa_s']:
        assert cfg[key]==old[key]
    assert cfg['injection_depth_m']==2064
    assert s.sha(Path(cfg['geology']['field_file']))==cfg['geology']['field_sha256']
    errors=[]
    for row in rows:
        t=float(row['time_s'])
        added=s.pumped(cfg,t,seed)
        assert abs(added-s.pumped(old,t,seed))<1.e-11
        assert abs(added-float(row['pumped_since_seed_m3']))<1.e-10
        error=abs(float(row['volume_m3'])+float(row['leakoff_m3'])-seed_vol-added)/(seed_vol+added)
        assert error<=1e-6
        errors.append(error)
    steps=[]
    absolute_pressures=[]
    for i,r in enumerate(all_records):
        assert len(r['checks'])==9 and all(r['checks'].values()) and r['independent_geometry']['passed']
        assert r['parent_full_state']['sha256']==parent['sha256']
        assert r['parent_full_state']['schema_sha256']==parent['schema_sha256']
        assert r['history_row']==rows[674+i]
        assert r['old_time_s']==float(rows[673+i]['time_s'])
        s.verify_full(r['parent_full_state']);s.verify_full(r['full_state'])
        saved=s.decode(Path(r['full_state']['path']))
        absolute_pressures.append(float(saved.pFluid[saved.EltCrack].min()))
        assert np.isfinite(saved.pFluid[saved.EltCrack]).all() and absolute_pressures[-1]>=0
        parent=r['full_state']
        steps.append(dict(dt_s=r['actual_dt_s'],elapsed_s=float(r['history_row']['elapsed_from_seed_s']),
            added_m3=float(r['history_row']['pumped_since_seed_m3']),time_s=r['time_s'],state=r['full_state'],
            R=r['unrelaxed_R'],step_balance=r['step_mass_relative_error'],cumulative_balance=r['cumulative_relative_error'],
            receded_area_m2=r['independent_geometry']['receded_area_m2']))
    added=float(rows[-1]['pumped_since_seed_m3'])
    assert abs(added-3.6)<1.e-10 and abs(cfg['final_time_s']-float(rows[-1]['time_s']))<1.e-7
    target_files=[]
    for f in (run/'results').glob('state_*.npz'):
        with np.load(f,allow_pickle=False) as npz:
            if abs(float(npz['time_s'])-cfg['final_time_s'])<1.e-7:target_files.append(f)
    assert len(target_files)==1
    state=target_files[0]
    fr=s.decode(Path(parent['path']))
    with np.load(state,allow_pickle=False) as p:
        print('state fields',p.files)
        front=fr.Ffront.copy()
        front[:,[1,3]]=float(p['depth_reference_m'])-front[:,[1,3]]
        assert np.array_equal(fr.w,p['aperture_m']) and np.array_equal(front,p['front_segments_m'])
        assert np.array_equal(fr.pFluid,p['fluid_pressure_pa'],equal_nan=True)
    result=dict(passed=True,depth_m=2064,checked_utc=s.now(),solver=summary['solver_commit'],
        scipy_runtime=scipy.__version__,scipy_metadata=md.version('scipy'),numpy=np.__version__,python=sys.version,
        source_state=prefix['retained_tail_steps'][-1]['full_state'],source_rows=674,accepted_rows=len(rows),
        preserved_prefix=True,full_history_max_relative_balance_error=max(errors),seed_time_s=seed,seed_volume_m3=seed_vol,
        postseed_time_s=float(rows[-1]['elapsed_from_seed_s']),added_volume_m3=added,all_accepted_new_steps=steps,
        native_validation_checks=len(native['checks']),external_terminal_checks=final_audit['check_count'],
        native_validation=str(run/'results/validation.json'),independent_terminal_audit=str(run/'independent_continuation_audit.json'),
        actual_rate_history_m3_s=cfg['injection_schedule'],physical_time_comparable_to_constant_rate=False,
        max_unrelaxed_R=max(r['R'] for r in steps),minimum_pressure_Pa=min(absolute_pressures),branches=branches,
        branch_commands=[s.read(W/lab/'command.json')['launch'] for lab in branches],
        branch_methods=[s.read(W/lab/'run/continuation_manifest.json')['branch_method'] for lab in branches],
        max_new_step_relative_error=max(r['step_balance'] for r in steps),max_new_cumulative_relative_error=max(r['cumulative_balance'] for r in steps),
        final_history=rows[-1],state=str(state),state_sha256=s.sha(state),full_state=parent,
        method='One historical continuation step, then Anderson acceleration of trial widths only, direct linear solves, original tolerances',
        terminal_audit_command=cmd,case_label='equal added volume after a historical rate switch')
    s.write(W/'qualified.json',result)
    print({k:v for k,v in result.items() if k not in ('all_accepted_new_steps','actual_rate_history_m3_s')})
    return result
if __name__=='__main__':check(sys.argv[1:] or ['main'])
