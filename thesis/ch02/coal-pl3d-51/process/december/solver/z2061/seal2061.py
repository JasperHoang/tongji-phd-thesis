"""Check the complete submitted continuation chain, including contact and true initialization records."""
from track2061 import *
from audit2061 import do_audit
def records(base,name):
    path=base/'patch_evidence'/name
    if not path.exists():path=Path(auditcode.read(base/'patch_evidence/ssd_spool.json')['SSD_stage'])/name
    return lines(path)
def dynamics(names):
    by_step=[]
    sources=[]
    original=auditcode.decode(S/PARENT)
    root_cfg=auditcode.read(S/'config.json')
    for nm in names:
        base=D/nm
        meta=auditcode.read(D/(nm+'.json'))
        adapter=next(x for x in D.glob('*.py') if sha(x)==meta['modifications_sha256'])
        assert sha(D/'run2061.py')==meta['harness_sha256']
        if 'resume_sha256' in meta:assert any(sha(x)==meta['resume_sha256'] for x in D.glob('*.py'))
        raw=auditcode.read(base/'continuation_manifest.json')
        assert all(sha(Path(path))==digest for path,digest in raw['sources_sha256'].items())
        cfg=auditcode.read(base/'config.json')
        assert cfg['injection_schedule'][:2]==root_cfg['injection_schedule']
        assert all(abs(row['rate_m3_s']-.04)<1e-15 for row in cfg['injection_schedule'][1:])
        old=auditcode.decode(Path(raw['checkpoint']))
        assert old.time==original.time
        for k in vars(old):
            if isinstance(getattr(old,k),np.ndarray):
                assert np.array_equal(getattr(old,k),getattr(original,k),equal_nan=True),k
        src=Path(raw['source'])
        lineage=src/'lineage.json'
        if lineage.exists():
            info=auditcode.read(lineage)
            assert info['supply_sha256']==sha(src/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl')
            assert sha(src/'results/history.csv')==sha(Path(info.get('parent',info.get('source')))/'results/history.csv')
        sources.append(dict(run=nm,actual_checkpoint=str(raw['checkpoint']),checkpoint_sha256=sha(Path(raw['checkpoint'])),
                         adapter=adapter.name,adapter_sha256=sha(adapter),prefix_history_sha256=sha(src/'results/history.csv')))
        gj=records(base,'implicit_front/iterations.jsonl')
        ct=records(base,'contact_traction/iterations.jsonl')
        moving=lines(base/'old_aperture_initialization.jsonl')
        coupled=lines(base/'coupled_acceptance.jsonl')
        for rec in lines(base/'capture/accepted_full_index.jsonl'):
            new=auditcode.decode(Path(rec['full_state']['path']))
            cert=next(x for x in coupled if x['time_s']==new.time and x['width_sha256']==auditcode.array_sha(new.w))
            assert cert['kind']=='converged_extended_front' and cert['old_time_s']==old.time
            branch=[x for x in gj if x['attempt']==cert['attempt'] and x['phase']=='extended']
            success=[x for x in branch if x['status']==1 and x.get('ehl',{}).get('entered')]
            assert success and success[-1]==branch[-1]
            close=success[-1]['post_ehl_closed']
            assert close['closed_unchanged_from_ehl'] and close['width_pressure_unchanged_from_ehl']
            assert np.array_equal(close['closed_from_ehl'],new.closed) and not close['solved_contact_state_modified']
            if moving:
                guess=next(x for x in moving if x['attempt']==cert['attempt'])
                assert guess['initial_width_sha256']==auditcode.array_sha(old.w)
                assert guess['old_time_s']==old.time and abs(new.time-old.time-guess['dt_s'])<1e-12
                assert len(success)>=2 and not guess['predictor_accepted']
            elif adapter.name=='direct_front.py':
                raise RuntimeError('Missing old aperture initialization record')
            traction=[x for x in ct if x['old_time_s']==old.time and abs(x['dt_s']-(new.time-old.time))<1e-12
                      and not x['release_ids'] and np.array_equal(x['contact_ids'],new.closed)
                      and np.array_equal(x['fluid_pressure_pa'],new.pFluid[new.closed])]
            assert traction or not len(new.closed),('Unmatched actual contact state',nm,new.time)
            margin=None
            if traction:
                c=traction[-1]
                assert not c['pressure_clipped']
                check=np.array(c['total_elastic_traction_pa'])-np.array(c['fluid_pressure_pa'])
                assert np.array_equal(check,c['reaction_pa'])
                assert np.all(check>=-np.array(c['arithmetic_tolerance_pa']))
                margin=float(check.min())
            by_step.append(dict(branch=nm,clock_s=float(new.time),attempt=cert['attempt'],checked_moving_maps=len(success),
                       old_aperture_initialization=bool(moving),contact_cells=int(len(new.closed)),min_contact_reaction_pa=margin))
            old=new
        original=old
    return sources,by_step
def seal(names):
    result=track(names)
    sources,records=dynamics(names)
    assert len(records)==result['new_steps']
    audits={}
    for nm in names:
        if (D/nm/'execution.json').exists():
            answer=do_audit(D/nm)
            assert answer['passed'],answer
            audits[nm]=answer
    end=audits.get(names[-1])
    target=bool(end and end['terminal'] and len(audits)==len(names))
    if target:
        assert abs(result['added_volume_m3']-3.6)<1e-10
        assert sum(a['accepted_tail_steps_independently_checked'] for a in audits.values())==result['new_steps']
        assert len(lines(D/names[-1]/'capture'/'accepted_full_index.jsonl'))==end['history_rows']-end['source_rows']
    summary=dict(terminal_validated=target,branches=names,checked=result['checked'],prefix_rows=369,tail_steps=result['new_steps'],
             full_rows=369+result['new_steps'],last=result['last'],accepted_state_sources=sources,verified_contact_records=records,
             segment_audits=audits,script_sha256=sha(Path(__file__)),all_checks_passed_for_recorded_steps=True)
    if target:
        st=next((D/names[-1]/'results').glob('state_00115.*s.npz'))
        assert abs(float(np.load(st)['time_s'])-result['last']['time_s'])<1e-7
        summary.update(terminal_field_file=str(st),terminal_sha256=sha(st),history=str(D/names[-1]/'results/history.csv'),
                       terminal_native_validation=str(D/names[-1]/'results/validation.json'),terminal_independent_audit=str(D/names[-1]/'independent_audit.json'))
    dump(D/'segment_audit.tmp',summary);(D/'segment_audit.tmp').replace(D/'segment_audit.json')
    return summary
if __name__=='__main__':
    summary=seal(sys.argv[1:])
    print(json.dumps({k:v for k,v in summary.items() if k not in ('accepted_state_sources','verified_contact_records','segment_audits')},ensure_ascii=False,indent=2))

