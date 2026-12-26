"""Recheck startup states, neighbor rule, aperture and pressure constraints on every accepted full state."""
from terminal import *
from verify import hasha
def diagnostics(run,name):
    f=run/'patch_evidence'/name
    if not f.exists():f=P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])/name
    return lines(f)
def audit(q):
    assert q['passed'] and q['depth_m']==2025
    assert sha(P(q['source']['parent']))==q['source']['parent_sha256']==sha(A/'source/capture/checkpoint.npz')
    assert sha(A/'source/results/history.csv')==sha(P(q['source']['parent']).parents[2]/'results/history.csv')
    assert sha(A/'source/config.json')==sha(P(q['source']['parent']).parents[2]/'config.json')
    assert sha(A/'direct_front.py')==sha(W/'solver/z2067/direct_front.py') and sha(A/'anderson.py')==sha(W/'solver/z2064/anderson.py')
    old=decode(A/'source/capture/checkpoint.npz')
    checked=[];runs={}
    for s in q['steps']:
        p=P(s['raw']);assert sha(p)==s['sha256'];fr=decode(p)
        run=p.parents[2]
        assert run.parent==A
        if run.name not in runs:
            raw=read(A/(run.name+'_launch.json'))
            script=P(raw['args'][0])
            launched=A/(run.name+'_driver.py.txt')
            entry=A/(run.name+'_entry.py.txt')
            assert raw['executed_sha256']==hashlib.sha256(entry.read_text('utf8').encode('utf8')).hexdigest() and raw['original_sha256']==sha(script)
            assert sha(script)==read(A/'input_validation.json')['entry_sha256']
            assert sha(launched)==sha(A/'launch.py') or any(sha(launched)==sha(x) for x in A.glob('launch*.py'))
            runs[run.name]=dict(entry_text_lf_sha256=raw['executed_sha256'],entry_file_sha256=sha(entry),launch_sha256=sha(launched))
            certs=diagnostics(run,'accepted_supply_guard/accepted_supply.jsonl')
            front=diagnostics(run,'implicit_front/iterations.jsonl')
            contact=diagnostics(run,'contact_traction/iterations.jsonl')
            cc=lines(run/'coupled_acceptance.jsonl')
            first=lines(run/'old_aperture_initialization.jsonl') if (run/'old_aperture_initialization.jsonl').exists() else []
            assert sha(P(read(run/'continuation_manifest.json')['checkpoint']))==sha(P(q['source']['parent']) if not checked else P(checked[-1]['path']))
        neighbors=np.unique(old.mesh.NeiElements[old.EltTip].flatten())
        far=np.setdiff1d(fr.fully_traversed,neighbors)
        assert not len(far)
        gross=float(fr.w.sum()*fr.mesh.EltArea+fr.LkOffTotal)
        balance=gross-s['added_m3']-q['seed_volume_m3']
        assert abs(balance)/(s['added_m3']+q['seed_volume_m3'])<1e-6
        assert not len(np.setdiff1d(old.EltChannel,fr.EltChannel))
        assert np.isfinite(fr.pFluid[fr.EltCrack]).all() and np.isfinite(fr.pNet[fr.EltCrack]).all()
        cert=next(c for c in certs if abs(c['time_s']-fr.time)<1.e-10 and c['passed'] and c['fluid_pressure_sha256']==hasha(fr.pFluid))
        ids=np.asarray(cert['limited_ids'],int)
        assert np.all(abs(fr.pFluid[ids]-1.)<=.01) and np.all(fr.LkOff[ids]>=0.)
        coup=next(c for c in cc if c['time_s']==fr.time and c['width_sha256']==hasha(fr.w))
        assert coup['kind']=='converged_extended_front' and coup['old_time_s']==old.time
        actual=[x for x in front if x['attempt']==coup['attempt'] and x['phase']=='extended']
        valid=[x for x in actual if x['status']==1 and x['ehl']['entered']]
        assert valid and valid[-1]==actual[-1]
        post=valid[-1]['post_ehl_closed']
        assert post['closed_unchanged_from_ehl'] and post['width_pressure_unchanged_from_ehl'] and not post['solved_contact_state_modified']
        assert np.array_equal(post['closed_from_ehl'],fr.closed)
        if first:
            ini=next(x for x in first if x['attempt']==coup['attempt'])
            assert len(valid)>=2 and not ini['predictor_accepted'] and ini['initial_width_sha256']==hasha(old.w)
        if len(fr.closed):
            c=next(c for c in contact if c['old_time_s']==old.time and abs(c['dt_s']-s['dt'])<1e-12 and not c['release_ids'] and np.array_equal(c['contact_ids'],fr.closed) and np.array_equal(c['fluid_pressure_pa'],fr.pFluid[fr.closed]))
            assert not c['pressure_clipped']
            check=np.array(c['total_elastic_traction_pa'])-np.array(c['fluid_pressure_pa'])
            assert np.array_equal(check,c['reaction_pa']) and np.all(check>=-np.array(c['arithmetic_tolerance_pa']))
        checked.append(dict(path=str(p),accepted_dt_s=s['dt'],total_m3=s['added_m3'],gross_minus_seed_minus_injected_m3=balance,active_cells=len(fr.EltCrack),closed_cells=len(fr.closed),traversed_count=len(fr.fully_traversed),traversed_outside_old_tip_neighbors=far.tolist(),carter_max_m3=cert['potential_Carter_volume_m3'],actual_m3=float(fr.LkOff.sum()),min_fluid_p_pa=float(fr.pFluid[fr.EltCrack].min()),limited=ids.tolist(),limited_leakoff_m3=fr.LkOff[ids].tolist(),ehl_maps=len(valid),unrelaxed_R=s['width_R']))
        old=fr
    return dict(passed=True,original_runtimes=runs,old_source_and_config_copied_byte_exact=True,all_previous_channels_preserved=True,steps=checked)
if __name__=='__main__':
    report=audit(read(A/'qualified.json'))
    write(A/'neighbor_and_mass_check.json',report)
    print([(P(x['path']).name,x['traversed_count'],x['gross_minus_seed_minus_injected_m3']) for x in report['steps']])
