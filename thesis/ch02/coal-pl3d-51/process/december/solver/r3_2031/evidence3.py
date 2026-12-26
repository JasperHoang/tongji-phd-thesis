"""Independent link audit from the archived source to each retained endpoint."""
from resume3 import ROOT as W,D,S,V,P,read,write,rows,sha,lines
import csv,json,sys,numpy as np,hashlib
from verify import decode
def digest(array):return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
def check():
    q=read(W/'qualified.json')
    assert q['passed'] and q['terminal_qualified'] and q['preserved_prefix']
    original=next(x for x in read(V/'snapshot/comparison.json')['source_rows'] if int(x['depth_m'])==D)
    path=P(original['source']);m=read(P(original['source_run'])/'continuation_manifest.json')
    assert sha(path)==original['source_sha256']==sha(W/'initial/capture/checkpoint.npz')
    assert sha(path.with_name(path.stem+'_schema.json'))==original['source_schema_sha256']==sha(W/'initial/capture/checkpoint_schema.json')
    assert original['geometry_audit']['passed'] and original['exact_supply_certificate']
    assert sha(P(original['source_run'])/'results/history.csv')==sha(W/'initial/results/history.csv')
    assert sha(P(original['source_run'])/'config.json')==sha(W/'initial/config.json')
    initial=decode(path);cert=read(W/q['branches'][0]/'prefix_certificate.json')
    e=cert['exact_checkpoint_supply_certificate']
    assert e['passed'] and abs(initial.time-e['time_s'])<1.e-10 and cert['all_prefix_rows_pressure_and_global_mass_checked']
    for a,k in [('w','width_sha256'),('pFluid','fluid_pressure_sha256'),('Ffront','front_sha256'),('LkOff','actual_leakoff_sha256')]:
        assert digest(getattr(initial,a))==e[k]
    assert np.min(initial.pFluid[initial.EltCrack])>=0 and np.min(initial.w)>=-1.e-10
    assert abs(initial.LkOffTotal-original['leakoff_m3'])<1.e-10
    assert abs(initial.w.sum()*initial.mesh.EltArea-original['volume_m3'])<1.e-10
    terminal=decode(P(q['full_state']['path']))
    assert np.array_equal(terminal.mesh.CenterCoor,initial.mesh.CenterCoor)
    assert sha(P(q['full_state']['path']))==q['full_state']['sha256']
    schedule=original['config']['injection_schedule']
    assert schedule[-1]['rate_m3_s']==3.2 and q['tail_rate_m3_min']==192.
    for b in q['branches']:
        a=read(W/b/'continuation_manifest.json')
        assert a['mode']==m['mode'] and a['accelerated_tail_rate_m3_min']==192.
        assert all(sha(P(name))==value for name,value in a['sources_sha256'].items())
        launch=read(W/(b+'_launch.json'))
        assert sha(P(launch['args'][0]))==launch['original_sha256']==m['sources_sha256'][launch['args'][0]]
        assert sha(W/(b+'_entry.py.txt'))==launch['effective_sha256']
        guess=W/b/'first_guess.json'
        if guess.exists():
            item=read(guess);assert sha(P(item['path']))==item['sha256']
            with np.load(item['path']) as z:
                assert not bool(z['accepted']) and float(z['minimum_pressure_pa'])>=0 and int(z['status'])==1
                assert np.array_equal(z['ids'],initial.EltRibbon) and abs(float(z['old_time'])-initial.time)<1.e-10
    assert abs((terminal.time-initial.time)*3.2+original['added_volume_m3']-3.6)<1.e-10
    assert abs(terminal.w.sum()*terminal.mesh.EltArea+terminal.LkOffTotal-q['seed_volume_m3']-3.6)/(3.6+q['seed_volume_m3'])<1.e-6
    history=rows(W/q['branches'][-1]/'results/history.csv')
    assert len(history)==q['history_rows'] and history[:q['prefix_rows']]==rows(P(original['source_run'])/'results/history.csv')
    report=dict(passed=True,depth_m=D,source_snapshot=str(V/'snapshot/comparison.json'),source_sha256=original['source_sha256'],
        original_entry=m['mode'],historical_schedule=schedule,raw_checkpoint_time_s=initial.time,starting_volume_m3=original['added_volume_m3'],
        full_history_prefix_unchanged=True,seed_volume_m3=q['seed_volume_m3'],terminal_hash=q['full_state']['sha256'],
        independent_terminal_audit_passed=read(P(q['independent_terminal_audit']))['passed'],native_validation_passed=read(P(q['native_validation']))['passed'],
        terminal_time_s=terminal.time,terminal_volume_m3=float(terminal.w.sum()*terminal.mesh.EltArea),terminal_leakoff_m3=terminal.LkOffTotal,
        actual_added_volume_m3=(terminal.time-initial.time)*3.2+original['added_volume_m3'],max_aperture_mm=float(terminal.w.max())*1000.,
        accepted_steps=q['accepted_steps'],history_rows=q['history_rows'],x_grid_spacing_m=terminal.mesh.hx,y_grid_spacing_m=terminal.mesh.hy)
    assert report['independent_terminal_audit_passed'] and report['native_validation_passed']
    write(W/'source_to_endpoint.json',report)
    with (W/'accepted_steps.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=q['steps'][0]);writer.writeheader();writer.writerows(q['steps'])
    print('verified',D,report['terminal_time_s'],report['actual_added_volume_m3'],report['terminal_hash'])
if __name__=='__main__':check()
