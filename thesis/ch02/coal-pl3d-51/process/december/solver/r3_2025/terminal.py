"""Replay original independent audit, cross-check raw and plotting arrays, and replay full mass history."""
from prepare import *
from verify import verify,decode,asgrid,pumped
import numpy as np
def rows(run):
    with (run/'results/history.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def main(run):
    assert run.resolve().parent==A
    execution=read(run/'execution.json'); assert execution['return_code']==0 and execution['native_reached_target'] and execution['sources_unchanged']
    v=P(read(A/'source/resume.json')['entry']).parent
    assert sha(v/'authorized_audit_full_continuation.py')==read(run/'continuation_manifest.json')['sources_sha256'][str(v/'authorized_audit_full_continuation.py')]
    call=subprocess.run([sys.executable,'-B',str(v/'authorized_audit_full_continuation.py'),'--run',str(run),'--require-terminal'],capture_output=True,encoding='utf8',cwd=A)
    (A/(run.name+'_terminal.log')).write_text(call.stdout+'\n'+call.stderr,'utf8')
    print(call.returncode,call.stdout[:380],call.stderr[:380])
    assert call.returncode==0
    independent=read(run/'independent_continuation_audit.json');native=read(run/'results/validation.json')
    assert independent['passed'] and independent['require_terminal'] and native['passed']
    hist=rows(run); prefix=rows(A/'source')
    assert hist[:len(prefix)]==prefix
    cfg=read(run/'config.json'); old_cfg=read(A/'source/config.json')
    seed=read(A/'source/results/summary.json')
    ts,vs=seed['seed_time_s'],seed['seed_volume_m3']
    errors=[];local_errors=[]
    for j,row in enumerate(hist):
        t=float(row['time_s']);v0=float(row['volume_m3']);leak=float(row['leakoff_m3'])
        amount=pumped(cfg,t,ts)
        assert abs(amount-pumped(old_cfg,t,ts))<1e-10 and abs(amount-float(row['pumped_since_seed_m3']))<1e-9
        errors.append(abs(v0+leak-(vs+amount))/(vs+amount))
        if j>0:
            assert t>lastt
            local_errors.append(abs(v0-lastv+leak-lastleak-(amount-lastamount))/v0)
        lastv,lastleak,lastt,lastamount=v0,leak,t,amount
    assert max(errors)<1.e-6 and max(local_errors)<1.e-6 and abs(lastamount-3.6)<1.e-10
    origin=A/'source'; chain=[]; node=run
    while True:
        assert node.parent==A
        verify(node)
        branch=read(A/(node.name+'_verified.json'))
        chain=branch['steps']+chain
        manifest=read(node/'continuation_manifest.json');source=P(manifest['source'])
        resume=read(source/'resume.json')
        assert sha(P(manifest['checkpoint']))==resume['parent_sha256']==sha(P(resume['parent']))
        if source==origin:break
        node=P(resume['parent']).parents[2]
    assert len(chain)==len(hist)-len(prefix)
    assert all(abs(r['time_s']-float(h['time_s']))<1e-10 for r,h in zip(chain,hist[len(prefix):]))
    last=chain[-1]; final=P(last['raw']);fr=decode(final);grid=asgrid(fr,2025)
    snap=next(f for f in (run/'results').glob('state_*.npz') if abs(np.load(f,allow_pickle=False)['time_s']-lastt)<1.e-8)
    equal={}
    with np.load(snap,allow_pickle=False) as g:
        for key in ('x_m','depth_m','fill_fraction','aperture_m','fluid_pressure_pa','net_pressure_pa','front_segments_m','active','time_s'):
            equal[key]=bool(np.array_equal(g[key],grid[key],equal_nan=True))
    print('grid agreement',equal)
    assert all(equal.values())
    f=grid['fill_fraction'].reshape(int(grid['ny']),int(grid['nx']))
    met=dict(L_m=float(f.sum(axis=1).max()*grid['hx_m']),H_m=float(f.sum(axis=0).max()*grid['hy_m']),W_mm=float(np.max(fr.w)*1000),area_m2=float(f.sum()*fr.mesh.EltArea),volume_m3=float(fr.w.sum()*fr.mesh.EltArea))
    report=dict(passed=True,depth_m=2025,source=read(origin/'resume.json'),preserved_prefix=True,prefix_rows=len(prefix),history_rows=len(hist),new_steps=len(chain),
      elapsed_s=last['elapsed_s'],raw_time_s=last['time_s'],added_volume_m3=lastamount,seed_volume_m3=vs,seed_time_s=ts,tail_m3_s=cfg['injection_schedule'][-1]['rate_m3_s'],
      full_history_max_relative_balance_error=max(errors),full_history_max_step_error=max(local_errors),tail_max_relative_balance_error=max(s['cumulative_mass_rel'] for s in chain),
      tail_max_step_relative_error=max(s['step_mass_rel'] for s in chain),tail_max_width_R=max(s['width_R'] for s in chain),tail_min_abs_p_pa=min(s['min_p_pa'] for s in chain),
      tail_max_front_retreat_m2=max(s['front_retreat_m2'] for s in chain),leakoff_total_m3=last['leakoff'],metrics=met,
      full_state=dict(path=str(final),sha256=sha(final)),snapshot=dict(path=str(snap),sha256=sha(snap),exact_fields=equal),
      history=str(run/'results/history.csv'),native_validation=str(run/'results/validation.json'),independent_terminal_audit=str(run/'independent_continuation_audit.json'),
      native_check_count=len(native['checks']),terminal_check_count=independent['check_count'],steps=chain)
    write(A/'qualified.json',report)
    with (A/'accepted.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,fieldnames=list(last));writer.writeheader();writer.writerows(chain)
    print('terminal summary',met,last)
if __name__=='__main__': main(A/sys.argv[1])

