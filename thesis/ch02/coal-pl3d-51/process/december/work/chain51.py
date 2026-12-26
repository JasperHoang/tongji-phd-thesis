"""Cross-check the selected PL3D branch steps and re-evaluate pumping and storage."""
from front51 import *
import csv
def confirm(d,q):
    control=find(ROWS,d);cfg=control['config'];v0=control['seed_volume_m3'];t0=control['seed_time_s']
    prior=P(control['source'])
    assert sha(prior)==control['source_sha256']
    times=[];summary=[];old=decode(prior)
    prior_t=old.time;prior_v=float(old.w.sum()*old.mesh.EltArea)
    prior_loss=float(old.LkOffTotal);prior_pump=pumped(cfg,prior_t,t0)
    if d==2073:
        hist=read(W/'solver/r3_2073alt/strict/continuation_manifest.json')
        mid=P(hist['source'])/'capture/checkpoint.npz';m=decode(mid)
        assert m.time>old.time and abs(pumped(cfg,m.time,t0)-q['starting_volume_m3'])<1e-9
        assert abs(m.w.sum()*m.mesh.EltArea+m.LkOffTotal-v0-q['starting_volume_m3'])<1.e-6
        old=m;prior_t=old.time;prior_v=float(old.w.sum()*old.mesh.EltArea)
        prior_loss=float(old.LkOffTotal);prior_pump=pumped(cfg,prior_t,t0)
    for i,k in enumerate(q['steps'],1):
        path=P(k['raw']);assert sha(path)==k['sha256'];state=decode(path)
        t=state.time;dt=t-prior_t;v=float(state.w.sum()*state.mesh.EltArea);leak=float(state.LkOffTotal)
        cumulative=pumped(cfg,t,t0);step=cumulative-prior_pump
        assert np.array_equal(old.mesh.CenterCoor,state.mesh.CenterCoor) and state.mesh.EltArea==old.mesh.EltArea
        assert abs(k['time_s']-t)<1e-10 and dt>0. and abs(dt-k['dt'])<1e-10
        assert abs(cumulative-k['added_m3'])<1e-9 and abs(step-dt*cfg['injection_schedule'][-1]['rate_m3_s'])<1e-10
        assert k['min_p_pa']>=0 and k['front_retreat_m2']<=1e-8 and k['width_R']<=1
        balance_step=abs(v-prior_v+leak-prior_loss-step)/v
        balance_total=abs(v+leak-v0-cumulative)/(v0+cumulative)
        assert max(balance_step,balance_total)<1e-6
        assert leak>=prior_loss-1e-13 and abs(state.LkOff.sum()-leak+prior_loss)<1.e-11
        if d==1977:component_check(path,state,read(P(k['audit'])))
        else:assert np.isfinite(state.pFluid[state.EltCrack]).all() and np.min(state.pFluid[state.EltCrack])>=0
        assert np.isfinite(state.w).all() and np.min(state.w)>=-1e-10
        grid=asgrid(state,d);boundary=grid['front_segments_m'];rings(boundary)
        fill_area=np.sum(grid['fill_fraction'])*grid['hx_m']*grid['hy_m']
        delta=abs(fg.polygon_area(boundary)-fill_area);assert delta<1e-6
        summary.append(dict(depth_m=d,step=i,dt_s=dt,elapsed_s=t-t0,pumped_m3=cumulative,width_R=k['width_R'],p_min_Pa=k['min_p_pa'],
               local_mass_rel=balance_step,cumulative_mass_rel=balance_total,front_retreat_m2=k['front_retreat_m2'],front_area_delta_m2=float(delta),sha256=k['sha256']))
        old=state;prior_t=t;prior_v=v;prior_loss=leak;prior_pump=cumulative
    assert sha(path)==q['full_state']['sha256'] and abs(cumulative-3.6)<1e-9
    return summary
def scan(strict):
    out=W/'work/chain';out.mkdir(exist_ok=True);allrows=[]
    for d in (*GAPS,1998):
        p=W/'solver'/('r3_2073alt' if d==2073 else f'r3_{d}')/'qualified.json'
        if not p.exists():
            assert not strict or d==1998,d
            continue
        q=read(p);target=out/f'{d}.json'
        if target.exists() and read(target)['receipt_sha256']==sha(p):
            ss=read(target)['steps']
        else:
            ss=confirm(d,q)
            write(target,dict(depth_m=d,receipt_sha256=sha(p),steps=ss))
        allrows.extend(ss)
        print(d,len(ss),'verified',ss[-1]['pumped_m3'],flush=True)
    if strict:
        base.write_csv(W/'work/english51/step_checks.csv',allrows)
        print('Steps',len(allrows),'max residual',max(r['width_R'] for r in allrows),'max local',max(r['local_mass_rel'] for r in allrows))
if __name__=='__main__':scan('--final' in sys.argv)

