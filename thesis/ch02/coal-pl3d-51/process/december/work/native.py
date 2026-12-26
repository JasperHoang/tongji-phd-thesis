"""Restart preserved PL3D states. Keep all native physics and checks intact.
The driver translates output & evidence roots and stops on severely stalled progress.
"""
from pathlib import Path as P
import json, sys, os, hashlib, csv, shutil, subprocess, traceback, time
W=P(__file__).resolve().parents[1]
S=next(W.parent.glob('薄煤层工程响应型可压裂性综合交付包_*/*_煤层PL3D_150m_3m_180s_20261027'))
V=next(S.parent.glob('27_PL3D*'))
def read(p):return json.loads(p.read_text('utf-8-sig'))
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cpy(p,q):
    q.parent.mkdir(exist_ok=True,parents=True)
    if not q.exists():shutil.copyfile(p,q)
    assert sha(p)==sha(q)
def prepare(d):
    cid='z'+str(d)
    sel=next(r for r in read(V/'snapshot/selection.json')['selected'] if r['case_id']==cid)
    checkpoint=P(sel['source'])
    assert sha(checkpoint)==sel['source_sha256']
    dest=W/'solver'/cid/'prefix'
    run=checkpoint.parents[2]; a=run.parents[1]
    orig=next(q for q in read(a/'formal_launches.json') if q['case_id']==cid)
    script=next(P(name) for name in orig['command'] if name.endswith('.py'))
    m=read(run/'continuation_manifest.json')
    ancestor=P(m['source'])
    t=read(ancestor/'results/summary.json')['seed_time_s'] + sel['elapsed_s']
    cfg=read(run/'config.json')
    hist=list(csv.DictReader((run/'results/history.csv').open(encoding='utf-8-sig')))
    assert abs(float(hist[-1]['time_s'])-t)<1e-10
    dt=t-float(hist[-2]['time_s'])
    idx=json.loads((run/'capture/accepted_full_index.jsonl').read_text('utf8').splitlines()[-1])
    assert idx['full_state']['sha256']==sha(checkpoint) and abs(idx['time_s']-t)<1.e-10
    cpy(checkpoint,dest/'capture/checkpoint.npz')
    cpy(checkpoint.with_name(checkpoint.stem+'_schema.json'),dest/'capture/checkpoint_schema.json')
    cpy(run/'config.json',dest/'config.json')
    for p in (run/'results').iterdir():
        if p.is_file() and (p.name in ('seed_state.npz','seed_state_front.csv','seed_checks.json','coordinate_metadata.json','geology_metadata.json','history.csv') or p.name.startswith('state_')):cpy(p,dest/'results'/p.name)
    su=read(ancestor/'results/summary.json')
    su.update(derived_prefix_only=True,reached_final_time=False,original_run=str(run),restored_prefix_raw_time_s=t,administrative_summary_reconstructed_from_original_seed=True)
    write(dest/'results/summary.json',su)
    spool=P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])
    certs={}
    for p in (ancestor/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl',spool/'accepted_supply_guard/accepted_supply.jsonl'):
        for line in p.read_text('utf-8-sig').splitlines():
            if line.strip():
                c=json.loads(line)
                if c['time_s']<=t+1e-10 and c.get('passed') is True:certs[json.dumps(c,sort_keys=True)]=c
    journal=dest/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl'
    journal.parent.mkdir(parents=True,exist_ok=True)
    journal.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in certs.values()),'utf8')
    cpy(run/'continuation_manifest.json',dest/'ancestor_continuation_manifest.json')
    rate=cfg['injection_schedule'][-1]['rate_m3_s']*60
    assert abs(sel['added_volume_m3']+(cfg['final_time_s']-t)*rate/60-3.6)<1e-9
    info=dict(depth=d,parent_sha256=sha(checkpoint),parent=str(checkpoint),entry=str(script),entry_sha256=sha(script),dt=dt,rate=rate,t=t,added=sel['added_volume_m3'],history_length=len(hist),certs=len(certs),final_time=cfg['final_time_s'])
    write(dest/'resume.json',info)
    print(d,'time',t,'rate',rate,'last dt',dt,len(hist),len(certs),flush=True)
    return info
def worker(d,kind):
    root=W/'solver'/('z'+str(d)); src=root/('second' if kind.startswith('direct') else 'prefix'); info=read(src/'resume.json')
    out=root/kind; script=P(info['entry']); assert sha(script)==info['entry_sha256']
    tmp=root/'tmp'
    tmp.mkdir(exist_ok=True)
    os.environ.update(TEMP=str(tmp),TMP=str(tmp),MPLCONFIGDIR=str(tmp))
    seed=info['dt']
    maxi={2019:.002,2034:.25,2040:.25,2043:.1,2067:.25,2070:.25}[d]
    if kind.startswith('wide'):
        seed={2019:.025,2034:.1,2040:.08,2043:.1,2067:.1,2070:.1}[d]
        maxi=max(maxi,seed)
        if d in (2040,2067,2070):script=S/'a232/code/continue_full_state.py'
        if kind=='wide_acc':
            seed={2019:.014,2034:.035,2040:.11,2043:.10,2067:.1,2070:.045}[d]
            maxi=seed
    if d==2070 and kind.startswith('native'):maxi=seed
    if d==2043 and kind.startswith('native'):maxi=seed
    if kind.startswith('direct'):
        seed=.084 if kind=='direct' else .056
        maxi=seed
    sys.argv=[str(script),'--source',str(src),'--checkpoint','capture/checkpoint.npz','--output',str(out),'--max-dt',repr(maxi),'--tail-rate',repr(info['rate'])]
    if d!=2070 or kind.startswith('wide'):sys.argv+=['--initial-dt',repr(seed)]
    sys.path.insert(0,str(script.parent))
    # All diagnostic spools, configurations and case outputs use the new workspace.
    source=script.read_text('utf-8-sig')
    if kind.startswith('direct'):
        direct_module=root/'direct_front.py'
        sys.path.insert(0,str(root))
        source=source.replace('    frozen = {str(p):',f'    sources.append(Path({str(direct_module)!r}))\n    frozen = {{str(p):')
        source=source.replace('        coupling = GlobalizedFront(','''        import types, direct_front
        direct_front.install(output,types.SimpleNamespace(mode="alpha95"))
        coupling = GlobalizedFront(''')
    if kind=='wide_acc':
        script2=W/'solver/z2064/anderson.py'
        local_exp=root/'anderson.py'
        cpy(script2,local_exp)
        source=source.replace('    frozen = {str(p):',f'    sources.append(Path({str(local_exp)!r}))\n    frozen = {{str(p):')
        source=source.replace('        controller.run()', '        import anderson\n        coupling.relaxation = 1.\n        anderson.install(locals())\n        controller.run()')
        sys.path.insert(0,str(root))
    if kind.startswith('wide') and 'sim.fixedTmStp = float' not in source:
        source=source.replace('        controller.run()', '        sim.fixedTmStp = float(args.initial_dt)\n        controller.run()')
    assert 'output.relative_to(ROOT)' in source
    source=source.replace('output.relative_to(ROOT)',f'output.relative_to(Path({str(root)!r}))')
    source=source.replace('from ssd_v15.repairs import Composite', '''from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    old_load=repairs.load
    def remap(fn,*args,**kwargs):
        mod=old_load(fn,*args,**kwargs)
        if fn=="evidence_spool.py":mod.SSD_ROOT=output.parent/"spool"
        return mod
    repairs.load=remap''')
    # Protect against millions of negligible accepted steps without skipping or rescaling any step.
    pattern='            before = self.output_history.journal_count'
    assert pattern in source
    source=source.replace(pattern,pattern+f'''
            if before>=5 and fr.time-{info["t"]}<before*0.0005 and fr.time < requested_target-1e-9:
                raise RuntimeError("Plateau: accepted steps average <0.5 ms. Retain last written and certified checkpoint.")''')
    write(root/(kind+'_launch.json'),dict(args=sys.argv,original_sha256=sha(script),executed_sha256=hashlib.sha256(source.encode()).hexdigest(),pid=os.getpid(),io_redirected=True))
    (root/(kind+'_entry.py.txt')).write_text(source,'utf8')
    os.chdir(root)
    exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script)})
def batch(kind,depths):
    tasks=[]
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MPLBACKEND='Agg')
    for d in depths:
        root=W/'solver'/('z'+str(d))
        if not (root/'prefix/resume.json').exists():prepare(d)
        if (root/kind).exists():continue
        with (root/(kind+'.log')).open('wb') as f:
            proc=subprocess.Popen([sys.executable,'-B','-u',str(P(__file__).resolve()),'worker',str(d),kind],stdout=f,stderr=subprocess.STDOUT,cwd=root,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        print(kind,d,proc.pid,flush=True); tasks.append((d,proc))
    while tasks:
        for d,proc in tasks.copy():
            if proc.poll() is not None:
                print(d,proc.returncode,flush=True);tasks.remove((d,proc))
        if tasks:time.sleep(5)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    else:batch(sys.argv[1],list(map(int,sys.argv[2:])) or [2019,2034,2040,2043,2067,2070])

