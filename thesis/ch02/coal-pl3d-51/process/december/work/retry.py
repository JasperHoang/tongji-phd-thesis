from native import *
from verify import lines,verify
import argparse
def make(d,run,base):
    root=W/'solver'/f'z{d}'; prev=root/'prefix'
    r=read(run.parent/(run.name+'_verified.json'))['steps'][-1]
    p=P(r['raw'])
    assert sha(p)==r['sha256']
    cpy(p,base/'capture/checkpoint.npz')
    cpy(p.with_name(p.stem+'_schema.json'),base/'capture/checkpoint_schema.json')
    cpy(run/'config.json',base/'config.json')
    for f in (run/'results').iterdir():
        if f.name.startswith(('state_','seed_')) or f.name in ('coordinate_metadata.json','geology_metadata.json','history.csv'):cpy(f,base/'results'/f.name)
    summary=read(prev/'results/summary.json');summary.update(original_run=str(run),restored_prefix_raw_time_s=r['time_s'])
    write(base/'results/summary.json',summary)
    name='accepted_supply_guard/accepted_supply.jsonl'
    journal=base/'patch_evidence'/name;journal.parent.mkdir(exist_ok=True,parents=True)
    certs={}
    prev=P(read(run/'continuation_manifest.json')['source'])
    for folder in [prev/'patch_evidence',P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])]:
        for row in lines(folder/name):
            if row['passed'] and row['time_s']<=r['time_s']+1e-10:certs[json.dumps(row,sort_keys=True)]=row
    journal.write_text(''.join(json.dumps(c)+'\n' for c in certs.values()),'utf-8')
    info=read(root/'prefix/resume.json')
    info.update(t=r['time_s'],dt=r['dt'],parent=str(p),parent_sha256=sha(p),added=r['added_m3'],certs=len(certs),history_length=len((run/'results/history.csv').read_text('utf8').splitlines())-1)
    write(base/'resume.json',info)
def start(d,name,dt,mode,init):
    root=W/'solver'/f'r2_{d}';root.mkdir(exist_ok=True)
    if init=='latest':
        prev=W/'solver'/f'z{d}'/'native2'
    elif init=='wide0':
        prev=W/'solver'/f'z{d}'/'wide'
    else:prev=root/init
    src=root/('s_'+init)
    if not (src/'resume.json').exists():make(d,prev,src)
    info=read(src/'resume.json')
    assert sha(src/'capture/checkpoint.npz')==info['parent_sha256']
    script=S/'a232/code/continue_full_state.py'
    if 'v' in mode:script=S/'a224/code/high_rate_continue_full_state.py'
    out=root/name
    tmp=root/('tmp_'+name);tmp.mkdir()
    os.environ.update(TEMP=str(tmp),TMP=str(tmp),MPLCONFIGDIR=str(tmp))
    if d==2040 and (root/'tmp_pred1/b106_front_20261008_cache').is_dir():
        os.environ.update(TEMP=str(root/'tmp_pred1'),TMP=str(root/'tmp_pred1'),MPLCONFIGDIR=str(root/'tmp_pred1'))
    sys.argv=[str(script),'--source',str(src),'--checkpoint','capture/checkpoint.npz','--output',str(out),'--max-dt',repr(dt),'--initial-dt',repr(dt),'--tail-rate',repr(info['rate'])]
    sys.path[:0]=[str(script.parent),str(root)]
    source=script.read_text('utf-8-sig')
    if 'v' in mode:source=source.replace('        controller.run()', '        sim.fixedTmStp = float(args.initial_dt)\n        controller.run()')
    source=source.replace('output.relative_to(ROOT)',f'output.relative_to(Path({str(root)!r}))')
    source=source.replace('from ssd_v15.repairs import Composite', '''from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    old_load=repairs.load
    def remap(fn,*args,**kwargs):
        mod=old_load(fn,*args,**kwargs)
        if fn=="evidence_spool.py":mod.SSD_ROOT=output.parent/"spool"
        return mod
    repairs.load=remap''')
    modules=[]
    if 'd' in mode:
        modules.append(W/'solver/z2067/direct_front.py')
        source=source.replace('        coupling = GlobalizedFront(','''        import types, direct_front
        direct_front.install(output,types.SimpleNamespace(mode="alpha95"))
        coupling = GlobalizedFront(''')
    if 'a' in mode:
        modules.append(W/'solver/z2064/anderson.py')
        source=source.replace('        controller.run()', '        import anderson\n        coupling.relaxation = 1.\n        anderson.install(locals())\n        controller.run()')
    source=source.replace('        controller.run()', '''        coupling.backtracks=1
        controller.run()''')
    if 'x' in mode:
        modules.append(W/'work/boost.py')
        source=source.replace('        controller.run()',f'        import boost\n        boost.install(locals(),{mode!r})\n        controller.run()')
    pattern='            before = self.output_history.journal_count'
    source=source.replace(pattern,pattern+f'''
            if (output.parent/(output.name+'.stop')).exists() or (before>=3 and fr.time-{info["t"]}<before*0.0004 and fr.time < requested_target-1e-9):
                raise RuntimeError("Stop after last saved step")''')
    for p in modules:
        target=tmp/p.name;cpy(p,target)
        source=source.replace('    frozen = {str(p):',f'    sources.insert(0,Path({str(target)!r}))\n    frozen = {{str(p):')
    sys.path.insert(0,str(tmp))
    write(root/(name+'_launch.json'),dict(args=sys.argv,mode=mode,original_sha256=sha(script),executed_sha256=hashlib.sha256(source.encode()).hexdigest(),pid=os.getpid(),io_redirected=True))
    (root/(name+'_entry.py.txt')).write_text(source,'utf8')
    os.chdir(root)
    try:exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script)})
    finally:
        if (out/'capture/accepted_full_index.jsonl').exists():verify(out)
if __name__=='__main__':
    d=int(sys.argv[1]);name=sys.argv[2]
    root=W/'solver'/f'r2_{d}';root.mkdir(exist_ok=True)
    print(root,name,os.getpid(),flush=True)
    with (root/(name+'.log')).open('w',encoding='utf8',buffering=1) as fd:
        sys.stdout=fd;sys.stderr=fd
        try:start(d,name,float(sys.argv[3]),sys.argv[4],sys.argv[5] if len(sys.argv)>5 else 'latest')
        except Exception:traceback.print_exc();raise SystemExit(1)

