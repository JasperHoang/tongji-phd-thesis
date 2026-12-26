"""Replay the exact accepted source and the original current-mobility high-rate PL3D."""
from pathlib import Path as P
import os,sys,json,csv,hashlib,shutil
ROOT=P(__file__).resolve().parent; D=2073;assert ROOT.name=='r3_2073alt'
os.chdir(ROOT);TMP=ROOT/'tmp';TMP.mkdir(exist_ok=True)
assert sys.flags.dont_write_bytecode
os.environ.update(TEMP=str(TMP),TMP=str(TMP),MPLCONFIGDIR=str(TMP),MPLBACKEND='Agg',
    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_CACHE_DIR=str(TMP/'b106_front_20261008_cache'))
sys.path.insert(0,str(ROOT.parents[1]/'work'))
from native import W,S,V,read,write,sha,cpy
def lines(path):
    return [json.loads(l) for l in path.read_text('utf-8-sig').splitlines() if l.strip()]
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def stage(run,dest,state,seed_from):
    assert not dest.exists()
    cpy(state,dest/'capture/checkpoint.npz')
    schema=state.with_name(state.stem+'_schema.json')
    cpy(schema,dest/'capture/checkpoint_schema.json')
    cpy(run/'config.json',dest/'config.json')
    hist=rows(run/'results/history.csv'); last=hist[-1]; t=float(last['time_s'])
    rec=lines(run/'capture/accepted_full_index.jsonl')[-1]
    assert abs(t-rec['time_s'])<1.e-10 and rec['full_state']['sha256']==sha(state)
    for p in (run/'results').iterdir():
        if p.is_file() and (p.name.startswith(('seed_','state_')) or p.name in ('coordinate_metadata.json','geology_metadata.json','history.csv')):
            cpy(p,dest/'results'/p.name)
    summary=read(seed_from/'results/summary.json')
    summary.update(derived_prefix_only=True,reached_final_time=False,original_run=str(run),restored_prefix_raw_time_s=t,administrative_summary_reconstructed_from_original_seed=True)
    write(dest/'results/summary.json',summary)
    spool=P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage']); part='accepted_supply_guard/accepted_supply.jsonl'
    certs={}
    for base in [seed_from/'patch_evidence',spool]:
        for x in lines(base/part):
            if x.get('passed') and x['time_s']<=t+1.e-10:certs[json.dumps(x,sort_keys=True)]=x
    journal=dest/'patch_evidence'/part;journal.parent.mkdir(parents=True,exist_ok=True)
    journal.write_text(''.join(json.dumps(x)+'\n' for x in certs.values()),'utf8')
    cfg=read(run/'config.json'); q=cfg['injection_schedule'][-1]['rate_m3_s']
    assert q==12.8 and abs(float(last['pumped_since_seed_m3'])+(cfg['final_time_s']-t)*q-3.6)<1.e-9
    info=dict(depth=D,parent_sha256=sha(state),parent=str(state),schema_sha256=sha(schema),dt=t-float(hist[-2]['time_s']),rate=q*60,
        t=t,added=float(last['pumped_since_seed_m3']),history_length=len(hist),certs=len(certs),final_time=cfg['final_time_s'])
    write(dest/'resume.json',info);print(info,flush=True)
def init():
    row=next(x for x in read(V/'snapshot/comparison.json')['source_rows'] if int(x['depth_m'])==D)
    raw=P(row['source']);run=P(row['source_run']);m=read(run/'continuation_manifest.json')
    assert raw.parents[2]==run and sha(raw)==row['source_sha256'] and row['geometry_audit']['passed'] and row['exact_supply_certificate']
    assert row['config']['injection_schedule']==read(run/'config.json')['injection_schedule']
    if not (ROOT/'initial/resume.json').is_file():stage(run,ROOT/'initial',raw,P(m['source']))
    a=read(ROOT/'initial/resume.json')
    assert a['parent_sha256']==row['source_sha256'] and a['schema_sha256']==row['source_schema_sha256']
    assert abs(row['added_volume_m3']-a['added'])<1.e-10 and abs(row['elapsed_s']+row['seed_time_s']-a['t'])<1.e-10
    row.update(raw_state=str(raw),raw_sha256=sha(raw))
    write(ROOT/'starting_point.json',row)
def launch(label,src,dt,mode):
    source=ROOT/src; out=ROOT/label
    assert not out.exists()
    info=read(source/'resume.json')
    assert sha(source/'capture/checkpoint.npz')==info['parent_sha256'] and info['rate']==768
    case=next(x for x in read(V/'snapshot/comparison.json')['source_rows'] if int(x['depth_m'])==D); orig=read(P(case['source_run'])/'continuation_manifest.json')
    script=S/'code'/('accelerated_volume_v67' if D==2073 else 'accelerated_volume_v85')/'high_rate_continue_full_state.py'
    assert orig['sources_sha256'][str(script)]==sha(script)
    sys.argv=[str(script),'--source',str(source),'--checkpoint','capture/checkpoint.npz','--output',str(out),
         '--max-dt',str(dt),'--initial-dt',str(dt),'--tail-rate',str(info['rate'])]
    sys.path[:0]=[str(ROOT),str(script.parent)]
    geom=S/'code/accelerated_volume_v121'
    sys.path.insert(0,str(geom))
    import geometry_check,exact_geometry
    assert P(geometry_check.__file__).resolve()==geom/'geometry_check.py' and P(exact_geometry.__file__).resolve()==geom/'exact_geometry.py'
    sys.path.pop(0)
    code=script.read_text('utf-8-sig')
    def sub(k,v):
        nonlocal code
        assert code.count(k)==1,k
        code=code.replace(k,v)
    sub('output.relative_to(ROOT)',f'output.relative_to(Path({str(ROOT)!r}))')
    sub('from ssd_v15.repairs import Composite','''from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    old_load=repairs.load
    def remap(fn,*args,**kwargs):
        mod=old_load(fn,*args,**kwargs)
        if fn=="evidence_spool.py":mod.SSD_ROOT=output.parent/"spool"
        return mod
    repairs.load=remap''')
    effective=ROOT/(label+'_entry.py.txt');frozen=[P(__file__).resolve(),effective]
    pre='        sim.fixedTmStp=float(args.initial_dt)\n'
    if 'd' in mode:
        frozen.append(ROOT/'direct_front.py')
        sub('        coupling = GlobalizedFront(','''        import types, direct_front
        direct_front.install(output,types.SimpleNamespace(mode="alpha95"))
        coupling = GlobalizedFront(''')
    if 'a' in mode:
        frozen.append(ROOT/'anderson.py')
        pre+='        import anderson\n        coupling.relaxation=1.\n        anderson.install(locals())\n'
    if 'x' in mode:
        frozen.extend([ROOT/'exact73.py',ROOT/'halo73.py',ROOT/'sweep/probe_007.npz',S/'code/accelerated_volume_v121/geometry_check.py',S/'code/accelerated_volume_v121/exact_geometry.py'])
        pre+=f'        import exact73 as extra\n        extra.install(locals(),{mode!r})\n'
    pre+='        coupling.backtracks=3\n'
    sub('        controller.run()',pre+'        controller.run()')
    sub('    frozen = {str(p):','    sources.extend(['+','.join('Path('+repr(str(p))+')' for p in frozen)+'])\n    frozen = {str(p):')
    sub('    write(output / "continuation_manifest.json", manifest)',f'    manifest.update(r3_method={mode!r},exact_ancillary_geometry_check_v121=True,single_thread=True,requested_dt_s={dt!r},outer_backtracks=3,effective_initial_relaxation=1.)\n    write(output / "continuation_manifest.json", manifest)')
    effective.write_text(code,'utf8')
    write(ROOT/(label+'_launch.json'),dict(depth=D,pid=os.getpid(),args=sys.argv,mode=mode,original_sha256=sha(script),effective_sha256=sha(effective)))
    exec(compile(code,str(script),'exec'),dict(__name__='__main__',__file__=str(script)))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='init':raise ValueError('Prevalidated a121 exact source is required')
    elif op=='run':launch(sys.argv[2],sys.argv[3],float(sys.argv[4]),sys.argv[5])
    elif op=='verify':
        from verify import verify
        verify(ROOT/sys.argv[2])
    elif op=='stage':
        run=ROOT/sys.argv[2];r=read(ROOT/(run.name+'_verified.json'));assert r['independent_prefix_checks_passed']
        state=r['steps'][-1]
        assert sha(P(state['raw']))==state['sha256']
        stage(run,ROOT/sys.argv[3],P(state['raw']),P(read(run/'continuation_manifest.json')['source']))






