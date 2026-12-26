"""Restart an independently verified raw state of the native-only PL3D branch."""
from pathlib import Path as P
import argparse,json,sys,os,shutil,csv,hashlib,time
W=P(__file__).resolve().parent
D=int(W.name.split('_')[-1]);PROJECT=W.parents[1]
ROOT=next(PROJECT.parent.glob('薄煤层工程响应型可压裂性综合交付包_*/*_煤层PL3D_150m_3m_180s_20261027'))
assert D in [2040,2043] and sys.flags.dont_write_bytecode
os.chdir(W)
os.environ.update(TEMP=str(W/'tmp'),TMP=str(W/'tmp'),MPLCONFIGDIR=str(W/'tmp'),NUMBA_CACHE_DIR=str(W/'tmp/b106_front_20261008_cache'),
                  OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg')
def read(p):return json.loads(p.read_text('utf8-sig' if False else 'utf-8-sig'))
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def initial():
    row=next(v for v in read(PROJECT/'work/native_only/source.json') if v['depth_m']==D)
    state=P(row['raw_state']);assert sha(state)==row['raw_sha256']
    audit=read(state.parents[2].parent/(state.parents[2].name+'_verified.json'))
    assert audit['independent_prefix_checks_passed'] and audit['steps'][-1]['sha256']==sha(state)
    dest=W/'initial'
    if not dest.is_dir():prepare(state.parents[2],dest)
    a=read(dest/'independent_prefix_audit.json')
    assert a['passed'] and a['checkpoint_sha256']==sha(state)
    assert abs(a['actual_added_volume_m3']-row['added_volume_m3'])<1.e-10
    write(W/'starting_point.json',row)
def prepare(run,dest):
    sys.path.append(str(W.parent/'z2064'))
    import seal as helper
    helper.W=W
    helper.seal(run,dest,'audit_'+dest.name)
def launch(label,src,dt,steps,mode):
    root=W;out=W/label
    assert not out.exists()
    source=W/src
    a=read(source/'independent_prefix_audit.json')
    assert a['passed'] and a['tail_rate_m3_min']==48 and a['checkpoint_sha256']==sha(source/'capture/checkpoint.npz')
    frozen=read(W.parent/('z'+str(D))/('wide_launch.json' if D==2040 else 'native2_launch.json'))
    script=P(frozen['args'][0])
    assert sha(script)==frozen['original_sha256']
    args=[str(script),'--source',str(source),'--checkpoint','capture/checkpoint.npz','--output',str(out),'--max-dt',str(max(.25,dt)),'--tail-rate','48.0','--initial-dt',str(dt)]
    sys.path.insert(0,str(script.parent))
    code=script.read_text('utf-8-sig')
    def sub(k,v):
        nonlocal code
        assert code.count(k)==1,k
        code=code.replace(k,v)
    sub('output.relative_to(ROOT)',f'output.relative_to(Path({str(root)!r}))')
    sub('from ssd_v15.repairs import Composite','''from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    old_load=repairs.load
    def remap(fn,*args,**kwargs):
        mod=old_load(fn,*args,**kwargs)
        if fn=="evidence_spool.py":mod.SSD_ROOT=output.parent/"spool"
        return mod
    repairs.load=remap''')
    effective=W/(label+'_entry.py.txt')
    exp=W/(mode+'.py') if mode!='base' else None
    additions=[effective,P(__file__).resolve()]
    if exp: additions.append(exp)
    sub('    frozen = {str(p):', '    sources.extend(['+','.join('Path('+repr(str(p))+')' for p in additions)+'])\n    frozen = {str(p):')
    sub('    write(output / "continuation_manifest.json", manifest)', f'    manifest.update(r2_method={mode!r},requested_step_limit={steps},single_thread=True)\n    write(output / "continuation_manifest.json", manifest)')
    before='        sim.maxTimeSteps=min(sim.maxTimeSteps,'+str(steps)+')\n'
    if D==2043:before+='        sim.fixedTmStp=float(args.initial_dt)\n'
    if exp:before+='        import '+mode+' as r2_method\n        coupling.relaxation=1.\n        r2_method.install(locals())\n'
    sub('        controller.run()',before+'        controller.run()')
    effective.write_text(code,encoding='utf8')
    write(W/(label+'_launch.json'),dict(depth=D,entry_sha256=sha(script),effective_sha256=sha(effective),mode=mode,argv=args,pid=os.getpid(),requested_steps=steps))
    sys.argv=args
    exec(compile(code,str(script),'exec'),dict(__name__='__main__',__file__=str(script)))
if __name__=='__main__':
    action=sys.argv[1]
    if action=='init':initial()
    elif action=='stage':prepare(W/sys.argv[2],W/sys.argv[3])
    elif action=='run':launch(sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]),sys.argv[6])
    elif action=='verify':
        sys.path.insert(0,str(PROJECT/'work'));from verify import verify
        verify(W/sys.argv[2])

