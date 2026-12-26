"""Isolated continuation from the exact archival PL3D 2061 m branch."""
from pathlib import Path
import argparse,hashlib,os,json,sys,time,inspect,types,traceback
D=Path(__file__).resolve().parent
ROOT=D.parents[2]/'薄煤层工程响应型可压裂性综合交付包_2026-08-14'/'16_煤层PL3D_150m_3m_180s_20261027'
B=ROOT/'code'/'accelerated_volume_v168'
S=ROOT/'a211'/'sources'/'z2061_valid369'
F=Path(r'G:\thesis_code\Fortran转Python_sr311')/'single_fracture'
PARENT='capture/accepted_states/output_000001.npz'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def setup():
    os.chdir(D)
    for k in ['NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        os.environ[k]='1'
    for k,path in {'TEMP':'cache','TMP':'cache','NUMBA_CACHE_DIR':'cache/b106_front_20261008_cache','MPLCONFIGDIR':'cache/mpl'}.items():
        (D/path).mkdir(parents=True,exist_ok=True)
        os.environ[k]=str(D/path)
    os.environ.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(F),str(B),str(ROOT/'code'),str(ROOT/'a231')]
def driver():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--rate',type=float,default=2.4)
    parser.add_argument('--dt',type=float,default=.44)
    parser.add_argument('--attempts',type=int,default=1)
    parser.add_argument('--outputs',type=int,default=1)
    parser.add_argument('--mode',default='native')
    args=parser.parse_args()
    setup()
    out=(D/args.name).resolve()
    assert out.parent==D and not out.exists()
    asserts=ROOT/'equal_volume_20261030'/'runs'/'z2061'/PARENT
    assert sha(asserts)==sha(S/PARENT)=='f9125088bbfa2f90f015b722b74349bf3c9f4a35e8520d28dea3aed01089db74'
    assert sha(asserts.with_name('output_000001_schema.json'))==sha((S/PARENT).with_name('output_000001_schema.json'))
    print(args,flush=True)
    import run as native
    import pyfrac.controller as controller
    import ssd_v15.repairs as repairs
    import high_rate_continue_full_state as entry
    from candidate_entry import bounded_run
    from actual_attempt_limit import ActualAttemptLimit
    native_load=repairs.load
    def local_load(path,name):
        result=native_load(path,name)
        if path=='evidence_spool.py':result.SSD_ROOT=D/'spool'/args.name
        return result
    repairs.load=local_load
    script=Path(entry.__file__)
    orig=script.read_text('utf-8')
    assert orig.count('output.relative_to(ROOT)')==1
    src=orig.replace('output.relative_to(ROOT)','output.relative_to(LOCAL_ROOT)')
    ns={'__file__':str(script),'__name__':'isolated_v168','LOCAL_ROOT':D}
    exec(compile(src,str(script),'exec'),ns)
    original_run=controller.Controller.run
    original_wrap=ActualAttemptLimit.wrap
    def budget(self,original):
        inner=original_wrap(self,original)
        def call(*a,**kw):
            if len(self.events)>=args.attempts or (out/'STOP').is_file():
                raise RuntimeError('Diagnostic attempt limit reached before next call')
            print('Attempt',len(self.events)+1,time.time(),flush=True)
            result=inner(*a,**kw)
            print('Status',self.events[-1],time.time(),flush=True)
            return result
        return call
    ActualAttemptLimit.wrap=budget
    controller.Controller.run=bounded_run(original_run,out/'output_budget.json',args.outputs,args.dt)
    ctl={'pid':os.getpid(),'harness_sha256':sha(Path(__file__)),'prefix':str(S),'checkpoint':str(asserts),
         'checkpoint_sha256':sha(asserts),'params':vars(args),'in_process_adapter':'output root limited to delivery tree, local evidence spool, native dt fixed and output/attempt budget',
         'v168_source':str(script),'v168_sha256':sha(script),'adapted_sha256':hashlib.sha256(src.encode()).hexdigest()}
    if args.mode!='native':
        import modifications
        ctl['modifications_sha256']=sha(Path(modifications.__file__))
        modifications.install(out,args)
    dump(D/(args.name+'.json'),ctl)
    sys.argv=[str(script),'--source',str(S),'--checkpoint',PARENT,'--output',str(out),'--max-dt',str(args.dt),'--initial-dt',str(args.dt),'--tail-rate',str(args.rate)]
    try:
        return ns['main']()
    finally:
        print('Stopped',args.name,time.time())
if __name__=='__main__':raise SystemExit(driver())

