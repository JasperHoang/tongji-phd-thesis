"""Isolated A214 copy. Redirect independent run and numerical caches locally."""
from pathlib import Path
import os,sys,shutil,subprocess,json,difflib,argparse,hashlib
W=Path(__file__).resolve().parent
os.chdir(W)
root=W.parents[2]/'薄煤层工程响应型可压裂性综合交付包_2026-08-14/16_煤层PL3D_150m_3m_180s_20261027'
src=root/'a214/code'
parser=argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('--source',default='source')
parser.add_argument('--steps',default=1,type=int)
parser.add_argument('--dt',type=float)
parser.add_argument('--max-dt',type=float,default=0.25)
parser.add_argument('--profile',action='store_true')
parser.add_argument('--experiment',default=None)
args=parser.parse_args()
assert sys.flags.dont_write_bytecode
source=(W/args.source).resolve()
source.relative_to(W)
branch=(W/args.label).resolve()
branch.relative_to(W)
branch.mkdir(exist_ok=False)
code=branch/'code'
code.mkdir()
for f in src.glob('*.py'): shutil.copyfile(f,code/f.name)
target=code/'continue_full_state.py'
old=text=target.read_text('utf-8')
def replace(a,b):
    global text
    assert text.count(a)==1,a
    text=text.replace(a,b)
replace('ROOT = Path(__file__).resolve().parents[2]',f'ROOT = Path({str(root)!r})\nWORK = Path(__file__).resolve().parents[2]')
replace('output.relative_to(ROOT)','output.relative_to(WORK)')
replace('str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache")','str(WORK / "numba")')
replace('    from ssd_v15.repairs import Composite','''    from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    base_load = repairs.load
    def local_load(relative,name):
        mod=base_load(relative,name)
        if relative=="evidence_spool.py":
            mod.SSD_ROOT=output/"diagnostics_stage"
        return mod
    repairs.load=local_load''')
replace('sim.maxTimeSteps = cfg.get("max_time_steps", 4000)',f'sim.maxTimeSteps = min({args.steps}, cfg.get("max_time_steps", 4000))')
replace('    write(output / "continuation_manifest.json", manifest)',f'    manifest.update(branch_step_limit={args.steps},branch_method={args.experiment!r},diagnostics_local=True)\n    write(output / "continuation_manifest.json", manifest)')
if args.experiment:
    exp=(W/args.experiment).resolve()
    exp.relative_to(W)
    shutil.copyfile(exp,code/'experiment.py')
    replace('    frozen = {str(p):','    sources.append(Path(__file__).with_name("experiment.py"))\n    frozen = {str(p):')
    replace('        controller.run()', '        import experiment\n        experiment.install(locals())\n        controller.run()')
target.write_text(text,encoding='utf8')
(branch/'scope.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),text.splitlines(True),fromfile=str(src/target.name),tofile=str(target))),encoding='utf-8')
audit=json.loads((source/'independent_prefix_audit.json').read_text('utf8'))
assert audit['passed'] and audit['tail_rate_m3_min']==48 and audit['checkpoint_sha256']==hashlib.sha256((source/'capture/checkpoint.npz').read_bytes()).hexdigest()
dt=args.dt or audit['last_accepted_dt_s']
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR=str(W/'mpl'),MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',NUMBA_CACHE_DIR=str(W/'numba'),TEMP=str(W/'tmp'),TMP=str(W/'tmp'))
for k in ['tmp','mpl','numba']: (W/k).mkdir(exist_ok=True)
cmd=[sys.executable,'-B','-u']
if args.profile: cmd+=['-m','cProfile','-o',str(branch/'profile.bin')]
cmd+=[str(target),'--source',str(source),'--checkpoint','capture/checkpoint.npz','--output',str(branch/'run'),'--max-dt',str(args.max_dt),'--initial-dt',str(dt),'--tail-rate','48']
(branch/'command.json').write_text(json.dumps({'command':cmd,'args':vars(args),'launch':sys.argv},ensure_ascii=False,indent=2),encoding='utf-8')
with (branch/'stdout.txt').open('wb') as stdout,(branch/'stderr.txt').open('wb') as stderr:
    result=subprocess.run(cmd,env=env,cwd=branch,stdout=stdout,stderr=stderr)
print((branch/'stderr.txt').read_text('utf8',errors='replace')[-1800:])
for f in ['progress.json','failure.json','execution.json']:
    if (branch/'run'/f).is_file():print((branch/'run'/f).read_text('utf8')[-1200:])
print('exit',result.returncode)
