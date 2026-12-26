"""Original archived scalar to spatial components, independent time discretization."""
from pathlib import Path
import os,sys,hashlib
here=Path(__file__).resolve()
A=here.parents[1]/'solver/r3_1977'
name=sys.argv[1]
assert name.startswith('early') and name.isalnum()
os.environ.update(CASE_DT=sys.argv[2],WARM_MAPS='cold',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
path=A/name
assert not path.exists()
sys.path[:0]=[str(A)]
sys.argv=['transition_restart.py','--case','z1977','--output',str(path)]
src=(A/'transition_restart.py').read_text('utf-8-sig')
checkpoint=hashlib.sha256((A/'source/source_sha256.json').read_bytes()).hexdigest()
src=src.replace("plan=finite_restart.build_plan(output)","""plan=convex.build_plan(output)
    for path in [A/'audits/finite_domain.py', A/'audits/finite_proof.py', A/'audits/check_motion.py', A/'audits/motion_regression.json',here]:
        plan['protected_sha256'][str(path)]=sha(path)""")
src=src.replace('source_manifest=authority.committed_manifest_sha256,','source_manifest=(authority.committed_manifest_sha256 if authority is not None else '+repr(checkpoint)+'),')
(A/(name+'_script.txt')).write_text(src,'utf8')
os.chdir(A)
with (A/(name+'.log')).open('x',encoding='utf8',buffering=1) as f:
    sys.stdout=sys.stderr=f
    import traceback
    try:exec(compile(src,str(A/'transition_restart.py')+'[scalar restart]','exec'),globals())
    except Exception:traceback.print_exc();raise SystemExit(1)

