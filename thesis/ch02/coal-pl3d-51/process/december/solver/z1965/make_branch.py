"""Set up a new isolated z1965 branch from adopted component state 268."""
from pathlib import Path
import hashlib, sys, json, time
A=Path(__file__).resolve().parent
O=Path(r'G:\thesis_code\可压性指数\deliverables\薄煤层工程响应型可压裂性综合交付包_2026-08-14\16_煤层PL3D_150m_3m_180s_20261027')
R=O/'a221/revision05'
RUN=R/'run_z1965_component267_to_target'
BASE=RUN/'accepted_step_001'
INPUT=RUN/'step_002/native_outer/map_012'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def make():
    prep=(R/'prepare_real_runtime.py').read_text('utf8')
    prep=prep.replace('O=A.parents[1]','from make_branch import R,O').replace("str(A/'code')","str(R/'code')").replace("source=A.parent/","source=R.parent/")
    (A/'prepare_real_runtime.py').write_text(prep+'\nsys.path.append(str(R))\n','utf8')
    raw=(R/'bounded_native_outer.py').read_text('utf8')
    raw=raw[raw.index('from pathlib import Path'):]
    raw=raw.replace('O=A.parents[1]','from make_branch import R,O')
    raw=raw[:raw.index("    plan=read(A/'candidate_plan.json')")]+'''    from start_input import build_plan, Warm
    from make_branch import BASE
    plan=build_plan(args.output)
    if args.output.resolve().parent!=A or args.output.exists():raise ValueError('Wrong/reused output')
    if not all(sha(p)==h for p,h in plan['protected_sha256'].items()):raise ValueError('Frozen inputs changed')
'''+raw[raw.index('    started=time.monotonic()'):]
    raw=raw.replace("    if state_digest(r.old)!=plan['physical_old_state_digest']:raise ValueError('Full committed source fields changed')","    plan['physical_old_state_digest']=state_digest(r.old)")
    raw=raw.replace("    if contract!=plan['first_step_contract']:raise ValueError('Exact first tail contract differs')","""    assert contract['original_added_m3']==3.3131768798827803 and contract['original_rate_m3_s']==0.8
    plan['first_step_contract']=contract
    write(args.output/'plan.json',plan)
    plan_sha=sha(args.output/'plan.json')""")
    raw=raw.replace("A/'contact_warm_observer.py'","R/'contact_warm_observer.py'")
    raw=raw.replace('for step_number in range(1,6):','for step_number in range(1,2):')
    raw=raw.replace('source_hashes,min(12,60-calls_before))','source_hashes,min(12,60-calls_before),initial_input=Warm(source_hashes,globalized.residual,step_output))')
    raw=raw.replace('return prepare_outer_map(runtime,trial,map_dt,map_adapter,output,source_hashes)',"""print('START MAP',outer.calls,time.monotonic()-started,flush=True)
                return prepare_outer_map(runtime,trial,map_dt,map_adapter,output,source_hashes)""")
    raw=raw.replace('    from ssd_v15.repairs import Composite', '''    from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    archived_load=repairs.load
    def local_diagnostics(relative,name):
        obj=archived_load(relative,name)
        if relative=='evidence_spool.py':obj.SSD_ROOT=args.output/'diagnostic_spool'
        return obj
    repairs.load=local_diagnostics''')
    (A/'first_step.py').write_text(raw,'utf8')
if __name__=='__main__':make()

