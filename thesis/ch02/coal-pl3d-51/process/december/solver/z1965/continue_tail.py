"""Continuation driver for the 1965 m q48 tail. The original checks remain authoritative."""
from make_branch import A,R,O,read,sha,write,BASE
from pathlib import Path
import os,sys,hashlib
def build_plan(output):
    start_path=Path(os.environ.get('P11_RESTART_AUDIT',str(A/'r2/audit_001.json'))).resolve()
    start_path.relative_to(A)
    src=read(start_path)
    assert src['case_id']=='z1965' and src['passed'] and src['original_nine_independently_replayed']
    source=Path(src['source']);source.relative_to(A)
    assert src['prefix_rows']>=269 and src['actual_added_volume_m3']<3.6 and read(source/'config.json')==read(BASE/'config.json')
    validation=read(A/'algebra_validation.json')
    assert validation['passed'] and validation['reference']==sha(A/'algebra.py')
    original=read(A/'r2/plan.json')
    files=dict(original['protected_sha256'])
    for p in [*source.iterdir(),start_path,A/'replay.py',A/'algebra.py',A/'algebra_validation.json',A/'continue_tail.py',A/'r2/plan.json']:
        if p.is_file():files[str(p)]=sha(p)
    dt=float(os.environ.get('P11_MAX_DT','0.1'));assert 0<dt<=.1
    beta=float(os.environ.get('P11_RELAX','1.0'));assert 0<beta<=1.
    return dict(source=str(source),source_manifest_sha256=src['manifest_sha256'],source_history_rows=src['prefix_rows'],source_added_m3=src['actual_added_volume_m3'],tail_config=str(source/'config.json'),rate_m3_s=0.8,maximum_requested_dt_s=dt,maximum_predictor_contact_iterations=original['maximum_predictor_contact_iterations'],unsupported=original['unsupported'],protected_sha256=files,output=str(output),case_id='z1965',maximum_native_attempts=5,maximum_maps_per_attempt=12,maximum_accepted_steps=5,initial_input='original cold accepted width; use current actual solved width for next numerical iterate',relaxation=beta,automatic_publication=False)
def optimize(plan,ComponentOuter,output):
    from algebra import install,rewrite
    cache,src=install()
    validation=read(A/'algebra_validation.json')
    assert src==validation['transformed_sources']
    # Full fixed-point iteration uses the last actual map, never a predicted physical state.
    # Use only a convex weight in [0,1]; original unrelaxed R and native fill checks are retained.
    ComponentOuter.extended,new=rewrite(ComponentOuter.extended,[("trial = np.asarray(anchor) + .5 * (requested - anchor)","beta="+repr(plan['relaxation'])+"\n    trial = requested.copy() if beta==1. else np.asarray(anchor) + beta * (requested - anchor)")])
    write(output/'runtime_sources.json',dict(**src,iteration=new))
    return cache
def main():
    text=(A/'first_step.py').read_text('utf8')
    def change(old,new):
        nonlocal text
        assert text.count(old)==1,old
        text=text.replace(old,new)
    change('from start_input import build_plan, Warm','from __main__ import build_plan, optimize')
    change("contract['original_added_m3']==3.3131768798827803","contract['original_added_m3']==plan['source_added_m3']")
    change('for step_number in range(1,2):',"""face_cache=optimize(plan,ComponentOuter,args.output)
        for step_number in range(1,6):""")
    change("print('START MAP',outer.calls,time.monotonic()-started,flush=True)","face_cache.clear()\n                print('START STEP',step_number,'MAP',outer.calls,'elapsed',time.monotonic()-started,flush=True)")
    change(',initial_input=Warm(source_hashes,globalized.residual,step_output)','')
    change('2390-(time.monotonic()-started)','7200-(time.monotonic()-started)')
    change("            attach_restored_runtime(r,restored,Fracture)","            print('ACCEPTED',step_number,newrow['pumped_since_seed_m3'],newrow['mass_relative_error'],flush=True)\n            attach_restored_runtime(r,restored,Fracture)")
    ns=dict(__file__=str(A/'continue_tail.py'),__name__='_tail')
    exec(compile(text,str(A/'continue_tail.py')+'[derived driver]','exec'),ns)
    return ns['main']()
if __name__=='__main__':raise SystemExit(main())
