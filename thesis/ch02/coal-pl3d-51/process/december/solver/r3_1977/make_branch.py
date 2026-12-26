from prepare import *
O=S
R=O/'a221/revision05'
BASE=A/'source'
p0=W/'solver/z1965'
def link():
    for name in ['algebra.py','algebra_validation.json']:cpy(p0/name,A/name)
    rt=(p0/'prepare_real_runtime.py').read_text('utf8')
    rt=rt.replace("source=R.parent/'source_z1965_verified_264';manifest=json.loads((source/'source_manifest.json').read_text('utf-8'))","source=A/'source';manifest={'files':json.loads((source/'source_sha256.json').read_text('utf-8'))}")
    rt=rt.replace("checkpoint=source/'capture/accepted_states/output_000011.npz'","checkpoint=source/'capture/checkpoint.npz'")
    rt=rt.replace('z1965','z1977').replace("O/'a48/z1977_passive_capture/contact_cycle/effective_ehl.py'","O/'a48/z1965_passive_capture/contact_cycle/effective_ehl.py'")
    rt=rt.replace("str(A/'numba_cache')","str(A/'tmp/b106_front_20261008_cache')").replace("sys.path.append(str(R))","sys.path.append(str(R));sys.path.insert(0,str(A))")
    (A/'prepare_real_runtime.py').write_text(rt,'utf8')
    sc=(R.parent/'code/step_contract.py').read_text('utf8')
    sc=sc.replace("!=264","!=572").replace("verified264","verified572").replace("requested_dt!=.1 or ","").replace("Only reviewed dt0.1 and actual predecessor time step","Positive finite request and unchanged actual predecessor time step required")
    sc=sc.replace("def prepare_contract(source,old,requested_dt,original_dt,rate):","def scalar_contract(source,old,requested_dt,original_dt,rate):")
    sc+="""
def prepare_contract(source,old,requested_dt,original_dt,rate,manifest_sha256,*,tail_config,expected_history_rows,maximum_requested_dt):
    source=Path(source)
    if not hasattr(old,'component_authority'):
        assert expected_history_rows==572 and requested_dt==min(maximum_requested_dt,tail_config['final_time_s']-old.time)
        assert json.loads((source/'config.json').read_text('utf-8-sig'))==tail_config
        import hashlib
        s=source/'source_sha256.json'
        assert hashlib.sha256(s.read_bytes()).hexdigest()==manifest_sha256
        assert all(hashlib.sha256((source/f).read_bytes()).hexdigest()==h for f,h in json.loads(s.read_text('utf8')).items())
        return scalar_contract(source,old,requested_dt,original_dt,rate)
    from make_branch import R
    from load_saved_input import module
    import sys
    dep=sys.modules.get('original_split_contract') or module('original_split_contract',R/'code/step_contract.py')
    return dep.prepare_contract(source,old,requested_dt,original_dt,rate,manifest_sha256,tail_config=tail_config,expected_history_rows=expected_history_rows,maximum_requested_dt=maximum_requested_dt)
"""
    (A/'step_contract.py').write_text(sc,'utf8')
    ac=(R/'code/accepted_checkpoint.py').read_text('utf8').replace('z1965','z1977')
    ac=ac.replace("_,old_ledgers=restore_components(outer.runtime.old.component_authority)","scalar=not hasattr(outer.runtime.old,'component_authority')\n    old_ledgers=() if scalar else restore_components(outer.runtime.old.component_authority)[1]")
    for k,v in [('accepted_history.csv','results/history.csv'),('actual_native_candidate.npz','capture/checkpoint.npz'),('actual_native_candidate_schema.json','capture/checkpoint_schema.json'),('original_summary.json','results/summary.json')]:
        ac=ac.replace("(source/"+repr(k)+")","(source/("+repr(v)+" if scalar else "+repr(k)+"))")
    (A/'accepted_checkpoint.py').write_text(ac,'utf8')
    dr=(p0/'first_step.py').read_text('utf8')
    dr=dr.replace('z1965','z1977').replace('from start_input import build_plan, Warm','from driver_plan import build_plan, optimize')
    dr=dr.replace("restored=restore_verified(source,saved['serializer'],source_manifest);attach_restored_runtime(r,restored,Fracture)","if source!=BASE:\n        restored=restore_verified(source,saved['serializer'],source_manifest);attach_restored_runtime(r,restored,Fracture)")
    dr=dr.replace("contract['original_added_m3']==3.3131768798827803","abs(contract['original_added_m3']-plan['source_added_m3'])<1.e-10")
    dr=dr.replace("for step_number in range(1,2):","face_cache=optimize(plan,ComponentOuter,args.output)\n        for step_number in range(1,6):")
    dr=dr.replace("print('START MAP',","face_cache.clear()\n                print('START MAP',")
    dr=dr.replace(",initial_input=Warm(source_hashes,globalized.residual,step_output)","")
    dr=dr.replace("            attach_restored_runtime(r,restored,Fracture)","            print('ACCEPTED',step_number,newrow['pumped_since_seed_m3'],flush=True)\n            attach_restored_runtime(r,restored,Fracture)")
    dr=dr.replace("2390-(time.monotonic()-started)","7200-(time.monotonic()-started)")
    (A/'component_driver.py').write_text(dr,'utf8')
if __name__=='__main__':link()

