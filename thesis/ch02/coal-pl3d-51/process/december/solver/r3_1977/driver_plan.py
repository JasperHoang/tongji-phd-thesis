from make_branch import *
def build_plan(output):
    original=read(R/'candidate_plan.json')
    source=BASE; src=read(BASE/'resume.json')
    assert src['parent_sha256']=='1021af287bd9dfd797061125597438f9208881138e014c15345e2c9a98569fcb' and sha(BASE/'capture/checkpoint.npz')==src['parent_sha256']
    count,volume,h=src['history_length'],src['added'],sha(source/'source_sha256.json')
    dt=float(os.environ.get('CASE_DT','.30'));assert 0<dt<=1
    validation=read(A/'algebra_validation.json');assert validation['passed'] and validation['reference']==sha(A/'algebra.py')
    files={str(p):sha(p) for p in [*source.rglob('*'),*A.glob('*.py'),*R.glob('*.py'),*(R/'code').glob('*.py'),*(O/'a122/runtime_revision_06/code').glob('*.py'),*(O/'code/accelerated_volume_v63').glob('*.py'),*(O/'code/ssd_v15').rglob('*.py'),A/'algebra_validation.json'] if p.is_file()}
    return dict(source=str(source),source_manifest_sha256=h,source_history_rows=count,source_added_m3=volume,tail_config=str(source/'config.json'),rate_m3_s=0.8,maximum_requested_dt_s=dt,maximum_predictor_contact_iterations=original['maximum_predictor_contact_iterations'],unsupported=original['unsupported'],protected_sha256=files,output=str(output),case_id='z1977',maximum_native_attempts=5,maximum_maps_per_attempt=12,maximum_accepted_steps=5,initial_input='original motion predictor followed by full mapped trial inputs only',relaxation=1.,automatic_publication=False)
def optimize(plan,ComponentOuter,output):
    from algebra import install,rewrite
    cache,src=install()
    validation=read(A/'algebra_validation.json')
    assert src==validation['transformed_sources']
    ComponentOuter.extended,new=rewrite(ComponentOuter.extended,[("trial = np.asarray(anchor) + .5 * (requested - anchor)","trial = requested.copy()")])
    write(output/'runtime_sources.json',dict(**src,iteration=new))
    return cache
