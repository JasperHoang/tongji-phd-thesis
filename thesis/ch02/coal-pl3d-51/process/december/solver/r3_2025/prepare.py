from pathlib import Path as P
import sys,inspect,os
A=P(__file__).resolve().parent
sys.path.insert(0,str(A.parents[1]/'work'))
from native import *
def lines(p):return [json.loads(x) for x in p.read_text('utf-8-sig').splitlines() if x.strip()]
def source():
    row=next(x for x in read(V/'snapshot/comparison.json')['source_rows'] if x['depth_m']==2025)
    assert row['case_id']=='z2025' and row['exact_supply_certificate']
    raw=P(row['source'])
    assert sha(raw)==row['source_sha256']=='7bc696b16908ae845d0a9e3e59cd6f63229ad69f7e2d0a8521a3d195ab6e2b8a'
    assert sha(raw.with_name(raw.stem+'_schema.json'))==row['source_schema_sha256']
    run=P(row['source_run'])
    assert read(run/'config.json')==row['config']
    arch=read(run/'continuation_manifest.json')
    assert arch['mode']=='accelerated_volume_v67_current_mobility'
    script=S/'code/accelerated_volume_v67/high_rate_continue_full_state.py'
    assert sha(script)==arch['sources_sha256'][str(script)]
    src=inspect.getsource(prepare)
    src=src.replace("read(V/'snapshot/selection.json')['selected']","read(V/'snapshot/comparison.json')['source_rows']")
    src=src.replace("dest=W/'solver'/cid/'prefix'","dest=A/'source'")
    src=src.replace("script=next(P(name) for name in orig['command'] if name.endswith('.py'))","script=cpu_entry")
    namespace=globals().copy()
    namespace['cpu_entry']=script
    exec(src,namespace)
    info=namespace['prepare'](2025)
    assert info['rate']==768. and info['added']==row['added_volume_m3']
    write(A/'input_validation.json',dict(source=str(raw),source_sha256=sha(raw),entry=str(script),
        entry_sha256=sha(script),source_mode=arch['mode'],original_elastic_backend=arch.get('elastic_matvec_backend'),
        next_backend='original CPU v67 native_direct',time_s=info['t'],rate_m3_min=info['rate'],
        schedule=row['config']['injection_schedule'],target_time_s=info['final_time'],added_m3=info['added'],
        source_rows=info['history_length'],qcerts=info['certs'],parent_manifest_sha256=sha(run/'continuation_manifest.json'),
        comparison_sha256=sha(V/'snapshot/comparison.json'),prep_sha256=sha(P(__file__))))
if __name__=='__main__':source()
