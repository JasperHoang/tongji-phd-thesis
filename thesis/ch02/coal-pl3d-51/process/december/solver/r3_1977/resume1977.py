from make_branch import *
import convex
def build_plan(output):
    plan=convex.build_plan(output)
    source=(A/os.environ['RESUME']).resolve();source.relative_to(A)
    assert read(source/'config.json')==read(BASE/'config.json')
    assert read(source/'independent_cumulative_check.json')['passed'] and read(source/'nine_checks.json')['passed']
    with (source/'accepted_history.csv').open(encoding='utf-8-sig') as f: hist=list(csv.DictReader(f))
    assert len(hist)>572
    assert (source/'accepted_history.csv').read_bytes().startswith((BASE/'results/history.csv').read_bytes())
    marker=read(source/'COMMITTED.json');manifest=read(source/'manifest.json')
    assert marker['manifest_sha256']==sha(source/'manifest.json') and all(sha(source/f)==digest for f,digest in manifest['files'].items())
    files=plan['protected_sha256']
    for p in source.iterdir():
        if p.is_file():files[str(p)]=sha(p)
    plan.update(source=str(source),source_manifest_sha256=marker['manifest_sha256'],source_history_rows=len(hist),
        source_added_m3=float(hist[-1]['pumped_since_seed_m3']),tail_config=str(source/'config.json'))
    return plan
def optimize(plan,ComponentOuter,output):
    return convex.optimize(plan,ComponentOuter,output)
if __name__=='__main__':
    convex.sample()
    raw=(A/'component_driver.py').read_text('utf8').replace('from driver_plan import build_plan, optimize','from __main__ import build_plan, optimize')
    ns=dict(__file__=str(A/'component_driver.py'),__name__='_resume_convex_driver')
    exec(compile(raw,str(A/'component_driver.py')+'[convex_restart]', 'exec'),ns)
    raise SystemExit(ns['main']())
