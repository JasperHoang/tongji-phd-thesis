"""Only replace a failed convex support certificate by a stricter, exact full finite-feature proof."""
from resume1977 import *
import resume1977
def build_plan(output):
    plan=resume1977.build_plan(output)
    proof_paths=[A/'audits'/f for f in ('finite_domain.py','finite_proof.py','check_motion.py','motion_regression.json')]
    for f in proof_paths:plan['protected_sha256'][str(f)]=sha(f)
    plan['geometry_extension']='If convex supporting planes fail, use exact finite projection cells, including true endpoints. All other law, discretization, history, speed and checks remain.'
    return plan
if __name__=='__main__':
    convex.sample()
    raw=(A/'component_driver.py').read_text('utf8').replace('from driver_plan import build_plan, optimize','from __main__ import build_plan, optimize')
    marker="    from component_outer_map import prepare_outer_map"
    assert raw.count(marker)==1
    raw=raw.replace(marker,"    sys.path.insert(0,str(A/'audits'))\n    import finite_domain\n    finite_domain.install()\n"+marker)
    ns=dict(__file__=str(A/'component_driver.py'),__name__='_finite_projection_restart')
    exec(compile(raw,str(A/'component_driver.py')+'[finite_projection_restart]', 'exec'),ns)
    raise SystemExit(ns['main']())

