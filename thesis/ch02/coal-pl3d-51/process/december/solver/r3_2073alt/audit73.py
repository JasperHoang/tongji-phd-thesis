"""Reload the independent verifier with v121 exact endpoint identity, retaining v67 audits."""
from resume73 import ROOT as W,D,S,P,read,write,sha,sys
geom=S/'code/accelerated_volume_v121'
sys.path.insert(0,str(geom))
import geometry_check,exact_geometry
sys.path.pop(0)
assert P(geometry_check.__file__).resolve()==geom/'geometry_check.py'
assert P(exact_geometry.__file__).resolve()==geom/'exact_geometry.py'
from verify import verify,decode
assert verify.__globals__['inspect'] is geometry_check.inspect
folder=S/'code/accelerated_volume_v67'
sys.path.insert(0,str(folder))
import authorized_audit_full_continuation as native
assert P(native.__file__).resolve()==folder/'authorized_audit_full_continuation.py'
if __name__=='__main__':
    run=W/sys.argv[1]
    assert run.parent==W
    verify(run)
    if read(W/(run.name+'_verified.json'))['reached_volume']:
        result=native.audit(run,True)
        write(run/'independent_continuation_audit.json',result)
        print(result,flush=True)
        assert result['passed'] and result['require_terminal']
