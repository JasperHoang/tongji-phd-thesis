"""Seal only fully audited, internally consistent restart data in a new local directory."""
from seal import W,s,seal,sys
from audit import audit
def stage(label,source_name):
    run=W/label/'run'
    if not (W/label/'audit/independent_audit.json').is_file():
        audit(label,'audit')
    result=s.read(W/label/'audit/independent_audit.json')
    assert result['passed'] and result['last_state']['sha256']==s.sha(run/'capture/last_accepted_full.npz')
    old=s.decode(run/'capture/last_accepted_full.npz')
    i=10051
    print('time',old.time,'closed',i in old.closed,'inside',i in old.EltCrack,'tip',i in old.EltTip,'width',old.w[i],'absolute pressure',old.pFluid[i],'actual leakoff',old.LkOff[i])
    seal(run,W/source_name,source_name+'_audit')
if __name__=='__main__':
    stage(*sys.argv[1:])
