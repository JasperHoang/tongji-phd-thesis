"""Read-only historical audit and new branch preparation for z2064."""
from pathlib import Path
import sys
W = Path(__file__).resolve().parent
ROOT = W.parents[2] / '薄煤层工程响应型可压裂性综合交付包_2026-08-14/16_煤层PL3D_150m_3m_180s_20261027'
A = ROOT / 'a214'
R = A / 'runs/z2064'
sys.path.insert(0, str(A))
import staged_seal as s

def seal(run, target, label):
    dest=W/label
    dest.mkdir(parents=True,exist_ok=False)
    s.A=dest
    s.R=run
    state=s.snapshot(dest/'preaudit')
    assert state['index'][-1]['full_state']['sha256']==s.sha(run/'capture/last_accepted_full.npz')
    print(len(state['rows']),len(state['prefix']),state['index'][-1],flush=True)
    if run==R:
        assert len(state['rows'])==674 and len(state['prefix'])==600
        assert state['index'][-1]['full_state']['sha256']=='1725d7d39fcd96707d2ba2a2dc6cb9a861a85fc2c38baed44b93208ad85c468d'
        assert state['index'][-1]['full_state']['path']==str(run/'capture/accepted_states/output_000074.npz')
    parent=state['checkpoint']
    old=s.decode(Path(parent['path']))
    records=[]
    for i,row in enumerate(state['rows'][len(state['prefix']):],1):
        record,old,_=s.audit_step(state,old,parent,row)
        parent=record['full_state']
        p=dest/'preaudit'/f'audit_{i:06}.json'
        s.write(p,record)
        records.append({'path':str(p),'sha256':s.sha(p)})
        if i==1 or i%10==0: print('accepted',i,record['unrelaxed_R'],flush=True)
    m=dest/'preaudit/manifest.json'
    s.write(m,dict(passed=True,new_PDE_calls=0,records=records,static_sha256=state['static_sha256'],snapshot_prefixes=state['snapshot_prefixes']))
    audit=s.seal(dict(preaudit_manifest=str(m),preaudit_manifest_sha256=s.sha(m)),target)
    assert audit['passed'] and audit['retained_capture_count']==len(records)
    print({k:v for k,v in audit.items() if k not in ('retained_tail_steps','original_file_sha256')})
if __name__=='__main__':
    seal(R,W/'source',sys.argv[1])
