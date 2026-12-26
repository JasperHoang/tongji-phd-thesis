"""Audit every accepted native step against the former tip's neighbor list, guard, and schedule."""
from terminal import *
q=read(A/'qualified.json')
assert q['passed'] and q['new_steps']==4
run=A/'large'
raw=read(A/'large_launch.json')
script=P(raw['args'][0])
assert raw['executed_sha256']==hashlib.sha256((A/'large_entry.py.txt').read_text('utf8').encode('utf8')).hexdigest() and raw['original_sha256']==sha(script)
assert sha(A/'large_driver.py.txt')==sha(A/'launch.py')
assert sha(P(q['source']['parent']))==q['source']['parent_sha256']==sha(A/'source/capture/checkpoint.npz')
assert sha(A/'source/results/history.csv')==sha(P(q['source']['parent']).parents[2]/'results/history.csv')
assert sha(A/'source/config.json')==sha(P(q['source']['parent']).parents[2]/'config.json')
assert sha(A/'direct_front.py')==sha(W/'solver/z2067/direct_front.py') and sha(A/'anderson.py')==sha(W/'solver/z2064/anderson.py')
rows_cert=lines(run/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl')
old=decode(A/'source/capture/checkpoint.npz')
r=[]
for s in q['steps']:
    p=P(s['raw']);assert sha(p)==s['sha256'];fr=decode(p)
    neighbors=np.unique(old.mesh.NeiElements[old.EltTip].flatten())
    far=np.setdiff1d(fr.fully_traversed,neighbors)
    assert not len(far)
    gross=float(fr.w.sum()*fr.mesh.EltArea+fr.LkOffTotal)
    balance=gross-s['added_m3']-q['seed_volume_m3']
    assert abs(balance)/(s['added_m3']+q['seed_volume_m3'])<1e-6
    assert not len(np.setdiff1d(old.EltChannel,fr.EltChannel))
    assert np.isfinite(fr.pFluid[fr.EltCrack]).all() and np.isfinite(fr.pNet[fr.EltCrack]).all()
    cert=next(c for c in rows_cert if abs(c['time_s']-fr.time)<1.e-10 and c['passed'])
    r.append(dict(file=p.name,accepted_dt_s=s['dt'],total_m3=s['added_m3'],gross_minus_seed_minus_injected_m3=balance,active_cells=len(fr.EltCrack),closed_cells=len(fr.closed),traversed_count=len(fr.fully_traversed),traversed_outside_old_tip_neighbors=far.tolist(),carter_max_m3=cert['potential_Carter_volume_m3'],actual_m3=float(fr.LkOff.sum()),min_fluid_p_pa=float(fr.pFluid[fr.EltCrack].min())))
    old=fr
write(A/'neighbor_and_mass_check.json',dict(passed=True,entry_text_lf_sha256=raw['executed_sha256'],entry_file_sha256=sha(A/'large_entry.py.txt'),old_source_and_config_copied_byte_exact=True,all_previous_channels_preserved=True,steps=r))
print([(x['file'],x['traversed_count'],x['gross_minus_seed_minus_injected_m3']) for x in r])

