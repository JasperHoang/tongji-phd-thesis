from prepare import *
d=A.parent/'r3_2073'; run=S/'a121'; original=run/'source_z2073_after_first_exact_validated_step'; dest=d/'exact'
m=read(original/'source_sha256.json')
for filename,digest in m.items():
    p=original/filename
    assert sha(p)==digest,filename
    cpy(p,dest/filename)
cpy(original/'source_sha256.json',dest/'source_sha256.json')
q=read(run/'first_prefix_and_preflight_validation.json')
r=read(run/'independent_first_candidate_audit.json')
assert q['passed'] and q['all_retained_independent_nine_checks_passed'] and r['independent_accepted_states_passed']
assert q['original_history_bytes_unchanged_prefix']
p=original/'capture/checkpoint.npz'; check=run/'run_z2073_v121/candidate_full_000.npz'; assert sha(p)==sha(check)
assert (dest/'results/history.csv').read_bytes().startswith((d/'source/results/history.csv').read_bytes())
hist=list(csv.DictReader((dest/'results/history.csv').open(encoding='utf-8-sig')))
script=S/'code/accelerated_volume_v121/high_rate_continue_full_state.py'
cfg=read(original/'config.json')
info=dict(depth=2073,dt=float(hist[-1]['time_s'])-float(hist[-2]['time_s']),t=float(hist[-1]['time_s']),parent=str(p),parent_sha256=sha(p),added=float(hist[-1]['pumped_since_seed_m3']),history_length=len(hist),entry=str(script),entry_sha256=sha(script),rate=cfg['injection_schedule'][-1]['rate_m3_s']*60,final_time=cfg['final_time_s'])
assert info['rate']==768 and abs(info['added']-q['total_actual_added_volume_m3'])<1.e-10 and len(hist)==1040
for file in ('first_prefix_and_preflight_validation.json','independent_first_candidate_audit.json'):cpy(run/file,d/file)
write(dest/'resume.json',info)
print(info)
