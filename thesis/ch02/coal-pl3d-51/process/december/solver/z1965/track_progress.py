"""Write progress only from committed, independently validated states. Never mutate the run."""
from make_branch import A,R,O,BASE,sha,read,write
import csv,io,sys,os,time,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
def atomic(p,v):
    p=Path(p);tmp=p.with_suffix('.tmp')
    if isinstance(v,str):tmp.write_text(v,encoding='utf-8-sig',newline='')
    else:write(tmp,v)
    tmp.replace(p)
def audit_if_new(run,n,term):
    out=run/('audit_%03d%s.json'%(n,'_terminal' if term else ''))
    if not out.exists():
        subprocess.run([sys.executable,'-B',str(A/'replay.py'),str(run),str(n)]+(['--terminal'] if term else []),check=True)
    review=read(out)
    assert review['passed'] and review['require_terminal']==term
    assert review['manifest_sha256']==sha(Path(review['source'])/'manifest.json')
    assert all(sha(f)==h for f,h in review['evidence_sha256'].items())
    return out,review
def summarize(runs,failed=None):
    records=[]
    for run in runs:
        run=Path(run).resolve();run.relative_to(A)
        report=read(run/'report.json');plan=read(run/'plan.json')
        numbered=[s for s in report['steps'] if s['committed']]
        assert len(numbered)==report['accepted_steps']
        for step in numbered:
            index=step['step'];is_end=bool(report.get('terminal_reached') and index==numbered[-1]['step'])
            out,entry=audit_if_new(run,index,is_end)
            if not records: assert step['source']==str(BASE)
            else:assert step['source']==records[-1]['checkpoint']
            snap=entry['independent_replay'];checks=snap['independent_original_nine']
            assert entry['source']==step['proposed_checkpoint'] and entry['manifest_sha256']==step['manifest_sha256']
            assert checks['passed'] and len(checks['checks'])==9 and all(checks['checks'].values())
            assert entry['prefix_rows']==269+len(records)
            assert entry['actual_added_volume_m3']==step['history_row']['pumped_since_seed_m3']
            assert step['step_contract']['original_rate_m3_s']==snap['physical_Q_m3_s']==.8
            records.append(dict(depth_m=1965,history_row=entry['prefix_rows'],dt_s=step['actual_dt_s'],q_m3_s=snap['physical_Q_m3_s'],
                full_maps=step['actual_extended_maps'],R=checks['unrelaxed_residual'],step_rel_error=checks['mass_relative_error'],
                max_history_rel_error=entry['maximum_all_history_cumulative_relative_error'],retreated_area_m2=checks['independent_geometry']['receded_area_m2'],
                components=entry['component_count'],lineages=entry['spatial_ledger_count'],split_parents='|'.join(map(str,entry['split_parent_ids'])),
                **step['history_row'],terminal=entry['terminal_qualified'],checkpoint=entry['source'],manifest_sha256=entry['manifest_sha256'],
                native_sha256=entry['checkpoint_sha256'],review=str(out),review_sha256=sha(out)))
    if not records:return
    buf=io.StringIO(newline='');cw=csv.DictWriter(buf,fieldnames=list(records[0]));cw.writeheader();cw.writerows(records)
    atomic(A/'steps.csv',buf.getvalue()); row=records[-1];cfg=read(BASE/'config.json')
    v=dict(case_id='z1965',updated_utc=datetime.now(timezone.utc).isoformat(),original_source=str(BASE),original_manifest=sha(BASE/'manifest.json'),original_history_rows=268,seed_time_s=cfg['original_seed_time_s'],seed_volume_m3=read(BASE/'original_summary.json')['seed_volume_m3'],seed_excluded=True,original_rate_schedule=cfg['injection_schedule'],target_added_m3=cfg['target_added_volume_m3'],actual_added_m3=row['pumped_since_seed_m3'],remaining_m3=cfg['target_added_volume_m3']-row['pumped_since_seed_m3'],postseed_s=row['elapsed_from_seed_s'],terminal_verified=row['terminal'],history_rows=row['history_row'],new_commits=len(records),native_state=str(Path(row['checkpoint'])/'actual_native_candidate.npz'),status='verified_terminal' if row['terminal'] else ('stopped' if failed else 'verified_prefix'),error=failed,latest=row)
    atomic(A/'progress.json',v)
    print('Audited',v['history_rows'],v['postseed_s'],v['actual_added_m3'],v['status'],flush=True)
def watch(runs):
    previous=None;start=time.monotonic()
    while time.monotonic()-start<7400:
        try:report=read(Path(runs[-1])/'report.json')
        except (OSError,json.JSONDecodeError):time.sleep(3);continue
        final='protected_sources_unchanged' in report
        flag=report['accepted_steps'],final
        if flag!=previous:
            if final:assert report['protected_sources_unchanged'] and not report['cleanup_errors']
            failed=report.get('error') or ('native status '+str(report['steps'][-1].get('native_status')) if final and not report.get('terminal_reached') and report['steps'] and not report['steps'][-1].get('committed') else None)
            summarize(runs,failed)
            previous=flag
        if final:return
        time.sleep(4)
    raise TimeoutError('No final solver receipt within this monitoring window')
if __name__=='__main__':watch(sys.argv[1:])
