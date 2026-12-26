"""Verify an explicit z1965 trajectory and write the final independent numerical receipt."""
from make_branch import A,R,O,read,write,sha,BASE
import sys,datetime,json,csv
from pathlib import Path
from verify_fields import verify_fields
import track_progress
def collect(runs,publish=False,read_only=False):
    from replay import endpoint_reference
    reports=[];entries=[];protected={}
    previous=BASE
    for run in runs:
        run=Path(run).resolve();run.relative_to(A)
        report=read(run/'report.json');plan=read(run/'plan.json')
        assert Path(plan['source'])==previous and plan['source_manifest_sha256']==sha(previous/'manifest.json')
        assert report['case_id']==plan['case_id']=='z1965'
        assert report['accepted_steps']==report['checkpoint_commits']
        if publish:assert report['protected_sources_unchanged'] and not report['cleanup_errors']
        for key,digest in plan['protected_sha256'].items():
            if key in protected:assert digest==protected[key]
            protected[key]=digest
        reports.append(dict(directory=str(run),plan_sha256=sha(run/'plan.json'),report_sha256=sha(run/'report.json'),wall_s=report.get('wall_s'),accepted_steps=report['accepted_steps'],maps=report['actual_extended_maps'],status=report['status'],error=report.get('error')))
        for step in report['steps']:
            if not step['committed']:continue
            n=step['step']
            current=Path(step['proposed_checkpoint'])
            assert Path(step['source'])==previous and step['source_manifest_sha256']==sha(previous/'manifest.json')
            assert sha(current/'manifest.json')==step['manifest_sha256'] and read(current/'manifest.json')['predecessor_sha256']==sha(previous/'manifest.json')
            terminal=bool(report.get('terminal_reached') and str(current)==report['latest_committed_source'])
            audit_path=run/('audit_%03d%s.json'%(n,'_terminal' if terminal else ''))
            audit=read(audit_path)
            assert audit['manifest_sha256']==step['manifest_sha256'] and audit['passed'] and audit['original_nine_independently_replayed'] and audit['terminal_qualified']==terminal
            assert all(sha(f)==h for f,h in audit['evidence_sha256'].items())
            assert audit['actual_step_snapshot']==step
            replay=audit['independent_replay'];checks=replay['independent_original_nine'];cert=replay['supply_certificate']
            assert checks['passed'] and len(checks['checks'])==9 and all(checks['checks'].values()) and not checks['numerical_thresholds_changed']
            assert replay['physical_Q_m3_s']==.8 and replay['actual_dt_s']==step['actual_dt_s']
            fields=verify_fields(current)
            assert fields['history_rows']==269+len(entries) and fields['actual_added_m3']==audit['actual_added_volume_m3']
            assert fields['manifest_sha256']==audit['manifest_sha256']
            entries.append(dict(**fields,dt_s=step['actual_dt_s'],rate_m3_s=.8,actual_maps=step['actual_extended_maps'],original_nine=checks['checks'],unrelaxed_R=checks['unrelaxed_residual'],step_mass_relative_error=checks['mass_relative_error'],recession_m2=checks['independent_geometry']['receded_area_m2'],max_carter_excess_m3=cert['maximum_leakoff_bound_excess_m3'],max_limited_pressure_error_pa=cert['maximum_limited_pressure_error_pa'],audit_path=str(audit_path),audit_sha256=sha(audit_path),terminal=terminal))
            previous=current
    assert all(sha(f)==h for f,h in protected.items())
    gate,criterion=endpoint_reference(O)
    cfg=read(BASE/'config.json')
    final=entries[-1]
    if publish:
        assert final['terminal'] and reports[-1]['status']=='bounded_original_continuation_finished'
        gate(cfg,final['raw_time_s'],final['actual_added_m3'])
        assert all(not e['terminal'] for e in entries[:-1])
        assert len(entries)==sum(r['accepted_steps'] for r in reports)
    out=dict(case_id='z1965',independent_numerical_audit_passed=True,terminal_verified=publish,original_project_modified=False,original_registry_modified=False,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),historical_breakpoint=str(BASE),initial_history_rows=268,initial_manifest=sha(BASE/'manifest.json'),schedule=cfg['injection_schedule'],target_added_m3=cfg['target_added_volume_m3'],seed_excluded=True,endpoint_criterion=criterion,verified_source_file_count=len(protected),selected_runs=reports,new_verified_steps=len(entries),verified_steps=entries,latest=final)
    if publish:
        if not read_only:track_progress.summarize(runs)
        assert read(A/'progress.json')['terminal_verified']
        dest=A/'terminal_audit.json'
        if read_only:assert dest.is_file()
        if not dest.exists():write(dest,out)
        else:
            old=read(dest);out['created_utc']=old['created_utc'];assert old==out
    print(json.dumps({k:out[k] for k in ('terminal_verified','new_verified_steps','latest')},ensure_ascii=False))
if __name__=='__main__':collect([p for p in sys.argv[1:] if p not in ('--terminal','--check')],'--terminal' in sys.argv or '--check' in sys.argv,'--check' in sys.argv)
