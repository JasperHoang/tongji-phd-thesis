"""Preparation-only checks for selection contract and unchanged physics; no PDE calls."""
from pathlib import Path
from datetime import datetime
from copy import deepcopy
import ast
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import run_downstream_study as driver
import selected_inputs as selection
import run_proppant_history as transport


def must_fail(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError('Invalid fixture accepted')


def selection_checks():
    old = {key: getattr(selection, key) for key in ('ORIGINAL', 'PILOT', 'RECOVERY', 'FRESH', 'SELECTION')}
    with tempfile.TemporaryDirectory(prefix='_selection_fixture_', dir=ROOT) as temp:
        base = Path(temp)
        selection.ORIGINAL = base / 'original'
        selection.PILOT = base / 'pilot'
        selection.RECOVERY = selection.PILOT / 'dispatch_transition'
        selection.FRESH = selection.PILOT / 'fresh_support'
        selection.SELECTION = selection.RECOVERY / 'selected_cohort.json'
        try:
            cfg = {'final_time_s': 120., 'injection_rate_m3_s': .025, 'actual_max_dt_s': .5,
                   'leakoff_pressure_model': 'bounded_outflow_valve', 'snapshot_times_s': [10, 120]}
            config = selection.ORIGINAL / 'inputs/config.json'
            driver.write(config, cfg)
            originals = [{'case_id': f'u{i:03d}', 'output': str(selection.ORIGINAL / 'r' / f'u{i:03d}'),
                          'config': str(config), 'config_sha256': driver.sha(config), 'rate_m3_s': .025}
                         for i in range(134)]
            driver.write(selection.ORIGINAL / 'registry.json', {'case_count': 134, 'cases': originals})
            rows = [{'case_id': c['case_id'], 'eligible_120s': False, 'selected_output': None,
                     'selected_method': None, 'unresolved_reason': 'fixture_incomplete'} for c in originals]
            pause = dict(zip(selection.RECOVERY_KEYS, (3, 27.5, 110., .25)))
            for index, method, owner in ((0, 'original', selection.ORIGINAL), (1, 'pilot_front_pause', selection.PILOT),
                    (2,'recovery_front_pause',selection.RECOVERY), (3,'fresh_front_pause',selection.RECOVERY),
                    (4,'fresh_front_pause',selection.FRESH)):
                cid = rows[index]['case_id']
                folder = selection.FRESH / cid if method == 'fresh_front_pause' else owner / 'r' / cid
                selected_cfg = deepcopy(cfg)
                if method != 'original':
                    selected_cfg['snapshot_times_s'] = [20, 120]
                cp = folder / 'config.json'; sp = folder / 'summary.json'; ap = folder / 'hydraulic_acceptance.json'
                manifest = owner / ('manifest.json' if method == 'original' else 'implementation_manifest.json'); ep = owner / 'logs' / f'{cid}_exit.json'
                driver.write(cp, selected_cfg); driver.write(sp, {'reached_final_time': True, 'failure': None, 'config': selected_cfg})
                driver.write(ap, {'passed': True, 'time_s': 120.}); driver.write(manifest, {'fixture_only': True})
                driver.write(ep, {'case_id': cid, 'status': 'numerical_checks_passed' if index == 0 else '120s_numerical_checks_passed_with_front_pause_approximation',
                                  'returncode': 0, 'verification_returncode': 0})
                driver.write(folder / 'accepted_history/index.json', {'fixture_only': True})
                (folder / 'state_00120.000s.npz').write_bytes(b'pure gate fixture, never replayed')
                if index:
                    driver.write(folder / 'front_pause_summary.json', pause)
                rows[index].update(eligible_120s=True, selected_output=str(folder), selected_method=method,
                    selected_config_path=str(cp), selected_config_sha256=driver.sha(cp),
                    selected_summary_path=str(sp), selected_summary_sha256=driver.sha(sp),
                    hydraulic_acceptance_path=str(ap), verification_exit_path=str(ep),
                    source_manifest_path=str(manifest), source_manifest_sha256=driver.sha(manifest),
                    **(pause if index else {}))
            chosen = {'schema_version': 1, 'selection_final': True, 'all_queue_processes_ended': True, 'all_134_eligible':True, 'cases': rows}
            driver.write(selection.SELECTION, chosen)
            registry = selection.selected_registry(chosen)
            assert selection.selected_gate(registry['cases'][0])['hydraulic_eligible']
            recovered = selection.selected_gate(registry['cases'][1])
            assert recovered['hydraulic_eligible'] and recovered['recovery_fraction_of_accepted_tail_time'] == .25
            for index in (2,3,4):
                assert selection.selected_gate(registry['cases'][index])['hydraulic_eligible']
            assert not selection.selected_gate(registry['cases'][5])['hydraulic_eligible']
            for key in ('selection_final', 'all_queue_processes_ended','all_134_eligible'):
                must_fail(lambda: selection.selected_registry({**chosen, key: False}))
            duplicate = deepcopy(chosen); duplicate['cases'][-1] = duplicate['cases'][0]
            must_fail(lambda: selection.selected_registry(duplicate))
            wrong_priority = deepcopy(chosen); wrong_priority['cases'][0]['selected_method'] = 'pilot_front_pause'
            must_fail(lambda: selection.selected_registry(wrong_priority))
            mismatch = deepcopy(registry['cases'][1]); mismatch['selection']['recovery_fraction_of_accepted_tail_time'] = .5
            assert not selection.selected_gate(mismatch)['hydraulic_eligible']
            ep = Path(rows[1]['verification_exit_path']); success = selection.read(ep)
            for bad in ({**success, 'verification_returncode': 1}, {**success, 'case_id': 'u002'},
                        {**success, 'forced_resource_stop': True}, {**success, 'status': 'time_resource_stop'}):
                driver.write(ep, bad)
                assert not selection.selected_gate(registry['cases'][1])['hydraulic_eligible']
            driver.write(ep, success)
            stop = selection.PILOT / 'logs/u001_stop_request.json'; driver.write(stop, {'fixture_only': True})
            assert not selection.selected_gate(registry['cases'][1])['hydraulic_eligible']; stop.unlink()
            ap = Path(rows[1]['hydraulic_acceptance_path'])
            for invalid_time in (119., float('nan')):
                ap.write_text(json.dumps({'passed': True, 'time_s': invalid_time}), 'utf-8')
                assert not selection.selected_gate(registry['cases'][1])['hydraulic_eligible']
            driver.write(ap, {'passed': True, 'time_s': 120.})
            selection.confirm_sources(selection.selected_gate(registry['cases'][1]))
        finally:
            for key, value in old.items():
                setattr(selection, key, value)


def main():
    assert not (ROOT / 'launch.json').exists(), 'Preparation check cannot modify a launched package'
    assert not any((ROOT / p).exists() for p in ('transport', 'productivity', 'predictions', 'selected_input_registry.json'))
    source = ROOT.parent / 'downstream_final'
    copied = []
    for name in ('code', 'inputs'):
        for target in sorted((ROOT / name).rglob('*')):
            origin = source / target.relative_to(ROOT)
            if target.is_file() and origin.is_file():
                copied.append({'source': str(origin), 'target': str(target), 'source_sha256': driver.sha(origin)})
    driver.write(ROOT / 'source_copy_manifest.json', copied)
    modifications = {'run_downstream_study.py', 'selected_inputs.py', 'check_final_downstream_setup.py'}
    for row in copied:
        if Path(row['target']).name not in modifications:
            assert driver.sha(row['target']) == row['source_sha256'], row['target']
    cores = [r for r in copied if '/code/productivity/' in Path(r['target']).as_posix() and r['target'].endswith('.py')]
    assert len(cores) == 9
    selection_checks()
    all_good=[{'case_id':f'u{i:03d}','hydraulic_eligible':True,'transport_eligible':True} for i in range(134)]
    assert driver.all_positions_qualified(all_good,'hydraulic_eligible')
    assert driver.all_positions_qualified(all_good,'transport_eligible')
    for key in ('hydraulic_eligible','transport_eligible'):
        partial=deepcopy(all_good);partial[-1][key]=False
        assert not driver.all_positions_qualified(partial,key)
    must_fail(lambda:driver.all_positions_qualified(all_good[:-1],'hydraulic_eligible'))
    assert abs(driver.phi_for_rate(.025) - .048) < 1e-14
    planned = 2650 * .025 * transport.schedule_integral(0, 120, 120, .048)
    assert abs(planned - 225.3825) < 1e-10
    tr = {'passed': True, 't_end_s': 120., 'relative_solid_balance': 0., 'planned_sand_kg': 225.3825,
          'admitted_sand_kg': 200., 'withheld_sand_kg': 25.3825, 'max_contraction_excess_m3': 0.}
    assert driver.transport_gate(tr)[0]
    assert not driver.transport_gate({**tr, 't_end_s': 119.})[0]
    files = sorted((ROOT / 'code').rglob('*.py'))
    for path in files:
        ast.parse(path.read_text('utf-8-sig'))
    manifest = {'created_local': driver.now(), 'source': str(source),
                'modifications_scope': 'Selection source changed to dispatch_transition; explicit fresh/continuation owner mapping; all-134 hydraulic gate before transport and all-134 transport gate before PC. Readonly re-verification IO retained; nine productivity cores and transport/freeze algorithms unchanged.',
                'declared_modified_copies': [{**r, 'target_sha256': driver.sha(r['target'])} for r in copied if Path(r['target']).name in modifications],
                'code': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': driver.sha(p)} for p in files],
                'inputs': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': driver.sha(p)} for p in sorted((ROOT / 'inputs').rglob('*')) if p.is_file()]}
    driver.write(ROOT / 'implementation_manifest.json', manifest)
    preflight = driver.preflight()
    result = {'checked_local': driver.now(), 'passed': True, 'simulation_calls': 0,
              'preflight': preflight, 'syntax_files': len(files), 'nine_core_files_byte_identical': True,
              'checks': ['134 unique IDs', 'original-pass priority', 'wait for final selection, ended queue and all_134_eligible',
                         'positive original/pilot/transition recovery/fresh-pilot/fresh-dispatch source mappings',
                         'all 134 hydraulic eligibility required before transport and all 134 transports before PC freeze', 'incomplete/failed/stop/wrong-id rejection',
                         '120s actual acceptance requirement including NaN rejection', 'selected source fingerprints',
                         'recovery fraction preserved and mismatch rejected', 'Q.025/phi.048/225.3825kg schedule',
                         'withheld sand separately accounted', 'unchanged transport and freeze algorithm'],
              'temporary_fixtures_removed': True, 'limits': 'Pure interface/preparation checks, not new scientific validation.'}
    driver.write(ROOT / 'setup_checks.json', result)
    driver.report('prepared_waiting_for_final_selection')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
