"""Read-only selection of current qualified branches for final scientific plots.

The maintained injection ledger selects the effective branch, while launch
registries, immutable state hashes, native validation and require_terminal
audits independently gate publication. No historical maximum-time selection,
PDE solve, extrapolation, or solver file mutation occurs here.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import equal_volume_plot_core as core
import build_composite_figure as base
from publish_equal_volume import qualification
from accepted_diagnostic_selection import select_terminal
from accepted_component_terminal import select_component_terminal, same_saved_field
from current_publication_sources_v50 import process_identity, publication_metrics

ROOT = core.ROOT
LEDGER = ROOT / '独立清单/逐深度注液时长与注液量_20261030_103243.json'
BASE = ROOT / 'equal_volume_20261030'
OUTPUT = ROOT / 'final_visuals_v49'


def registry_rows():
    paths = [BASE / 'launches.json', BASE / 'accelerated_v29/launches.json']
    paths += sorted(ROOT.glob('a*/formal_launches.json'))
    latest = {}
    for path in paths:
        if not path.exists():
            continue
        raw = core.read(path)
        rows = raw if isinstance(raw, list) else raw.get('launches', [])
        for row in rows:
            if not row.get('output') or not row.get('case_id'):
                continue
            stamp = float(row.get('created', row.get('create_time', 0)) or 0)
            old = latest.get(row['case_id'])
            if old is None or stamp >= old['registry_created']:
                latest[row['case_id']] = {**row, 'registry_created': stamp,
                                          'registry_file': str(path)}
    return latest


def snapshot_signature():
    ledger = core.read(LEDGER)
    registries = registry_rows()
    selected = []
    for row in ledger['rows']:
        if row['status'] == '已验收':
            reg = registries.get(row['case_id'], {})
            path = Path(row['evidence'])
            audit_hashes = []
            diagnostic = select_terminal(ROOT,row['case_id'],row['source_sha256'],reg,
                                         bool(process_identity(reg)))
            if not diagnostic:
                diagnostic = select_component_terminal(ROOT,row['case_id'],row['source_sha256'],reg,bool(process_identity(reg)))
            if diagnostic:
                audit_hashes.append(diagnostic['evidence_hashes'])
            if path.parent.name == 'accepted_states':
                run = path.parents[2]
                for name in ('execution.json', 'independent_continuation_audit.json', 'results/validation.json'):
                    audit = run / name
                    audit_hashes.append(core.sha(audit) if audit.exists() else None)
            selected.append([row['case_id'], row['source_sha256'], row['evidence'],
                             reg.get('output'), reg.get('registry_created'),
                             core.sha(path) if path.exists() else None, audit_hashes])
    return hashlib.sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def collect(output=OUTPUT):
    ledger = core.read(LEDGER)
    campaign = core.read(BASE / 'original_120s/summary.json')
    old_cases = {r['case_id']: r for r in campaign['cases']}
    registered = registry_rows()
    layers = core.render.load_layers(ROOT, campaign['metadata'])
    selected, states, excluded = [], {}, []
    audit_files = {}
    for entry in sorted(ledger['rows'], key=lambda r: r['depth_m']):
        cid = entry['case_id']
        if entry['status'] != '已验收':
            excluded.append({'case_id': cid, 'depth_m': entry['depth_m'],
                             'reason': entry['status'], 'terminal_qualified': False})
            continue
        path = Path(entry['evidence'])
        assert core.sha(path) == entry['source_sha256'], f'{cid}: ledger source changed'
        case = copy.deepcopy(old_cases[cid])
        case['status'] = 'completed'
        reg = registered.get(cid)
        diagnostic = select_terminal(ROOT,cid,entry['source_sha256'],reg,bool(process_identity(reg)))
        if not diagnostic:diagnostic = select_component_terminal(ROOT,cid,entry['source_sha256'],reg,bool(process_identity(reg)))
        if diagnostic:
            assert path.resolve() == diagnostic['source'].resolve()
            state, info = diagnostic['state'], diagnostic['info']
            audit_files.update(diagnostic['evidence_hashes'])
            original = False
        elif path.parent.name == 'accepted_states':
            run = path.parents[2]
            reg = registered.get(cid)
            assert reg and Path(reg['output']).resolve() == run.resolve(), f'{cid}: ledger is not latest formal branch'
            assert qualification(run), f'{cid}: missing complete native/terminal qualification'
            audit = core.read(run / 'independent_continuation_audit.json')
            assert Path(audit['run']).resolve() == run.resolve()
            assert abs(audit['elapsed_from_original_seed_s'] - entry['accepted_elapsed_s']) < 1.e-7
            full = core.tail_records(run / 'capture/accepted_full_index.jsonl', 2 ** 18)[-1]
            assert Path(full['full_state']['path']).resolve() == path.resolve()
            assert full['full_state']['sha256'] == entry['source_sha256']
            manifest = core.read(run / 'continuation_manifest.json')
            assert abs(full['time_s'] - manifest['target_time_s']) < 1.e-7
            # Recovery branches preserve the coupled wet-area audit. Include
            # their explicit mode so from_full checks the hash-bound coupling.
            core.WET_MODES.add(manifest['mode'])
            state, info = core.from_full(run, full)
            for name in ['execution.json', 'results/validation.json', 'independent_continuation_audit.json',
                         'continuation_manifest.json', 'config.json', 'prefix_certificate.json']:
                audit_files[str(run / name)] = core.sha(run / name)
            original = False
        else:
            assert old_cases[cid]['status'] == 'completed', f'{cid}: not an original qualified result'
            assert (ROOT / old_cases[cid]['raw_npz']).resolve() == path.resolve()
            run = ROOT / old_cases[cid]['run_directory']
            state = core.render.read_snapshot(path)
            cfg = core.read(run / 'config.json')
            if case.get('completion_qualification') == 'independent_saved_snapshot_prefix_audit':
                # A preserved original case can qualify at the requested 120 s
                # snapshot although its historical longer run timed out. Keep
                # that explicit saved-prefix protocol, never claim child success.
                audit_path = ROOT / case['terminal_snapshot_audit_json']
                audit = core.read(audit_path)
                assert core.sha(audit_path) == case['terminal_snapshot_audit_sha256']
                assert audit['passed'] and audit['adoption_kind'] == 'actual_saved_terminal_snapshot_prefix_numeric_audit'
                assert audit['raw_npz_sha256'] == entry['source_sha256'] and all(audit['checks'].values())
                assert Path(audit['source_run']).resolve() == run.resolve()
                assert abs(audit['target_duration_s'] - entry['accepted_elapsed_s']) < 1.e-7
                audit_files[str(audit_path)] = core.sha(audit_path)
            else:
                valid = core.read(run / 'results/validation.json')
                assert valid['passed'], f'{cid}: original validation failed'
                audit_files[str(run / 'results/validation.json')] = core.sha(run / 'results/validation.json')
            seed = core.render.read_snapshot(run / 'results/seed_state.npz')
            info = dict(seed_time_s=case['seed_time_s'],
                        seed_volume_m3=float(seed['aperture_m'].sum() * seed['hx_m'] * seed['hy_m']),
                        leakoff_m3=case['leakoff_m3'], source=str(path), source_sha256=entry['source_sha256'],
                        source_run=str(run), config=cfg, numerical_variant=case.get('numerical_variant'))
            original = True
        row = publication_metrics(state, info, case, layers) if diagnostic else core.metrics(state, info, case, layers)
        assert abs(row['added_volume_m3'] - 3.6) < 1.e-7
        assert abs(row['elapsed_s'] - entry['accepted_elapsed_s']) < 1.e-7
        assert abs(row['added_volume_m3'] - entry['added_injection_m3']) < 1.e-7
        # Mean over occupied physical footprint, using the saved cell-average
        # volume integral. This does not modify the displayed local w field.
        row['mean_aperture_footprint_mm'] = 1000 * row['volume_m3'] / row['area_m2']
        mask = state['active'].astype(bool) & (state['fill_fraction'] > 0)
        row['mean_saved_cell_aperture_mm'] = float(core.np.mean(state['aperture_m'][mask]) * 1000)
        row.update(case_id=cid, injection_depth_m=row['depth_m'], original_completed=original,
                   planned_final_elapsed_s=entry['planned_final_elapsed_s'],
                   continuation_rate_m3_min=entry['tail_rate_m3_min'],
                   switch_elapsed_s=entry['switch_elapsed_s'][-1] if entry['switch_elapsed_s'] else None,
                   rate_history_m3_min=entry['rate_schedule_m3_min'],
                   planned_schedule=entry['planned_schedule'], rate_switch_elapsed_s=entry['switch_elapsed_s'],
                   run_state='qualified 3.6 m³', ledger_status=entry['status'],
                   terminal_evidence_kind='accepted_component_terminal' if info.get('numerical_variant')=='accepted_component_terminal' else 'accepted_diagnostic_terminal' if diagnostic else 'existing_qualification_protocol')
        selected.append(row)
        states[cid] = state
    assert len(ledger['rows']) == 51
    assert [r['depth_m'] for r in ledger['rows']] == list(range(1950, 2101, 3))
    qualified = {r['case_id'] for r in selected}
    values = dict(metrics=[], rows=[], columns=[], faces={}, identities=[], configs=[],
                  availability=[dict(case_id=r['case_id'], injection_depth_m=r['depth_m'],
                                     eligible_target_state=r['case_id'] in qualified) for r in ledger['rows']],
                  layers=base.load_layers(ROOT, campaign['metadata']), qualified_rows=selected,
                  metadata=campaign['metadata'], states=states)
    data_dir = Path(output) / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    for row in selected:
        cid = row['case_id']; path = data_dir / (cid + '_' + row['source_sha256'][:12] + '.npz')
        if not path.exists():
            core.np.savez_compressed(path, **states[cid])
        saved = base.load_state(path)
        assert set(saved) == set(states[cid])
        for name, arr in saved.items():
            assert same_saved_field(arr, states[cid][name]), f'{cid}: changed export {name}'
        metric, rows, columns, face = base.analyse_state({'case_id': cid}, saved, path)
        metric.update(injection_duration_s=row['elapsed_s'], added_volume_m3=row['added_volume_m3'],
                      initial_rate_m3_min=1.8, continuation_rate_m3_min=row['continuation_rate_m3_min'],
                      switch_elapsed_s=row['switch_elapsed_s'], rate_history_m3_min=row['rate_history_m3_min'])
        values['metrics'].append(metric); values['rows'].extend(rows); values['columns'].extend(columns)
        values['faces'][cid] = face; values['configs'].append(row['config'])
        values['identities'].append(dict(case_id=cid, path=str(path), sha256_before=core.sha(path),
            sha256_after=core.sha(path), unchanged=True, original_source=row['source'],
            original_source_sha256=row['source_sha256']))
    values.update(audit_file_hashes=audit_files, ledger_captured_utc=ledger['captured_utc'],
                  ledger_source_sha256=core.sha(LEDGER), excluded=excluded)
    return values, campaign
