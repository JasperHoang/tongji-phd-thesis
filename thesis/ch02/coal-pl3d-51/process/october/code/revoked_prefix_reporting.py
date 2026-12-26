"""Select an explicitly audited retained prefix of one stopped, revoked branch.

Reporting only. No source edits, solver registration, or terminal qualification.
The usual physical checks still run on the selected original capture.
"""
import csv
import io
import json
import math
from pathlib import Path

from continuation_publication import read, sha
from volume_schedule import pumped


IDENTITY_FIELDS = ('output', 'pid', 'created', 'command')


def checked_history(raw, cfg, summary):
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert rows
    times = [float(row['time_s']) for row in rows]
    assert all(math.isfinite(t) for t in times)
    assert all(b > a for a, b in zip(times, times[1:]))
    assert abs(times[0] - summary['seed_time_s']) < 1.e-7
    for row, time in zip(rows, times):
        injected = summary['seed_volume_m3'] + pumped(cfg, time, summary['seed_time_s'])
        total = float(row['volume_m3']) + float(row['leakoff_m3'])
        error = abs(total - injected) / max(injected, 1.e-15)
        assert math.isfinite(error) and error <= 1.e-6
        assert abs(float(row['mass_relative_error']) - error) <= 1.e-10 + 1.e-6 * abs(error)
    return rows


def select_revoked_prefix(root, case_id, current, is_live, entries, progress,
                          cache, registry_path=None):
    """Return only an explicit stopped identity's certified original capture."""
    unchanged = (entries, progress, None)
    if is_live or current is None:
        return unchanged
    registry = Path(registry_path) if registry_path else Path(root) / 'verification/revoked_prefix_reporting.json'
    if not registry.exists():
        return unchanged
    rule = read(registry).get('cases', {}).get(case_id)
    identity = {key: current.get(key) for key in IDENTITY_FIELDS}
    if not rule or identity != rule['revoked_formal_identity']:
        return unchanged
    root = Path(root).resolve()
    source = Path(rule['source']).resolve()
    source.relative_to(root)
    manifest = source / 'source_sha256.json'
    receipt_path = Path(rule['stop_receipt'])
    audit_path = Path(rule['step_audit'])
    for p in (receipt_path, audit_path):
        p.resolve().relative_to(root)
    assert sha(manifest) == rule['bundle_manifest_sha256']
    hashes = read(manifest)
    paths = [source / name for name in hashes]
    for p in paths:
        p.resolve().relative_to(source)
    original = Path(current['output']).resolve()
    original.relative_to(root)
    assert sha(audit_path) == rule['step_audit_sha256']
    audit = read(audit_path)
    paths += [receipt_path, audit_path, original / 'results/history.csv']
    paths += [Path(name) for name in rule['original_metadata_sha256']]
    for record in audit['qualified_records']:
        for label in ('parent_full_state', 'full_state'):
            p = Path(record[label]['path']).resolve()
            p.relative_to(root)
            paths += [p, p.with_name(p.stem + '_schema.json')]
    signature = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    key = (case_id, json.dumps(rule, sort_keys=True), signature,
           json.dumps(entries, sort_keys=True))
    if key in cache:
        return cache[key]
    assert sha(receipt_path) == rule['stop_receipt_sha256']
    assert sha(audit_path) == rule['step_audit_sha256']
    assert all(sha(Path(name)) == digest for name, digest in rule['original_metadata_sha256'].items())
    assert sha(original / 'config.json') == sha(source / 'config.json')
    prefix = read(original / 'prefix_certificate.json')
    summary = read(source / 'results/summary.json')
    assert prefix['original_seed_time_s'] == summary['seed_time_s']
    assert prefix['original_seed_volume_m3'] == summary['seed_volume_m3']
    receipt = read(receipt_path)
    assert receipt['solver_identity_gone'] and receipt['all_preserved_files_unchanged']
    assert receipt['original_failed_branch_retained'] and not receipt['restart']
    assert receipt['case_id'] == case_id
    assert {k: receipt['solver'].get(k) for k in IDENTITY_FIELDS} == identity
    assert Path(receipt['source']).resolve() == source
    assert all(sha(source / name) == digest for name, digest in hashes.items())
    sealed = read(source / 'independent_prefix_audit.json')
    assert sealed['passed'] and sealed['source_hashes_unchanged']
    assert not sealed['formal_completion_claimed']
    assert sealed['all_history_cumulative_error_max'] <= 1.e-6
    assert Path(audit['run']).resolve() == original
    records = audit['qualified_records']
    assert len(records) == audit['valid_new_steps'] == sealed['retained_capture_count']
    assert audit['first_invalid_tail_number'] == len(records) + 1
    assert receipt['excluded_invalid_tail_numbers'] == list(range(len(records) + 1, audit['tail_outputs'] + 1))
    previous = None
    for record in records:
        assert len(record['checks']) == 9 and all(record['checks'].values())
        assert record['independent_geometry']['passed']
        if previous is not None:
            assert record['parent_full_state']['sha256'] == previous['sha256']
        parent = record['parent_full_state']
        parent_path = Path(parent['path'])
        assert sha(parent_path) == parent['sha256']
        assert sha(parent_path.with_name(parent_path.stem + '_schema.json')) == parent['schema_sha256']
        state = record['full_state']
        p = Path(state['path']).resolve()
        p.relative_to(original)
        assert sha(p) == state['sha256']
        assert sha(p.with_name(p.stem + '_schema.json')) == state['schema_sha256']
        previous = state
    endpoint = records[-1]
    cp = source / 'capture/checkpoint.npz'
    assert sha(cp) == endpoint['full_state']['sha256'] == sealed['checkpoint_sha256'] == rule['checkpoint_sha256']
    raw = (source / 'results/history.csv').read_bytes()
    assert (original / 'results/history.csv').read_bytes().startswith(raw)
    rows = checked_history(raw, read(source / 'config.json'), summary)
    assert len(rows) == sealed['prefix_rows'] == audit['valid_prefix_rows'] == rule['prefix_rows']
    assert float(rows[-1]['time_s']) == endpoint['time_s'] == sealed['raw_time_s']
    chosen = [e for e in entries if e['full_state']['sha256'] == rule['checkpoint_sha256']]
    assert len(chosen) == 1 and chosen[0]['time_s'] == endpoint['time_s']
    selected = [e for e in entries if e['time_s'] <= endpoint['time_s']]
    assert selected and selected[-1] == chosen[0]
    status = dict(progress or {}, time_s=endpoint['time_s'],
                  updated_utc=rule['last_valid_accepted_utc'])
    note = dict(reason='超限尾步已撤回；仅报告完整核验有效前缀',
                source=str(source), prefix_rows=len(rows),
                excluded_tail_numbers=receipt['excluded_invalid_tail_numbers'],
                original_metadata_sha256=rule['original_metadata_sha256'],
                terminal_qualification_claimed=False, step_audit=str(audit_path))
    result = selected, status, note
    cache[key] = result
    return result
