"""Report explicitly adopted, independently certified prefixes without claiming a terminal.

This module reads immutable bundles only. It cannot register or start a solver.
An override applies only to enumerated ancestors, never to a different branch.
"""
import csv
import io
import json
from pathlib import Path

import numpy as np

from continuation_publication import read, sha
from equal_volume_plot_core import decode, array_sha
from volume_schedule import pumped


def validated_prefix(root, case_id, current_hash, qualified, is_live, cache,
                     current_formal=None, registry_path=None):
    if qualified or is_live:
        return None
    registry = Path(registry_path) if registry_path else Path(root) / 'verification/validated_prefix_reporting.json'
    if not registry.exists():
        return None
    entry = read(registry).get('cases', {}).get(case_id)
    if not entry:
        return None
    # The ledger first selects an explicit ancestor. Publication subsequently
    # revalidates that selected, sealed checkpoint under the same stopped
    # formal identity. Neither path may select an unrelated/live branch.
    eligible_hashes = list(entry['superseded_checkpoint_sha256'])
    if entry.get('checkpoint_sha256'):
        eligible_hashes.append(entry['checkpoint_sha256'])
    if current_hash not in eligible_hashes:
        return None
    identity={k:current_formal.get(k) for k in ('output','pid','created','command')} if current_formal else None
    if identity != entry['superseded_formal_identity']:
        return None
    source = Path(entry['source']).resolve()
    source.relative_to(Path(root).resolve())
    manifest = source / 'source_sha256.json'
    assert sha(manifest) == entry['bundle_manifest_sha256']
    hashes = read(manifest)
    paths = [source / name for name in hashes]
    for path in paths:
        path.resolve().relative_to(source)
    ancestor_paths=[Path(a['source'])/name for a in entry['ancestors']
                    for name in ('capture/checkpoint.npz','results/history.csv')]
    audit_path = source / 'independent_prefix_audit.json'
    if entry.get('reporting_audit_path'):
        audit_path = Path(entry['reporting_audit_path']).resolve()
        audit_path.relative_to(Path(root).resolve())
        assert sha(audit_path) == entry['reporting_audit_sha256']
        paths.append(audit_path)
        for name in read(audit_path)['independent_evidence_sha256']:
            evidence = Path(name).resolve()
            evidence.relative_to(Path(root).resolve())
            paths.append(evidence)
    signature = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths+ancestor_paths)
    key = (case_id, json.dumps(entry,sort_keys=True,ensure_ascii=False), signature)
    if key in cache:
        return cache[key]
    assert all(sha(source / name) == expected for name, expected in hashes.items())
    audit = read(audit_path)
    if entry.get('reporting_audit_path'):
        assert audit['sealed_original_prefix_audit_sha256'] == sha(source / 'independent_prefix_audit.json')
        assert all(sha(Path(name)) == digest for name,digest in audit['independent_evidence_sha256'].items())
    branch = read(source / 'recovery_branch_manifest.json')
    assert audit['passed'] and not audit['terminal_completion_claimed']
    assert audit['original_history_prefix_bytes_retained']
    assert audit['all_original_and_accepted_fields_unchanged']
    assert audit['diagnostic_rows_remeasured_from_actual_full_states']
    assert branch['case_id'] == case_id and branch['no_new_rollback']
    assert branch['all_prior_revoked_captures_still_excluded']
    states = audit['one_diagnostic_states_retained']
    assert states and all(len(s['original_nine_checks']) == 9
                          and all(s['original_nine_checks'].values())
                          and s['independent_geometry']['passed'] for s in states)
    cp = source / 'capture/checkpoint.npz'
    assert sha(cp) == audit['checkpoint_sha256'] == branch['restored_checkpoint_sha256']
    if entry.get('checkpoint_sha256'):
        assert sha(cp) == entry['checkpoint_sha256']
    fr = decode(cp)
    cert = audit['exact_checkpoint_certificate']
    assert cert['passed'] and abs(cert['time_s'] - float(fr.time)) < 1.e-9
    for name, value in [('width', fr.w), ('fluid_pressure', fr.pFluid),
                        ('front', fr.Ffront), ('actual_leakoff', fr.LkOff)]:
        assert cert[name + '_sha256'] == array_sha(value)
    cfg = read(source / 'config.json')
    summary = read(source / 'results/summary.json')
    assert f"z{int(cfg['injection_depth_m'])}" == case_id
    seed = summary['seed_time_s']
    raw = float(fr.time)
    added = pumped(cfg, raw, seed)
    assert abs(added - audit['actual_added_volume_m3']) < 1.e-10
    assert 0 <= added < 3.6 - 1.e-7
    expected = summary['seed_volume_m3'] + added
    actual = float(np.sum(fr.w) * fr.mesh.EltArea + np.sum(fr.LkOffTotal))
    assert abs(actual - expected) / expected <= 1.e-6
    active_pressure = fr.pFluid[np.asarray(fr.EltCrack, dtype=int)]
    assert np.all(np.isfinite(active_pressure)) and np.min(active_pressure) >= 0
    assert cert['maximum_leakoff_bound_excess_m3'] <= 1.e-13
    assert cert['maximum_limited_pressure_error_pa'] <= .01
    history = (source / 'results/history.csv').read_bytes()
    rows = list(csv.DictReader(io.StringIO(history.decode('utf-8-sig'))))
    assert len(rows) == audit['prefix_rows'] == entry['prefix_rows']
    assert abs(float(rows[-1]['time_s']) - raw) < 1.e-9
    assert abs(float(rows[-1]['pumped_since_seed_m3']) - added) < 1.e-10
    # Every registered ancestor is an exact retained history prefix, not a
    # selection by maximum time from unrelated or revoked branches.
    for ancestor in entry['ancestors']:
        parent = Path(ancestor['source'])
        assert sha(parent / 'capture/checkpoint.npz') == ancestor['checkpoint_sha256']
        parent_history = (parent / 'results/history.csv').read_bytes()
        assert sha(parent / 'results/history.csv') == ancestor['history_sha256']
        assert history.startswith(parent_history)
    result = dict(cfg=cfg, seed=seed, elapsed=raw-seed, added=added,
                  source=cp, source_hash=sha(cp), last_accepted=entry['accepted_utc'],
                  fr=fr, summary=summary)
    cache[key] = result
    return result
