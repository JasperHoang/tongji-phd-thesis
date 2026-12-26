"""Create audited continuation inputs from intact pre-reboot v18 records.

Original output files are never rewritten. A derived prefix is explicitly not
a completed result. Exact checkpoint arrays, original seed, actual branch CSV,
and the inherited per-step supply certificates must agree before copying.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np

from continuation_publication import read, write, sha
from sync_depth_figures import cert_path, tail_records, from_full, metrics
import render_results as render
from verify_delivery import load_state, independent_front_geometry

ROOT = Path(__file__).resolve().parents[1]


def certificates(run: Path, cutoff: float, protected: dict, seen=None) -> list:
    seen = set() if seen is None else seen
    if run in seen:
        raise ValueError('Cyclic continuation ancestry')
    seen.add(run)
    path = cert_path(run)
    protected[str(path)] = sha(path)
    rows = tail_records(path, budget=path.stat().st_size + 1)
    rows = [r for r in rows if float(r['time_s']) <= cutoff + 1.e-9]
    manifest_path = run/'continuation_manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        protected[str(manifest_path)] = sha(manifest_path)
        rows += certificates(Path(manifest['source']), min(cutoff, manifest['checkpoint_time_s']), protected, seen)
    return list({json.dumps(r, sort_keys=True): r for r in rows}.values())


def recover(identifier: str, run: Path | None = None, dest: Path | None = None) -> dict:
    run = ROOT/'runs_coupled_v18'/(identifier+'_to120') if run is None else Path(run).resolve()
    dest = ROOT/'recovered_reboot_prefixes_20261029'/identifier if dest is None else Path(dest).resolve()
    run.relative_to(ROOT);dest.relative_to(ROOT)
    if dest.exists():
        audit = read(dest/'prefix_recovery_audit.json')
        assert audit['passed']
        assert all(sha(Path(p)) == v for p,v in audit['original_source_sha256'].items())
        assert all(sha(dest/p) == v for p,v in audit['derived_files_sha256'].items())
        return audit['continuation_job']
    index = run/'capture/accepted_full_index.jsonl'
    entry = tail_records(index, index.stat().st_size + 1)[-1]
    state, info = from_full(run, entry)
    document = read(ROOT/'summary.json')
    case = next(c for c in document['cases'] if c['case_id'] == identifier)
    row = metrics(state, info, case, render.load_layers(ROOT, document['metadata']))
    assert not row['qualified120'] and row['elapsed_s'] < 120.
    cfg = read(run/'config.json')
    seed = load_state(run/'results/seed_state.npz')
    seed_time = float(seed['time_s'])
    seed_volume = float(np.sum(seed['aperture_m'])*seed['hx_m']*seed['hy_m'])
    assert abs(seed_time - info['seed_time_s']) < 1.e-12
    assert abs(seed_volume - info['seed_volume_m3']) < 1.e-12
    assert cfg['injection_rate_m3_s'] == .03 and abs(cfg['final_time_s']-seed_time-120.) < 1.e-9
    history_path = run/'results/history.csv'
    reconstructed = False
    evidence_paths = []
    if b'\x00' in history_path.read_bytes():
        # Replay the original append/rollback bookkeeping from its intact log;
        # do not manufacture metrics or change the damaged source table.
        prefix_path = run/'prefix_history.json'
        journal_path = run/'results/accepted_output_journal.jsonl'
        rows = read(prefix_path)['rows']
        records = tail_records(journal_path, journal_path.stat().st_size+1)
        assert records
        for event in records:
            r = event['row']; current = float(r['time_s'])
            if rows and abs(current-float(rows[-1]['time_s'])) < 1.e-9:
                continue
            rows = [a for a in rows if float(a['time_s']) < current-1.e-9]
            rows.append(r)
        rows = [r for r in rows if float(r['time_s']) <= float(state['time_s']) + 1.e-9]
        columns = list(rows[0])
        evidence_paths = [prefix_path,journal_path]
        reconstructed = True
    else:
        with history_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = [r for r in reader if float(r['time_s']) <= float(state['time_s']) + 1.e-9]
    assert len(rows) > 1 and abs(float(rows[-1]['time_s'])-float(state['time_s'])) < 1.e-9
    assert abs(float(rows[0]['time_s'])-seed_time) < 1.e-12
    assert all(float(b['time_s']) > float(a['time_s']) for a,b in zip(rows,rows[1:]))
    assert abs(float(rows[-1]['volume_m3'])-row['volume_m3']) < 1.e-11
    assert abs(float(rows[-1]['leakoff_m3'])-row['leakoff_m3']) < 1.e-11
    checkpoint = Path(info['source'])
    schema = checkpoint.with_name(checkpoint.stem+'_schema.json')
    protected = {str(p): sha(p) for p in (index, checkpoint, schema, run/'config.json', run/'results/history.csv', run/'prefix_certificate.json')}
    protected.update({str(p):sha(p) for p in evidence_paths})
    certs = certificates(run, float(state['time_s']), protected)
    by_time = {}
    for c in certs:
        by_time.setdefault(round(float(c['time_s']),9), []).append(c)
    for r in rows[1:]:
        candidates = by_time.get(round(float(r['time_s']),9), [])
        assert any(c.get('passed') is True and c.get('minimum_fluid_pressure_pa',-1) >= 0
                   and abs(c['actual_volume_m3']-float(r['volume_m3'])) < 1.e-10 for c in candidates)
        supplied = seed_volume + .03*(float(r['time_s'])-seed_time)
        assert abs(float(r['volume_m3'])+float(r['leakoff_m3'])-supplied)/supplied <= 1.e-6
    names = ['seed_state.npz','seed_state_front.csv','seed_checks.json','coordinate_metadata.json','geology_metadata.json']
    for path in (run/'results').glob('state_*.npz'):
        snap = load_state(path)
        if float(snap['time_s']) <= float(state['time_s']) + 1.e-9:
            assert independent_front_geometry(snap)[1]['passed']
            names.extend([path.name,path.stem+'_front.csv'])
    for name in names:
        protected[str(run/'results'/name)] = sha(run/'results'/name)
    (dest/'capture').mkdir(parents=True)
    (dest/'results').mkdir()
    (dest/'patch_evidence/accepted_supply_guard').mkdir(parents=True)
    shutil.copy2(run/'config.json',dest/'config.json')
    shutil.copy2(checkpoint,dest/'capture/checkpoint.npz')
    shutil.copy2(schema,dest/'capture/checkpoint_schema.json')
    for name in names:
        shutil.copy2(run/'results'/name,dest/'results'/name)
    with (dest/'results/history.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)
    (dest/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in certs),encoding='utf-8')
    write(dest/'results/summary.json',{'seed_time_s':seed_time,'seed_volume_m3':seed_volume,'config':cfg,
          'reached_final_time':False,'derived_prefix_only':True,'original_run':str(run),
          'failure':{'type':'InterruptedOrFailedSourcePrefix','message':'Recovered actual accepted branch; not a final result.'}})
    job = {'case_id':identifier,'source':str(dest),'checkpoint':'capture/checkpoint.npz',
           'checkpoint_elapsed_s':row['elapsed_s'],'original_checkpoint':str(checkpoint)}
    assert all(sha(Path(p)) == v for p,v in protected.items())
    audit = {'passed':True,'original_files_modified':False,'completion_claimed':False,
             'history_replayed_from_original_append_log':reconstructed,
             'prefix_rows_checked':len(rows),'all_prefix_rows_have_exact_volume_and_pressure_certificates':True,
             'latest_checkpoint_independent_metrics':row,'original_source_sha256':protected,
             'continuation_job':job,'derived_files_sha256':{str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}}
    write(dest/'prefix_recovery_audit.json',audit)
    return job


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='+')
    arguments=parser.parse_args()
    jobs=[recover(c) for c in arguments.cases]
    write(ROOT/'verification/reboot_recovered_continuation_jobs.json',jobs)
    print(json.dumps(jobs,ensure_ascii=False))
