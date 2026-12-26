"""Read-only inventory of actual 90 s saved states and restart checkpoints."""
from __future__ import annotations
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path: Path):
    return json.loads(path.read_text('utf-8-sig'))

def main() -> None:
    live = read(ROOT/'live_depth/manifest.json')
    rows = []
    for row in live['source_rows']:
        run = Path(row['source_run'])
        history_path = run/'results/history.csv'
        with history_path.open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
        seed = row['seed_time_s']
        target = seed + 90.
        exact = [r for r in history if abs(float(r['time_s'])-target) < 1.e-8]
        indices = []
        for name in ('accepted_full_index.jsonl', 'full_state_index.jsonl'):
            path = run/'capture'/name
            if path.exists():
                for line in path.read_bytes().splitlines():
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    t = entry.get('time_s', entry.get('state', {}).get('time_s', -1))
                    if abs(t-target) < 1.e-8:
                        indices.append(entry)
        snapshots = [str(p) for p in (run/'results').glob('state_00090*.npz')]
        rows.append({'case_id': row['case_id'], 'depth_m': row['depth_m'],
                     'elapsed_s': row['elapsed_s'], 'already_qualified120': row['qualified120'],
                     'source_run': str(run), 'target_time_s': target,
                     'history_has_exact90': bool(exact), 'exact90_full_entries': indices,
                     'exact90_snapshot_candidates': snapshots})
    result = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'rows': rows}
    path = ROOT/'verification/target90_inventory.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    for row in rows:
        print(row['case_id'], round(row['elapsed_s'], 4), 'old120='+str(row['already_qualified120']),
              'history90='+str(row['history_has_exact90']), 'full90='+str(len(row['exact90_full_entries'])),
              'snap90='+str(len(row['exact90_snapshot_candidates'])))

if __name__ == '__main__':
    main()
