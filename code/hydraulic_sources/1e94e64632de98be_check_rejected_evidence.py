"""Replay capture/serialization on existing rejected-state evidence, not the PDE."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from numerics_v15.pressure_supply import PressureSupply, rejected_snapshot_arrays


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check() -> dict:
    destination = ROOT / '运行记录/拒绝证据离线序列化核查' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    recorder = PressureSupply(destination)
    cases = []
    for case in ('u020', 'u052', 'u072'):
        evidence = ROOT / 'runs' / (case + '_layered_valve120') / 'numerical_evidence'
        paths = [evidence / 'pressure_observer/latest_event' / name
                 for name in ('state.npz', 'event.json', 'actual_FinDiffOprtr.npz')]
        paths.append(evidence / 'pressure_supply/iterations.jsonl')
        source_hashes = {str(p): sha(p) for p in paths}
        with np.load(paths[0], allow_pickle=False) as archive:
            state = {name: archive[name].copy() for name in archive.files}
        event = json.loads(paths[1].read_text('utf-8'))['summary']
        rows = [json.loads(line) for line in paths[3].read_text('utf-8').splitlines()]
        row = deepcopy(rows[-1])
        assert row['failure'] == 'absolute pressure below safeguard with zero available leakoff'
        assert abs(row['old_time_s'] - event['old_time_s']) < 1e-9
        assert abs(row['dt_s'] - float(state['dt'])) < 1e-9
        ids = state['global_ids']
        assert abs(row['minimum_fluid_pressure_pa'] - float(state['final_p'][ids].min())) < 1e-6
        F = sparse.load_npz(paths[2]).tocsr()
        potential = state['leakoff'].copy()
        native = potential.copy()
        shut = np.array(row['zero_outflow_ids'], dtype=int)
        native[shut] = 0.
        old = SimpleNamespace(w=state['old_w'], pFluid=state['old_p'], time=row['old_time_s'],
                              mesh=SimpleNamespace(EltArea=float(state['cell_area'])))
        system = [None] * 16
        for number, key in ((0, 'global_ids'), (1, 'to_solve'), (2, 'to_impose'),
                            (3, 'imposed_val'), (4, 'wc_to_impose'), (10, 'Q'), (15, 'active')):
            system[number] = state[key]
        system[5], system[9] = old, float(state['dt'])
        width, pressure = state['final_w'], state['final_p']
        pressure_vector = np.r_[pressure[ids], np.zeros(F.shape[1] - len(ids))]
        demand = (float(state['dt']) * (F @ pressure_vector)
                  + float(state['dt']) * state['Q'][ids] / old.mesh.EltArea
                  - (width[ids] - old.w[ids])) * old.mesh.EltArea
        local = np.flatnonzero(np.isin(ids, row['pressure_bound_ids']))
        limited, required = ids[local], demand[local]
        last = (system, F, state['assembly_solk'])
        before = {name: value.copy() for name, value in {
            'native': native, 'potential': potential, 'w': width, 'p': pressure,
            'old_w': old.w, 'old_p': old.pFluid, 'Q': state['Q'], 'F': F.data,
        }.items()}
        recorder.save_rejected_snapshot(row, last, width, pressure, native,
                                         potential, limited, required, shut)
        assert 'rejected_snapshot_error' not in row
        recorder.record(row)
        for name, value in {'native': native, 'potential': potential, 'w': width, 'p': pressure,
                            'old_w': old.w, 'old_p': old.pFluid, 'Q': state['Q'], 'F': F.data}.items():
            assert np.array_equal(value, before[name]), f'Observation modified {name}'
        copied = rejected_snapshot_arrays(last, width, pressure, native, potential, limited, required, shut)
        native[:] = potential  # Exact failed-solve restoration whose aliasing caused the old defect.
        assert np.all(copied['native_leakoff_argument_m3'][shut] == 0.)
        assert np.any(native[shut] > 0.)
        width[:] = 0.; pressure[:] = 0.; old.w[:] = 0.; old.pFluid[:] = 0.; F.data[:] = 0.
        assert np.array_equal(copied['width_m'], before['w'])
        assert np.array_equal(copied['pressure_pa'], before['p'])
        assert np.array_equal(copied['old_width_m'], before['old_w'])
        assert np.array_equal(copied['F_data'], before['F'])
        stream = BytesIO()
        np.savez_compressed(stream, **copied)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as loaded:
            assert np.array_equal(loaded['native_leakoff_argument_m3'], before['native'])
            assert np.all(~loaded['actual_leakoff_known_mask'][limited])
            assert np.all(np.isnan(loaded['known_actual_leakoff_m3'][limited]))
            assert np.all(loaded['known_actual_leakoff_m3'][shut] == 0.)
            assert np.array_equal(loaded['pressure_bound_continuity_candidate_m3'][limited], required)
        saved = destination / 'latest_rejected/state.npz'
        metadata = json.loads((saved.parent / 'event.json').read_text('utf-8'))
        assert sha(saved) == row['rejected_snapshot']['sha256'] == metadata['state_sha256']
        assert metadata['operator_assembly_width_available'] is False
        assert len(list(saved.parent.iterdir())) == 2, 'Full rejected snapshots accumulated'
        assert {str(p): sha(p) for p in paths} == source_hashes
        cases.append({'case': case, 'old_time_s': row['old_time_s'], 'dt_s': row['dt_s'],
                      'source_sha256': source_hashes, 'pressure_bound_rows': len(limited),
                      'known_zero_outflow_rows': len(shut), 'observation_changed_inputs': False,
                      'copied_arrays_survived_source_restoration_and_mutation': True,
                      'npz_roundtrip_preserved_masks_and_values': True,
                      'full_snapshot_sha256': metadata['state_sha256']})
        bad = deepcopy(row)
        recorder.save_rejected_snapshot(bad, last, width, pressure, native,
                                         potential, limited, required[:-1], shut)
        assert bad['rejected_snapshot_error']['type'] == 'ValueError'
        assert sha(saved) == metadata['state_sha256'], 'Failed observation overwrote last complete snapshot'
    result = {
        'checked_local': datetime.now().astimezone().isoformat(), 'passed': True,
        'scope': 'Offline capture/serialization replay using three existing rejected states and their recorded zero-outflow sets. No EHL/PDE re-solve or new physical validation.',
        'native_argument_reconstruction': 'Saved restored Carter potential, with recorded zero_outflow_ids set to zero, matching the documented solve_valve call-input rule.',
        'full_snapshot_retention_verified': 'Only latest event.json and state.npz; iteration log holds three lightweight records.',
        'observation_failure_does_not_raise': True,
        'candidate_pressure_bound_leakoff_not_mislabelled_as_committed': True,
        'current_running_simulation_not_modified': True,
        'code_sha256': {str(p): sha(p) for p in (Path(__file__), ROOT / 'code/numerics_v15/pressure_supply.py')},
        'cases': cases,
    }
    (destination / 'check_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    (ROOT / '运行记录/拒绝状态快照核验_20261111.json').write_text(
        json.dumps(dict(result, output_directory=str(destination)), ensure_ascii=False, indent=2), 'utf-8')
    return {'passed': True, 'replayed_cases': len(cases), 'output_directory': str(destination),
            'scope': result['scope']}


if __name__ == '__main__':
    print(json.dumps(check(), ensure_ascii=False, indent=2))
