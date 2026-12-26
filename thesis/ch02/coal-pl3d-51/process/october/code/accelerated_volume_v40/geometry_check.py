"""Isolated diagnostic: compare unchanged candidate using both node rules."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from exact_geometry import inspect_pair
from legacy_geometry_check import inspect as legacy_inspect

def inspect(old, candidate):
    target = Path(os.environ['GEOMETRY_COMPARISON_DIR'])
    target.mkdir(exist_ok=True, parents=True)
    front_before = candidate.Ffront.copy()
    try:
        legacy = legacy_inspect(old, candidate)
    except Exception as exc:
        legacy = {'passed': False, 'error_type': type(exc).__name__, 'error': str(exc)}
    exact = inspect_pair(old, candidate)
    assert np.array_equal(candidate.Ffront, front_before)
    mesh = candidate.mesh
    fill = np.zeros(mesh.NumberOfElts)
    fill[candidate.EltChannel] = 1.
    fill[candidate.EltTip] = candidate.FillF
    path = target / ('candidate_' + str(len(list(target.glob('candidate_*.npz')))) + '.npz')
    np.savez_compressed(path, front_segments_m=candidate.Ffront, fill_fraction=fill,
        x_m=mesh.CenterCoor[:,0], depth_m=mesh.CenterCoor[:,1], hx_m=mesh.hx,
        hy_m=mesh.hy, width_m=candidate.w, pressure_pa=candidate.pFluid,
        time_s=candidate.time, old_front=old.Ffront)
    segments = candidate.Ffront.reshape(-1,2,2)
    lengths = np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
    record = dict(time_s=float(candidate.time), old_time_s=float(old.time), legacy=legacy,
        exact=exact, candidate_path=str(path), candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        min_segment_length_m=float(lengths.min()), shortest_segment=segments[int(np.argmin(lengths))].tolist(),
        original_candidate_arrays_modified=False, purpose='diagnostic_comparison_only')
    with (target/'comparison.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    return exact
