"""Frozen-geometry numerical FMM tests; no PDE restart or transient advance."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r'G:\thesis_code\Fortran转Python_sr311')


def main():
    import numpy as np
    sys.path.insert(0, str(PROJECT / 'single_fracture'))
    import bootstrap
    bootstrap.load_solver()
    from mesh_config import make_mesh
    from pyfrac.level_set.FMM import fmm
    import pyfrac.level_set.FMM as native
    from pyfrac.level_set.level_set_utils import get_front_region
    from ordered_fmm_v14.correct_fmm import calc_ls, solve_fmm
    spec = importlib.util.spec_from_file_location('fmm_frozen_reader', PROJECT / 'research/b106_scan_20261008/u013_guard_repro/observer.py')
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    report = {'transient_advance': False, 'cases': []}
    native_pop = native.heapq.heappop
    heap_checks = {'calls': 0, 'violations': 0, 'cell_key_mismatches': 0}
    active_fm = [None]

    def checked_pop(heap):
        heap_checks['calls'] += 1
        if any(heap[(i-1)//2] > heap[i] for i in range(1, len(heap))):
            heap_checks['violations'] += 1
        fm = active_fm[0]
        if fm is not None and any(float(v) != float(fm.LS[int(i)]) for v, i in heap):
            heap_checks['cell_key_mismatches'] += 1
        return native_pop(heap)

    for case_id in ('z2064', 'z2022', 'z1989', 'z1965'):
        root = ROOT / 'diagnostics/recovery_20261028'
        run = root / ('supply_pilots' if case_id in ('z2064', 'z2022') else 'pilots_b') / case_id
        p = run / 'capture/last_accepted_full'
        if not p.with_suffix('.npz').exists():
            run = root / 'pilots_b' / case_id
            p = run / 'capture/last_accepted_full'
        if not p.with_suffix('.npz').exists():
            report['cases'].append({'case_id':case_id,'skipped':'running; final full fracture not yet captured'})
            continue
        schema = json.loads(p.with_name(p.name+'_schema.json').read_text('utf-8'))
        with np.load(p.with_suffix('.npz'), allow_pickle=False) as z:
            old = observer.thaw_object({k: z[k].copy() for k in z.files}, schema)
        cfg = json.loads((run/'config.json').read_text('utf-8-sig'))
        mesh = make_mesh(cfg['mesh'])
        assert np.array_equal(mesh.CenterCoor, old.mesh.CenterCoor)
        old.mesh = mesh
        # Match the fixed accepted actual-contour signed distances used by the adapter.
        sys.path.insert(0, str(ROOT / 'code/supply_v13/upstream_v11'))
        import implicit_front_adapter as adapter
        old = adapter.canonical(old)
        seeds = old.sgndDist[old.EltRibbon].copy()
        rng = np.random.default_rng(20261028)

        def phi(values, region, variant, inspect_heap=False):
            pos = np.setdiff1d(region, old.EltChannel)
            neg = np.setdiff1d(region, pos)
            fm = fmm(mesh)
            if variant in ('ordered','causal_only'):
                fm.calcLs = types.MethodType(calc_ls, fm)
            if variant in ('ordered','queue_only'):
                fm.solveFMM = types.MethodType(solve_fmm, fm)
            if inspect_heap:
                native.heapq.heappop = checked_pop
                active_fm[0] = fm
            try:
                fm.solveFMM((values, old.EltRibbon), np.union1d(pos,old.EltRibbon), mesh)
                inward = np.union1d(neg,old.EltRibbon)
                fm.solveFMM((-values, old.EltRibbon), inward, mesh)
                result = fm.LS.copy()
                result[inward] *= -1
                return result
            finally:
                native.heapq.heappop = native_pop
                active_fm[0] = None

        row = {'case_id': case_id, 'actual_old_time_s': float(old.time), 'tests': []}
        for index in range(8):
            decrement = rng.uniform(0., .5, seeds.size)
            if index == 0:
                decrement[:] = 0.
            elif index == 1:
                decrement[:] = .001
            else:
                decrement[rng.uniform(size=seeds.size) < .8] = 0.
            trial = seeds - decrement
            region = get_front_region(mesh, old.EltRibbon, trial)
            region = np.union1d(region, mesh.NeiElements[region].ravel())
            item = {'perturbation_id': index, 'seed_decrement_min_m': float(decrement.min()),
                    'seed_decrement_max_m': float(decrement.max())}
            for label in ('native','causal_only','queue_only','ordered'):
                before = phi(seeds,region,label,inspect_heap=(index==0 and label=='native'))
                after = phi(trial,region,label)
                finite = np.isfinite(before) & np.isfinite(after)
                delta = after[finite] - before[finite]
                item[label] = {'positive_increments_gt_1e_12': int(np.count_nonzero(delta>1.e-12)),
                               'max_increment_m': float(delta.max()),
                               'min_increment_m': float(delta.min()),
                               'finite_cells': int(finite.sum())}
                if label=='ordered':
                    assert not np.any(delta > 1.e-12), item
            row['tests'].append(item)
        report['cases'].append(row)
        print(json.dumps({'case_id':case_id,'time_s':old.time,
              'native_positive':sum(x['native']['positive_increments_gt_1e_12'] for x in row['tests']),
              'ordered_positive':sum(x['ordered']['positive_increments_gt_1e_12'] for x in row['tests']),
              'heap_checks':heap_checks}), flush=True)
        (ROOT / 'diagnostics/recovery_20261028/fmm_order_partial.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    report['native_heap_checks'] = heap_checks
    dest = ROOT / 'diagnostics/recovery_20261028/fmm_order.json'
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(dest),'native_heap_checks':heap_checks}),flush=True)


if __name__ == '__main__':
    main()
