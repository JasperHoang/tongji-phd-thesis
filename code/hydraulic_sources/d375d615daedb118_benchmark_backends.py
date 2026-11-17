"""Run sequential, same-configuration CPU/cache/CUDA PDE comparisons.

Only completed runs with independently validated snapshots receive a speedup
ratio. Solver and full subprocess timings are separately reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent


def compare_states(reference: Path, candidate: Path) -> dict:
    with np.load(reference,allow_pickle=False) as a, np.load(candidate,allow_pickle=False) as b:
        for key in ("x_m", "depth_m", "stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"):
            np.testing.assert_array_equal(a[key], b[key])
        assert float(a["time_s"]) == float(b["time_s"])
        aw, bw = a["aperture_m"], b["aperture_m"]
        common = a["active"] & b["active"]
        ap, bp = a["net_pressure_pa"][common], b["net_pressure_pa"][common]
        af = a["front_segments_m"].reshape(-1,2)
        bf = b["front_segments_m"].reshape(-1,2)
        distances = cdist(af,bf)
        hausdorff = max(float(distances.min(axis=0).max()),float(distances.min(axis=1).max()))
        return {"time_s":float(a["time_s"]), "input_fields_exact":True,
                "aperture_exact":bool(np.array_equal(aw,bw)),
                "aperture_relative_l2":float(np.linalg.norm(aw-bw)/max(np.linalg.norm(aw),1e-30)),
                "common_active_pressure_relative_l2":float(np.linalg.norm(ap-bp)/max(np.linalg.norm(ap),1e-30)),
                "active_mask_difference_cells":int(np.count_nonzero(a["active"] != b["active"])),
                "raw_front_endpoint_hausdorff_m":hausdorff,
                "scope":"Raw endpoint distance and field errors; no smoothing and no claim of mesh convergence."}


def benchmark(config: Path, output: Path, backends: list[str], threads: int) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        environment[key] = "1"
    environment["NUMBA_NUM_THREADS"] = str(threads)
    report = {"config":str(config.resolve()),
              "config_sha256":hashlib.sha256(config.read_bytes()).hexdigest(),
              "sequential_runs":True,"numba_threads":threads,"blas_threads":1,
              "cases":[],"comparisons":[],
              "scope":"Same physical/numerical configuration. Backend and arithmetic accumulation alone may change iteration history. Both state validation and trajectory differences are reported."}
    for backend in backends:
        destination = output/backend
        command = [sys.executable,str(ROOT/'run.py'),'--config',str(config.resolve()),
                   '--output',str(destination.resolve()),'--backend',backend]
        started = time.perf_counter()
        with (output/f'{backend}.log').open('w',encoding='utf-8') as log:
            process = subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT)
        process_wall = time.perf_counter()-started
        case = {"backend":backend,"directory":str(destination.resolve()),
                "process_return_code":process.returncode,"process_wall_s":process_wall}
        if (destination/'summary.json').exists():
            summary = json.loads((destination/'summary.json').read_text(encoding='utf-8'))
            case.update(solver_wall_s=summary['wall_time_s'],actual_time_s=summary['final']['time_s'],
                        reached_final_time=summary['reached_final_time'],successful_steps=summary['successful_time_steps'],
                        compute_backend=summary.get('compute_backend'),failure=summary['failure'])
        with (output/f'{backend}_validation.log').open('w',encoding='utf-8') as log:
            validation_process = subprocess.run([sys.executable,str(ROOT/'validate_results.py'),
                '--results',str(destination.resolve())],env=environment,stdout=log,stderr=subprocess.STDOUT)
        case['validation_return_code'] = validation_process.returncode
        if (destination/'validation.json').exists():
            validation = json.loads((destination/'validation.json').read_text(encoding='utf-8'))
            case['complete_validation_passed'] = validation['passed']
        report['cases'].append(case)
        (output/'benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'backend':backend,'process_wall_s':process_wall,
                          'solver_wall_s':case.get('solver_wall_s'),
                          'passed':case.get('complete_validation_passed',False)}),flush=True)
    baseline = report['cases'][0]
    for case in report['cases'][1:]:
        comparisons = []
        ref_dir, cand_dir = Path(baseline['directory']),Path(case['directory'])
        for path in sorted(ref_dir.glob('state_*.npz')):
            candidate = cand_dir/path.name
            if candidate.exists():
                comparisons.append(compare_states(path,candidate))
        passed = baseline.get('complete_validation_passed',False) and case.get('complete_validation_passed',False)
        report['comparisons'].append({'reference':baseline['backend'],'candidate':case['backend'],
            'both_complete_validation_passed':passed,
            'solver_wall_speedup':baseline['solver_wall_s']/case['solver_wall_s'] if passed else None,
            'process_wall_speedup':baseline['process_wall_s']/case['process_wall_s'] if passed else None,
            'states':comparisons})
    (output/'benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backends',nargs='+',choices=('cpu','cpu_cached','cuda'),default=['cpu','cpu_cached','cuda'])
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args()
    benchmark(args.config,args.output,args.backends,args.threads)
