"""Measure synchronized CPU/GPU elastic matvec on an actual saved crack.

Warm timings include callback bookkeeping and host/device transfers. They are
kernel measurements, not predicted complete-simulation speedups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from bootstrap import load_solver
from gpu_elasticity import install_gpu_elasticity
from solver_compat import keep_matvec_vector

load_solver()
from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz


def measure(function, repeats: int) -> dict:
    function()
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        durations.append(time.perf_counter() - started)
    return {"median_s": statistics.median(durations), "minimum_s": min(durations),
            "maximum_s": max(durations), "repeats": repeats}


def benchmark(state_path: Path, output: Path, repeats: int = 30) -> dict:
    if output.exists():
        raise FileExistsError(output)
    with np.load(state_path, allow_pickle=False) as data:
        nx, ny = int(data["nx"]), int(data["ny"])
        active = np.flatnonzero(data["active"])
        widths = np.asarray(data["aperture_m"])
        # Archived example's physical spacings and Eprime are checked below.
        hx, hy = float(data["hx_m"]), float(data["hy_m"])
    config_path = state_path.parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    eprime = config["young_modulus_pa"] / (1-config["poisson_ratio"]**2)
    mesh = CartesianMesh((nx-1)*hx/2, (ny-1)*hy/2, nx, ny)
    matrix = load_isotropic_elasticity_matrix_toepliz(
        mesh, eprime, C_precision=np.float64, Kernel="R0")
    keep_matvec_vector(matrix)
    original = matrix.f_matvec_fast
    records = []
    gpu_environment = None
    for count in (64, 256, 512, 1024, len(active)):
        if count > len(active):
            continue
        ids = np.ascontiguousarray(active[np.linspace(0, len(active)-1, count).astype(int)])
        vector = np.ascontiguousarray(widths[ids], dtype=np.float64)
        arguments = (vector, ids, ids, count, nx, matrix.C_toeplitz_coe, np.float64)
        cpu = {}
        with threadpool_limits(limits=1, user_api="blas"):
            for threads in (1, 4, 8):
                numba.set_num_threads(threads)
                cpu[str(threads)] = measure(lambda: original(*arguments), repeats)
            reference = original(*arguments)
            adapter = install_gpu_elasticity(matrix, min_entries=0)
            try:
                started = time.perf_counter()
                result = matrix.f_matvec_fast(*arguments)
                cold_s = time.perf_counter() - started
                np.testing.assert_allclose(result, reference, rtol=2e-12, atol=2e-7)
                gpu = measure(lambda: matrix.f_matvec_fast(*arguments), repeats)
                metrics = adapter.report()
                gpu_environment = {key:metrics[key] for key in
                                   ("device_name", "cupy_version", "dtype", "cache_limit_bytes")}
            finally:
                adapter.uninstall()
        records.append({"rows": count, "columns": count, "entries": count*count,
                        "cpu_numba_threads": cpu, "gpu_warm_with_transfers": gpu,
                        "gpu_cold_block_s": cold_s,
                        "relative_l2_difference": float(np.linalg.norm(result-reference)/max(np.linalg.norm(reference),1e-30)),
                        "max_abs_difference_pa": float(np.max(np.abs(result-reference))),
                        "gpu_statistics": metrics,
                        "speedup_vs_cpu1": cpu["1"]["median_s"]/gpu["median_s"],
                        "speedup_vs_best_cpu": min(v["median_s"] for v in cpu.values())/gpu["median_s"]})
    report = {"state_path":str(state_path.resolve()),
              "state_sha256":hashlib.sha256(state_path.read_bytes()).hexdigest(),
              "config_sha256":hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "platform":platform.platform(), "logical_cpu_count":os.cpu_count(),
              "gpu":gpu_environment, "cases":records,
              "timing_scope":"Synchronous whole elastic callback, with transfers and content-cache checks; CPU BLAS1, Numba1/4/8. Warm medians exclude first compilation. Not a whole PDE speedup.",
              "precision":"FP64 throughout, actual archived aperture input; rtol2e-12 atol2e-7Pa checks."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,default=30)
    args = parser.parse_args()
    result = benchmark(args.state,args.output,args.repeats)
    for case in result["cases"]:
        print(f"n={case['rows']}: GPU {case['gpu_warm_with_transfers']['median_s']*1e3:.4f}ms, "
              f"speedup CPU1 {case['speedup_vs_cpu1']:.3f}x, bestCPU {case['speedup_vs_best_cpu']:.3f}x")
