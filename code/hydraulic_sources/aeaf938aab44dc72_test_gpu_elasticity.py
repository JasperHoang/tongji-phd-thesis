"""Actual CUDA parity and lifecycle tests; these do not advance a PDE time step."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bootstrap import load_solver
from gpu_elasticity import GPUElasticityAdapter, install_gpu_elasticity, load_cupy
from solver_compat import keep_matvec_vector

load_solver()
from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
from pyfrac.solid.elasticity_toeplitz import matvec_fast


@pytest.fixture(scope="module")
def cuda_runtime():
    try:
        cp = load_cupy()
        cp.asarray([1.0], dtype=cp.float64).sum().get()
        cp.cuda.get_current_stream().synchronize()
        return cp
    except RuntimeError as exc:
        pytest.skip(str(exc))


def operator(nx=31, ny=25):
    mesh = CartesianMesh((nx-1)*0.75, (ny-1)*0.25, nx, ny)
    result = load_isotropic_elasticity_matrix_toepliz(
        mesh, 15e9, C_precision=np.float64, Kernel="R0")
    keep_matvec_vector(result)
    return result


def call(c, columns, rows, widths, coefficients=None, nx=None):
    return c.f_matvec_fast(widths, columns, rows, len(rows), c.nx if nx is None else nx,
                          c.C_toeplitz_coe if coefficients is None else coefficients,
                          c.C_precision)


@pytest.mark.parametrize("ncolumns,nrows", [(1,1),(1,17),(13,1),(337,291)])
def test_actual_pinned_cpu_gpu_rectangular_parity(ncolumns, nrows, cuda_runtime):
    c = operator()
    rng = np.random.default_rng(61)
    # Deliberate duplicates and arbitrary order exercise exact submatrix semantics.
    columns = rng.integers(0, 775, ncolumns, dtype=np.int64)
    rows = rng.integers(0, 775, nrows, dtype=np.int64)
    widths = rng.normal(0, .002, ncolumns)
    expected = call(c, columns, rows, widths)
    adapter = install_gpu_elasticity(c, min_entries=0)
    try:
        input_width = np.float64(widths[0]) if ncolumns == 1 else widths
        actual = call(c, columns, rows, input_width)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-7)
        np.testing.assert_array_equal(call(c,columns,rows,input_width), actual)
        assert adapter.counts["gpu_calls"] == 2
        assert adapter.counts["cache_hits"] == 1
    finally:
        adapter.uninstall()


def test_inplace_coefficients_remesh_and_reordered_indices_invalidate(cuda_runtime):
    c = operator()
    adapter = install_gpu_elasticity(c, min_entries=0)
    rows = np.array([9,8,9,25,77])
    cols = np.array([4,1,90,2,4,6])
    widths = np.arange(1., 7.) * .001
    coefficients = c.C_toeplitz_coe.copy()
    try:
        for nx, change, reverse in [(31,0,False),(31,.1,False),(25,0,False),(25,0,True)]:
            coefficients[0] *= 1 + change
            # Change an actually used off-diagonal coefficient too.
            coefficients[5] *= 1 + change
            these_rows = rows[::-1].copy() if reverse else rows
            these_cols = cols[::-1].copy() if reverse else cols
            expected = matvec_fast(widths, these_cols, these_rows, len(rows), nx,
                                   coefficients, np.float64)
            actual = call(c, these_cols, these_rows, widths, coefficients, nx)
            np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-7)
        assert adapter.counts["kernel_invalidations"] == 2
        assert adapter.counts["cache_misses"] == 4
    finally:
        adapter.uninstall()


def test_lru_budget_and_routing_preserve_original_callback(cuda_runtime):
    c = operator()
    original = c.f_matvec_fast
    adapter = install_gpu_elasticity(c, min_entries=4, cache_bytes=64)
    try:
        cols = np.array([0,2])
        for rows in [np.array([2,3]),np.array([4,5]),np.array([6,7])]:
            expected = original(np.array([.001,.002]),cols,rows,2,c.nx,c.C_toeplitz_coe,np.float64)
            np.testing.assert_allclose(call(c,cols,rows,np.array([.001,.002])),expected,rtol=1e-12)
        call(c, np.array([0]), np.array([0]), np.float64(.001))
        call(c, np.arange(3), np.arange(3), np.ones(3))
        assert adapter.cache_bytes <= 64
        assert adapter.counts["cache_evictions"] == 1
        assert adapter.cpu_reasons == {"below_min_entries":1,"block_exceeds_cache_budget":1}
    finally:
        adapter.uninstall()
    assert c.f_matvec_fast is original
    adapter.uninstall()
    assert adapter.report()["uninstalled"]


def test_non_fp64_is_explicit_cpu_route_and_no_numpy_patch(cuda_runtime):
    original_dot = np.dot
    received = []
    def cpu(*args):
        received.append(args)
        return np.array([7.],dtype=np.float32)
    c = SimpleNamespace(f_matvec_fast=cpu)
    adapter = install_gpu_elasticity(c, min_entries=0)
    try:
        actual = c.f_matvec_fast(np.float32(2),np.array([0]),np.array([0]),1,1,
                                np.array([3.],dtype=np.float32),np.float32)
        assert actual.dtype == np.float32
        assert received[0][0].shape == (1,)
        assert adapter.cpu_reasons == {"non_fp64":1}
        assert np.dot is original_dot
    finally:
        adapter.uninstall()


def test_small_cpu_route_keeps_original_nonfinite_behavior_and_dtype_accounting(cuda_runtime):
    received = []
    def cpu(*args):
        received.append(args)
        return np.array([np.nan], dtype=args[-1])
    c = SimpleNamespace(f_matvec_fast=cpu)
    adapter = install_gpu_elasticity(c, min_entries=100)
    try:
        for dtype in (np.float64, np.float32):
            result = c.f_matvec_fast(dtype(np.nan), np.array([0]), np.array([0]),
                                    1, 1, np.array([np.inf], dtype=dtype), dtype)
            assert np.isnan(result[0])
            assert result.dtype == dtype
        assert len(received) == 2
        assert adapter.cpu_reasons == {"below_min_entries":1, "non_fp64":1}
        assert adapter.counts["gpu_calls"] == 0
    finally:
        adapter.uninstall()


def test_memory_reserve_routes_explicitly(cuda_runtime):
    c = operator()
    adapter = install_gpu_elasticity(c,min_entries=0,device_reserve_bytes=10**15)
    try:
        result = call(c,np.array([0,1]),np.array([0,1]),np.ones(2))
        assert np.isfinite(result).all()
        assert adapter.cpu_reasons == {"device_memory_reserve":1}
        assert adapter.counts["gpu_calls"] == 0
    finally:
        adapter.uninstall()


def test_gpu_error_is_not_silently_replaced_by_cpu(cuda_runtime):
    c = operator()
    adapter = install_gpu_elasticity(c,min_entries=0)
    def broken(*args,**kwargs):
        raise RuntimeError("injected CUDA launch failure")
    adapter.assemble = broken
    try:
        with pytest.raises(RuntimeError,match="no numerical CPU fallback"):
            call(c,np.array([0,1]),np.array([0,1]),np.ones(2))
        assert adapter.counts["gpu_errors"] == 1
        assert adapter.counts["cpu_calls"] == 0
    finally:
        adapter.uninstall()


@pytest.mark.parametrize("which", ["vector","coefficients"])
def test_nonfinite_inputs_fail(which, cuda_runtime):
    c = operator()
    adapter = install_gpu_elasticity(c,min_entries=0)
    coefficients = c.C_toeplitz_coe.copy()
    widths = np.ones(2)
    if which == "vector":
        widths[0] = np.nan
    else:
        coefficients[0] = np.inf
    try:
        with pytest.raises(FloatingPointError,match="Nonfinite"):
            call(c,np.array([0,1]),np.array([0,1]),widths,coefficients)
    finally:
        adapter.uninstall()


def test_stock_tip_correction_remains_outside_gpu(cuda_runtime):
    c = operator()
    columns = np.array([14,15,16,17,18])
    rows = np.array([18,15,14,17])
    widths = np.linspace(.001,.003,5)
    c._set_tipcorr(np.array([.3,.8]),np.array([15,18]))
    c._set_domain_and_codomain_IDX(columns,rows)
    expected = c._matvec(widths)
    adapter = install_gpu_elasticity(c,min_entries=0)
    try:
        np.testing.assert_allclose(c._matvec(widths),expected,rtol=2e-12,atol=2e-7)
        # A changing tip factor must not invalidate the uncorrected base block.
        c._set_tipcorr(np.array([.4,.7]),np.array([15,18]))
        c._set_domain_and_codomain_IDX(columns,rows)
        actual = c._matvec(widths)
        assert adapter.counts["cache_hits"] == 1
        adapter.uninstall()
        np.testing.assert_allclose(actual,c._matvec(widths),rtol=2e-12,atol=2e-7)
    finally:
        adapter.uninstall()


def test_actual_90s_fracture_geometry_and_aperture(cuda_runtime):
    path = Path(__file__).resolve().parent / "results/samefield_thickness2_strong180_20261005/state_00090.000s.npz"
    if not path.exists():
        pytest.skip("The archived 90 s geometry is not in this checkout.")
    with np.load(path,allow_pickle=False) as data:
        c = operator(int(data["nx"]),int(data["ny"]))
        columns = np.flatnonzero(data["active"])
        rows = np.flatnonzero(data["channel"])[::-1].copy()
        widths = data["aperture_m"][columns]
    expected = call(c,columns,rows,widths)
    adapter = install_gpu_elasticity(c,min_entries=0)
    try:
        np.testing.assert_allclose(call(c,columns,rows,widths),expected,rtol=2e-12,atol=2e-7)
        assert adapter.counts["gpu_calls"] == 1
        assert adapter.cache_bytes == 8*len(rows)*len(columns)
        assert adapter.cache_bytes < 512*1024**2
    finally:
        adapter.uninstall()


def test_uninstall_remains_idempotent_after_cache_release_failure():
    # Exercise lifecycle without importing CuPy or creating a CUDA context.
    adapter = GPUElasticityAdapter.__new__(GPUElasticityAdapter)
    adapter.closed = False
    adapter.original = object()
    adapter.callback = object()
    adapter.matrix = SimpleNamespace(f_matvec_fast=adapter.callback,
                                     single_fracture_gpu_elasticity=adapter)
    releases = []
    def release_fails():
        releases.append(True)
        raise RuntimeError("injected CUDA release failure")
    adapter.clear_cache = release_fails
    with pytest.raises(RuntimeError, match="injected CUDA release failure"):
        adapter.uninstall()
    assert adapter.closed
    assert adapter.matrix.f_matvec_fast is adapter.original
    assert not hasattr(adapter.matrix, "single_fracture_gpu_elasticity")
    adapter.uninstall()
    assert releases == [True]
