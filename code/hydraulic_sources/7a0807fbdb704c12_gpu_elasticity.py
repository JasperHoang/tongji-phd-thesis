"""Optional FP64 GPU matvec for one pinned PyFrac R0 Toeplitz operator.

Only the callback computing C[rows, columns] @ opening is replaced.  PyFrac's
tip corrections, front tracking, fluid solve and tolerances remain outside it.
Dense *active subblocks* are bounded by an LRU cache; the full mesh matrix is
never constructed.  The size threshold is a tuning parameter, not a measured
speed-up claim.  No CuPy linear-system solver or global NumPy patch is used.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

MAX_CACHE_BYTES = 512 * 1024**2
DEFAULT_MIN_ENTRIES = 262144
_DLL_HANDLES: list[Any] = []


def load_cupy():
    """Load CUDA in the current process; Conda's bin is needed on Windows."""
    if sys.platform == "win32":
        cuda_bin = Path(sys.prefix) / "bin"
        if cuda_bin.is_dir():
            location = str(cuda_bin)
            if location not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = location + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory") and not _DLL_HANDLES:
                _DLL_HANDLES.append(os.add_dll_directory(location))
    os.environ.setdefault(
        "CUPY_CACHE_DIR", str(Path(__file__).resolve().parent / ".cupy_cache")
    )
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device is visible.")
        return cp
    except Exception as exc:
        raise RuntimeError(
            "GPU elasticity was requested, but CuPy/CUDA could not initialize. "
            "Use the sr311 environment with its CUDA DLL directory, or select CPU elasticity."
        ) from exc


_ASSEMBLE_SOURCE = r'''
extern "C" __global__ void assemble_r0(
    const long long* columns, const long long* rows, const double* coefficients,
    double* block, const long long ncolumns, const long long nrows,
    const long long nx) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= ncolumns * nrows) return;
    const long long a = columns[k % ncolumns];
    const long long b = rows[k / ncolumns];
    long long dx = a % nx - b % nx;
    long long dy = a / nx - b / nx;
    if (dx < 0) dx = -dx;
    if (dy < 0) dy = -dy;
    block[k] = coefficients[dx + dy * nx];
}
'''


class GPUElasticityAdapter:
    """Synchronous NumPy-in/NumPy-out callback with a private GPU memory pool."""

    def __init__(self, matrix, *, min_entries: int, cache_bytes: int,
                 device_reserve_bytes: int) -> None:
        if min_entries < 0 or not 0 <= cache_bytes <= MAX_CACHE_BYTES:
            raise ValueError("min_entries must be nonnegative; cache_bytes must be in [0, 512 MiB].")
        if device_reserve_bytes < 0:
            raise ValueError("device_reserve_bytes must be nonnegative.")
        self.matrix = matrix
        self.original = matrix.f_matvec_fast
        self.min_entries = int(min_entries)
        self.cache_limit = int(cache_bytes)
        self.reserve = int(device_reserve_bytes)
        self.cp = load_cupy()
        self.device = self.cp.cuda.Device()
        self.device_id = int(self.device.id)
        self.pool = self.cp.cuda.MemoryPool()
        self.assemble = self.cp.RawKernel(_ASSEMBLE_SOURCE, "assemble_r0")
        self.cache: OrderedDict[tuple, Any] = OrderedDict()
        self.cache_bytes = 0
        self.peak_cache_bytes = 0
        self.kernel_signature: tuple | None = None
        self.coefficients_device = None
        self.counts: Counter = Counter()
        self.cpu_reasons: Counter = Counter()
        self.closed = False
        # Save this bound-method object so uninstall uses identity, not equality.
        self.callback = self.matvec
        matrix.f_matvec_fast = self.callback
        matrix.single_fracture_gpu_elasticity = self

    def _cpu(self, reason: str, vector, columns, rows, dim_y, nx, coefficients, precision):
        self.counts["cpu_calls"] += 1
        self.cpu_reasons[reason] += 1
        return self.original(vector, columns, rows, dim_y, nx, coefficients, precision)

    def _evict(self) -> None:
        _, block = self.cache.popitem(last=False)
        self.cache_bytes -= int(block.nbytes)
        del block
        self.counts["cache_evictions"] += 1

    def clear_cache(self) -> None:
        self.cache.clear()
        self.cache_bytes = 0
        self.coefficients_device = None
        self.kernel_signature = None
        with self.device:
            self.pool.free_all_blocks()

    def matvec(self, uk, elemX, elemY, dimY, nx, C_toeplitz_coe, C_precision):
        """Match the original callback's seven positional arguments exactly."""
        if self.closed:
            raise RuntimeError("GPU elasticity adapter is uninstalled.")
        self.counts["calls"] += 1
        vector = np.ascontiguousarray(np.asarray(uk).reshape(-1))
        columns, rows = np.asarray(elemX), np.asarray(elemY)
        coefficients = np.asarray(C_toeplitz_coe)
        if columns.ndim != 1 or rows.ndim != 1:
            raise ValueError("Toeplitz row and column indices must be one-dimensional.")
        if len(vector) != len(columns) or int(dimY) != len(rows):
            raise ValueError("Toeplitz vector, row, or column dimensions do not agree.")
        if int(nx) != nx or nx <= 0:
            raise ValueError("Toeplitz nx must be a positive integer.")
        args = (vector, elemX, elemY, dimY, nx, C_toeplitz_coe, C_precision)
        if (np.dtype(C_precision) != np.dtype("float64") or
                vector.dtype != np.dtype("float64") or coefficients.dtype != np.dtype("float64")):
            return self._cpu("non_fp64", *args)
        if coefficients.ndim != 1:
            return self._cpu("unsupported_kernel_shape", *args)
        entries = len(rows) * len(columns)
        if entries == 0 or entries < self.min_entries:
            # Small blocks are executed by the captured CPU callback.  Do not
            # scan the full mesh coefficient array or indices on this hot route;
            # the original CPU semantics and its validation remain authoritative.
            return self._cpu("below_min_entries", *args)
        if columns.dtype.kind not in "iu" or rows.dtype.kind not in "iu":
            raise ValueError("Toeplitz indices must be integer arrays.")
        for indices in (columns, rows):
            if indices.size and (indices.min() < 0 or indices.max() >= coefficients.size):
                raise ValueError("Toeplitz indices lie outside the coefficient grid.")
        if coefficients.size % int(nx):
            raise ValueError("Toeplitz coefficient count must be divisible by nx.")
        if not np.isfinite(vector).all() or not np.isfinite(coefficients).all():
            raise FloatingPointError("Nonfinite opening or coefficient supplied to GPU elasticity.")
        block_bytes = entries * np.dtype("float64").itemsize
        if block_bytes > self.cache_limit:
            return self._cpu("block_exceeds_cache_budget", *args)

        # Exact bytes, not object identity or sampled checksums: in-place kernel
        # changes, reordered/duplicate indices and remesh changes cannot hit stale data.
        signature = (int(nx), coefficients.dtype.str, coefficients.tobytes())
        columns64 = np.ascontiguousarray(columns, dtype=np.int64)
        rows64 = np.ascontiguousarray(rows, dtype=np.int64)
        key = (columns64.tobytes(), rows64.tobytes(), signature)
        try:
            with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
                if signature != self.kernel_signature:
                    if self.kernel_signature is not None:
                        self.counts["kernel_invalidations"] += 1
                    self.clear_cache()
                    self.kernel_signature = signature
                block = self.cache.get(key)
                if block is None:
                    while self.cache and self.cache_bytes + block_bytes > self.cache_limit:
                        self._evict()
                    # Release only this adapter's unused blocks, never the global pool.
                    self.pool.free_all_blocks()
                    free_bytes, _ = self.cp.cuda.runtime.memGetInfo()
                    scratch = coefficients.nbytes + 8 * (2 * len(columns) + 2 * len(rows))
                    required = block_bytes + scratch + self.reserve
                    while self.cache and free_bytes < required:
                        self._evict()
                        self.pool.free_all_blocks()
                        free_bytes, _ = self.cp.cuda.runtime.memGetInfo()
                    if free_bytes < required:
                        return self._cpu("device_memory_reserve", *args)
                    if self.coefficients_device is None:
                        self.coefficients_device = self.cp.asarray(coefficients)
                    block = self.cp.empty((len(rows), len(columns)), dtype=self.cp.float64)
                    self.assemble(((entries + 255) // 256,), (256,), (
                        self.cp.asarray(columns64), self.cp.asarray(rows64),
                        self.coefficients_device, block, np.int64(len(columns)),
                        np.int64(len(rows)), np.int64(nx)))
                    self.cache[key] = block
                    self.cache_bytes += block_bytes
                    self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes)
                    self.counts["cache_misses"] += 1
                else:
                    self.cache.move_to_end(key)
                    self.counts["cache_hits"] += 1
                result = self.cp.asnumpy(block @ self.cp.asarray(vector))
                # asnumpy synchronizes the copy; asynchronous errors therefore surface here.
                if not np.isfinite(result).all():
                    raise FloatingPointError("GPU elasticity produced a nonfinite traction vector.")
                self.counts["gpu_calls"] += 1
                self.counts["gpu_entries"] += entries
                return result
        except FloatingPointError:
            self.counts["gpu_errors"] += 1
            raise
        except self.cp.cuda.memory.OutOfMemoryError:
            # Memory pressure is an explicit routing condition, not a hidden numerical fallback.
            self.counts["gpu_allocation_failures"] += 1
            self.clear_cache()
            return self._cpu("cuda_allocation_failure", *args)
        except Exception as exc:
            self.counts["gpu_errors"] += 1
            raise RuntimeError(
                "GPU R0 elasticity matvec failed; no numerical CPU fallback was performed. "
                "Check the CuPy/CUDA runtime or rerun with CPU elasticity."
            ) from exc

    def report(self) -> dict:
        properties = self.cp.cuda.runtime.getDeviceProperties(self.device_id)
        name = properties.get("name", "unknown")
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        return {
            "backend": "cupy_fp64_cached_r0_subblocks",
            "device_id": self.device_id, "device_name": name,
            "cupy_version": self.cp.__version__, "dtype": "float64",
            "min_entries": self.min_entries, "cache_limit_bytes": self.cache_limit,
            "device_reserve_bytes": self.reserve,
            "cache_bytes": self.cache_bytes, "peak_cache_bytes": self.peak_cache_bytes,
            "cache_blocks": len(self.cache), "counts": dict(self.counts),
            "cpu_routing_reasons": dict(self.cpu_reasons), "uninstalled": self.closed,
            "scope": "R0 elastic matvec only; stock tip correction and fluid/front solve retained",
        }

    def uninstall(self) -> None:
        """Restore the captured callback without overwriting a later owner's edit."""
        if self.closed:
            return
        if self.matrix.f_matvec_fast is not self.callback:
            raise RuntimeError("Elastic callback changed after GPU installation; refusing to overwrite it.")
        self.matrix.f_matvec_fast = self.original
        if getattr(self.matrix, "single_fracture_gpu_elasticity", None) is self:
            del self.matrix.single_fracture_gpu_elasticity
        # Callback ownership is already released.  If CUDA memory cleanup raises,
        # propagate it while keeping a second uninstall harmless and accurate.
        self.closed = True
        self.clear_cache()


def install_gpu_elasticity(matrix, *, min_entries: int = DEFAULT_MIN_ENTRIES,
                          cache_bytes: int = MAX_CACHE_BYTES,
                          device_reserve_bytes: int = 256 * 1024**2) -> GPUElasticityAdapter:
    """Install explicitly on one operator; callers may tune min_entries by benchmark."""
    if getattr(matrix, "single_fracture_gpu_elasticity", None) is not None:
        raise ValueError("GPU elasticity is already installed on this operator.")
    return GPUElasticityAdapter(matrix, min_entries=min_entries, cache_bytes=cache_bytes,
                                device_reserve_bytes=device_reserve_bytes)
