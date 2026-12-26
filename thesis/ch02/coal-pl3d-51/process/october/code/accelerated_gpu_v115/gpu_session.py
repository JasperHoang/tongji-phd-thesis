"""Process-local R0 FP64 callback lifecycle and passive timing; no solver changes."""
from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import tempfile
import time
import numpy as np

ASCII_ROOT = Path(r'C:\Users\CJHoang\.codex\visualizations\2026\10\27\01a17cf0-de28-79f3-aa3f-7e6f01d3e2cb')


class LocalRuntime:
    """ASCII CUDA/compiler paths are scoped to this new diagnostic process."""
    def __init__(self, directory: Path):
        self.directory = Path(directory).resolve()
        self.directory.relative_to(ASCII_ROOT.resolve())
        if not str(self.directory).isascii():
            raise ValueError('CUDA compiler temporary path must be ASCII')
        self.previous = {}
        self.previous_tempdir = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        locations = {k: self.directory for k in ('TEMP', 'TMP', 'TMPDIR')}
        locations.update(CUPY_CACHE_DIR=self.directory/'cupy', CUDA_CACHE_PATH=self.directory/'cuda')
        self.previous = {k: os.environ.get(k) for k in locations}
        self.previous_tempdir = tempfile.tempdir
        for key, value in locations.items():
            value.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(value)
        tempfile.tempdir = str(self.directory)
        return self

    def __exit__(self, *exc):
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        tempfile.tempdir = self.previous_tempdir


class GPUSession:
    """Install only after the unchanged CPU vector-compat callback is installed.

    The frozen adapter is the only numeric substitution. Timers call their
    original callable once, forward arguments unchanged, and return its object.
    Original guard/scheduler wrappers install outside our attempt timer and
    uninstall before this session closes.
    """
    def __init__(self, compat, controller, install_adapter, *, min_entries=262144,
                 cache_bytes=256*1024**2, reserve_bytes=256*1024**2, stats_path=None,
                 stats_interval_s=60., clock=time.monotonic):
        self.compat = compat
        self.controller = controller
        self.install_adapter = install_adapter
        self.settings = dict(min_entries=min_entries, cache_bytes=cache_bytes,
                             device_reserve_bytes=reserve_bytes)
        self.original_compat = compat.keep_matvec_vector
        self.original_attempt = controller.attempt_time_step
        self.bindings = []
        self.steps = deque(maxlen=50)
        self.attempt_counts = Counter()
        self.attempt_wall_s = 0.
        self.stats_path = Path(stats_path) if stats_path is not None else None
        self.stats_interval_s = float(stats_interval_s)
        if self.stats_interval_s < 60.:
            raise ValueError('Live I/O interval must be at least60s')
        self.clock = clock
        self.last_stats_at = None
        self.stats_writes = 0
        self.stats_errors = deque(maxlen=50)
        self.stats_error_count = 0
        self.closed = False
        self.installed = False
        self.errors = []
        self.compat_callback = self._compat
        self.attempt_callback = self._attempt

    def install(self):
        if self.installed or self.closed:
            raise RuntimeError('Session cannot be installed twice or after close')
        self.compat.keep_matvec_vector = self.compat_callback
        self.controller.attempt_time_step = self.attempt_callback
        self.installed = True
        return self

    def _compat(self, matrix):
        if self.bindings:
            raise RuntimeError('Diagnostic is pinned to exactly one elastic operator')
        if getattr(matrix, 'kerneltype', None) != 'Isotropic_R0':
            raise ValueError('Only the original Isotropic_R0 operator is authorized')
        if np.dtype(matrix.C_precision) != np.dtype('float64') or matrix.useHMATdot:
            raise ValueError('Only FP64 non-HMAT callback is authorized')
        result = self.original_compat(matrix)
        original = matrix.f_matvec_fast
        started = time.perf_counter()
        adapter = self.install_adapter(matrix, **self.settings)
        binding = dict(matrix=matrix, original=original, adapter=adapter,
                       initialization_wall_s=time.perf_counter()-started,
                       timings=Counter(), calls=Counter())
        inner = adapter.callback

        def timed(*args, **kwargs):
            gpu_before = adapter.counts['gpu_calls']
            cpu_before = adapter.counts['cpu_calls']
            begin = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                elapsed = time.perf_counter()-begin
                route = ('gpu' if adapter.counts['gpu_calls'] > gpu_before else
                         'cpu' if adapter.counts['cpu_calls'] > cpu_before else 'error')
                binding['timings']['all_wall_s'] += elapsed
                binding['timings'][route+'_wall_s'] += elapsed
                binding['calls'][route] += 1
                self.publish()
        binding['callback'] = timed
        matrix.f_matvec_fast = timed
        self.bindings.append(binding)
        self.publish(force=True)
        return result

    def _attempt(self, *args, **kwargs):
        begin = time.perf_counter()
        record = {'step_index': self.attempt_counts['total']}
        try:
            result = self.original_attempt(*args, **kwargs)
            record['returned_status'] = int(result[0])
            return result
        except BaseException as exc:
            record['error'] = type(exc).__name__+': '+str(exc)
            raise
        finally:
            record['native_attempt_wall_s'] = time.perf_counter()-begin
            self.steps.append(record)
            self.attempt_counts['total'] += 1
            self.attempt_counts[str(record.get('returned_status', 'exception'))] += 1
            self.attempt_wall_s += record['native_attempt_wall_s']
            self.publish()

    def close(self):
        if self.closed:
            return
        errors = []
        for binding in reversed(self.bindings):
            matrix, adapter = binding['matrix'], binding['adapter']
            try:
                if matrix.f_matvec_fast is not binding['callback']:
                    raise RuntimeError('Elastic callback ownership changed; refusing overwrite')
                matrix.f_matvec_fast = adapter.callback
                adapter.uninstall()
                binding['callback_restored'] = matrix.f_matvec_fast is binding['original']
            except BaseException as exc:
                errors.append(type(exc).__name__+': '+str(exc))
        for owner, name, ours, original in (
            (self.compat, 'keep_matvec_vector', self.compat_callback, self.original_compat),
            (self.controller, 'attempt_time_step', self.attempt_callback, self.original_attempt)):
            if getattr(owner, name) is ours:
                setattr(owner, name, original)
            else:
                errors.append(name+' ownership changed; refusing overwrite')
        self.errors.extend(errors)
        self.closed = not errors
        self.publish(force=True)
        if errors:
            raise RuntimeError('; '.join(errors))

    def report(self):
        operators = []
        for binding in self.bindings:
            try:
                details = binding['adapter'].report()
            except BaseException as exc:
                details = {'report_error': type(exc).__name__+': '+str(exc)}
            operators.append(dict(adapter=details, initialization_wall_s=binding['initialization_wall_s'],
                callback_timings=dict(binding['timings']), callback_routes=dict(binding['calls']),
                callback_restored=binding.get('callback_restored', False)))
        return dict(scope='Only f_matvec_fast R0 FP64; direct Ax=b and original acceptance unchanged',
                    operators=operators, actual_attempts=list(self.steps), closed=self.closed,
                    actual_attempt_totals=dict(self.attempt_counts), total_native_attempt_wall_s=self.attempt_wall_s,
                    retained_attempt_limit=50, stats_interval_s=self.stats_interval_s, stats_writes=self.stats_writes,
                    stats_error_count=self.stats_error_count, recent_stats_errors=list(self.stats_errors),
                    lifecycle_errors=self.errors, extra_PDE_or_linear_solve_calls=0)

    def publish(self, force=False):
        if self.stats_path is None:
            return
        now=self.clock()
        if not force and self.last_stats_at is not None and now-self.last_stats_at<self.stats_interval_s:
            return
        # Bound retries too: an I/O error does not turn every matvec into a write.
        self.last_stats_at=now
        try:
            details=self.report()
            # The atomically published snapshot includes this completed write.
            details['stats_writes']=self.stats_writes+1
            gpu=sum(op.get('adapter',{}).get('counts',{}).get('gpu_calls',0) for op in details['operators'])
            cpu=sum(op.get('adapter',{}).get('counts',{}).get('cpu_calls',0) for op in details['operators'])
            payload=dict(updated_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                requested_backend='CPU direct Ax=b + GPU FP64 R0 elastic matvec only',
                actual_completed_GPU_callbacks=gpu,actual_completed_CPU_callbacks=cpu,
                GPU_activity_observed=bool(gpu>0),full_GPU_solver=False,
                whole_case_acceleration_proven=False,terminal_completion_claimed=False,gpu_session=details)
            write_report(self.stats_path,payload)
            self.stats_writes+=1
        except Exception as exc:
            self.stats_error_count+=1
            self.stats_errors.append(type(exc).__name__+': '+str(exc))


def write_report(path: Path, value: dict):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)
