"""Cached-factor defect correction, with fresh factorization on any failure.

Only the linear solve changes. Every reused solve must satisfy the current
matrix equation, then the original V6 nonlinear/physical acceptance remains.
"""
from __future__ import annotations
import time
import numpy as np
from pypardiso import PyPardisoSolver
import numerics


class CachedCorrection:
    def __init__(self):
        self.cache = {}
        self.counts = {'factor': 0, 'exact_cache': 0, 'corrected': 0, 'corrections': 0}
        self.seconds = 0.
        self.max_relative_residual = 0.

    def solve(self, matrix, rhs):
        start = time.perf_counter()
        a = matrix.tocsr()
        a.sort_indices()
        key = a.shape
        engine, previous = self.cache.get(key, (None, None))
        same = (previous is not None and np.array_equal(previous.indptr, a.indptr)
                and np.array_equal(previous.indices, a.indices) and np.array_equal(previous.data, a.data))
        norm = max(float(np.linalg.norm(rhs)), 1e-30)
        x = None
        if previous is not None:
            trial = engine.solve(previous, rhs)
            for i in range(7):
                defect = rhs-a@trial
                relative = float(np.linalg.norm(defect))/norm
                if relative <= 1e-11:
                    x = trial
                    self.counts['exact_cache' if same else 'corrected'] += 1
                    self.counts['corrections'] += i
                    break
                if i < 6:
                    trial += engine.solve(previous, defect)
        if x is None:
            if engine is None:
                engine = PyPardisoSolver(mtype=11)
            engine.factorize(a)
            self.cache[key] = (engine, a.copy())
            x = engine.solve(a, rhs)
            self.counts['factor'] += 1
        relative = float(np.linalg.norm(rhs-a@x))/norm
        self.seconds += time.perf_counter()-start
        self.max_relative_residual = max(self.max_relative_residual, relative)
        if not np.isfinite(x).all() or relative > 1e-8:
            raise numerics.StepRejected(f'Current linear equation residual {relative:.3e}')
        return x


def install():
    accelerator = CachedCorrection()
    numerics._linear_solve = accelerator.solve
    return accelerator


class MixedAnderson:
    """Pressure-based guess acceleration with signed auxiliary fluxes allowed."""
    def __init__(self, depth, pressure_mask):
        self.depth, self.mask, self.history = depth, pressure_mask, []

    def update(self, x, g):
        f = (g[0]-x[0])[self.mask]
        self.history.append((f.copy(), tuple(v.copy() for v in g)))
        self.history = self.history[-(self.depth+1):]
        if len(self.history) < 2:
            return g
        df = np.column_stack([b[0]-a[0] for a, b in zip(self.history[:-1], self.history[1:])])
        scale = max(float(np.linalg.norm(f)), 1.)
        weights = np.linalg.lstsq(df/scale, f/scale, rcond=1e-8)[0]
        if not np.isfinite(weights).all() or np.abs(weights).sum() > 20:
            self.history = self.history[-1:]
            return g
        result = [v.copy() for v in g]
        for w, previous, following in zip(weights, self.history[:-1], self.history[1:]):
            for k in range(len(g)):
                result[k] -= w*(following[1][k]-previous[1][k])
        if (not all(np.isfinite(v).all() for v in result) or (result[0][self.mask] <= 0).any()
                or any(((s < 0) | (s > 1)).any() for s in result[2:])):
            self.history = self.history[-1:]
            return g
        return tuple(result)


def install_mixed_anderson(sim):
    import iteration_acceleration
    iteration_acceleration.Anderson = lambda depth: MixedAnderson(depth, sim.grid.is_pressure)
