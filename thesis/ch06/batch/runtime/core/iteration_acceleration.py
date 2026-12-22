"""Optional Anderson acceleration of guesses, never of accepted states."""
from __future__ import annotations
import numpy as np


class Anderson:
    def __init__(self, depth=4):
        self.depth = depth
        self.history = []

    def update(self, x, g):
        """Pressure residual selects one set of weights for all coupled fields."""
        f = g[0]-x[0]
        self.history.append((f.copy(), tuple(a.copy() for a in g)))
        self.history = self.history[-(self.depth+1):]
        if len(self.history) < 2:
            return g
        df = np.column_stack([b[0]-a[0] for a,b in zip(self.history[:-1], self.history[1:])])
        scale = max(float(np.linalg.norm(f)), 1.)
        coefficients = np.linalg.lstsq(df/scale, f/scale, rcond=1e-8)[0]
        if not np.isfinite(coefficients).all() or np.abs(coefficients).sum() > 20:
            self.history = self.history[-1:]
            return g
        result = [v.copy() for v in g]
        for weight, previous, following in zip(coefficients, self.history[:-1], self.history[1:]):
            for k in range(len(g)):
                result[k] -= weight*(following[1][k]-previous[1][k])
        if not all(np.isfinite(v).all() for v in result):
            self.history = self.history[-1:]
            return g
        # Preserve the admissible pressure and saturation domains of guesses.
        if (result[0] <= 0).any() or any(((s < 0) | (s > 1)).any() for s in result[2:]):
            self.history = self.history[-1:]
            return g
        return tuple(result)
