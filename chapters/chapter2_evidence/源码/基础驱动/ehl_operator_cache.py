"""Cache the pinned EHL operator's nine sparse slices per nonlinear update.

The original assembly, preconditioner, elasticity operator and operation order
are retained. Only the constructor imported by ``sol_sys_EHL`` is replaced;
NumPy, SciPy and the vendored source are not modified.
"""
from __future__ import annotations

from collections import Counter
import importlib
from typing import Callable

import numpy as np
from scipy import sparse

from bootstrap import load_solver

load_solver()
from pyfrac.systems.make_sys_back_subst_EHL import EHL_sys_obj as OriginalEHLOperator


class CachedEHLOperator(OriginalEHLOperator):
    """Reuse sparse blocks only until the next stock system update."""

    def __init__(self, system_dim: int, dtype=np.float64, *, counters: Counter | None = None):
        super().__init__(system_dim, dtype=dtype)
        self._cache_counts = counters if counters is not None else Counter()
        self._cache_counts["operator_instances"] += 1
        self._blocks = None
        self._cache_source = None
        self._fallback_reason = "not_assembled"

    def _invalidate(self) -> None:
        self._blocks = None
        self._cache_source = None
        self._fallback_reason = "not_assembled"

    def _getsys(self, solk, interItr, *args):
        self._invalidate()
        result = super()._getsys(solk, interItr, *args)
        self._rebuild_cache()
        return result

    def _getsys_simplif(self, solk, interItr, *args, decay_tshold=0.9, probability=0.15):
        self._invalidate()
        result = super()._getsys_simplif(
            solk, interItr, *args, decay_tshold=decay_tshold, probability=probability
        )
        self._rebuild_cache()
        return result

    def _update_sys(self, solk, interItr):
        self._invalidate()
        result = super()._update_sys(solk, interItr)
        self._rebuild_cache()
        return result

    def _unsupported_reason(self) -> str | None:
        if self.args is None or len(self.args) != 18:
            return "unsupported_argument_layout"
        fluid, sim, boundary = self.args[6], self.args[8], self.args[12]
        if getattr(fluid, "rheology", None) != "Newtonian" or getattr(fluid, "turbulence", True):
            return "unsupported_fluid"
        if getattr(sim, "solve_monolithic", True):
            return "monolithic_system"
        if not getattr(sim, "solveDeltaP", False) or not getattr(sim, "solveSparse", False):
            return "unsupported_formulation"
        if boundary is not None:
            return "boundary_effects"
        if np.dtype(self.dtype) != np.dtype(np.float64):
            return "non_float64_operator"
        if not sparse.issparse(self.FinDiffOprtr) or self.FinDiffOprtr.dtype != np.float64:
            return "unsupported_sparse_operator"
        return None

    def _rebuild_cache(self) -> None:
        self._invalidate()
        reason = self._unsupported_reason()
        if reason is not None:
            self._fallback_reason = reason
            self._cache_counts["unsupported_updates"] += 1
            return
        to_solve, to_impose, imposed_val, active = (
            self.args[1], self.args[2], self.args[3], self.args[15]
        )
        n_ch, n_act, n_tip = len(to_solve), len(active), len(imposed_val)
        n_total = n_ch + n_act + n_tip
        if len(to_impose) != n_tip or self.shape != (n_total, n_total):
            raise ValueError("EHL block sizes disagree with the original system shape.")
        # The stock finite-difference matrix has an extra ghost-neighbour column.
        if self.FinDiffOprtr.shape[0] != n_total or self.FinDiffOprtr.shape[1] < n_total:
            raise ValueError("EHL finite-difference matrix has an incompatible shape.")
        self._ch = np.arange(n_ch)
        self._act = n_ch + np.arange(n_act)
        self._tip = n_ch + n_act + np.arange(n_tip)
        groups = (self._ch, self._act, self._tip)
        dt = self.args[9]
        blocks = []
        for rows in groups:
            row = self.FinDiffOprtr[rows, :].tocsc()
            # Preserve the original order: multiply dt into column-0 blocks
            # before dot; for columns 1/2 multiply dot results by dt instead.
            blocks.append(tuple(dt * row[:, cols] if j == 0 else row[:, cols]
                                for j, cols in enumerate(groups)))
        self._blocks = tuple(blocks)
        self._cache_source = (self.args, self.FinDiffOprtr, self.wcNplusHalf)
        self._fallback_reason = None
        self._cache_counts["cache_builds"] += 1

    def _matvec(self, solk):
        # Stock methods replace these objects when an operator changes. Explicit
        # method hooks above also rebuild if stock ever reuses their identities.
        if self._cache_source is not None and any(
            before is not now for before, now in zip(
                self._cache_source, (self.args, self.FinDiffOprtr, self.wcNplusHalf)
            )
        ):
            self._rebuild_cache()
        if self._blocks is None:
            self._cache_counts["fallback_matvecs"] += 1
            self._cache_counts["fallback:" + str(self._fallback_reason)] += 1
            return super()._matvec(solk)
        x = np.asarray(solk)
        if x.ndim != 1 or x.shape != (self.shape[1],) or x.dtype != np.float64:
            self._cache_counts["fallback_matvecs"] += 1
            self._cache_counts["fallback:unsupported_vector"] += 1
            return super()._matvec(solk)

        to_solve, to_impose, fluid, dt, c, active = (
            self.args[1], self.args[2], self.args[6], self.args[9], self.args[11], self.args[15]
        )
        ch, act, tip = self._ch, self._act, self._tip
        b = self._blocks
        res = np.zeros(self.shape[0], dtype=np.float64)
        # C is shared by stock RHS assembly. Always restore its current domain;
        # keep its own tip correction and any installed GPU matvec backend.
        c._set_domain_and_codomain_IDX(to_solve, to_solve)
        res[ch] = c._matvec(x[ch])
        c_dot_x = np.copy(res[ch])
        res[ch] = (-b[0][0].dot(res[ch])
                   + fluid.compressibility * self.wcNplusHalf[to_solve] * res[ch] + x[ch])
        res[act] = -b[1][0].dot(c_dot_x)
        res[tip] = -b[2][0].dot(c_dot_x)
        res[ch] = res[ch] - dt * b[0][1].dot(x[act])
        res[act] = (res[act] - dt * b[1][1].dot(x[act])
                    + fluid.compressibility * self.wcNplusHalf[active] * x[act])
        res[tip] = res[tip] - dt * b[2][1].dot(x[act])
        res[ch] = res[ch] - dt * b[0][2].dot(x[tip])
        res[act] = res[act] - dt * b[1][2].dot(x[tip])
        res[tip] = (res[tip] - dt * b[2][2].dot(x[tip])
                    + fluid.compressibility * self.wcNplusHalf[to_impose] * x[tip])
        self._cache_counts["cached_matvecs"] += 1
        return res


class EHLOperatorCacheAdapter:
    def __init__(self, module, original: Callable):
        self._module = module
        self._original = original
        self.counts = Counter()
        adapter = self

        class InstalledCachedEHLOperator(CachedEHLOperator):
            ehl_operator_cache_adapter = adapter

            def __init__(self, system_dim, dtype=np.float64):
                super().__init__(system_dim, dtype=dtype, counters=adapter.counts)

        self._installed = InstalledCachedEHLOperator
        module.EHL_sys_obj = self._installed

    def report(self) -> dict:
        return {"schema_version": 1,
                "hook": "pyfrac.systems.sol_sys_EHL.EHL_sys_obj",
                "counts": dict(self.counts),
                "scope": "Cache nine original CSC blocks once per nonlinear system update; FP64 and original arithmetic order. Original elasticity, tip correction, ILU, BiCGSTAB, Anderson and front/contact logic retained.",
                "supported": "Newtonian laminar sparse pressure-substitution deltaP EHL operator without boundary effects; injection-line and monolithic constructors are not replaced.",
                "fallback": "Unsupported operator/vector inputs use the original _matvec and are counted.",
                "installed": self._module is not None}

    def uninstall(self) -> None:
        if self._module is None:
            return
        if self._module.EHL_sys_obj is not self._installed:
            raise RuntimeError("Another hook replaced EHL_sys_obj; refusing to overwrite it.")
        self._module.EHL_sys_obj = self._original
        self._module = None


def install_ehl_operator_cache() -> EHLOperatorCacheAdapter:
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    if module.EHL_sys_obj is not OriginalEHLOperator:
        raise RuntimeError("EHL_sys_obj is already replaced; uninstall its adapter first.")
    return EHLOperatorCacheAdapter(module, module.EHL_sys_obj)
