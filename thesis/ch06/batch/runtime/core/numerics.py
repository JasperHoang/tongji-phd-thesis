"""SciPy sparse solves with diagonal equilibration and failure detection."""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

LINEAR_SOLVER = "scipy"
_PARDISO_CACHE: dict = {}


def configure_linear_solver(name: str) -> None:
    global LINEAR_SOLVER
    if name not in ("auto", "scipy", "pardiso"):
        raise ValueError("Unknown sparse solver")
    LINEAR_SOLVER = name


def _linear_solve(a, b):
    use_pardiso = LINEAR_SOLVER == 'pardiso' or (LINEAR_SOLVER == 'auto' and a.shape[0] > 15000)
    if use_pardiso:
        try:
            from pypardiso import PyPardisoSolver
        except ImportError:
            if LINEAR_SOLVER == 'pardiso':
                raise StepRejected('Requested Pardiso is not installed')
        else:
            a = a.tocsr()
            key = a.shape
            cached = _PARDISO_CACHE.get(key)
            if cached is None:
                solver, previous = PyPardisoSolver(mtype=11), None
            else:
                solver, previous = cached
            same = (previous is not None and np.array_equal(previous.indptr, a.indptr)
                    and np.array_equal(previous.indices, a.indices) and np.array_equal(previous.data, a.data))
            if not same:
                solver.factorize(a)
                _PARDISO_CACHE[key] = (solver, a.copy())
            return solver.solve(a, b)
    return sla.spsolve(a, b)


class StepRejected(RuntimeError):
    """A trial step failed acceptance. Its committed state is unchanged."""


def solve_sparse(a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
    # Diagonal equilibration is important for SI flow coefficients ~1e-18.
    signed_diag = a.diagonal()
    diag = np.abs(signed_diag)
    # Auxiliary fracture fluxes have tiny negative resistance diagonals.
    if (signed_diag < 0).any():
        row_max = np.asarray(abs(a).max(axis=1).toarray()).ravel()
        diag = np.where(signed_diag < 0, row_max, diag)
    if not np.isfinite(diag).all() or (diag <= 0).any():
        raise StepRejected("Singular/invalid system diagonal")
    scale = 1/np.sqrt(diag)
    aa = (sp.diags(scale) @ a @ sp.diags(scale)).tocsc()
    with warnings.catch_warnings():
        warnings.simplefilter("error", sla.MatrixRankWarning)
        try:
            y = _linear_solve(aa, scale*b)
        except (sla.MatrixRankWarning, RuntimeError) as exc:
            raise StepRejected(f"Linear solve failed: {exc}") from exc
    x = scale*y
    if not np.isfinite(x).all():
        raise StepRejected("Nonfinite linear solution")
    return x
