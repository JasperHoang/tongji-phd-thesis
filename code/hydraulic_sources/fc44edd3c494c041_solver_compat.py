"""Narrow array-shape compatibility for the pinned Toeplitz matvec.

The upstream caller casts with np.float64(uk), which collapses a one-element
vector to a scalar with the installed NumPy. Restore that vector before the
unchanged accelerated dot product. No kernel coefficients or physics change.
"""
from __future__ import annotations

import numpy as np


def keep_matvec_vector(matrix) -> None:
    if getattr(matrix, "single_fracture_vector_compat", False):
        return
    original = matrix.f_matvec_fast

    def vector_matvec(uk, elem_x, elem_y, dim_y, nx, coefficients, precision):
        vector = np.ascontiguousarray(np.asarray(uk).reshape(-1))
        if len(vector) != len(elem_x):
            raise ValueError("Toeplitz matvec opening size differs from its column indices.")
        return original(vector,elem_x,elem_y,dim_y,nx,coefficients,precision)

    matrix.f_matvec_fast = vector_matvec
    matrix.single_fracture_vector_compat = True


COMPATIBILITY_NOTE = "Restore 1D matvec input after upstream NumPy scalar cast; pinned kernel and coefficients unchanged."
