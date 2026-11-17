"""Regression for the real compressed operator's singleton column path."""
from __future__ import annotations

import numpy as np
import pytest

from bootstrap import load_solver
from solver_compat import keep_matvec_vector

load_solver()
from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz


@pytest.mark.parametrize("columns", [[60], [59,60,61]])
def test_compressed_vector_matches_explicit_small_block(columns: list[int]) -> None:
    mesh = CartesianMesh(4.,4.,11,11)
    c = load_isotropic_elasticity_matrix_toepliz(mesh,15e9,C_precision=np.float64,Kernel="R0")
    rows = np.array([48,60,72],dtype=int)
    cols = np.array(columns,dtype=int)
    width = np.arange(1,len(cols)+1,dtype=float)*1e-4
    expected = c[np.ix_(rows,cols)] @ width
    c._set_domain_and_codomain_IDX(cols,rows)
    keep_matvec_vector(c)
    actual = c._matvec(width)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-7)
    keep_matvec_vector(c)
    np.testing.assert_array_equal(c._matvec(width),actual)
