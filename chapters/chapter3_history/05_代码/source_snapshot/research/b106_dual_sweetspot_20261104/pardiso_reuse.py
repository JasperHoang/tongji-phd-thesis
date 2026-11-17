"""Reuse symbolic analysis only when CSR sparsity is identical (SPD mtype=2).

Numerical coefficients are refactorized on EVERY call. Matrix assembly, time
steps, nonlinear tolerance and iterative refinement stay in the original solver.
Intel documentation: https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/pardiso.html
"""
import numpy as np
import pypardiso

COUNTS={'analysis':0,'numeric_refactor':0}
ORIGINAL=pypardiso.PyPardisoSolver.factorize

def factorize(self,A):
    old=getattr(self,'_dss_pattern',None)
    same=(old is not None and old[0]==A.shape and np.array_equal(old[1],A.indptr)
          and np.array_equal(old[2],A.indices))
    if not same:
        ORIGINAL(self,A)
        self._dss_pattern=(A.shape,A.indptr.copy(),A.indices.copy())
        COUNTS['analysis']+=1
    else:
        self._check_A(A)
        self.factorized_A=self._hash_csr_matrix(A) if A.nnz>self.size_limit_storage else A.copy()
        self.set_phase(22)
        self._call_pardiso(A,np.zeros((A.shape[0],1)))
        COUNTS['numeric_refactor']+=1

def install():
    pypardiso.PyPardisoSolver.factorize=factorize
