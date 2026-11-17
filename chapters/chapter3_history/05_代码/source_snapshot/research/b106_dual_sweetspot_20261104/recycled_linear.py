"""Exact assembled TPFA equations with an optional recycled Cholesky preconditioner.

The previous direct factorization preconditions CG for the CURRENT matrix.
No coefficients, timesteps or nonlinear tolerances are frozen or relaxed.
Every result is checked against the current infinity-norm residual. Failure
or excessive CG work triggers a fresh direct factorization and refinement.
This adapter remains opt-in until full native-output comparison is passed.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import system

COUNTS={'calls':0,'direct':0,'cg':0,'cg_iterations':0,'fallback':0,'max_residual':0.0}
ORIGINAL=system.System.solve_linear

def solve_linear(self,T,D_old,dt):
    if self.solver is None:
        return ORIGINAL(self,T,D_old,dt)
    n=self.free.size
    sdt=self.store[self.free]/dt
    Tff,Tfx=T[self.ff],T[self.fx]
    ufx=self.uid[self.fx_free[self.fx]]
    diag=(sdt+np.bincount(self.uid[self.a[self.ff]],Tff,n)
          +np.bincount(self.uid[self.b[self.ff]],Tff,n)+np.bincount(ufx,Tfx,n))
    rhs=sdt*D_old[self.free]+np.bincount(ufx,Tfx*self.dp,n)
    data=np.bincount(self.inv,weights=np.concatenate([-Tff,diag]),minlength=self.rows_u.size)
    U=sp.csr_matrix((data,self.cols_u,self.indptr),shape=(n,n))
    # Explicit symmetric CSR saves transposed sparse multiplies in CG.
    A=U+U.T-sp.diags(U.diagonal())
    scale=max(float(np.abs(rhs).max()),1e-300)
    residual=lambda x: float(np.abs(A@x-rhs).max()/scale)
    COUNTS['calls']+=1
    x=None
    if hasattr(self,'_dss_factor_U'):
        nit=0
        def count(_):
            nonlocal nit
            nit+=1
        pre=lambda v: self.solver.solve(self._dss_factor_U,v)
        M=spla.LinearOperator(A.shape,matvec=pre,dtype=float)
        guess=D_old[self.free]
        x,info=spla.cg(A,rhs,x0=guess,rtol=2e-14,atol=scale*1e-15,maxiter=14,M=M,callback=count)
        COUNTS['cg_iterations']+=nit
        if info==0 and np.isfinite(x).all() and residual(x)<1e-12:
            COUNTS['cg']+=1
        else:
            COUNTS['fallback']+=1
            x=None
    if x is None:
        self.solver.factorize(U)
        self._dss_factor_U=U.copy()
        x=self.solver.solve(U,rhs)
        for _ in range(3):
            if residual(x)<1e-12:break
            x+=self.solver.solve(U,rhs-A@x)
        COUNTS['direct']+=1
    rel=residual(x)
    if not np.isfinite(x).all():raise FloatingPointError('Nonfinite pressure solution')
    if rel>1e-10:raise FloatingPointError(f'Current-matrix residual too large: {rel}')
    COUNTS['max_residual']=max(COUNTS['max_residual'],rel)
    D=np.full(self.Nm+self.nf,self.dp);D[self.free]=x
    return D,rel

def install():
    system.System.solve_linear=solve_linear
