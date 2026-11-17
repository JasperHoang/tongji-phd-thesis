"""Experimental algebraically equivalent pressure shift for high-conductance jobs.

Solve for P = dp - D so the right hand side contains storage terms only.
This avoids testing a tiny physical flux against a large Dirichlet RHS.
The current numerical matrix is unchanged. Never enabled by default.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import system

COUNTS={'calls':0,'direct':0,'cg':0,'cg_iterations':0,'fallback':0,'max_shifted_residual':0.}
ORIGINAL=system.System.solve_linear

def solve_linear(self,T,D_old,dt):
    if self.solver is None:return ORIGINAL(self,T,D_old,dt)
    n=self.free.size;sdt=self.store[self.free]/dt
    Tff,Tfx=T[self.ff],T[self.fx];ufx=self.uid[self.fx_free[self.fx]]
    diag=sdt+np.bincount(self.uid[self.a[self.ff]],Tff,n)+np.bincount(self.uid[self.b[self.ff]],Tff,n)+np.bincount(ufx,Tfx,n)
    data=np.bincount(self.inv,weights=np.concatenate([-Tff,diag]),minlength=self.rows_u.size)
    U=sp.csr_matrix((data,self.cols_u,self.indptr),shape=(n,n))
    A=U+U.T-sp.diags(U.diagonal())
    rhs=sdt*(self.dp-D_old[self.free])
    scale=max(float(np.abs(rhs).max()),1e-300)
    residual=lambda v:float(np.abs(A@v-rhs).max()/scale)
    x=None;COUNTS['calls']+=1
    if hasattr(self,'_shift_factor'):
        nit=0
        def count(_):
            nonlocal nit
            nit+=1
        M=spla.LinearOperator(A.shape,matvec=lambda v:self.solver.solve(self._shift_factor,v),dtype=float)
        x,info=spla.cg(A,rhs,x0=self.dp-D_old[self.free],rtol=2e-14,atol=0,maxiter=14,M=M,callback=count)
        COUNTS['cg_iterations']+=nit
        if info==0 and np.isfinite(x).all() and residual(x)<1e-11:COUNTS['cg']+=1
        else:COUNTS['fallback']+=1;x=None
    if x is None:
        self.solver.factorize(U);self._shift_factor=U.copy()
        x=self.solver.solve(U,rhs)
        for _ in range(3):
            if residual(x)<1e-12:break
            x+=self.solver.solve(U,rhs-A@x)
        COUNTS['direct']+=1
    rs=residual(x);COUNTS['max_shifted_residual']=max(COUNTS['max_shifted_residual'],rs)
    if not np.isfinite(x).all() or rs>1e-8:raise FloatingPointError(f'Shifted residual {rs}')
    D=np.full(self.Nm+self.nf,self.dp);D[self.free]=self.dp-x
    original_rhs=sdt*D_old[self.free]+np.bincount(ufx,Tfx*self.dp,n)
    original_res=float(np.abs(A@D[self.free]-original_rhs).max()/max(np.abs(original_rhs).max(),1e-300))
    return D,original_res

def install():system.System.solve_linear=solve_linear
