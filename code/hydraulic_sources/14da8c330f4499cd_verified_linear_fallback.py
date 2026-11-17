"""Optional exact-operator fallback for a failed native Krylov linear solve.

The native solver returns its last vector even when Krylov reports failure.
This adapter tests the actual residual and, only on failure, materializes the
same current matrix-free operator column by column. No EHL equation, nonlinear
tolerance, front, pressure constraint or source term is changed.
"""
from __future__ import annotations
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve


def materialized_solve(matvec,b,max_size=6000):
    b=np.asarray(b,dtype=float).copy();n=len(b)
    if n>max_size:raise np.linalg.LinAlgError('Exact fallback exceeds declared matrix-size limit')
    A=np.empty((n,n),dtype=float,order='F');basis=np.zeros(n)
    for column in range(n):
        basis[column]=1.
        A[:,column]=np.asarray(matvec(basis)).reshape(-1)
        basis[column]=0.
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise np.linalg.LinAlgError('Nonfinite native linear operator or RHS')
    probe=np.sin(np.arange(n)+.123)
    direct_probe=A@probe;native_probe=np.asarray(matvec(probe)).reshape(-1)
    denominator=np.abs(A)@np.abs(probe)+np.abs(native_probe)+1e-300
    discrepancy=float(np.max(np.abs(direct_probe-native_probe)/denominator))
    if discrepancy>1e-10:raise np.linalg.LinAlgError('Materialized operator does not match native matvec')
    # Row/column equilibration is an invertible change of linear coordinates.
    rs=np.max(np.abs(A),axis=1)
    if np.any(rs==0):raise np.linalg.LinAlgError('Zero matrix row')
    scaled=A/rs[:,None];rhs=b/rs
    cs=np.max(np.abs(scaled),axis=0)
    if np.any(cs==0):raise np.linalg.LinAlgError('Zero matrix column')
    scaled/=cs[None,:]
    x=solve(scaled,rhs,assume_a='gen',check_finite=False)/cs
    residual=np.asarray(matvec(x)).reshape(-1)-b
    backward=float(np.max(np.abs(residual)/(np.abs(A)@np.abs(x)+np.abs(b)+1e-300)))
    if not np.all(np.isfinite(x)) or backward>1e-10:
        raise np.linalg.LinAlgError('Direct fallback fails native-operator backward-error check')
    return x,A,dict(operator_probe_componentwise_error=discrepancy,
                    componentwise_backward_error=backward,residual_l2=float(np.linalg.norm(residual)))


class VerifiedLinearFallback:
    def __init__(self,output,max_size=6000):
        self.output=Path(output);self.max_size=max_size;self.bindings=[]
        self.calls=self.fallbacks=self.failed=0

    def record(self,row):
        with (self.output/'linear_solves.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')

    def recover(self,solver,result):
        self.calls+=1;x,info=result
        b=np.asarray(solver.b);finite=np.all(np.isfinite(x))
        residual=solver.sys_func._matvec(x)-b if finite else np.full_like(b,np.inf)
        norm=float(np.linalg.norm(residual));limit=max(float(solver.atol),1e-9*float(np.linalg.norm(b)))
        if int(info)==0 and finite and norm<=1.05*limit+1e-15:
            return result
        self.fallbacks+=1;started=time.perf_counter()
        row=dict(call=self.calls,fallback=self.fallbacks,n=len(b),native_info=int(info),
                 native_residual_l2=norm if np.isfinite(norm) else None,native_acceptance_limit=limit,
                 old_time_s=float(solver.sys_func.args[5].time),dt_s=float(solver.sys_func.args[9]),
                 equations_changed=False,nonlinear_tolerance_changed=False)
        try:
            corrected,A,checks=materialized_solve(solver.sys_func._matvec,b,self.max_size)
            row.update(checks,accepted_linear_return=True,matrix_sha256=hashlib.sha256(A.tobytes()).hexdigest(),
                       rhs_sha256=hashlib.sha256(b.tobytes()).hexdigest())
            if self.fallbacks<=2:
                np.savez_compressed(self.output/f'fallback_{self.fallbacks:03d}.npz',A=A,b=b,
                                    native_result=np.asarray(x),verified_result=corrected)
            return corrected,0
        except np.linalg.LinAlgError as error:
            self.failed+=1;row.update(accepted_linear_return=False,error=str(error))
            # Use the native nonlinear solver's declared LinAlgError failure path.
            raise
        finally:
            row['wall_s']=time.perf_counter()-started;self.record(row)

    def install(self):
        self.output.mkdir(parents=True,exist_ok=False)
        klass=importlib.import_module('pyfrac.linear_solvers.linear_iterative_solver').Iterative_linear_solver
        owner=self
        for name in ('call_bicgstab','call_gmres'):
            original=getattr(klass,name)
            def wrap(function):
                @wraps(function)
                def checked(solver,*args,**kwargs):
                    return owner.recover(solver,function(solver,*args,**kwargs))
                return checked
            installed=wrap(original);setattr(klass,name,installed)
            self.bindings.append((klass,name,original,installed))
        return self

    def uninstall(self):
        for klass,name,original,installed in reversed(self.bindings):
            if getattr(klass,name) is not installed:raise RuntimeError('Foreign linear solver binding')
            setattr(klass,name,original)
        self.bindings.clear()
        self.output.mkdir(parents=True,exist_ok=True)
        (self.output/'summary.json').write_text(json.dumps(dict(calls=self.calls,fallbacks=self.fallbacks,
             failed_fallbacks=self.failed,max_matrix_size=self.max_size,equations_changed=False,
             scope='Linear-system accuracy only; does not repair an infeasible front/storage problem'),indent=2),'utf-8')
