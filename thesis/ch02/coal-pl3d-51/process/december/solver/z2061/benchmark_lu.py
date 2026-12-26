"""Offline test on an actually assembled matrix. No changes in the production solver."""
from run2061 import *
setup()
import numpy as np
from ctypes import CDLL,c_int,c_void_p,c_char,c_int64
lib=next((Path(sys.executable).parent/'Lib'/'site-packages'/'numpy.libs').glob('libscipy_openblas64*.dll'))
c=CDLL(str(lib))
factor=c.scipy_LAPACKE_dgetrf64_
factor.argtypes=[c_int,c_int64,c_int64,c_void_p,c_int64,c_void_p]
factor.restype=c_int64
solve=c.scipy_LAPACKE_dgetrs64_
solve.argtypes=[c_int,c_char,c_int64,c_int64,c_void_p,c_int64,c_void_p,c_void_p,c_int64]
solve.restype=c_int64
def lu(A):
    assert A.ndim==2 and A.shape[0]==A.shape[1] and A.dtype==np.float64
    n=len(A)
    LU=np.array(A,order='F',copy=True)
    piv=np.zeros(n,np.int64)
    code=factor(102,n,n,LU.ctypes.data,n,piv.ctypes.data)
    if code!=0:raise np.linalg.LinAlgError('LAPACK factorization failed with code '+str(code))
    def back(b):
        assert b.shape==(n,) and b.dtype==np.float64
        x=b.copy()
        code=solve(102,b'N',n,1,LU.ctypes.data,n,piv.ctypes.data,x.ctypes.data,n)
        if code!=0:raise np.linalg.LinAlgError('Triangular solve failed with code '+str(code))
        return x
    return back
def benchmark(A,b,ref,nfree):
    t=time.perf_counter();back=lu(A);tf=time.perf_counter()-t
    t=time.perf_counter();x=back(b);tb=time.perf_counter()-t
    print(len(A),tf,tb,np.max(abs(x-ref)),np.max(abs(A@x-b)))
    # A modest diagonal perturbation, exercising a new linearization as an extra test.
    B=A.copy()
    ii=np.arange(nfree)
    B[ii,ii]+=1.e-3
    t=time.perf_counter();x=back(b)
    for k in range(10):
        d=back(b-B@x)
        rel=np.max(abs(d)/np.maximum(abs(x),np.where(np.arange(len(x))<nfree,1e-10,1.)))
        if rel<1.e-10:break
        x+=d
    total=time.perf_counter()-t
    reference=np.linalg.solve(B,b)
    print('perturbed',total,k,rel,'dw',max(abs(x[:nfree]-reference[:nfree])),'dp',max(abs(x[nfree:]-reference[nfree:])),'res',max(abs(B@x-b)))
if __name__=='__main__':
    m=D/'main'/'iteration_capture'/'matrices'/'first_passed'
    v=np.load(m/'vectors.npz');A=np.load(m/'A.npy');b=v['b'];n=len(v['free'])
    test=A[:20,:20];x=b[:20].copy();x[0]=1e-5
    assert np.allclose(lu(test)(x),np.linalg.solve(test,x),rtol=1e-13,atol=1e-16)
    benchmark(A,b,v['linear_return'],n)

