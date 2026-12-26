"""Apply the existing supply equations to the native direct assembly route.

Native direct EHL calls a free assembly function, not EHL_sys_obj._getsys.
Record its exact F matrix and apply the same pressure_rows used by the existing
iterative supply system. No nonlinear tolerance or returned field is edited.
"""
from functools import wraps
import importlib
import sys
import numpy as np
from scipy import sparse


class DirectAssemblyObserver:
    def __init__(self, supply):
        self.supply=supply
        self.owner=importlib.import_module('pyfrac.systems.sol_sys_EHL')
        self.name='MakeEquationSystem_ViscousFluid_pressure_substituted_deltaP_sparse'
        self.pressure_rows=sys.modules[type(supply).__module__].pressure_rows

    def install(self):
        adapter=self
        self.original=getattr(self.owner,self.name)
        @wraps(self.original)
        def assembled(solk, interItr, *args, return_w=False, **kwargs):
            A,b,inter,indices,half,F=adapter.original(solk,interItr,*args,return_w=True,**kwargs)
            context=adapter.supply.context
            if context is not None:
                context['last']=(args,F.copy(),np.array(solk,copy=True))
                if len(context['limited']):
                    rows,R,rhs=adapter.pressure_rows(args,context['limited'])
                    if sparse.issparse(A):
                        A=A.tolil(copy=True);A[rows,:]=R;A=A.tocsc()
                    else:
                        A=np.array(A,copy=True);A[rows,:]=R.toarray()
                    b=np.array(b,copy=True);b[rows]=rhs
            result=(A,b,inter,indices)
            return (*result,half,F) if return_w else result
        self.installed=assembled
        setattr(self.owner,self.name,assembled)
        return self

    def uninstall(self):
        if getattr(self.owner,self.name) is not self.installed:
            raise RuntimeError('Foreign direct supply assembly hook')
        setattr(self.owner,self.name,self.original)
