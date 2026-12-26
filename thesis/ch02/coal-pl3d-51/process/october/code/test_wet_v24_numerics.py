"""Conservation and constrained direct-assembly regression checks."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0,r'G:\thesis_code\Fortran转Python_sr311\single_fracture')
import run as native
from pyfrac.systems.make_sys_common_fun import finiteDiff_operator_laminar
from wet_coupled_v24.wet_flux import matrix,measures
from wet_coupled_v24.direct_observer import DirectAssemblyObserver
from supply_v13.pressure_supply import PressureSupply,pressure_rows
from test_pressure_supply import Elasticity


def test_fully_wet_limit_matches_pinned_native_operator():
    ids=np.array([0,1]);neighbors=np.array([[2,1,2,2],[0,2,2,2],[2,2,2,2]])
    local=neighbors[ids];mask=np.array([1.,1.,0.]);w=np.array([1.e-3,2.e-3,0.])
    fraction=np.array([1.,1.,0.]);faces=np.ones((3,4))
    a=matrix(w,ids,.36,neighbors,1.,.5,mask,local,fraction,faces)
    b=finiteDiff_operator_laminar(w,ids,.36,neighbors,1.,.5,mask,local)
    np.testing.assert_allclose(a.toarray(),b.toarray(),rtol=2.e-15,atol=1.e-24)
    np.testing.assert_allclose(a.toarray().sum(axis=0),0.,atol=1.e-24)


def test_partial_two_dimensional_faces_are_reciprocal_and_conservative():
    points=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[100.,100.]])
    mesh=SimpleNamespace(NumberOfElts=5,CenterCoor=points,hx=1.,hy=1.)
    poly=np.array([[-.5,-.5],[1.4,-.5],[1.2,1.4],[-.5,1.1],[-.5,-.5]])
    fraction,faces=measures(np.c_[poly[:-1],poly[1:]],mesh,np.arange(4))
    neighbors=np.array([[4,1,4,2],[0,4,4,3],[4,3,0,4],[2,4,1,4],[4,4,4,4]])
    w=fraction*np.array([.001,.0015,.002,.0013,0.])
    a=matrix(w,np.arange(4),.36,neighbors,1.,1.,np.array([1,1,1,1,0]),
             neighbors[:4],fraction,faces).toarray()
    np.testing.assert_allclose(a[:,:4],a[:,:4].T,rtol=1.e-13,atol=1.e-24)
    np.testing.assert_allclose(a.sum(axis=0),0.,atol=1.e-23)
    assert np.all(np.diag(a[:,:4])<=0.)


@pytest.mark.parametrize('sparse_matrix',[False,True])
@pytest.mark.parametrize('limited',[False,True])
def test_direct_route_preserves_unconstrained_rows_and_applies_exact_pressure_equations(tmp_path,monkeypatch,sparse_matrix,limited):
    owner=PressureSupply(tmp_path/'supply')
    old=SimpleNamespace(w=np.array([1.e-4,.01]),pFluid=np.full(2,1.e6),
                        mesh=SimpleNamespace(EltArea=1.),time=0.)
    ids=np.array([1,0]);empty=np.empty(0,dtype=int);active=np.array([0])
    args=(ids,np.array([1]),empty,np.empty(0),old.w[active],old,SimpleNamespace(compressibility=0.),
          SimpleNamespace(SigmaO=np.array([1.e7,0.])),None,1.,np.array([0.,2.e-4]),Elasticity(),None,
          np.ones(2,dtype=bool),np.array([3.e-4,0.]),active,None,None)
    original_A=np.array([[1.01,-1.e-10],[-.01,1.e-10]])
    original_b=np.array([2.e-4,-3.e-4]);F=sparse.csr_matrix([[-1.e-10,1.e-10,0.],[1.e-10,-1.e-10,0.]])
    adapter=DirectAssemblyObserver(owner)
    def assembly(solk,interItr,*received,return_w=False):
        assert return_w and received is not None
        A=sparse.csc_matrix(original_A) if sparse_matrix else original_A.copy()
        return A,original_b.copy(),interItr,[0,1],old.w.copy(),F
    monkeypatch.setattr(adapter.owner,adapter.name,assembly)
    owner.context={'limited':active if limited else empty,'last':None}
    adapter.install()
    try:
        x=np.zeros(2)
        out=getattr(adapter.owner,adapter.name)(x,None,*args)
        A,b=out[:2];dense=A.toarray() if sparse.issparse(A) else A
        expected_A=original_A.copy();expected_b=original_b.copy()
        if limited:
            rows,R,rhs=pressure_rows(args,active)
            expected_A[rows]=R.toarray();expected_b[rows]=rhs
        np.testing.assert_array_equal(dense,expected_A)
        np.testing.assert_array_equal(b,expected_b)
        np.testing.assert_array_equal(owner.context['last'][1].toarray(),F.toarray())
        np.testing.assert_array_equal(owner.context['last'][2],x)
        assert len(out)==4
    finally:adapter.uninstall()
    assert getattr(adapter.owner,adapter.name) is assembly
