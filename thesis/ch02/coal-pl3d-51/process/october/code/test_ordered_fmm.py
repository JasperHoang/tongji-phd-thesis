"""Independent physical-grid invariants for first-order distance extension."""
from types import SimpleNamespace, MethodType
import unittest

import numpy as np

from ordered_fmm_v14.correct_fmm import calc_ls, solve_fmm


def experiment(nx=31,ny=23,hx=1.,hy=.5):
    ids=np.arange(nx*ny).reshape(ny,nx)
    neighbors=np.column_stack((np.c_[ids[:,0],ids[:,:-1]].ravel(),
                              np.c_[ids[:,1:],ids[:,-1]].ravel(),
                              np.r_[ids[:1,:],ids[:-1,:]].ravel(),
                              np.r_[ids[1:,:],ids[-1:,:]].ravel()))
    mesh=SimpleNamespace(hx=hx,hy=hy,NeiElements=neighbors)
    fm=SimpleNamespace(LS=np.full(nx*ny,np.inf),Status=np.full(nx*ny,-2,int),neiElems=neighbors)
    fm.calcLs=MethodType(calc_ls,fm)
    fm.solveFMM=MethodType(solve_fmm,fm)
    return fm,mesh,ids


class OrderedTest(unittest.TestCase):
    def test_axis_plane_on_anisotropic_cells(self):
        fm,mesh,ids=experiment()
        seeds=ids[:,0]
        fm.solveFMM((np.full(len(seeds),-.25),seeds),ids.ravel(),mesh)
        expected=np.broadcast_to(np.arange(ids.shape[1])*mesh.hx-.25,ids.shape)
        np.testing.assert_allclose(fm.LS.reshape(ids.shape),expected,atol=2.e-13,rtol=0.)

    def test_seed_order_and_sparse_lowering_cannot_reverse_distance(self):
        fm,mesh,ids=experiment()
        seeds=ids[:,0]; vals=np.sin(np.arange(len(seeds)))*.3
        fm.solveFMM((vals,seeds),ids.ravel(),mesh); base=fm.LS.copy()
        order=np.random.default_rng(19).permutation(len(seeds))
        fm.solveFMM((vals[order],seeds[order]),ids.ravel(),mesh)
        np.testing.assert_array_equal(fm.LS,base)
        vals[::3]-=.7
        fm.solveFMM((vals,seeds),ids.ravel(),mesh)
        self.assertLessEqual(float((fm.LS-base).max()),1.e-13)

    def test_previous_domain_cannot_contaminate_next_solve(self):
        fm,mesh,ids=experiment()
        fm.solveFMM((np.full(ids.shape[0],-100.),ids[:,-1]),ids.ravel(),mesh)
        retained=fm.LS.copy()
        domain=ids[:,:12].ravel(); seeds=ids[:,0]
        fm.solveFMM((np.zeros(len(seeds)),seeds),domain,mesh)
        np.testing.assert_allclose(fm.LS.reshape(ids.shape)[:,:12],np.broadcast_to(np.arange(12), (ids.shape[0],12)),atol=1e-13,rtol=0.)
        np.testing.assert_array_equal(fm.LS[ids[:,12:].ravel()],retained[ids[:,12:].ravel()])

    def test_causal_one_axis_branch(self):
        fm,mesh,ids=experiment(3,3,1.,.5)
        center=ids[1,1]; left=ids[1,0]; bottom=ids[0,1]
        fm.Status[[left,bottom]]=1; fm.LS[left]=0.; fm.LS[bottom]=1.05
        value=fm.calcLs([center],mesh)[0][0]
        # The two-axis quadratic has a real but noncausal root below 1.05.
        # Only the left direction contributes to the viscosity solution here.
        self.assertEqual(value,1.)


if __name__=='__main__':
    unittest.main()
