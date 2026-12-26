"""Analytic two-cell storage/flow checks for the new constitutive coupling."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse

from supply_v13.pressure_supply import PressureSupply, pressure_rows, PRESSURE_FLOOR_PA


class Elasticity:
    diag_val = 1.e8

    def __init__(self):
        self.matrix = np.eye(2)*self.diag_val

    def __getitem__(self, key):
        return self.matrix[key]


class SupplyTest(unittest.TestCase):
    def experiment(self, potential):
        workspace_verification = Path(__file__).resolve().parents[1]/'verification'
        with tempfile.TemporaryDirectory(dir=workspace_verification, prefix='supply_test_') as directory:
            owner = PressureSupply(Path(directory)/'supply')
            old = SimpleNamespace(w=np.array([1.e-4, .01]), pFluid=np.full(2,1.e6),
                                  mesh=SimpleNamespace(EltArea=1.), time=0.)
            g, E, Q = 1.e-10, 1.e8, np.array([0.,2.e-4])
            leak = np.array([potential,0.])
            ids = np.array([1,0]); free=np.array([1]); active=np.array([0]); empty=np.empty(0,dtype=int)
            args=(ids,free,empty,np.empty(0),old.w[active],old,SimpleNamespace(compressibility=0.),
                  SimpleNamespace(SigmaO=np.array([1.e7,0.])),None,1.,Q,Elasticity(),None,
                  np.ones(2,dtype=bool),leak,active,None,None)
            F=sparse.csr_matrix(np.array([[-g,g,0.],[g,-g,0.]]))

            def algebra():
                # The channel stores volume and has p=E*w. The second cell is
                # in mechanical contact and satisfies its own flow/leakoff row.
                A=np.array([[1+g*E,-g],[-g*E,g]])
                b=np.array([Q[1],-leak[0]])
                if len(owner.context['limited']):
                    rows,R,rhs=pressure_rows(args,owner.context['limited'])
                    A[rows]=R.toarray(); b[rows]=rhs
                x=np.linalg.solve(A,b)
                w=old.w.copy(); w[1]+=x[0]
                p=old.pFluid.copy(); p[1]=E*w[1]; p[0]+=x[1]
                owner.context['last']=(args,F,x)
                return w,p,[None,active,False]

            result=owner.solve(algebra,(),{}, {'Fr_lstTmStp':old,'LkOff':leak,'EltCrack':ids})
            self.assertEqual(np.ndim(result[0]),1)
            w,p,_=result
            self.assertGreaterEqual(float(p.min()),0.)
            self.assertAlmostEqual(float((w-old.w).sum()+leak.sum()),float(Q.sum()),places=15)
            self.assertGreaterEqual(leak[0],0.)
            self.assertLessEqual(leak[0],potential)
            return w,p,leak,owner.limited_calls

    def test_starved_contact_solves_leakoff_from_pressure_and_continuity(self):
        w,p,L,count=self.experiment(3.e-4)
        expected_w=(.01+2.e-4+1.e-10*PRESSURE_FLOOR_PA)/(1+1.e-10*1.e8)
        self.assertAlmostEqual(w[1],expected_w,places=15)
        self.assertAlmostEqual(p[0],PRESSURE_FLOOR_PA,places=6)
        self.assertAlmostEqual(L[0],1.e-10*(p[1]-p[0]),places=15)
        self.assertEqual(count,1)

    def test_sufficient_supply_retains_full_potential(self):
        w,p,L,count=self.experiment(5.e-5)
        self.assertEqual(L[0],5.e-5)
        self.assertAlmostEqual(w[1],.01+2.e-4-5.e-5,places=15)
        self.assertEqual(count,0)


if __name__=='__main__':
    unittest.main()
