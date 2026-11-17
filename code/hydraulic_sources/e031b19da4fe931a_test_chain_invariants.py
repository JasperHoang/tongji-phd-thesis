"""Small physical/causal invariants, independent of a successful field case."""
from pathlib import Path
import json
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import numpy as np
from run_proppant_history import PHI_M, conservative_transfer, schedule_integral, particle_face_rates
from proppant_closures import ProppantSpec
from freeze_pc import solve_pc, layer_g


class ChainTests(unittest.TestCase):
    def test_settling_has_no_extra_advective_slip_factor(self):
        spec=ProppantSpec('test',.15e-3,2650.,1000.,.06)
        width=np.array([.001,.001]);phib=np.array([.1,0.])
        up,down,rate,_=particle_face_rates(width,phib,np.array([0]),np.array([1]),np.array([0.]),np.array([True]),np.array([0.,1.]),1.,spec,.03)
        expected=PHI_M*.1*spec.stokes_velocity(.03)*(1-.1*PHI_M)**5*(1-spec.d_p/.001)**2*.001
        self.assertAlmostEqual(float(rate.sum())/expected,1.,places=12)
        self.assertEqual(up[-1],0);self.assertEqual(down[-1],1)

    def test_schedule_exact_and_partition_independent(self):
        self.assertAlmostEqual(schedule_integral(0,120)*.02*2650,225.3825,places=9)
        self.assertAlmostEqual(sum(schedule_integral(a,b) for a,b in zip([0,29,30,49,75,87],[29,30,49,75,87,120])),schedule_integral(0,120),places=12)

    def test_closed_transfer_preserves_solids_and_capacity(self):
        solid=np.array([.2,.1,0.])
        result,admit,deny=conservative_transfer(solid,np.array([1.,.2,.5]),np.array([0,1]),np.array([1,2]),np.array([.8,.15]),np.zeros(3))
        self.assertAlmostEqual(float(result.sum()),.3,places=14)
        self.assertTrue(np.all(result>=0))
        self.assertTrue(np.all(result<=PHI_M*np.array([1.,.2,.5])+1e-14))
        self.assertEqual(admit,0)
        self.assertEqual(deny,0)

    def test_rejected_source_is_explicitly_accounted(self):
        result,admit,deny=conservative_transfer(np.array([0.]),np.array([.1]),np.array([],int),np.array([],int),np.array([]),np.array([.1]))
        self.assertAlmostEqual(float(result.sum()),admit)
        self.assertAlmostEqual(admit+deny,.1)
        self.assertGreater(deny,0)

    def test_leakoff_volume_shrink_does_not_remove_particles(self):
        solids=np.array([.01])
        result,admit,deny=conservative_transfer(solids,np.array([.05]),np.array([],int),np.array([],int),np.array([]),np.zeros(1))
        self.assertEqual(result[0],solids[0])
        self.assertGreater(result[0]/(PHI_M*.05),solids[0]/(PHI_M*.1))

    def test_two_cell_pc_analytic(self):
        C=np.array([2e-14,2e-14]);g=np.array([.5,.5]);perf=np.array([True,False])
        d,res=solve_pc(np.array([0,0]),np.array([0,1]),C,g,perf,1.,.5)
        edge=2e-14*.5
        sink=.00135*.5*1.28/(30*86400*3e6)*.5
        self.assertAlmostEqual(d[1],edge/(edge+sink),places=12)
        self.assertLess(res,1e-12)

    def test_pc_conductivity_monotonicity(self):
        args=(np.array([0,0,0]),np.array([0,1,2]))
        g=np.ones(3);perf=np.array([True,False,False])
        low,_=solve_pc(*args,np.full(3,1e-16),g,perf,1.,.5)
        high,_=solve_pc(*args,np.full(3,1e-12),g,perf,1.,.5)
        self.assertGreater(float(high.sum()),float(low.sum()))


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ChainTests))
    (ROOT/"chain_unit_checks.json").write_text(json.dumps({"passed":result.wasSuccessful(),"tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors)},indent=2),"utf-8")
    raise SystemExit(not result.wasSuccessful())
