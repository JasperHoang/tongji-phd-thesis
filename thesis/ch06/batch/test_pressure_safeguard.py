"""Test pressure positivity, exact unchanged steps, and signed flux variables."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime_pressure_guard/core'))
from pressure_safeguard import positive_pressure_step


class SafeguardTests(unittest.TestCase):
    def test_unneeded_safeguard_leaves_update_bitwise_identical(self):
        p=np.array([20.,10.]);delta=np.array([-10.,2.])
        actual,fraction=positive_pressure_step(p,delta,np.ones(2,dtype=bool))
        np.testing.assert_array_equal(actual,delta)
        self.assertEqual(fraction,1.)

    def test_one_fraction_preserves_positive_pressures_without_clipping(self):
        p=np.array([20.,10.]);delta=np.array([-20.2,-2.])
        actual,fraction=positive_pressure_step(p,delta,np.ones(2,dtype=bool))
        self.assertGreater(fraction,0.)
        self.assertLess(fraction,1.)
        np.testing.assert_array_equal(actual,fraction*delta)
        self.assertTrue((p+actual>0).all())
        self.assertAlmostEqual((p+actual)[0],2.)

    def test_signed_auxiliary_flux_is_not_a_pressure(self):
        p=np.array([20.,-3.]);delta=np.array([-1.,-500.])
        actual,fraction=positive_pressure_step(p,delta,np.array([True,False]))
        np.testing.assert_array_equal(actual,delta)
        self.assertEqual(fraction,1.)


if __name__=='__main__':
    unittest.main(verbosity=2)
