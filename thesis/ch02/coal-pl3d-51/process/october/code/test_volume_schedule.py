import unittest
from volume_schedule import pumped, rate_at, schedule_from_checkpoint, install_measure
from types import SimpleNamespace

class VolumeScheduleTests(unittest.TestCase):
    def config(self):
        return {'injection_rate_m3_s': .03, 'snapshot_times_s': [3.344,30.344,60.344,90.344,120.344]}
    def test_two_rate_total_and_unmodified_history(self):
        seed=.344488330205279
        for elapsed in (45.,60.,74.9,75.,81.,90.,105.,118.9924):
            with self.subTest(elapsed=elapsed):
                original=self.config()
                cfg,end=schedule_from_checkpoint(original,seed,seed+elapsed)
                self.assertNotIn('injection_schedule', original)
                self.assertEqual(cfg['continuation_rate_m3_s'], .06 if elapsed<75 else .04)
                self.assertAlmostEqual(pumped(cfg,seed+elapsed,seed), .03*elapsed,12)
                self.assertAlmostEqual(pumped(cfg,end,seed),3.6,12)
                self.assertLess(end-seed,120.)
                self.assertGreater(end-seed,elapsed)
                for t in (0.,1.,elapsed/2.,elapsed):
                    self.assertAlmostEqual(pumped(cfg,seed+t,seed),.03*t,12)
                self.assertAlmostEqual(pumped(cfg,end,seed)-pumped(cfg,end-.01,seed),
                                       cfg['continuation_rate_m3_s']*.01,12)
                self.assertEqual(rate_at(cfg,seed+elapsed),cfg['continuation_rate_m3_s'])
    def test_native_rhs_rate_switch_and_sum(self):
        import sys
        sys.path.insert(0,r'G:\thesis_code\Fortran转Python_sr311\single_fracture')
        from bootstrap import load_solver
        load_solver()
        import numpy as np
        from pyfrac.properties import InjectionProperties
        from pyfrac.mesh_obj.mesh import CartesianMesh
        mesh=CartesianMesh(2,2,5,5)
        old=SimpleNamespace(mesh=mesh,EltChannel=np.arange(mesh.NumberOfElts))
        for rate in (.04,.06):
            injection=InjectionProperties(np.array([[0.,80.344],[.03,rate]]),mesh,source_coordinates=[0.,0.])
            self.assertAlmostEqual(injection.get_injection_rate(80.,old).sum(),.03)
            self.assertAlmostEqual(injection.get_injection_rate(80.344,old).sum(),rate)
    def test_invalid_schedule_rejected(self):
        with self.assertRaises(ValueError):
            pumped({'injection_rate_m3_s':.03,'injection_schedule':[{'start_time_s':1.,'rate_m3_s':-.01}]},2.,1.)
        with self.assertRaises(ValueError):
            schedule_from_checkpoint(self.config(),.344,120.344)
    def test_measure_retains_original_seed_and_corrects_only_accounting(self):
        cfg,end=schedule_from_checkpoint(self.config(),.344,60.344)
        owner=SimpleNamespace(measure=lambda f,v,t,c:{'leakoff_m3':.1,'volume_m3':3.509,
                              'length_m':12.,'pumped_since_seed_m3':0.,'mass_relative_error':99.})
        install_measure(owner)
        measured=owner.measure(SimpleNamespace(time=end),.009,.344,cfg)
        self.assertAlmostEqual(measured['pumped_since_seed_m3'],3.6)
        self.assertAlmostEqual(measured['mass_relative_error'],0.)
        self.assertEqual(measured['length_m'],12.)

if __name__=='__main__':unittest.main()
