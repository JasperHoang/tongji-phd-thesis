"""Scope, duplicate-run, and terminal-validator routing checks without PDE."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock,patch

import run_accelerated120_pipeline as pipeline


class Tests(unittest.TestCase):
    def test_51_original_depths_preserved(self):
        self.assertEqual(len(pipeline.Guard(pipeline.ROOT).frozen['physical_target_configs']),51)

    def test_rate_duration_and_layer_coefficients_cannot_change(self):
        cfg=pipeline.duration.read(pipeline.ROOT/'configs_heterogeneous_q030_t120/z1950.json')
        for key,value in (('injection_rate_m3_s',.02),('final_time_s',180.),('viscosity_pa_s',.05)):
            bad=deepcopy(cfg);bad[key]=value
            with self.assertRaises(pipeline.base.ScopeChanged):
                pipeline.normalize(pipeline.ROOT,'z1950',bad)
        bad=deepcopy(cfg);bad['layers'][1]['carter_m_sqrt_s']=0.
        with self.assertRaises(pipeline.base.ScopeChanged):
            pipeline.normalize(pipeline.ROOT,'z1950',bad)

    def test_same_SSD_variant_not_launched_twice(self):
        p=pipeline.Pipeline.__new__(pipeline.Pipeline)
        p.state={'owned_attempts':{'z1950':[{'mode':pipeline.MODE}]}}
        p.root=pipeline.ROOT
        self.assertIsNone(p.plan({'case_id':'z1950'},{'completed':False}))

    def test_failed_pilot_not_adopted(self):
        manifest={'mode':pipeline.MODE}
        with patch.object(pipeline.duration,'read',side_effect=lambda p:
             manifest if p.name=='launch_manifest.json' else {'return_code':1}):
            self.assertIsNone(pipeline.candidate_pilot(pipeline.ROOT,'z2064'))

    def test_final_verifier_uses_strict_supply_extension(self):
        p=pipeline.Pipeline.__new__(pipeline.Pipeline)
        with patch.object(pipeline.duration.Pipeline,'run_step',return_value=None) as run:
            p.run_step('final',['verify_delivery.py','--stage','full'])
            self.assertEqual(run.call_args.args[1][0],'verify_supply_delivery.py')

    def test_unknown_mode_keeps_legacy_rejection_path(self):
        import verify_supply_delivery as verifier
        with patch.object(verifier,'LEGACY_IDENTITY',return_value='legacy') as legacy:
            result=verifier.audit_solver_identity(Path('none'),{}, {'mode':'unknown'},Mock(),'test')
            self.assertEqual(result,'legacy');legacy.assert_called_once()


if __name__=='__main__':
    unittest.main()
