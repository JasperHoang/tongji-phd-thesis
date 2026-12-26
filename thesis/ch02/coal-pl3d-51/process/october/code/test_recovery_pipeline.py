"""Exercise scope protection and one-attempt reservations without launching PDE."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import run_recovery120_pipeline as recovery


class RecoveryPipelineTests(unittest.TestCase):
    def config(self, case):
        return recovery.duration.read(recovery.ROOT / "configs_heterogeneous_q030_t120" / (case + ".json"))

    def test_complete_original_scope(self):
        scope = recovery.Guard(recovery.ROOT)
        self.assertEqual(len(scope.frozen["physical_target_configs"]), 51)

    def test_numerical_prefactor_permitted(self):
        config = self.config("z1950")
        original = recovery.normalize(recovery.ROOT, "z1950", config)
        config["time_step_prefactor"] = .25
        self.assertEqual(recovery.normalize(recovery.ROOT, "z1950", config), original)

    def test_physics_and_target_changes_rejected(self):
        original = self.config("z1950")
        for key,value in (("injection_rate_m3_s", .02), ("final_time_s", 180.),
                          ("viscosity_pa_s", .02)):
            config = deepcopy(original)
            config[key] = value
            with self.assertRaises(recovery.base.ScopeChanged):
                recovery.normalize(recovery.ROOT, "z1950", config)
        config = deepcopy(original)
        config["layers"][2]["carter_m_sqrt_s"] = 0.
        with self.assertRaises(recovery.base.ScopeChanged):
            recovery.normalize(recovery.ROOT, "z1950", config)

    def test_validated_domain_extension_accepted(self):
        config = self.config("z1989")
        original = recovery.normalize(recovery.ROOT, "z1989", config)
        config["mesh"].update(y_bounds_m=[-55.,55.],ny=221)
        self.assertEqual(recovery.normalize(recovery.ROOT, "z1989", config), original)

    def test_unverified_or_coarsened_domain_rejected(self):
        config = self.config("z1989")
        config["mesh"].update(y_bounds_m=[-55.,55.],ny=201)
        with self.assertRaises(recovery.base.ScopeChanged):
            recovery.normalize(recovery.ROOT, "z1989", config)
        config["mesh"]["ny"] = 221
        read = recovery.duration.read
        with patch.object(recovery.duration,"read",side_effect=lambda path:
            {"passed":False} if path.name == "comparison.json" else read(path)):
            with self.assertRaises(recovery.base.ScopeChanged):
                recovery.normalize(recovery.ROOT,"z1989",config)

    def pipeline(self):
        p = recovery.Pipeline.__new__(recovery.Pipeline)
        p.root, p.state = recovery.ROOT, {"owned_attempts":{}}
        p.save, p.update_case = Mock(), Mock()
        return p

    def test_existing_pilot_adopted_without_duplicate_launch(self):
        p = self.pipeline()
        case = next(c for c in recovery.duration.read(recovery.ROOT / "campaign.json")["cases"] if c["case_id"] == "z1950")
        plan = p.plan(case, {"completed":False})
        self.assertEqual(plan["phase"], "adopted")
        self.assertFalse(plan["restart_from_capture"])
        self.assertIsNone(p.plan(case, {"completed":False}))
        self.assertEqual(p.update_case.call_count, 1)

    def test_fresh_reservation_once_and_no_campaign_mutation(self):
        p = self.pipeline()
        campaign = recovery.ROOT / "campaign.json"
        before = recovery.base.digest(campaign)
        case = next(c for c in recovery.duration.read(campaign)["cases"] if c["case_id"] == "z1953")
        plan = p.plan(case, {"completed":False})
        self.assertEqual(plan["phase"], "selected")
        self.assertTrue(plan["fresh_seed"])
        self.assertFalse((p.root / plan["run_directory"]).exists())
        self.assertIsNone(p.plan(case, {"completed":False}))
        self.assertEqual(before, recovery.base.digest(campaign))


if __name__ == "__main__":
    unittest.main()
