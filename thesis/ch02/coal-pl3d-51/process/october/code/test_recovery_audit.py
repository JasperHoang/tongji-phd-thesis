"""Fault injection for the new scientific acceptance checks; no PDE imports."""
import ast
import json
from pathlib import Path
import unittest
import uuid

from recovery_audit import expected_assembly, canonical_function, accepted_pressure, identity
from verify_delivery import Audit, audit_solver_identity


class RecoveryAuditTests(unittest.TestCase):
    def test_only_prescribed_active_leakoff_change_allowed(self):
        original = ast.parse("def f(LeakOff, active):\n return 4 - 0.0 * LeakOff[active]\n").body[0]
        expected = expected_assembly(original)
        right = ast.parse("def f(LeakOff, active):\n return 4 - LeakOff[active]\n").body[0]
        wrong = ast.parse("def f(LeakOff, active):\n return 4 - .5 * LeakOff[active]\n").body[0]
        self.assertEqual(expected, canonical_function(right))
        self.assertNotEqual(expected, canonical_function(wrong))

    def test_missing_native_switch_rejected(self):
        with self.assertRaises(ValueError):
            expected_assembly(ast.parse("def f(LeakOff, active):\n return LeakOff[active]\n").body[0])

    def test_negative_accepted_pressure_detected(self):
        folder = Path(__file__).resolve().parents[1] / "verification/qa_recovery" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        run = folder
        (run / "capture").mkdir()
        rows = [{"state": {"fields_on_crack": {"pFluid": {"min": value, "nonfinite_count": 0}}}}
                for value in (1e6, -1., 2e6)]
        (run / "capture/accepted_pressure_front.jsonl").write_text(
            "\n".join(json.dumps(x) for x in rows), encoding="utf-8")
        audit = Audit()
        result = accepted_pressure(run, audit, "injected_negative")
        self.assertEqual(result["invalid_pressure_records"], 1)
        self.assertTrue(audit.errors)

    def test_real_candidate_sources_and_missing_campaign_declaration(self):
        run = Path(__file__).resolve().parents[1] / "diagnostics/recovery_20261028/pilots_b/z2022"
        declaration = json.loads((run / "coal_adapter_identity.json").read_text(encoding="utf-8"))
        audit, bad = Audit(), Audit()
        entry = {"numerical_variant": "implicit_consistent_carter_v12",
                 "declared_retry_settings": {"maxReattempts": 24, "reAttemptFactor": .8}}
        audit_solver_identity(run, entry, declaration, audit, "real_candidate")
        self.assertEqual(audit.errors, [])
        audit_solver_identity(run, {**entry, "numerical_variant": "undeclared"}, declaration, bad, "missing")
        self.assertTrue(any(x["code"] == "solver:deep24_explicit_campaign_declaration" for x in bad.errors))


if __name__ == "__main__":
    unittest.main()
