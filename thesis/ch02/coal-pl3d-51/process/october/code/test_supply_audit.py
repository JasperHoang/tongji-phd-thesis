"""Fault injection for independent accepted-step supply and mass checking."""
import json
from pathlib import Path
import tempfile
import unittest

from supply_audit import accepted_supply
from verify_delivery import Audit


class SupplyAuditTests(unittest.TestCase):
    def fixture(self, root, *, leak=1.e-4, missing_certificate=False):
        seed=.344488330205279
        v0=.009851929462360718
        v1=v0+.03*.1-1.e-4
        model={'layer_Carter_coefficients_changed':False,'pressure_clipping':False,
               'void_storage_added':False,'infeasible_tip_storage_rejected':True,'pressure_floor_pa':1.}
        def save(path,obj):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(obj),encoding='utf-8')
        save(root/'patch_evidence/pressure_supply/model.json',model)
        records=[{'seed':True,'time_s':seed,'front_sha256':'seed','passed':True},
                 {'seed':False,'time_s':seed+.1,'front_sha256':'grown','passed':True,
                  'actual_volume_m3':v1,'old_time_s':seed,'dt_s':.1,'actual_leakoff_m3':leak,
                  'potential_Carter_volume_m3':3.e-4,'maximum_leakoff_bound_excess_m3':0.,
                  'maximum_limited_pressure_error_pa':0.,'minimum_fluid_pressure_pa':1.,
                  'limited_ids':[0]}]
        p=root/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl'
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text('\n'.join(json.dumps(x) for x in records[:1 if missing_certificate else 2])+'\n',encoding='utf-8')
        observations=[]
        for t,v,front in [(seed,v0,'seed'),(seed+.1,v1,'grown')]:
            observations.append({'state':{'time_s':t,'whole_cell_volume_m3':v,'front_sha256':front,
                                          'fields_on_crack':{'pFluid':{'min':1.}}}})
        p=root/'capture/accepted_pressure_front.jsonl';p.parent.mkdir(exist_ok=True)
        p.write_text('\n'.join(json.dumps(x) for x in observations)+'\n',encoding='utf-8')

    def experiment(self, **kwargs):
        directory=Path(__file__).resolve().parents[1]/'verification'
        with tempfile.TemporaryDirectory(dir=directory,prefix='supply_audit_test_') as temp:
            root=Path(temp);self.fixture(root,**kwargs)
            audit=Audit(); result=accepted_supply(root,audit,'analytic_fixture')
            return audit,result

    def test_mass_recomputed_from_independent_native_volumes(self):
        audit,result=self.experiment()
        self.assertFalse(audit.errors)
        self.assertEqual(result['native_outputs_matched'],2)
        self.assertEqual(result['pressure_limited_accepted_outputs'],1)

    def test_tampered_leak_rejected_despite_reported_pass(self):
        audit,result=self.experiment(leak=2.e-4)
        self.assertTrue(audit.errors)
        self.assertGreater(result['maximum_independent_step_mass_relative_error'],1.e-6)

    def test_unmatched_accepted_state_rejected(self):
        audit,result=self.experiment(missing_certificate=True)
        self.assertTrue(audit.errors)
        self.assertEqual(result['native_outputs_matched'],1)


if __name__=='__main__':
    unittest.main()
