"""Reproducible small fixtures for the pressure-set initialization adapter."""
import unittest,hashlib,importlib.util,inspect,ast,textwrap
from types import SimpleNamespace
from prepare import S,A
import numpy as np
from warm_supply import transform_pressure

class WarmSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module=S/'code/ssd_v15/pressure_supply.py'
        assert hashlib.sha256(module.read_bytes()).hexdigest()=='9b823ccd738b66e0117cc5d33a3e9fced8f0a1d3dd3f6b15378e300073c26fed'
        spec=importlib.util.spec_from_file_location('test_pressure',module)
        native=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        root=A/'tmp'/'fixture'
        root.mkdir(parents=True,exist_ok=True)
        effective=transform_pressure(native.PressureSupply.solve,root)
        cls.initial=staticmethod(effective.__globals__['_previous_limited'])
        original=ast.parse(textwrap.dedent(inspect.getsource(native.PressureSupply.solve)))
        revised=ast.parse((root/'effective_pressure.py').read_text('utf8').replace('_previous_limited(self, old, ids, bound)','np.empty(0, dtype=int)'))
        assert ast.dump(original)==ast.dump(revised)
    def setUp(self):
        self.old=SimpleNamespace(w=np.array([.1,.2]),pFluid=np.array([2.,3.]),time=1.)
        key=(1.,hashlib.sha256(self.old.w.tobytes()).hexdigest(),hashlib.sha256(self.old.pFluid.tobytes()).hexdigest())
        self.owner=SimpleNamespace(calls=1,certificates={key:dict(old_time_s=.8,dt_s=.2,limited_ids=[10,11,12])})
    def query(self,dt=.25):
        return self.initial(self.owner,self.old,[10,12,13],{'timeStep':dt}).tolist()
    def test_empty_record(self):
        self.owner.certificates.clear()
        self.assertEqual(self.query(),[])
    def test_prior_state(self):
        self.assertEqual(self.query(),[10,12])
    def test_hash_or_time_mismatch(self):
        for field in ('w','pFluid'):
            prev=getattr(self.old,field).copy()
            getattr(self.old,field)[0]+=.01
            self.assertEqual(self.query(),[])
            setattr(self.old,field,prev)
        self.old.time+=.001
        self.assertEqual(self.query(),[])
    def test_matched_map_priority(self):
        self.owner.certificates['same']=dict(old_time_s=1.,dt_s=.25,limited_ids=[13])
        self.assertEqual(self.query(),[13])
        self.assertEqual(self.query(.5),[10,12])
if __name__=='__main__':unittest.main(verbosity=2)
