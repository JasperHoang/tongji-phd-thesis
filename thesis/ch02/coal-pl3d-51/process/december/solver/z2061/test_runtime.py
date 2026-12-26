"""Small deterministic guard checks on an isolated nonphysical dispatcher fixture."""
from run2061 import *
setup()
import ast,copy,logging,unittest,types
import numpy as np
from direct_front import front_tree
from warm_supply import transform_pressure
from ssd_v15 import pressure_supply
from types import SimpleNamespace as NS
class DirectTests(unittest.TestCase):
    def setUp(self):
        self.src=(D/'native085/patch_evidence/globalized_front/effective_dispatch.py').read_text('utf8')
        tree=ast.parse(self.src)
        result=front_tree(tree)
        loop=lambda t:next(n for n in t.body[0].body if isinstance(n,ast.While))
        self.assertEqual(ast.dump(loop(tree).test),ast.dump(loop(result).test.values[1]))
        self.assertEqual([ast.dump(n) for n in loop(tree).body],[ast.dump(n) for n in loop(result).body])
        self.tree=result
    def attempt(self,status=1,ready_from=0):
        self.calls=[]
        self.old=NS(time=1.,w=np.array([1.e-4,2.e-4]),FillF=np.array([.4]),Ffront=np.zeros((1,4)),
                    EltTip=np.array([1]),mesh=NS(NeiElements=np.array([[0,1],[1,0]])))
        sim=NS(maxFrontItrs=5,tolFractFront=.05,limitAdancementTo2cells=True,get_volumeControl=lambda:False)
        inj=NS(sinkLocFunc=None,delayed_second_injpoint_elem=None,modelInjLine=False,get_injection_rate=lambda t,fr:np.array([.04,0.]))
        mat=NS(sizeDependentToughness=[False],velocityDependentToughness=[False])
        def extended(w,old,C,Boundary,dt,Q,*args,**kw):
            self.calls.append(w.copy())
            if status!=1:return status,None
            answer=copy.deepcopy(old);answer.time=old.time+dt
            answer.w=old.w+1.e-6
            answer.FillF=old.FillF+0.001*len(self.calls)
            answer.fully_traversed=np.array([],dtype=int)
            return 1,answer
        ns=dict(np=np,logging=logging,copy=copy,injection_extended_footprint=extended,
                _z2061_reference=lambda old,*args:copy.deepcopy(old),_coal_v18_coupling_ready=lambda:len(self.calls)>=ready_from,
                you_advance_more_than_2_cells=lambda *a:False,instrument_start=lambda *a:None)
        exec(compile(self.tree,'<direct-moving-front-test>','exec'),ns)
        return ns['attempt_time_step'](self.old,None,None,mat,None,sim,inj,.5)
    def test_old_width_is_only_input(self):
        status,new=self.attempt()
        self.assertEqual(status,1);self.assertEqual(new.time,1.5)
        self.assertTrue(np.array_equal(self.calls[0],self.old.w))
        self.assertEqual(len(self.calls),2)
        self.assertFalse(np.array_equal(new.w,self.old.w))
    def test_original_coupling_gate_still_blocks(self):
        status,new=self.attempt(1,4)
        self.assertEqual(len(self.calls),4)
        self.assertEqual(status,1)
    def test_reject_instead_of_promoting_initial_guess(self):
        for code in (3,5,6):
            status,new=self.attempt(code)
            self.assertEqual((status,new),(code,None))
            self.assertEqual(len(self.calls),1)
    def test_pressure_initialization_requires_matching_source(self):
        path=D/'cache'/'warm_test';path.mkdir(exist_ok=True)
        solve=transform_pressure(pressure_supply.PressureSupply.solve,path)
        init=solve.__globals__['_previous_limited']
        state=NS(certificates={},calls=0)
        old=NS(time=1.)
        def apply(dt):return init(state,old,[1,2,3],{'timeStep':dt}).tolist()
        self.assertEqual(apply(.5),[])
        state.certificates['old']=dict(old_time_s=.5,dt_s=.5,limited_ids=[2])
        self.assertEqual(apply(.5),[])
        state.certificates['matching']=dict(old_time_s=1.,dt_s=.5,limited_ids=[1,3,4])
        self.assertEqual(apply(.5),[1,3]);self.assertEqual(apply(.25),[])
if __name__=='__main__':unittest.main(verbosity=2)

