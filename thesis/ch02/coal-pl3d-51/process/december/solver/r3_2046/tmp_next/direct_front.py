"""Initialize a moving-front fixed point at the old accepted aperture only.

Preserves the native extended map, all stopping conditions, physics and output gates.
No stationary-footprint predictor is evaluated. The known initial iterate cannot
be returned, even for a nominally stagnant fracture, and two actual evaluations
of the moving-front system are mandatory.
"""
import ast,copy,inspect,hashlib,json,sys,textwrap
from pathlib import Path
import numpy as np
def front_tree(base):
    tree=copy.deepcopy(base)
    f=tree.body[0]
    start=next(i for i,v in enumerate(f.body) if isinstance(v,ast.If) and ast.unparse(v.test)=="sim_properties.frontAdvancing == 'explicit'")
    end=next(i for i,v in enumerate(f.body) if isinstance(v,ast.Assign) and ast.unparse(v)=='norm = 10.0')
    physical=[ast.dump(v,include_attributes=False) for v in ast.walk(f) if isinstance(v,ast.Call) and ast.unparse(v.func) in ('injection_extended_footprint','you_advance_more_than_2_cells')]
    assert 'injection_same_footprint(' in ast.unparse(f.body[start]) and end>start
    f.body[start:end]=ast.parse('Fr_k = _z2061_reference(Frac, timeStep, sim_properties, inj_properties)').body
    loops=[n for n in f.body if isinstance(n,ast.While)]
    assert len(loops)==1 and '_coal_v18_coupling_ready' in ast.unparse(loops[0].test)
    loops[0].test=ast.BoolOp(op=ast.Or(),values=[ast.parse('k < 2',mode='eval').body,loops[0].test])
    assert [ast.dump(v,include_attributes=False) for v in ast.walk(f) if isinstance(v,ast.Call) and ast.unparse(v.func)=='injection_extended_footprint']==[v for v in physical if 'injection_extended_footprint' in v]
    assert any(isinstance(n,ast.Call) and ast.unparse(n.func)=='you_advance_more_than_2_cells' for n in ast.walk(f))
    return ast.fix_missing_locations(tree)
def install(out,args):
    from globalized_front import GlobalizedFront
    alpha=float(args.mode[5:])/100.
    assert 0<alpha<=1
    old_init=GlobalizedFront.__init__
    old_install=GlobalizedFront.install
    old_uninstall=GlobalizedFront.uninstall
    def init(self,*a,**kw):
        kw.update(relaxation=alpha,backtracks=2)
        return old_init(self,*a,**kw)
    def installed(self):
        result=old_install(self)
        dispatch=self.dispatch
        assert not hasattr(dispatch,'_z2061_reference')
        def reference(old,dt,sim,inj):
            if sim.frontAdvancing!='implicit' or sim.projMethod!='LS_continousfront' or sim.get_volumeControl() or inj.modelInjLine:
                raise ValueError('Needs implicit native moving front, no volume control, no injection line')
            if self.geometry.active is not None:raise RuntimeError('Reentrant initialization')
            self.geometry.establish(old,dt)
            with (out/'old_aperture_initialization.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(old_time_s=float(old.time),dt_s=float(dt),initial_width_sha256=hashlib.sha256(old.w.tobytes()).hexdigest(),
                    attempt=self.geometry.attempt['attempt'],predictor_accepted=False,minimum_extended_evaluations=2))+'\n')
            return copy.deepcopy(old)
        dispatch._z2061_reference=reference
        src=(self.output/'effective_dispatch.py').read_text('utf8')
        code=ast.unparse(front_tree(ast.parse(src)))+'\n'
        path=self.output/'effective_direct_front_dispatch.py';path.write_text(code,encoding='utf8')
        local={};exec(compile(code,str(path),'exec'),vars(dispatch),local)
        self._old_effective_code=self.effective_code
        self.effective_code=local['attempt_time_step'].__code__
        self.function.__code__=self.effective_code
        return result
    def uninstall(self):
        assert self.function.__code__ is self.effective_code
        self.function.__code__=self.effective_code=self._old_effective_code
        del self.dispatch._z2061_reference
        return old_uninstall(self)
    GlobalizedFront.__init__=init
    GlobalizedFront.install=installed
    GlobalizedFront.uninstall=uninstall
    settings=dict(alpha=alpha,backtracks=2,initial_iterate='exact old aperture',minimum_real_extended_calls=2,stagnant_exit_disabled=True,
                  native_moving_EHL_and_pressure_and_contact=True,old_state_never_accepted_as_new_solution=True)
    Path(str(out)+'_controls.json').write_text(json.dumps(settings,indent=2),'utf8')

