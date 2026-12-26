"""Initialize only the discrete pressure active set from a previous successful map.

All EHL calls, bound equations, Carter potential and pressure residual tests remain
native. The selected initial guess contains integer cell indices only. Pressure
and width arrays are always solved afresh. On an initial or failed map, initialize
with precisely the empty pressure set of the original method.
"""
import ast,copy,hashlib,inspect,json,sys,textwrap
from pathlib import Path
import numpy as np
import direct_front
def transform_pressure(original,output):
    source=textwrap.dedent(inspect.getsource(original))
    tree=ast.parse(source);before=copy.deepcopy(tree)
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='self.context' and isinstance(n.value,ast.Dict)]
    if len(nodes)!=1:raise ValueError('Expected unique initialization point')
    n=nodes[0]
    assert [k.value for k in n.value.keys]==['limited','last']
    saved=n.value.values[0]
    assert ast.unparse(saved)=='np.empty(0, dtype=int)'
    n.value.values[0]=ast.parse('_previous_limited(self, old, ids, bound)',mode='eval').body
    changed=copy.deepcopy(tree)
    n.value.values[0]=saved
    assert ast.dump(tree,include_attributes=False)==ast.dump(before,include_attributes=False)
    def previous(self,old,ids,bound):
        key=(float(old.time),float(bound['timeStep']))
        # Only successful, exact-supply maps at the same old clock and dt are eligible.
        candidates=[v for v in self.certificates.values() if v['old_time_s']==key[0] and v['dt_s']==key[1]]
        limited=np.intersect1d(np.array(candidates[-1]['limited_ids'],int),ids) if candidates else np.empty(0,int)
        with (output/'pressure_initialization.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(call=self.calls,old_time_s=key[0],dt_s=key[1],initial_active_ids=limited.tolist(),
                prior_certified_maps=len(candidates),any_returned_arrays_reused=False))+'\n')
        return limited
    path=output/'effective_pressure.py'
    path.write_text(ast.unparse(ast.fix_missing_locations(changed))+'\n',encoding='utf8')
    ns=original.__globals__.copy()
    ns['_previous_limited']=previous
    exec(compile(path.read_text('utf8'),str(path),'exec'),ns)
    return ns['solve']
def install(out,args):
    from ssd_v15 import repairs
    load=repairs.load
    def local(path,name):
        module=load(path,name)
        if path=='pressure_supply.py':
            assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()=='9b823ccd738b66e0117cc5d33a3e9fced8f0a1d3dd3f6b15378e300073c26fed'
            module.PressureSupply.solve=transform_pressure(module.PressureSupply.solve,out)
        return module
    repairs.load=local
    direct_front.install(out,args)

