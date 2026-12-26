"""Initialize only the discrete pressure active set from a previous successful map.

All EHL calls, bound equations, Carter potential and pressure residual tests remain
native. The selected initial guess contains integer cell indices only. Pressure
and width arrays are always solved afresh. A new step starts from the exact previous accepted pressure-set certificate
when matched by time, width and pressure. Otherwise use the original empty set.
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
        h=lambda field:hashlib.sha256(np.asarray(field).tobytes()).hexdigest()
        old_key=(round(key[0],9),h(old.w),h(old.pFluid))
        prior=self.certificates.get(old_key)
        source='current_step_certificate' if candidates else ('exact_previous_accepted_certificate' if prior else 'empty')
        cert=candidates[-1] if candidates else prior
        limited=np.intersect1d(np.array(cert['limited_ids'],int),ids) if cert else np.empty(0,int)
        with (output/'pressure_initialization.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(call=self.calls,old_time_s=key[0],dt_s=key[1],initial_active_ids=limited.tolist(),
                prior_certified_maps=len(candidates),initial_source=source,old_key=old_key,any_returned_arrays_reused=False))+'\n')
        return limited
    path=output/'effective_pressure.py'
    path.write_text(ast.unparse(ast.fix_missing_locations(changed))+'\n',encoding='utf8')
    ns=original.__globals__.copy()
    ns['_previous_limited']=previous
    exec(compile(path.read_text('utf8'),str(path),'exec'),ns)
    return ns['solve']
