"""Passive copies of actual native EHL calls. Never reassemble or change results."""
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse


def arrays_hash(obj):
    h=hashlib.sha256()
    for key,value in sorted(vars(obj).items()):
        if isinstance(value,np.ndarray):
            h.update(key.encode());h.update(str(value.dtype).encode())
            h.update(str(value.shape).encode());h.update(value.tobytes())
    h.update(repr(obj.time).encode())
    return h.hexdigest()


class FieldCapture:
    def __init__(self,base,supply,wet,output,limit=16):
        self.namespace=base.installed.__globals__;self.supply=supply;self.wet=wet
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.limit=limit;self.count=0;self.tractions=0;self.bindings=[]
        self.mobility=None

    def install(self):
        owner=self
        common=importlib.import_module('pyfrac.systems.make_sys_common_fun')
        original_operator=common.finiteDiff_operator_laminar
        @wraps(original_operator)
        def operator(*args,**kwargs):
            result=original_operator(*args,**kwargs)
            owner.mobility=np.array(args[0],copy=True)
            return result
        common.finiteDiff_operator_laminar=operator
        self.bindings.append((common,'finiteDiff_operator_laminar',original_operator,operator))
        original_picard=self.namespace['Picard_Newton']
        def observed(call,linear,guess,typ,inter,sim,*args):
            owner.count+=1
            if owner.count>owner.limit:
                return call()
            start_hash=arrays_hash(args[5]);saved={};calls=0
            original_system=linear.sys_func
            @wraps(original_system)
            def system(x,it,*a,**kw):
                nonlocal calls
                result=original_system(x,it,*a,**kw);calls+=1
                # These are the matrices actually consumed by the linear solver.
                saved.update(A=result[0],b=result[1],assembly_input=np.array(x,copy=True),
                             below_before=np.array(it[1],copy=True),
                             mobility=np.array(owner.mobility,copy=True))
                residual=result[0]@x-result[1]
                maximum=int(np.argmax(np.abs(residual)))
                row={'ehl_call':owner.count,'assembly_call':calls,'max_nonlinear_residual_m':float(np.abs(residual).max()),
                     'max_cell':int(a[0][maximum]),'evaluated_at':'actual assembly input; current original interItr branch',
                     'target6545_residual_m':float(residual[np.flatnonzero(a[0]==6545)[0]]) if 6545 in a[0] else None}
                with (owner.output/'nonlinear_residuals.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                return result
            linear.sys_func=system
            try:
                result=call()
            finally:
                assert linear.sys_func is system
                linear.sys_func=original_system
            assert arrays_hash(args[5])==start_hash,'Passive capture detected source mutation'
            owner.save(args,result[0],guess,typ,saved,calls,sim,start_hash)
            return result
        @wraps(original_picard)
        def picard(residual,linear,guess,typ,inter,sim,*args,**kwargs):
            return observed(lambda:original_picard(residual,linear,guess,typ,inter,sim,*args,**kwargs),linear,guess,typ,inter,sim,*args)
        self.namespace['Picard_Newton']=picard
        self.picard_original=original_picard;self.picard_installed=picard
        original_anderson=self.namespace['Anderson']
        @wraps(original_anderson)
        def anderson(linear,guess,inter,sim,*args,**kwargs):
            return observed(lambda:original_anderson(linear,guess,inter,sim,*args,**kwargs),linear,guess,guess,inter,sim,*args)
        self.namespace['Anderson']=anderson
        self.anderson_original=original_anderson;self.anderson_installed=anderson
        original_traction=self.namespace['_b106_traction_reopen']
        @wraps(original_traction)
        def traction(*args,**kwargs):
            result=original_traction(*args,**kwargs)
            owner.tractions+=1
            if owner.tractions<=owner.limit:
                C,w,ids,free,contact,p,mat,boundary,t,dt,iteration=args
                rows=np.unique(np.asarray(contact,int))
                elastic=(C[np.ix_(rows,ids)]@w[ids])+mat.SigmaO[rows]
                np.savez_compressed(owner.output/f'traction_{owner.tractions:03d}.npz',
                    w=w,p=p,ids=ids,free=free,contact=contact,released=result,
                    contact_elastic_pressure=elastic,old_time=t,dt=dt,iteration=iteration)
            return result
        self.namespace['_b106_traction_reopen']=traction
        self.traction_original=original_traction;self.traction_installed=traction
        return self

    def save(self,args,sol,guess,typ,saved,calls,sim,source_hash):
        if not saved:return
        ids,free,tips,imposed,bound,old,fluid,mat=args[:8]
        active=args[15]
        prefix=self.output/f'picard_{self.count:03d}'
        A=saved.pop('A');b=np.array(saved.pop('b'),copy=True)
        # Preserve actual nonlinear inputs/outputs; do not retain large dense A/C.
        payload=dict(saved,solution=sol,initial_guess=guess,typ_value=typ,b=b,
            ids=ids,free=free,tips=tips,imposed=imposed,bound=bound,active=active,
            old_width=old.w,old_pressure=old.pFluid,old_width_history=old.wHist,
            sigma=mat.SigmaO,dt=args[9],Q=args[10],leakoff=args[14],
            minimum_width=mat.wc,element_area=old.mesh.EltArea,old_time=old.time)
        np.savez_compressed(str(prefix)+'.npz',**payload)
        finite=bool(np.isfinite(sol).all())
        residual=A@sol-b if finite else None
        row={'sequence':self.count,'native_system_calls':calls,'source_array_hash':source_hash,
             'source_unchanged':arrays_hash(old)==source_hash,'returned_finite':finite,
             'old_time_s':float(old.time),'dt_s':float(args[9]),'free_count':len(free),
             'contact_ids':np.asarray(active,int).tolist(),'toleranceEHL':float(sim.toleranceEHL),
             'relaxation_factor':float(sim.relaxation_factor),
             'linearized_residual_max_m':float(np.abs(residual).max()) if finite else None,
             'note':'actual native linearization only; no added nonlinear or EHL solve',
             'numerical_calls_added':0,'numerical_output_modified':False}
        with (self.output/'picard.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')

    def uninstall(self):
        assert self.namespace['Picard_Newton'] is self.picard_installed
        assert self.namespace['_b106_traction_reopen'] is self.traction_installed
        assert self.namespace['Anderson'] is self.anderson_installed
        self.namespace['Picard_Newton']=self.picard_original
        self.namespace['_b106_traction_reopen']=self.traction_original
        self.namespace['Anderson']=self.anderson_original
        for module,name,original,installed in reversed(self.bindings):
            assert getattr(module,name) is installed
            setattr(module,name,original)
