"""Observe real native inner returns and actual assembled operators; never re-solve."""
from functools import wraps
from pathlib import Path
import copy,hashlib,importlib,json,time
import numpy as np
from scipy import sparse

def ah(a): return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def matrix_hash(a):
    h=hashlib.sha256(str((a.shape,str(a.dtype))).encode())
    if sparse.issparse(a):
        h.update(a.format.encode())
        for v in (a.data,a.indices,a.indptr):h.update(ah(v).encode())
    else:h.update(ah(a).encode())
    return h.hexdigest()
def jwrite(p,x):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def freeze_tree(value,arrays):
    if isinstance(value,np.ndarray):
        a=np.array(value,copy=True);k='a'+str(len(arrays));arrays[k]=a
        return dict(kind='array',key=k,dtype=a.dtype.str,shape=list(a.shape),sha256_bytes=ah(a))
    if isinstance(value,np.generic):return freeze_tree(value.item(),arrays)
    if isinstance(value,float):return dict(kind='float',hex=value.hex())
    if value is None or isinstance(value,(bool,int,str)):return dict(kind='literal',value=value)
    if isinstance(value,(list,tuple)):
        return dict(kind='tuple' if isinstance(value,tuple) else 'list',items=[freeze_tree(x,arrays) for x in value])
    if isinstance(value,dict):
        return dict(kind='dict',items=[[freeze_tree(k,arrays),freeze_tree(v,arrays)] for k,v in value.items()])
    raise TypeError('Unsupported real return field '+type(value).__name__)
def save_tree(prefix,value):
    arrays={};schema=freeze_tree(value,arrays)
    with prefix.with_suffix('.npz.tmp').open('wb') as f:np.savez(f,**arrays)
    prefix.with_suffix('.npz.tmp').replace(prefix.with_suffix('.npz'))
    jwrite(prefix.with_name(prefix.name+'_schema.json'),schema)
    return dict(path=str(prefix.with_suffix('.npz')),schema_path=str(prefix.with_name(prefix.name+'_schema.json')),
                sha256=hashlib.sha256(prefix.with_suffix('.npz').read_bytes()).hexdigest(),array_count=len(arrays))
def source_hash(old):
    h=hashlib.sha256(repr(old.time).encode())
    for k,v in sorted(vars(old).items()):
        if isinstance(v,np.ndarray):h.update(k.encode());h.update(ah(v).encode())
    return h.hexdigest()

class FirstLimitedFailureCaptured(RuntimeError):
    """Explicit observation budget, raised only AFTER an original failed tuple is archived."""

class PassiveInnerCapture:
    def __init__(self,output,supply,max_matrix_bytes=300_000_000,stop_after_first_limited_failure=False,geometry=None):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.supply=supply;self.max_matrix_bytes=max_matrix_bytes
        self.bindings=[];self.active=None;self.sequence=0;self.direct_calls=0
        self.errors=[];self.first_failed_saved=False;self.closed=False
        self.stop_after_first_limited_failure=bool(stop_after_first_limited_failure)
        self.diagnostic_budget_stop=False
        self.geometry=geometry
    def safe(self,fn,*args):
        try:return fn(*args)
        except Exception as e:self.errors.append(type(e).__name__+': '+str(e));return None
    def event(self,row):
        with (self.output/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def install(self,direct_cls=None,norm_modules=None):
        owner=self
        original=self.supply.solve
        @wraps(original)
        def observe_supply(function,args,kwargs,bound):
            @wraps(function)
            def inner(*a,**kw):
                owner.sequence+=1;n=owner.sequence;previous=owner.active
                ctx=owner.supply.context
                state=dict(sequence=n,supply_call=owner.supply.calls,
                    limited_before=np.array(ctx['limited'],copy=True) if ctx else np.array([],int),
                    old_time=float(bound['Fr_lstTmStp'].time),dt=float(bound['timeStep']),
                    old_hash=source_hash(bound['Fr_lstTmStp']),last=None,norms=[],assembly_calls=0)
                state['geometry_artifact']=owner.safe(owner.geometry_snapshot,n,bound)
                owner.active=state;result=None;error=None;started=time.perf_counter()
                try:
                    result=function(*a,**kw)
                    return result
                except BaseException as e:error=e;raise
                finally:
                    saved=owner.safe(owner.finish_inner,state,result,error,bound,time.perf_counter()-started)
                    owner.active=previous
                    if (owner.stop_after_first_limited_failure and error is None and saved is not None
                        and saved['complete_failed_limited_capture'] and not owner.errors):
                        owner.diagnostic_budget_stop=True
                        raise FirstLimitedFailureCaptured('Original constrained inner failed tuple and last actual A/b/F archived; diagnostic budget reached, no native completion status')
            return original(inner,args,kwargs,bound)
        self.supply.solve=observe_supply
        self.bindings.append((self.supply,'solve',original,observe_supply))
        if direct_cls is None:
            direct_cls=importlib.import_module('pyfrac.linear_solvers.linear_direct_solver').Direct_linear_solver
        original_direct=direct_cls.solve
        @wraps(original_direct)
        def direct(linear,x,inter,*args,**kwargs):
            if owner.active is None:return original_direct(linear,x,inter,*args,**kwargs)
            state=owner.active;prior=linear.sys_func
            state['actual_linear_solver_identity']=id(linear)
            @wraps(prior)
            def system(solk,it,*given,**named):
                # Snapshot only tiny pre-call inputs; the original receives every same object.
                pre_x=np.array(solk,copy=True)
                pre_below=None;pre_below_kind='unavailable'
                try:
                    if it[1] is None:pre_below_kind='none'
                    else:
                        v=np.array(it[1],copy=True)
                        if v.dtype.hasobject:raise TypeError('Object below-marker array not supported')
                        pre_below=v;pre_below_kind='array'
                except Exception as e:owner.errors.append('Before-marker capture: '+str(e))
                result=prior(solk,it,*given,**named)
                state['assembly_calls']+=1
                state['last']=None
                def capture():
                    A,b=result[:2]
                    if not (sparse.issparse(A) or isinstance(A,np.ndarray)):raise TypeError('Unknown actual A type')
                    nbytes=A.data.nbytes+A.indices.nbytes+A.indptr.nbytes if sparse.issparse(A) else A.nbytes
                    if nbytes>owner.max_matrix_bytes:raise ValueError('Actual matrix exceeds declared capture budget')
                    context=owner.supply.context;last=context.get('last') if context else None
                    if last is None:raise ValueError('Actual supply F unavailable at this original assembly')
                    system_args,F,guess=last
                    if len(given)<17 or len(system_args)<17 or system_args[5] is not given[5] or not np.array_equal(guess,pre_x):
                        raise ValueError('Actual F does not match this sys_func input')
                    small=dict(assembly_input=pre_x,b=np.array(b,copy=True),
                        ids=np.array(system_args[0],copy=True),free=np.array(system_args[1],copy=True),
                        tips=np.array(system_args[2],copy=True),imposed=np.array(system_args[3],copy=True),
                        bound=np.array(system_args[4],copy=True),active=np.array(system_args[15],copy=True),
                        old_width=np.array(system_args[5].w,copy=True),old_pressure=np.array(system_args[5].pFluid,copy=True),
                        old_width_history=np.array(system_args[5].wHist,copy=True),
                        sigma=np.array(system_args[7].SigmaO,copy=True),Q=np.array(system_args[10],copy=True),
                        leakoff=np.array(system_args[14],copy=True),local_neighbors=np.array(system_args[16],copy=True),
                        limited=np.array(context['limited'],copy=True),
                        dt=np.asarray(system_args[9]),old_time=np.asarray(system_args[5].time))
                    small['below_before_kind']=np.asarray(pre_below_kind)
                    if pre_below is not None:small['below_before']=pre_below
                    # Retain actual result objects; original np.linalg.solve never reassembles.
                    state['last']=dict(A=A,F=F,b_original=b,small=small,indices=copy.deepcopy(result[3]),
                        original_A_sha256=matrix_hash(A),original_F_sha256=matrix_hash(F),original_b_sha256=ah(b),
                        linear_return=None,
                        assembly_ordinal=state['assembly_calls'])
                owner.safe(capture)
                return result
            linear.sys_func=system;owner.direct_calls+=1
            try:
                result=original_direct(linear,x,inter,*args,**kwargs)
                if state.get('last') is not None:
                    state['last']['linear_return']=np.array(result,copy=True)
                return result
            finally:
                if linear.sys_func is system:linear.sys_func=prior
                else:owner.errors.append('Foreign sys_func binding; original execution not masked')
        direct_cls.solve=direct
        self.bindings.append((direct_cls,'solve',original_direct,direct))
        if norm_modules is None:
            norm_modules=[importlib.import_module('pyfrac.non_linear_solvers.anderson'),
                          importlib.import_module('pyfrac.non_linear_solvers.picard_newton')]
        for mod in norm_modules:
            orig=mod.check_covergance
            def make(original_check):
                @wraps(original_check)
                def check(*a,**kw):
                    result=original_check(*a,**kw)
                    if owner.active is not None:
                        state=owner.active
                        def capture():
                            state['norms'].append(dict(sequence=len(state['norms'])+1,
                                converged=bool(result[0]),norm=float(result[1]) if np.isfinite(result[1]) else None,
                                original_tolerance=float(a[3]) if len(a)>3 else None))
                            state['last_convergence_inputs']=[np.array(a[0],copy=True),np.array(a[1],copy=True)]
                            state['last_convergence_result']=result
                        owner.safe(capture)
                    return result
                return check
            wrapped=make(orig);mod.check_covergance=wrapped;self.bindings.append((mod,'check_covergance',orig,wrapped))
        return self
    def geometry_snapshot(self,n,bound):
        if self.geometry is None:return None
        g=self.geometry;active=g.active
        data=dict(attempt=g.attempt,active_geometry=active)
        if active is not None and active.get('phase')=='extended':
            data.update(inversion_phi=g.inversion,true_phi=g.newphi,true_front=g.newfront)
        keys=('EltTip','partlyFilledTip','FillFrac','EltCrack','InCrack','LkOff','wTip','timeStep','Qin','Vel','corr_ribbon','stagnant_tip','inj_same_footprint')
        data['actual_native_inputs']={k:bound[k] for k in keys if k in bound}
        return save_tree(self.output/('inner_%04d_geometry'%n),data)
    def save_matrix(self,slot,state):
        last=state.get('last')
        if last is None:return None
        base=self.output/'matrices'/slot;base.mkdir(parents=True,exist_ok=True)
        A,F=last['A'],last['F'];small=dict(last['small'])
        if (matrix_hash(A)!=last['original_A_sha256'] or matrix_hash(F)!=last['original_F_sha256']
            or ah(last['b_original'])!=last['original_b_sha256']):
            raise ValueError('Original retained A/b/F was mutated after sys_func returned; no valid archive claimed')
        if sparse.issparse(A):
            sparse.save_npz(base/'A_sparse.npz',A);kind='sparse'
        else:
            with (base/'A.npy').open('wb') as f:np.save(f,A,allow_pickle=False)
            kind='dense'
        sparse.save_npz(base/'F.npz',F)
        if last['linear_return'] is not None:
            small['linear_return']=last['linear_return']
            small['last_linearized_residual_at_return']=A@last['linear_return']-small['b']
        small['last_linearized_residual_at_assembly_input']=A@small['assembly_input']-small['b']
        if state.get('last_convergence_inputs') is not None:
            small['original_check_current']=state['last_convergence_inputs'][0]
            small['original_check_previous']=state['last_convergence_inputs'][1]
        np.savez(base/'vectors.npz',**small)
        index_artifact=save_tree(base/'returned_indices',last['indices'])
        meta=dict(inner_sequence=state['sequence'],supply_call=state['supply_call'],
            old_time_s=state['old_time'],dt_s=state['dt'],assembly_ordinal=last['assembly_ordinal'],
            A_kind=kind,A_shape=list(A.shape),F_shape=list(F.shape),
            A_origin='actual original sys_func returned object, retained until inner return',
            F_origin='actual DirectAssemblyObserver context.last for same original sys_func',
            no_reassembly=True,no_added_linear_solve=True,
            original_non_linear_check=state['norms'][-1] if state['norms'] else None,
            original_returned_indices=index_artifact,
            original_A_b_F_unchanged_since_sys_func_return=True,
            original_A_sha256=last['original_A_sha256'],original_F_sha256=last['original_F_sha256'],original_b_sha256=last['original_b_sha256'],
            warning='A@x-b is the last linearized-system residual, not the original nonlinear convergence test.')
        names=['A_sparse.npz' if kind=='sparse' else 'A.npy','F.npz','vectors.npz']
        meta['files_sha256']={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
        jwrite(base/'capture.json',meta);return str(base/'capture.json')
    def finish_inner(self,state,result,error,bound,wall):
        prefix=self.output/('inner_%04d'%state['sequence'])
        artifact=save_tree(prefix,result)
        finite=bool(error is None and isinstance(result,tuple) and len(result)>=2 and
                    np.ndim(result[0])==1 and np.all(np.isfinite(result[0])) and np.all(np.isfinite(result[1])))
        slots={}
        slots['latest']=self.save_matrix('latest',state)
        if not finite:
            slots['last_failed']=self.save_matrix('last_failed',state)
            if not self.first_failed_saved:
                slots['first_failed']=self.save_matrix('first_failed',state);self.first_failed_saved=True
        norm_path=prefix.with_name(prefix.name+'_nonlinear_checks.json')
        jwrite(norm_path,state['norms'])
        row=dict(inner_sequence=state['sequence'],supply_call=state['supply_call'],
            limited_before=state['limited_before'].tolist(),old_time_s=state['old_time'],dt_s=state['dt'],
            finite_native_return=finite,original_exception=None if error is None else type(error).__name__,
            original_tuple=artifact,actual_matrix_slots=slots,original_system_calls=state['assembly_calls'],
            geometry_artifact=state['geometry_artifact'],
            original_convergence_checks=len(state['norms']),original_norms_file=str(norm_path),
            source_arrays_unchanged=source_hash(bound['Fr_lstTmStp'])==state['old_hash'],
            original_inner_wall_s_including_small_observation=wall,returned_original_result_object=True,
            extra_EHL_calls=0,extra_assembly_calls=0,extra_linear_solves=0,
            numerical_fields_modified=False,
            complete_failed_limited_capture=bool(error is None and not finite and len(state['limited_before']) and slots.get('last_failed') and source_hash(bound['Fr_lstTmStp'])==state['old_hash']))
        self.event(row)
        return row
    def close(self):
        if self.closed:return
        for obj,name,original,installed in reversed(self.bindings):
            if getattr(obj,name) is not installed:raise RuntimeError('Foreign observer hook '+name)
            setattr(obj,name,original)
        self.closed=True
        jwrite(self.output/'report.json',dict(inner_calls=self.sequence,direct_calls=self.direct_calls,
            original_call_return_objects_preserved=True,extra_EHL_calls=0,extra_assembly_calls=0,
            extra_linear_solves=0,numerical_fields_modified=False,hooks_restored=True,
            errors=self.errors,complete_capture=not self.errors,
            diagnostic_budget_stop=self.diagnostic_budget_stop,
            budget_exception_is_not_native_status=True,
            matrix_retention='latest + first failed + last failed; no first-N omission of the final failure',
            every_original_return_tuple_saved=True if not self.errors else None))

