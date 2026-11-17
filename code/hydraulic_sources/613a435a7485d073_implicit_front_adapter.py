"""Experimental native implicit coupling with a fixed accepted true contour.

Native outer loop, asymptotic inversion, EHL, dt and stopping checks remain.
Reconstruction and the meaning of stored geometry distance are changed.
The final closed list remains the actual EHL active set; the legacy post-EHL
closed-ribbon heuristic is observed without appending unsolved tip cells.
No Controller/attempt_time_step alias is installed or edited by this adapter.
"""
from __future__ import annotations
import ast
import copy
from functools import wraps
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from types import CodeType,FunctionType
import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize

SOURCE_DEPENDENCIES=('incremental_edge_front.py','incremental_front_contract.py')
EXPECTED={'extended':'afb1f9adc52559c257c887edc65eb721921b7777997da67bb6246400bbc31855',
          'same':'164ce4cb7a7be6779784463ea63652ce5414053909aec279def5753f958ad39d',
          'dispatch':'40dcb6fe30ea349089855a52d78d56a039a0e2545378ee7466abb604ec260e47'}


def local(name):
    path=Path(__file__).with_name(name+'.py').resolve()
    if name in sys.modules:
        module=sys.modules[name]
        if Path(module.__file__).resolve()!=path:raise RuntimeError('Foreign dependency '+name)
        return module
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    try:spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(name) is module:del sys.modules[name]
        raise
    return module


edge=local('incremental_edge_front')
contract=local('incremental_front_contract')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(v):
    if isinstance(v,np.ndarray):return encode(v.tolist())
    if isinstance(v,np.generic):return encode(v.item())
    if isinstance(v,dict):return {str(k):encode(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [encode(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return {'finite':False,'representation':repr(v)}
    if v is None or isinstance(v,(str,int,float,bool)):return v
    raise TypeError(type(v).__name__)


def identity(old):
    h=hashlib.sha256()
    h.update(repr(float(old.time)).encode())
    for name in ('Ffront','EltTip','EltChannel','EltRibbon','EltCrack','w','closed','sgndDist','v','wHist','Tarrival','TarrvlZrVrtx'):
        a=np.asarray(getattr(old,name));h.update(str((name,a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def canonical(old):
    result=copy.deepcopy(old)
    pieces=list(polygonize([LineString(s.reshape(2,2)) for s in old.Ffront]))
    if len(pieces)!=1 or not pieces[0].is_valid or pieces[0].interiors:raise edge.UnsupportedGeometry('Accepted front is not one valid simple cycle')
    edge.verify_all_segments_consumed(old.Ffront,pieces[0])
    result.sgndDist=edge.true_sdf(pieces[0],old.mesh.CenterCoor)
    if np.any(result.sgndDist[old.EltRibbon]>=0):raise edge.UnsupportedGeometry('Accepted ribbon not inside actual contour')
    return result


def valid_dt(dt,old):
    if dt is None or isinstance(dt,bool):raise ValueError('Implicit dt must be explicitly provided, finite and positive')
    dt=float(dt)
    if not math.isfinite(dt) or dt<=0 or not math.isfinite(float(old.time)+dt) or float(old.time)+dt<=float(old.time):
        raise ValueError('Implicit dt must be explicitly provided, finite and positive')
    return dt


def ribbon_baseline(module,old,region):
    pos=np.setdiff1d(region,old.EltChannel);neg=np.setdiff1d(region,pos)
    seeds=old.sgndDist[old.EltRibbon]
    fm=module.fmm(old.mesh)
    fm.solveFMM((seeds,old.EltRibbon),np.unique(np.r_[pos,old.EltRibbon]),old.mesh)
    inward=np.unique(np.r_[neg,old.EltRibbon])
    fm.solveFMM((-seeds,old.EltRibbon),inward,old.mesh)
    phi=fm.LS;phi[inward]=-phi[inward]
    return phi


def transform_extended(source):
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='injection_extended_footprint')
    original=copy.deepcopy(function)
    negative='sgndDist_k[EltsTipNew[Vel_k < 0]] = Fr_lstTmStp.sgndDist[EltsTipNew[Vel_k < 0]]'
    closed_append='Fr_kplus1.closed = np.append(Fr_kplus1.closed, tip_neg_rib)'
    counts={'negative_phi_overwrite_replaced':0,'before_ehl_observer':0,'post_ehl_closed_append_replaced':0}
    class Transform(ast.NodeTransformer):
        def visit_Assign(self,node):
            if ast.unparse(node)==negative:
                counts['negative_phi_overwrite_replaced']+=1
                return ast.parse('_implicit_observe_geometry_velocity(Fr_lstTmStp,sgndDist_k,EltsTipNew,Vel_k,timeStep)').body[0]
            if ast.unparse(node)==closed_append:
                counts['post_ehl_closed_append_replaced']+=1
                return ast.parse('_implicit_observe_post_ehl_closed(Fr_kplus1,data[1],tip_neg_rib,w_n_plus1,pf_n_plus1,EltsTipNew,corr_ribbon,partlyFilledTip)').body[0]
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='solve_width_pressure':
                counts['before_ehl_observer']+=1
                return ast.parse('_implicit_observe_ehl(Fr_lstTmStp,EltsTipNew,Vel_k,stagnant,FillFrac_k,wTip,timeStep)').body+[node]
            return self.generic_visit(node)
    function=Transform().visit(function)
    if any(v!=1 for v in counts.values()):raise ValueError('Pinned implicit AST changed')
    for name in ('toughness_direction_loop','reconstruct_front_continuous','Integral_over_cell','solve_width_pressure','UpdateListsFromContinuousFrontRec'):
        calls=lambda f:[ast.dump(n,include_attributes=False) for n in ast.walk(f) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
        if calls(original)!=calls(function):raise ValueError('Original call changed: '+name)
    return ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),counts


class ImplicitFrontAdapter:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.bindings=[];self.attempt=None;self.active=None;self.previous=None;self.counter=0
        self.evidence={'installed':False,'mode':'native_implicit_fixed_accepted_geometry','pde_validated':False,
          'native_outer_loop_and_stopping_unchanged':True,'controller_guard_scheduler_untouched':True,
          'native_ribbon_inversion_and_irreversibility_clamp_retained':True,
          'post_ehl_closed_append_disabled':True,'closed_state_from_actual_ehl_active_set':True,
          'spatial_interpolation_changed':True,'source_sha256':digest(__file__),
          'dependency_sha256':{n:digest(Path(__file__).with_name(n)) for n in SOURCE_DEPENDENCIES}}

    def write(self,name,value):
        (self.output/name).write_text(json.dumps(encode(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')

    def record(self,row):
        with (self.output/'iterations.jsonl').open('a',encoding='utf-8') as out:out.write(json.dumps(encode(row),allow_nan=False)+'\n')

    def establish(self,previous,dt):
        dt=valid_dt(dt,previous)
        self.counter+=1
        accepted=canonical(previous)
        self.attempt={'attempt':self.counter,'accepted_identity':identity(previous),'time_s':float(previous.time),'dt_s':dt,'outer_iteration':0}
        return accepted

    def reference(self,previous,dt):
        dt=valid_dt(dt,previous)
        if self.attempt is None:raise RuntimeError('Implicit extended trial without same-footprint accepted reference')
        if identity(previous)!=self.attempt['accepted_identity'] or dt!=self.attempt['dt_s']:
            raise RuntimeError('Implicit outer iteration changed its fixed accepted reference or dt')
        return canonical(previous)

    def geometry_velocity(self,previous,phi,ids,vel,dt):
        expected=-(np.asarray(phi)[ids]-previous.sgndDist[ids])/dt
        if not np.array_equal(expected,vel):raise RuntimeError('Implicit geometric secant mismatch')
        self.active['velocity']={'alltip':np.asarray(ids).copy(),'actual_secant_m_s':np.asarray(vel).copy(),
            'negative_count':int(np.count_nonzero(np.asarray(vel)<0)),'geometry_not_rewritten':True}

    def observe_ehl(self,previous,ids,vel,stagnant,fill,tipwidth,dt):
        self.active['ehl']={'entered':True,'alltip':np.asarray(ids).copy(),'applied_velocity_m_s':np.asarray(vel).copy(),
            'stagnant':np.asarray(stagnant).copy(),'fill':np.asarray(fill).copy(),'imposed_tip_width_m':np.asarray(tipwidth).copy(),'dt_s':dt}

    def observe_post_ehl_closed(self,result,ehl_closed,would_append,ehl_w,ehl_p,alltip,corr_ribbon,partial_indices):
        """Read-only: do not manufacture a new contact active set after EHL."""
        if self.active is None:raise RuntimeError('Post-EHL closure observation outside active implicit trial')
        if not np.array_equal(result.closed,ehl_closed):raise RuntimeError('Closed state differs from actual EHL active set')
        if not np.array_equal(result.w,ehl_w) or not np.array_equal(result.pFluid,ehl_p):
            raise RuntimeError('Post-EHL returned width/pressure differs from solved state')
        tip=np.asarray(result.EltTip);alltip=np.asarray(alltip);corr=np.asarray(corr_ribbon)
        if len(corr)!=len(alltip) or not np.array_equal(alltip[partial_indices],tip):
            raise RuntimeError('Post-EHL tip correspondence order differs')
        would=np.asarray(would_append,dtype=int)
        aligned_corr=corr[partial_indices]
        aligned_would=tip[np.isin(aligned_corr,ehl_closed)&~np.isin(tip,ehl_closed)]
        self.active['post_ehl_closed']={
            'closed_from_ehl':np.asarray(ehl_closed).copy(),
            'legacy_would_append':would.copy(),
            'legacy_would_append_width_m':np.asarray(result.w)[would].copy(),
            'legacy_would_append_fluid_pressure_Pa':np.asarray(result.pFluid)[would].copy(),
            'partial_order_aligned_would_append':aligned_would.copy(),
            'partial_order_aligned_ribbon_ids':aligned_corr.copy(),
            'legacy_partial_order_matches_alltip_prefix':bool(np.array_equal(corr[:len(tip)],aligned_corr)),
            'closed_unchanged_from_ehl':True,'width_pressure_unchanged_from_ehl':True,
            'heuristic_appended_count':0,'solved_contact_state_modified':False}

    def reconstruct(self,phi,annular,ribbon,channel,mesh,recompute,lstTmStp_EltCrack0=None,oldfront=None):
        if self.active is None or self.previous is None:raise RuntimeError('Implicit reconstruction outside active trial')
        old=self.previous
        if self.active['reconstruction_count']!=0:raise edge.UnsupportedGeometry('Repeated reconstruction/band expansion unsupported')
        self.active['reconstruction_count']+=1
        if mesh is not old.mesh or not np.array_equal(oldfront,old.Ffront) or not np.array_equal(ribbon,old.EltRibbon) or not np.array_equal(channel,old.EltChannel):
            raise RuntimeError('Implicit reconstruction reference differs')
        if recompute:raise edge.UnsupportedGeometry('Post-coalescence reconstruction unsupported')
        # The native toughness loop's final ribbon values are its exact FMM
        # seeds. Use those values to reproduce its full trial evaluation band.
        seeds=np.asarray(phi)[old.EltRibbon]
        region=self.level_utils.get_front_region(old.mesh,old.EltRibbon,seeds)
        expected_annular=region[np.where(np.asarray(phi)[region]>=-old.mesh.cellDiag)[0]]
        if not np.array_equal(annular,expected_annular):raise RuntimeError('Implicit trial FMM band differs from its inversion seeds')
        base=ribbon_baseline(self.extended,old,region)
        finite=np.isfinite(phi)&np.isfinite(base)
        delta=np.full_like(base,np.nan);delta[finite]=np.asarray(phi)[finite]-base[finite]
        # Native inversion enforces non-recession at the fixed ribbon seeds.
        # Two floating-point FMM solves can differ by a few ULPs elsewhere;
        # retain every increment unchanged and report that signed roundoff.
        numerical_bound=32*np.finfo(float).eps*max(1.,old.mesh.cellDiag,float(np.max(abs(old.sgndDist[region]))))
        self.active['fmm_increment']={'minimum_m':float(delta[finite].min()),'maximum_m':float(delta[finite].max()),
            'positive_count':int(np.count_nonzero(delta[finite]>0)),'machine_precision_sign_bound_m':numerical_bound,'increments_modified':False}
        if np.any(seeds>old.sgndDist[old.EltRibbon]) or np.any(delta[finite]>numerical_bound):
            raise edge.UnsupportedGeometry('Positive implicit FMM increment against fixed accepted reference: '+repr(self.active['fmm_increment']))
        raw=edge.reconstruct_from_increment(old,delta)
        result=contract.derive_native_fields(old,raw)
        if np.setdiff1d(result['EltsTipNew'],region).size:raise edge.UnsupportedGeometry('New implicit cells outside inversion band')
        self.inversion=np.asarray(phi).copy();self.newphi=result['phi'].copy();self.newfront=result['Ffront'].copy()
        self.active.update(geometry=raw['diagnostics'],geometry_contract=result['diagnostics'],
            inversion_ribbon={'ids':old.EltRibbon.copy(),'inverted_distance_m':-seeds.copy(),
                'implicit_backward_secant_m_s':-(seeds-old.sgndDist[old.EltRibbon])/self.active['dt_s'],
                'reconstructed_true_distance_m':-self.newphi[old.EltRibbon],
                'true_minus_inversion_phi_m':self.newphi[old.EltRibbon]-seeds})
        return contract.as_reconstruction_tuple(result)

    def install(self):
        self.extended=importlib.import_module('pyfrac.time_step.ts_implicit_front.inj_extended_footprint')
        same=importlib.import_module('pyfrac.time_step.ts_implicit_front.inj_same_footprint')
        dispatch=importlib.import_module('pyfrac.time_step.ts_solution')
        self.level_utils=importlib.import_module('pyfrac.level_set.level_set_utils')
        for name,module in (('extended',self.extended),('same',same),('dispatch',dispatch)):
            if digest(module.__file__)!=EXPECTED[name]:raise RuntimeError('Pinned source changed: '+name)
        extended0=self.extended.injection_extended_footprint;same0=same.injection_same_footprint
        if dispatch.injection_extended_footprint is not extended0 or dispatch.injection_same_footprint is not same0:raise RuntimeError('Foreign implicit aliases')
        for name in ('_implicit_observe_geometry_velocity','_implicit_observe_ehl','_implicit_observe_post_ehl_closed'):
            if name in self.extended.__dict__:raise RuntimeError('Occupied implicit helper')
        tree,changes=transform_extended(Path(self.extended.__file__).read_text(encoding='utf-8'))
        path=self.output/'effective_extended.py';path.write_text(ast.unparse(tree)+'\n',encoding='utf-8')
        code=next(c for c in compile(path.read_text(encoding='utf-8'),str(path),'exec',dont_inherit=True).co_consts if isinstance(c,CodeType) and c.co_name==extended0.__name__)
        effective=FunctionType(code,self.extended.__dict__,extended0.__name__,extended0.__defaults__,extended0.__closure__)
        effective.__kwdefaults__=extended0.__kwdefaults__

        @wraps(same0)
        def same_wrapped(*args,**kwargs):
            if self.active is not None:raise RuntimeError('Reentrant implicit same-footprint call')
            old=args[0] if args else kwargs['Fr_lstTmStp'];dt=args[3] if len(args)>3 else kwargs['timeStep']
            sim=args[8] if len(args)>8 else kwargs['sim_properties']
            if sim.frontAdvancing!='implicit' or sim.projMethod!='LS_continousfront':raise ValueError('Native continuous implicit mode required')
            accepted=self.establish(old,dt)
            changed=list(args);changed_kwargs=dict(kwargs)
            if changed:changed[0]=accepted
            else:changed_kwargs['Fr_lstTmStp']=accepted
            result=same0(*changed,**changed_kwargs)
            self.record({**self.attempt,'phase':'same_footprint','status':int(result[0]),'returned_time_s':float(result[1].time) if result[1] is not None else None})
            return result

        @wraps(extended0)
        def extended_wrapped(*args,**kwargs):
            if self.active is not None:raise RuntimeError('Reentrant implicit extended-footprint call')
            old=args[1] if len(args)>1 else kwargs['Fr_lstTmStp'];dt=args[4] if len(args)>4 else kwargs['timeStep']
            sim=args[9] if len(args)>9 else kwargs['sim_properties']
            if sim.frontAdvancing!='implicit' or sim.projMethod!='LS_continousfront':raise ValueError('Native continuous implicit mode required')
            accepted=self.reference(old,dt)
            self.attempt['outer_iteration']+=1
            self.previous=accepted;self.active={**self.attempt,'phase':'extended','reconstruction_count':0}
            self.inversion=self.newphi=self.newfront=None
            changed=list(args);changed_kwargs=dict(kwargs)
            if len(changed)>1:changed[1]=accepted
            else:changed_kwargs['Fr_lstTmStp']=accepted
            primary=None;start=time.perf_counter()
            try:
                result=effective(*changed,**changed_kwargs)
                self.active['status']=int(result[0])
                if result[0]==1:
                    fr=result[1]
                    if self.newphi is None or not np.array_equal(fr.sgndDist,self.newphi) or not np.array_equal(fr.Ffront,self.newfront):raise RuntimeError('Implicit true geometry changed after reconstruction')
                    if float(fr.time)!=float(old.time)+float(dt):raise RuntimeError('Implicit candidate physical time mismatch')
                    fr.implicit_inversion_sgndDist=self.inversion.copy()
                    fr.implicit_inversion_ribbon_ids=accepted.EltRibbon.copy()
                    fr.implicit_actual_step_velocity=-(fr.sgndDist[fr.EltTip]-accepted.sgndDist[fr.EltTip])/dt
                    self.active['returned_time_s']=float(fr.time)
                return result
            except edge.UnsupportedGeometry as error:
                self.active.update(status=3,rejection=str(error));return 3,None
            except BaseException as error:
                primary=error;self.active['exception']={'type':type(error).__name__,'message':str(error)};raise
            finally:
                self.active['wall_s']=time.perf_counter()-start
                try:self.record(self.active)
                except BaseException as error:
                    if primary is None:raise
                    primary.add_note('Implicit diagnostic write also failed: '+str(error))
                finally:self.active=None;self.previous=None

        self.same_wrapped=same_wrapped;self.extended_wrapped=extended_wrapped
        self.effective_extended=effective
        bindings=((same,'injection_same_footprint',same0,same_wrapped),
            (dispatch,'injection_same_footprint',same0,same_wrapped),
            (self.extended,'injection_extended_footprint',extended0,extended_wrapped),
            (dispatch,'injection_extended_footprint',extended0,extended_wrapped),
            (self.extended,'reconstruct_front_continuous',self.extended.reconstruct_front_continuous,self.reconstruct),
            (self.extended,'_implicit_observe_geometry_velocity',None,self.geometry_velocity),
            (self.extended,'_implicit_observe_ehl',None,self.observe_ehl),
            (self.extended,'_implicit_observe_post_ehl_closed',None,self.observe_post_ehl_closed))
        for module,name,original,new in bindings:setattr(module,name,new);self.bindings.append((module,name,original,new))
        self.evidence.update(installed=True,ast_changes=changes,effective_extended_sha256=digest(path))
        self.write('installation.json',self.evidence)
        return self

    def uninstall(self):
        if self.active is not None:raise RuntimeError('Cannot uninstall active implicit trial')
        if any(getattr(m,n,None) is not new for m,n,old,new in self.bindings):raise RuntimeError('Foreign implicit hook')
        for module,name,original,new in reversed(self.bindings):
            if original is None:delattr(module,name)
            else:setattr(module,name,original)
        self.bindings=[];self.evidence.update(installed=False,identity_restored=True)
        self.write('final.json',self.evidence)


def install_implicit_front(output_dir):
    adapter=ImplicitFrontAdapter(output_dir)
    try:return adapter.install()
    except BaseException as error:
        try:adapter.uninstall()
        except BaseException as cleanup:error.add_note('Implicit install cleanup failed: '+str(cleanup))
        raise
