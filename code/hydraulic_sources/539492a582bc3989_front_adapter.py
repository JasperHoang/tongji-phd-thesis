"""Limited stock-front experiment: separate actual geometry from inversion phi.

The original FMM, reconstruction, tip quadrature and EHL remain. Stock zero-dt
geometric drift is a known limitation; this is not a validated propagation law.
"""
from __future__ import annotations
import ast
import copy
from functools import wraps
import hashlib
import importlib
import json
import math
from pathlib import Path
from types import CodeType, FunctionType
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize

SOURCE_SHA256="9aa71d8196485a489a6e5d7bf97bfaa87b4afd6379a6fdeaee4c1aa8e6eb5e15"
HELPERS=("_b106_canonical_previous","_b106_new_geometry","_b106_finish_prediction","_b106_before_ehl")


class GeometryRejected(ValueError):
    pass


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_value(value):
    if isinstance(value,np.ndarray):return json_value(value.tolist())
    if isinstance(value,np.generic):
        scalar=value.item()
        if isinstance(scalar,np.generic):raise TypeError(f"Unsupported NumPy diagnostic dtype {value.dtype}")
        return json_value(scalar)
    if isinstance(value,dict):return {json_value(k):json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        return {"__nonfinite_float__":"NaN" if math.isnan(value) else "Infinity" if value>0 else "-Infinity"}
    if value is None or isinstance(value,(str,bool,int,float)):return value
    raise TypeError(f"Unsupported diagnostic type {type(value).__name__}")


def write(path,value):Path(path).write_text(json.dumps(json_value(value),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def polygon(front):
    front=np.asarray(front,dtype=float)
    if front.ndim!=2 or front.shape[1]!=4 or not np.all(np.isfinite(front)):
        raise GeometryRejected("nonfinite_or_wrong_front_shape")
    parts=list(polygonize([LineString(row.reshape(2,2)) for row in front]))
    if len(parts)!=1 or not parts[0].is_valid or len(parts[0].interiors) or parts[0].area<=0:
        raise GeometryRejected("one_simple_closed_front_required")
    return parts[0]


def signed_distance(poly,centers):
    pts=shapely.points(np.asarray(centers))
    distance=np.asarray(shapely.distance(pts,poly.boundary),dtype=float)
    distance[shapely.contains(poly,pts)]*=-1
    return distance


def fractions(poly,mesh,ids):
    centers=np.asarray(mesh.CenterCoor)[np.asarray(ids,dtype=int)]
    cells=shapely.box(centers[:,0]-mesh.hx/2,centers[:,1]-mesh.hy/2,
                      centers[:,0]+mesh.hx/2,centers[:,1]+mesh.hy/2)
    return np.asarray(shapely.area(shapely.intersection(poly,cells)))/(mesh.hx*mesh.hy)


def signature(code):
    return (code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount,code.co_nlocals,code.co_flags,
        code.co_code,code.co_exceptiontable,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,
        tuple(signature(x) if isinstance(x,CodeType) else x for x in code.co_consts))


def named_call(node,name):
    return isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==name


def transform(source):
    tree=ast.parse(source)
    found=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="time_step_explicit_front"]
    if len(found)!=1:raise ValueError("One pinned explicit function required")
    function=found[0]
    original=copy.deepcopy(function)
    count={"canonical_entry":0,"new_geometry":0,"tail":0,"before_ehl_observer":0}
    indexes=[i for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and named_call(n.value,"get_front_region")]
    if len(indexes)!=1:raise ValueError("Pinned entry changed")
    function.body[indexes[0]:indexes[0]]=ast.parse("Fr_lstTmStp = _b106_canonical_previous(Fr_lstTmStp)\n").body
    count["canonical_entry"]=1
    tail=ast.parse("""
Fr_kplus1.v = -(sgndDist_k[Fr_kplus1.EltTip] - Fr_lstTmStp.sgndDist[Fr_kplus1.EltTip]) / timeStep
sgndDist_k[Fr_kplus1.EltTip[Fr_kplus1.v < 0]] = Fr_lstTmStp.sgndDist[Fr_kplus1.EltTip[Fr_kplus1.v < 0]]
Fr_kplus1.v[Fr_kplus1.v < 0] = 0
Fr_kplus1.sgndDist = sgndDist_k
""").body
    expected=[ast.dump(n,include_attributes=False) for n in tail]
    matches=[i for i in range(len(function.body)-3) if [ast.dump(n,include_attributes=False) for n in function.body[i:i+4]]==expected]
    if len(matches)!=1:raise ValueError("Pinned tail changed")
    i=matches[0]
    function.body[i:i+4]=ast.parse("_b106_finish_prediction(Fr_kplus1,sgndDist_k,Fr_lstTmStp,timeStep)\n").body
    count["tail"]=1
    class Edit(ast.NodeTransformer):
        def visit_Assign(self,node):
            if ast.unparse(node)=="sgndDist_k = sgndDist_k_temp":
                count["new_geometry"]+=1
                return ast.parse("sgndDist_k = _b106_new_geometry(Fr_lstTmStp,Ffront,sgndDist_k_temp)\n").body[0]
            if named_call(node.value,"solve_width_pressure"):
                count["before_ehl_observer"]+=1
                return ast.parse("_b106_before_ehl(Fr_lstTmStp,EltsTipNew,Vel_k,stagnant,EltChannel_k,EltTip_k,EltCrack_k,EltRibbon_k,FillFrac_k,l_k,alpha_k,timeStep)\n").body+[node]
            return self.generic_visit(node)
    function=Edit().visit(function)
    if any(v!=1 for v in count.values()):raise ValueError(f"Pinned insertions changed: {count}")
    for name in ("fmm","reconstruct_front_continuous","Integral_over_cell","solve_width_pressure","toughness_direction_loop","UpdateListsFromContinuousFrontRec"):
        calls=lambda node:[ast.dump(n,include_attributes=False) for n in ast.walk(node) if named_call(n,name)]
        if calls(original)!=calls(function):raise ValueError(f"Original {name} arguments changed")
    return ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),count


class FrontAdapter:
    def __init__(self,output_dir):
        self.output=Path(output_dir);self.output.mkdir(parents=True,exist_ok=False)
        self.context=None;self.attempt_count=0;self.modules=None;self.original=None;self.installed=None
        self.changed_aliases=[];self.injected_helpers={}
        self.evidence={"mode":"stock_distance_split","installed":False,"stock_FMM_and_reconstruction_retained":True,
            "node_predictor_fit_limiter_used":False,"stock_zero_dt_drift_known":True,"pde_validated":False}

    def canonical_previous(self,previous):
        result=copy.deepcopy(previous)
        old=polygon(previous.Ffront);phi=signed_distance(old,previous.mesh.CenterCoor)
        delta=phi-np.asarray(previous.sgndDist)
        channel=np.asarray(previous.EltChannel,dtype=int);ribbon=np.asarray(previous.EltRibbon,dtype=int)
        checks={"channel_geometrically_full":bool(np.all(np.abs(fractions(old,previous.mesh,channel)-1)<=2e-11)),
            "ribbon_in_channel":bool(not np.setdiff1d(ribbon,channel).size),"ribbon_inside":bool(np.all(phi[ribbon]<0))}
        self.context.update(old_polygon=old,old_sdf=phi.copy(),canonical_old_checks=checks,
            canonicalization={"changed_count":int(np.count_nonzero(delta)),"max_abs_difference_m":float(np.max(np.abs(delta))),"caller_mutated":False})
        if len(phi)>14459:
            self.context["cell_14459_canonicalization"]={"stored_sdf_m":float(previous.sgndDist[14459]),
                "true_sdf_m":float(phi[14459]),"channel":bool(14459 in channel),"ribbon":bool(14459 in ribbon)}
        if not all(checks.values()):raise GeometryRejected("canonical_old_geometry_lists_inconsistent")
        result.sgndDist=phi.copy()
        return result

    def new_geometry(self,previous,front,stock_phi):
        new=polygon(front);phi=signed_distance(new,previous.mesh.CenterCoor)
        old=self.context["old_polygon"]
        stock_difference=np.asarray(stock_phi)-phi
        finite_difference=stock_difference[np.isfinite(stock_difference)]
        self.context.update(phase="stock_geometry_reconstructed",new_polygon=new,new_front=np.asarray(front).copy(),new_sdf=phi.copy(),
            geometry_diagnostics={"stock_phi_to_actual_max_abs_m":float(np.max(np.abs(np.asarray(stock_phi)-phi))),
                "stock_phi_to_actual_finite_count":int(finite_difference.size),
                "stock_phi_to_actual_total_count":int(stock_difference.size),
                "stock_phi_to_actual_finite_subset_max_abs_m":float(np.max(np.abs(finite_difference))) if finite_difference.size else None,
                "old_minus_new_area_m2":float(old.difference(new).area),"new_minus_old_area_m2":float(new.difference(old).area),
                "boundary_hausdorff_m":float(old.boundary.hausdorff_distance(new.boundary)),
                "actual_area_m2":float(new.area),"no_geometry_repair_applied":True})
        return phi.copy()

    def before_ehl(self,previous,alltip,vel,stagnant,channel,tip,crack,ribbon,fill,length,alpha,dt):
        new=self.context["new_polygon"];phi=self.context["new_sdf"]
        ids=np.asarray(alltip,dtype=int)
        actual=-(phi[ids]-self.context["old_sdf"][ids])/dt
        channel_fill=fractions(new,previous.mesh,channel)
        tip_fill=fractions(new,previous.mesh,ids)
        self.context.update(phase="original_ehl_entered",ehl_entered=True,alltip_ids=ids.copy(),actual_step_velocity_alltip=actual.copy(),
            applied_ehl_velocity_alltip=np.asarray(vel).copy(),stagnant_alltip=np.asarray(stagnant).copy(),
            downstream_geometry_diagnostics={"channel_full":bool(np.all(np.abs(channel_fill-1)<=2e-11)),
                "ribbon_in_channel":bool(not np.setdiff1d(ribbon,channel).size),
                "ribbon_inside":bool(np.all(phi[np.asarray(ribbon,dtype=int)]<0)),
                "polygon_vs_stock_tip_fill_max_abs":float(np.max(np.abs(tip_fill-np.asarray(fill)))) if ids.size else 0.,
                "old_nonzero_storage_outside_new_crack_count":int(np.setdiff1d(np.flatnonzero(np.abs(previous.w)>1e-10),crack).size),
                "old_closed_outside_new_crack_count":int(np.setdiff1d(previous.closed,crack).size)})
        self.context["cell_14459_before_ehl"]=self.cell_trace(previous,phi,channel,ribbon,tip)

    def cell_trace(self,previous,phi,channel,ribbon,tip):
        cell=14459
        if cell>=len(phi):return {"cell":cell,"in_mesh":False}
        return {"cell":cell,"in_mesh":True,"old_channel":bool(cell in previous.EltChannel),
            "old_ribbon":bool(cell in previous.EltRibbon),"new_channel":bool(cell in channel),
            "new_ribbon":bool(cell in ribbon),"new_tip":bool(cell in tip),
            "old_actual_sdf_m":float(previous.sgndDist[cell]),"new_actual_sdf_m":float(phi[cell])}

    def finish_prediction(self,fracture,prediction,previous,dt):
        ids=np.asarray(fracture.EltTip,dtype=int);phi=self.context["new_sdf"]
        raw_prediction=np.asarray(prediction).copy()
        raw=-(raw_prediction[ids]-previous.sgndDist[ids])/dt
        clipped_prediction=raw_prediction.copy();negative=raw<0
        clipped_prediction[ids[negative]]=previous.sgndDist[ids[negative]]
        fracture.prediction_sgndDist_raw=raw_prediction
        fracture.prediction_sgndDist=clipped_prediction
        fracture.prediction_tip_velocity_raw=raw.copy()
        fracture.v=np.maximum(raw,0.)
        fracture.sgndDist=phi.copy()
        fracture.actual_step_velocity=-(phi[ids]-previous.sgndDist[ids])/dt
        fracture.actual_step_velocity_cell_ids=ids.copy()
        fracture.prediction_geometry_gap_m=raw_prediction[ids]-phi[ids]
        fracture.prediction_geometry_gap_over_dt_m_s=fracture.prediction_geometry_gap_m/dt
        if "alltip_ids" in self.context:
            fracture.actual_step_velocity_alltip=self.context["actual_step_velocity_alltip"].copy()
            fracture.actual_step_velocity_alltip_cell_ids=self.context["alltip_ids"].copy()
            fracture.applied_ehl_velocity_alltip=self.context["applied_ehl_velocity_alltip"].copy()
            fracture.stagnant_alltip=self.context["stagnant_alltip"].copy()
        fracture.front_velocity_units="m/s; actual geometric secant, applied nonnegative EHL velocity, and inversion backward secant prediction are separate"
        self.context.update(phase="prediction_separated_after_ehl",prediction_diagnostics={"cell_ids":ids,
            "geometric_velocity_raw_m_s":fracture.actual_step_velocity,"prediction_velocity_raw_m_s":raw,
            "next_velocity_clipped_m_s":fracture.v,"negative_velocity_count":int(np.count_nonzero(negative)),
            "prediction_minus_actual_m":fracture.prediction_geometry_gap_m,
            "prediction_minus_actual_over_dt_m_s":fracture.prediction_geometry_gap_over_dt_m_s,
            "identity_v_prediction_equals_v_geometry_minus_gap_over_dt":bool(np.allclose(raw,fracture.actual_step_velocity-fracture.prediction_geometry_gap_over_dt_m_s,rtol=2e-14,atol=2e-14))})
        if not np.array_equal(fracture.Ffront,self.context["new_front"]):raise GeometryRejected("stock_front_changed_after_reconstruction")

    def append_context(self):
        row={k:v for k,v in self.context.items() if k not in ("old_polygon","new_polygon","old_sdf","new_sdf","new_front")}
        with (self.output/"attempts.jsonl").open("a",encoding="utf8") as out:out.write(json.dumps(json_value(row),ensure_ascii=False,allow_nan=False)+"\n")

    def install(self):
        module=importlib.import_module("pyfrac.time_step.ts_explicit_front");dispatch=importlib.import_module("pyfrac.time_step.ts_solution")
        source=Path(module.__file__);original=module.time_step_explicit_front
        if digest(source)!=SOURCE_SHA256:raise ValueError("Explicit source differs")
        if dispatch.time_step_explicit_front is not original or original.__globals__ is not module.__dict__:raise RuntimeError("Original aliases changed")
        text=source.read_text(encoding="utf8")
        stock=next(c for c in compile(text,str(source),"exec",dont_inherit=True).co_consts if isinstance(c,CodeType) and c.co_name==original.__name__)
        if signature(stock)!=signature(original.__code__):raise RuntimeError("Original explicit semantic signature changed")
        tree,counts=transform(text)
        target=self.output/"effective_function.py";target.write_text(ast.unparse(tree)+"\n",encoding="utf8")
        compiled=next(c for c in compile(target.read_text(encoding="utf8"),str(target),"exec",dont_inherit=True).co_consts if isinstance(c,CodeType) and c.co_name==original.__name__)
        effective=FunctionType(compiled,module.__dict__,original.__name__,original.__defaults__,original.__closure__)
        effective.__kwdefaults__=original.__kwdefaults__
        if any(name in module.__dict__ for name in HELPERS):raise RuntimeError("Helper global occupied")
        @wraps(original)
        def observed(*args,**kwargs):
            if self.context is not None:raise RuntimeError("Reentrant explicit call")
            sim=args[8] if len(args)>8 else kwargs["sim_properties"]
            if sim.projMethod!="LS_continousfront":raise ValueError("Only continuous single planar front supported")
            previous=args[0] if args else kwargs["Fr_lstTmStp"];dt=args[3] if len(args)>3 else kwargs["timeStep"]
            self.attempt_count+=1
            self.context={"attempt":self.attempt_count,"previous_time_s":float(previous.time),"dt_s":float(dt),
                "target_time_s":float(previous.time)+float(dt),"previous_front_sha256":hashlib.sha256(np.asarray(previous.Ffront).tobytes()).hexdigest(),
                "phase":"entry","ehl_entered":False}
            primary=None
            try:
                result=effective(*args,**kwargs);self.context["status"]=int(result[0]);return result
            except GeometryRejected as error:
                self.context.update(status=3,rejection=str(error));return 3,None
            except BaseException as error:
                primary=error;self.context["exception"]={"type":type(error).__name__,"message":str(error)};raise
            finally:
                try:self.append_context()
                except BaseException as error:
                    if primary is None:raise
                    primary.add_note(f"Diagnostic write also failed: {error}")
                finally:self.context=None
        self.modules=(module,dispatch);self.original=original;self.installed=observed
        for name,method in zip(HELPERS,(self.canonical_previous,self.new_geometry,self.finish_prediction,self.before_ehl)):
            module.__dict__[name]=method;self.injected_helpers[name]=method
        for destination in (module,dispatch):destination.time_step_explicit_front=observed;self.changed_aliases.append(destination)
        self.evidence.update(installed=True,source_sha256=SOURCE_SHA256,effective_function_sha256=digest(target),ast_changes=counts)
        write(self.output/"installation.json",self.evidence)
        return self

    def uninstall(self):
        if self.modules is None:return
        module,dispatch=self.modules
        if any(dst.time_step_explicit_front is not self.installed for dst in self.changed_aliases):raise RuntimeError("Foreign explicit hook")
        if any(module.__dict__.get(name)!=method for name,method in self.injected_helpers.items()):raise RuntimeError("Foreign helper binding")
        for dst in reversed(self.changed_aliases):dst.time_step_explicit_front=self.original
        for name in reversed(self.injected_helpers):del module.__dict__[name]
        self.changed_aliases=[];self.injected_helpers={};self.modules=None
        self.evidence.update(installed=False,original_aliases_restored=True)
        write(self.output/"final.json",self.evidence)


def install_front_adapter(output_dir):
    adapter=FrontAdapter(output_dir)
    try:return adapter.install()
    except BaseException as error:
        try:adapter.uninstall()
        except BaseException as cleanup:error.add_note(f"Partial install cleanup also failed: {cleanup}")
        raise
