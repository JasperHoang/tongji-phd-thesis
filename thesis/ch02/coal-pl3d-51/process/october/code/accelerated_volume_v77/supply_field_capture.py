"""Passive complete supply rows and actual returned maps, without a sample cap.

Capture is bounded by the separately enforced 600-second diagnostic, not by
the first sixteen EHL calls. It never reassembles F or invokes another solve.
"""
from copy import deepcopy
from functools import wraps
import hashlib
import inspect
import importlib
import json
from pathlib import Path
import numpy as np


def ah(a):
    a=np.asarray(a)
    return hashlib.sha256(str((a.shape,str(a.dtype))).encode()+a.tobytes()).hexdigest()


def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    return x


class SupplyFieldCapture:
    def __init__(self,supply,geometry,output):
        self.supply,self.geometry=supply,geometry
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.sequence=0;self.map_count=0;self.active_map=None;self.coupling=None
        self.operator_owner=None;self.last_operator=None

    def append(self,name,row):
        with (self.output/name).open('a',encoding='utf-8') as f:
            f.write(json.dumps(clean(row),allow_nan=False)+'\n')

    def install(self):
        self.original_record=self.supply.record
        owner=self
        @wraps(self.original_record)
        def record(row):
            frame=inspect.currentframe().f_back
            try:owner.capture(row,frame.f_locals)
            finally:del frame
            return owner.original_record(row)
        self.record_wrapper=record;self.supply.record=record
        return self

    def capture(self,row,local):
        names=('system_args','F','guess','w','p','L','potential','Q','required','demand','local','arithmetic','dt')
        missing=[k for k in names if k not in local]
        if missing:raise RuntimeError('Supply capture lacks actual native locals: '+repr(missing))
        args=local['system_args'];old=args[5];ids=np.asarray(args[0],int)
        arrays={k:np.asarray(local[k]) for k in ('guess','w','p','L','potential','Q','required','demand','local')}
        arrays.update(ids=ids,free=np.asarray(args[1]),tips=np.asarray(args[2]),
            imposed=np.asarray(args[3]),bound=np.asarray(args[4]),active=np.asarray(args[15]),
            old_width=np.asarray(old.w),old_pressure=np.asarray(old.pFluid),old_front=np.asarray(old.Ffront))
        F=local['F'];before={k:ah(a) for k,a in arrays.items()}
        fbefore=(ah(F.data),ah(F.indices),ah(F.indptr),F.shape)
        payload={k:np.array(a,copy=True) for k,a in arrays.items()}
        active=deepcopy(self.geometry.active)
        front=self.geometry.newfront if active and active.get('phase')=='extended' else old.Ffront
        if front is None:raise RuntimeError('Missing actual geometry for supply matrix')
        payload.update(new_front=np.array(front,copy=True),F_data=F.data.copy(),F_indices=F.indices.copy(),
                       F_indptr=F.indptr.copy(),F_shape=np.asarray(F.shape),F_format=np.asarray(F.format),dt=np.asarray(local['dt']),
                       old_time=np.asarray(old.time),area=np.asarray(old.mesh.EltArea))
        pressure=np.r_[arrays['p'][ids],np.zeros(F.shape[1]-len(ids))]
        payload['flow_volume']=float(local['dt'])*np.asarray(F@pressure).ravel()*old.mesh.EltArea
        payload['injection_volume']=float(local['dt'])*arrays['Q'][ids]
        payload['storage_volume']=(arrays['w'][ids]-old.w[ids])*old.mesh.EltArea
        reconstructed=payload['flow_volume']+payload['injection_volume']-payload['storage_volume']
        # Retain exact native demand as authority; record arithmetic-order drift.
        difference=float(np.max(np.abs(reconstructed-arrays['demand']),initial=0.))
        self.sequence+=1;path=self.output/f'supply_{self.sequence:05d}.npz'
        np.savez_compressed(path,**payload)
        assert before=={k:ah(a) for k,a in arrays.items()}
        assert fbefore==(ah(F.data),ah(F.indices),ah(F.indptr),F.shape)
        self.append('supply.jsonl',dict(sequence=self.sequence,map_index=self.active_map,
            native_row=deepcopy(row),old_time_s=float(old.time),dt_s=float(local['dt']),
            attempt=deepcopy(self.geometry.attempt),active_geometry=active,
            arrays_file=str(path),arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            native_demand_reconstruction_max_abs_m3=difference,
            required_ids=ids[arrays['local']].tolist(),required_m3=arrays['required'].tolist(),
            epsilon_m3=float(local['arithmetic']),actual_last_F=True,
            arrays_unchanged=True,additional_solver_calls=0))

    def install_operator(self,wet):
        self.operator_owner=importlib.import_module('pyfrac.systems.make_sys_common_fun')
        self.original_operator=self.operator_owner.finiteDiff_operator_laminar;owner=self
        @wraps(self.original_operator)
        def operator(*args,**kwargs):
            result=owner.original_operator(*args,**kwargs)
            fraction,faces=wet.context
            owner.last_operator=dict(F_data=result.data.copy(),F_indices=result.indices.copy(),
                F_indptr=result.indptr.copy(),F_shape=np.asarray(result.shape),F_format=np.asarray(result.format),
                mobility=np.array(args[0],copy=True),operator_ids=np.array(args[1],copy=True),
                wet_fraction=np.array(fraction,copy=True),wet_faces=np.array(faces,copy=True))
            return result
        self.operator_wrapper=operator;self.operator_owner.finiteDiff_operator_laminar=operator

    def install_map(self,coupling):
        if self.coupling is not None:raise RuntimeError('Map capture already installed')
        self.coupling=coupling;self.original_map=coupling.original_extended;owner=self
        @wraps(self.original_map)
        def mapped(*args,**kwargs):
            if owner.active_map is not None:raise RuntimeError('Reentrant front map')
            owner.map_count+=1;index=owner.map_count;owner.active_map=index
            owner.last_operator=None
            trial=args[0] if args else kwargs['w_k']
            old=args[1] if len(args)>1 else kwargs['Fr_lstTmStp']
            protected={'input':ah(trial),**{k:ah(v) for k,v in vars(old).items() if isinstance(v,np.ndarray)}}
            start=owner.sequence
            try:
                result=owner.original_map(*args,**kwargs)
                status,fr=result
                payload={'input_width':np.array(trial,copy=True)}
                output_hashes={}
                if fr is not None:
                    output_hashes={k:ah(v) for k,v in vars(fr).items() if isinstance(v,np.ndarray)}
                    payload.update({k:np.array(v,copy=True) for k,v in vars(fr).items() if isinstance(v,np.ndarray)})
                if owner.last_operator is not None:payload.update(owner.last_operator)
                path=owner.output/f'map_{index:04d}.npz';np.savez_compressed(path,**payload)
                assert protected=={'input':ah(trial),**{k:ah(v) for k,v in vars(old).items() if isinstance(v,np.ndarray)}}
                if fr is not None:assert output_hashes=={k:ah(v) for k,v in vars(fr).items() if isinstance(v,np.ndarray)}
                owner.append('maps.jsonl',dict(index=index,old_time_s=float(old.time),native_status=int(status),
                    returned_time_s=float(fr.time) if fr is not None else None,
                    native_supply_record_range=[start+1,owner.sequence],arrays_file=str(path),
                    arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    actual_last_operator_captured=owner.last_operator is not None,
                    same_actual_tuple_and_candidate_returned=True,additional_map_calls=0))
                return result
            except BaseException as error:
                owner.append('map_errors.jsonl',dict(index=index,error_type=type(error).__name__,error=str(error),
                    native_supply_record_range=[start+1,owner.sequence],additional_map_calls=0))
                raise
            finally:owner.active_map=None
        self.map_wrapper=mapped;coupling.original_extended=mapped

    def uninstall(self):
        if self.operator_owner is not None:
            if self.operator_owner.finiteDiff_operator_laminar is not self.operator_wrapper:raise RuntimeError('Foreign operator capture')
            self.operator_owner.finiteDiff_operator_laminar=self.original_operator;self.operator_owner=None
        if self.coupling is not None:
            if self.coupling.original_extended is not self.map_wrapper:raise RuntimeError('Foreign map capture')
            self.coupling.original_extended=self.original_map;self.coupling=None
        if self.supply.record is not self.record_wrapper:raise RuntimeError('Foreign supply record capture')
        self.supply.record=self.original_record
