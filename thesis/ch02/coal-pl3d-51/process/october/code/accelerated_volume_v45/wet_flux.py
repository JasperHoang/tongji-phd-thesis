"""Candidate conservative wet-area flow discretization for partial tip cells.

Storage retains whole-cell average aperture. Mobility uses aperture averaged
over the wet part, and the exact wet fraction of each shared face. Geometry
at the native midpoint-width evaluation uses arithmetic old/new wet measures.
This is an explicitly changed spatial discretization, requiring transient QA.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import wraps
import hashlib
import importlib
import inspect
import json
import struct
from pathlib import Path

import numpy as np
from scipy import sparse
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize


def polygon(front):
    polys=list(polygonize([LineString(s.reshape(2,2)) for s in np.asarray(front)]))
    if len(polys)!=1 or not polys[0].is_valid or polys[0].interiors:
        raise ValueError('One valid fracture polygon required for wet flux')
    return polys[0]


def measures(front,mesh,ids):
    from wet_geometry import numeric_measures
    poly=polygon(front)
    points=mesh.CenterCoor[ids];hx,hy=float(mesh.hx),float(mesh.hy)
    fraction=np.zeros(mesh.NumberOfElts)
    frac, normalized=numeric_measures(np.asarray(poly.exterior.coords),points,hx,hy)
    fraction[ids]=frac
    face=np.zeros((mesh.NumberOfElts,4));face[ids]=normalized
    return fraction,face


class OldFrontMeasuresCache:
    """Exact, per-WetFlux memoization of the unchanged old-front function.

    Keys contain complete dependency bytes, not object IDs or time. The cap
    counts retained key byte payload plus both result arrays; Python object
    overhead and temporary key/copy allocations are additional. Failed or
    unsupported inputs always take the original function, without caching.
    """
    def __init__(self, measure=measures, max_entries=2, max_payload_bytes=16*1024*1024):
        if max_entries < 0 or max_payload_bytes < 0:
            raise ValueError('Nonnegative cache bounds required')
        self._measure=measure
        self.max_entries=int(max_entries)
        self.max_payload_bytes=int(max_payload_bytes)
        self._entries=OrderedDict()
        self.payload_bytes=0
        self.peak_payload_bytes=0
        self.hits=0;self.misses=0;self.bypasses=0;self.evictions=0

    @staticmethod
    def _array_key(value):
        a=np.asarray(value)
        if a.dtype.hasobject or a.dtype.kind not in 'biufc':
            raise TypeError('Cache supports plain numeric arrays only')
        raw=a.tobytes(order='C')
        return (a.dtype.str,a.shape,a.strides,bool(a.flags.c_contiguous),
                bool(a.flags.f_contiguous),raw)

    @classmethod
    def _key(cls,front,mesh,ids):
        count=mesh.NumberOfElts
        if not isinstance(count,(int,np.integer)) or isinstance(count,(bool,np.bool_)):
            raise TypeError('Cache requires the declared integer mesh size')
        parts=(cls._array_key(front),cls._array_key(ids),
               cls._array_key(mesh.CenterCoor[ids]))
        scalars=struct.pack('>ddq',float(mesh.hx),float(mesh.hy),int(count))
        return (parts,scalars),sum(len(x[-1]) for x in parts)+len(scalars)

    def __call__(self,front,mesh,ids):
        if not self.max_entries or not self.max_payload_bytes:
            self.bypasses+=1
            return self._measure(front,mesh,ids)
        try:
            key,key_bytes=self._key(front,mesh,ids)
        except Exception:
            # Preserve the original validation/exception ordering for malformed
            # inputs instead of raising an earlier indexing/key-conversion error.
            self.bypasses+=1
            return self._measure(front,mesh,ids)
        if key in self._entries:
            values,size=self._entries.pop(key)
            self._entries[key]=(values,size)
            self.hits+=1
            return tuple(x.copy(order='K') for x in values)
        self.misses+=1
        result=self._measure(front,mesh,ids)
        if (not isinstance(result,tuple) or len(result)!=2
                or any(not isinstance(x,np.ndarray) or not x.size
                       or x.dtype.hasobject or not np.isfinite(x).all() for x in result)):
            return result
        size=key_bytes+sum(x.nbytes for x in result)
        if size>self.max_payload_bytes:
            self.bypasses+=1
            return result
        saved=tuple(x.copy(order='K') for x in result)
        for x in saved:x.flags.writeable=False
        while self._entries and (len(self._entries)>=self.max_entries
                                 or self.payload_bytes+size>self.max_payload_bytes):
            _,(_,removed)=self._entries.popitem(last=False)
            self.payload_bytes-=removed;self.evictions+=1
        self._entries[key]=(saved,size)
        self.payload_bytes+=size
        self.peak_payload_bytes=max(self.peak_payload_bytes,self.payload_bytes)
        return result

    def report(self):
        return dict(kind='exact_old_front_measures_lru_v45',hits=self.hits,misses=self.misses,
                    bypasses=self.bypasses,evictions=self.evictions,entries=len(self._entries),
                    payload_bytes=self.payload_bytes,peak_payload_bytes=self.peak_payload_bytes,
                    max_entries=self.max_entries,max_payload_bytes=self.max_payload_bytes,
                    returned_arrays_are_independent=True,newfront_cached=False)

    def clear(self):
        self._entries.clear();self.payload_bytes=0


def matrix(w,ids,mu,neighbors,dx,dy,in_crack,local_neighbors,fraction,wet_faces,sparse_flag=True):
    ids=np.asarray(ids,int);n=len(ids)
    if np.ndim(mu)!=0:
        raise ValueError('Only the declared homogeneous Newtonian viscosity is supported')
    wet_width=np.divide(w,fraction,out=np.zeros_like(w),where=fraction>0.)
    nei=neighbors[ids]
    edge=(wet_width[ids,None]+wet_width[nei])/2
    edge=edge*in_crack[nei]
    coeff=edge**3*wet_faces[ids]/float(mu)
    coeff[:,0:2]/=dx**2;coeff[:,2:4]/=dy**2
    diagonal=-(coeff[:,0]+coeff[:,1]+coeff[:,2]+coeff[:,3])
    row=np.r_[np.arange(n),np.repeat(np.arange(n),4)]
    col=np.r_[np.arange(n),np.asarray(local_neighbors).ravel()]
    data=np.r_[diagonal,coeff.ravel()]
    result=sparse.coo_matrix((data,(row,col)),shape=(n,n+1)).tocsc()
    result.eliminate_zeros()
    return result if sparse_flag else result.toarray()


class WetFlux:
    def __init__(self,output,geometry):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.geometry=geometry;self.context=None;self.calls=0;self.bindings=[]
        self.old_measures=OldFrontMeasuresCache()

    def install(self):
        common=importlib.import_module('pyfrac.systems.make_sys_common_fun')
        original=common.finiteDiff_operator_laminar
        owner=self

        @wraps(original)
        def wet_operator(w,EltCrack,muPrime,NeiElements,dx,dy,InCrack,neiInCrack,sparse_flag=True):
            if owner.context is None:
                raise RuntimeError('Wet mobility requested outside the declared EHL context')
            owner.calls+=1
            fraction,face=owner.context
            return matrix(w,EltCrack,muPrime,NeiElements,dx,dy,InCrack,neiInCrack,
                          fraction,face,sparse_flag)

        self.bindings.append((common,'finiteDiff_operator_laminar',original,wet_operator))
        common.finiteDiff_operator_laminar=wet_operator
        ehl=importlib.import_module('pyfrac.systems.sol_sys_EHL')
        dispatcher=importlib.import_module('pyfrac.systems.sol_sys_dispatcher')
        def wrap(function):
            @wraps(function)
            def solve(*args,**kwargs):
                if owner.context is not None:return function(*args,**kwargs)
                bound=inspect.signature(function).bind(*args,**kwargs).arguments
                old=bound['Fr_lstTmStp'];ids=np.asarray(bound['EltCrack'],int)
                f0,s0=owner.old_measures(old.Ffront,old.mesh,ids)
                if bound.get('inj_same_footprint',False):
                    owner.context=f0,s0
                else:
                    if owner.geometry.newfront is None:
                        raise RuntimeError('Extended wet flow requires the actual reconstructed front')
                    f1,s1=measures(owner.geometry.newfront,old.mesh,ids)
                    owner.context=(f0+f1)/2,(s0+s1)/2
                try:return function(*args,**kwargs)
                finally:owner.context=None
            return solve

        for module in (ehl,dispatcher):
            original_solve=module.sol_sys_EHL
            solve=wrap(original_solve)
            self.bindings.append((module,'sol_sys_EHL',original_solve,solve))
            module.sol_sys_EHL=solve
        (self.output/'model.json').write_text(json.dumps({
            'scheme':'midpoint_wet_area_and_face_fraction',
            'storage_width':'whole_cell_average','mobility_width':'whole_cell_average / wet_fraction',
            'face_wet_length_from_actual_polygon':True,'shared_face_mobility_symmetric':True,
            'geometric_measure_algorithm':'rectangular_polygon_clipping_and_face_interval_integration',
            'GEOS_intersection_used_for_wet_measures':False,
            'Carter_coefficients_changed':False,'pressure_or_width_clipping':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'implementation_variant':'accelerated_volume_v45_exact_old_front_cache',
            'old_front_cache':self.old_measures.report(),
            'validation_status':'candidate_discretization_not_yet_transient_validated'},indent=2),encoding='utf-8')
        return self

    def uninstall(self):
        for mod,name,original,installed in reversed(self.bindings):
            if getattr(mod,name) is not installed:raise RuntimeError('Foreign wet-flow hook')
            setattr(mod,name,original)
        self.bindings.clear()
        (self.output/'report.json').write_text(json.dumps({'operator_calls':self.calls,'restored':True,
            'old_front_cache':self.old_measures.report()}),encoding='utf-8')
        self.old_measures.clear()
