"""Candidate conservative wet-area flow discretization for partial tip cells.

Storage retains whole-cell average aperture. Mobility uses aperture averaged
over the wet part, and the exact wet fraction of each shared face. Geometry
at the native midpoint-width evaluation uses arithmetic old/new wet measures.
This is an explicitly changed spatial discretization, requiring transient QA.
"""
from __future__ import annotations

from functools import wraps
import hashlib
import importlib
import inspect
import json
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
    poly=polygon(front)
    points=mesh.CenterCoor[ids];hx,hy=float(mesh.hx),float(mesh.hy)
    cells=shapely.box(points[:,0]-hx/2,points[:,1]-hy/2,
                      points[:,0]+hx/2,points[:,1]+hy/2)
    fraction=np.zeros(mesh.NumberOfElts)
    frac=np.asarray(shapely.area(shapely.intersection(cells,poly)))/(hx*hy)
    if np.any(frac< -1.e-11) or np.any(frac>1+1.e-11):
        raise ValueError('Wet area outside cell bounds')
    fraction[ids]=np.clip(frac,0.,1.) # Geometric roundoff only.
    offsets=np.array([[[-hx/2,-hy/2],[-hx/2,hy/2]],
                      [[hx/2,-hy/2],[hx/2,hy/2]],
                      [[-hx/2,-hy/2],[hx/2,-hy/2]],
                      [[-hx/2,hy/2],[hx/2,hy/2]]])
    faces=points[:,None,None,:]+offsets[None,:,:,:]
    lengths=shapely.length(shapely.intersection(shapely.linestrings(faces),poly))
    normalized=np.asarray(lengths)/np.array([hy,hy,hx,hx])
    if np.any(normalized< -1.e-11) or np.any(normalized>1+1.e-11):
        raise ValueError('Wet face outside geometric bounds')
    face=np.zeros((mesh.NumberOfElts,4));face[ids]=np.clip(normalized,0.,1.)
    return fraction,face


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
        self.assemblies={}

    @staticmethod
    def key(ids, operator):
        value=sparse.csr_matrix(operator,copy=True);value.sort_indices()
        h=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes())
        for a in (value.indptr,value.indices,value.data):h.update(a.tobytes())
        return h.hexdigest()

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
            result=matrix(w,EltCrack,muPrime,NeiElements,dx,dy,InCrack,neiInCrack,
                          fraction,face,sparse_flag)
            key=owner.key(EltCrack,result)
            owner.assemblies.pop(key,None)
            owner.assemblies[key]={
                'wet_assembly_width_m':np.array(w,copy=True),
                'wet_area_fraction':np.array(fraction,copy=True),
                'wet_face_fraction':np.array(face,copy=True),
                'wet_global_neighbors':np.array(NeiElements,copy=True),
                'wet_local_neighbors':np.array(neiInCrack,copy=True),
                'wet_in_crack':np.array(InCrack,copy=True),
                'wet_mu_prime':float(muPrime),'wet_assembly_call':owner.calls,
            }
            while len(owner.assemblies)>64:owner.assemblies.pop(next(iter(owner.assemblies)))
            return result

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
                f0,s0=measures(old.Ffront,old.mesh,ids)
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
            'Carter_coefficients_changed':False,'pressure_or_width_clipping':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'validation_status':'candidate_discretization_not_yet_transient_validated'},indent=2),encoding='utf-8')
        return self

    def uninstall(self):
        for mod,name,original,installed in reversed(self.bindings):
            if getattr(mod,name) is not installed:raise RuntimeError('Foreign wet-flow hook')
            setattr(mod,name,original)
        self.bindings.clear()
        (self.output/'report.json').write_text(json.dumps({'operator_calls':self.calls,'restored':True}),encoding='utf-8')
