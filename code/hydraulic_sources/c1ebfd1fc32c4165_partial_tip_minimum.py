"""Candidate area-consistent residual aperture for fixed partially filled cells.

This changes a discretization threshold only inside same-footprint EHL calls.
The physical asperity aperture, geometry, pressure and Carter data are untouched.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json
import numpy as np

CURRENT=ContextVar('partial_tip_residual_aperture',default=None)
EVIDENCE=None
def configure_evidence(path):
    global EVIDENCE
    EVIDENCE=Path(path);EVIDENCE.parent.mkdir(parents=True,exist_ok=True)
def sha(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
def make_floor(frac,material,same_footprint):
    floor=np.full(frac.mesh.NumberOfElts,float(material.wc),dtype=np.float64)
    if same_footprint:
        ids=np.asarray(frac.EltTip,dtype=int);fill=np.asarray(frac.FillF,dtype=float)
        if ids.shape!=fill.shape or not np.isfinite(fill).all() or np.any(fill<0) or np.any(fill>1):raise ValueError('Invalid old partial-tip fill for residual-aperture mapping')
        floor[ids]=float(material.wc)*fill
    return floor
@contextmanager
def partial_contact_context(frac,material,same_footprint):
    floor=make_floor(frac,material,bool(same_footprint));floor.setflags(write=False)
    token=CURRENT.set((frac,material,floor))
    try:
        if same_footprint and EVIDENCE is not None:
            ids=np.asarray(frac.EltTip,dtype=int)
            row=dict(old_time_s=float(frac.time),same_footprint=True,physical_asperity_aperture_m=float(material.wc),
                effective_floor_sha256=sha(floor),old_fill_sha256=sha(frac.FillF),old_front_sha256=sha(frac.Ffront),
                partial_tip_ids=ids[np.asarray(frac.FillF)<1].tolist(),minimum_effective_floor_m=float(np.min(floor[ids])) if len(ids) else float(material.wc),
                geometry_modified=False,pressure_modified=False,material_wc_modified=False)
            with EVIDENCE.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        yield floor
    finally:CURRENT.reset(token)
def effective_minimum_width(frac,material):
    current=CURRENT.get()
    if current is None:return make_floor(frac,material,False)
    if current[0] is not frac or current[1] is not material:raise RuntimeError('Residual-aperture context does not match actual EHL inputs')
    return current[2]
