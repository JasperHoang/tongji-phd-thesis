"""Limiting-case checks for the explicitly experimental wet-face operator."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import run_hydraulic
from mesh_config import make_mesh
from pyfrac.systems.make_sys_common_fun import finiteDiff_operator_laminar
from numerics_v15.wet_flux_candidate import matrix

mesh=make_mesh({"x_bounds_m":[-2,2],"y_bounds_m":[-1,1],"nx":5,"ny":5,"depth_reference_m":0})
ids=np.array([6,7,8,11,12,13,16,17,18]);n=len(ids)
inside=np.zeros(mesh.NumberOfElts);inside[ids]=1
lookup=np.full(mesh.NumberOfElts,n,dtype=int);lookup[ids]=np.arange(n)
local=lookup[mesh.NeiElements[ids]]
w=np.zeros(mesh.NumberOfElts);w[ids]=.001*(1+np.arange(n)/10)
faces=np.ones((mesh.NumberOfElts,4));fraction=inside.copy()
A=matrix(w,ids,.36,mesh.NeiElements,mesh.hx,mesh.hy,inside,local,fraction,faces).tocsr()
B=finiteDiff_operator_laminar(w,ids,.36,mesh.NeiElements,mesh.hx,mesh.hy,inside,local,True).tocsr()
d=A-B;relative=float(np.max(np.abs(d.data),initial=0.)/np.max(np.abs(B.data)))
assert relative<1e-13
constant_error=float(np.max(np.abs(A@np.r_[np.ones(n),0.])))
assert constant_error<1e-22
ids=np.array([11,12]);n=2
inside[:]=0;inside[ids]=1;lookup[:]=2;lookup[ids]=[0,1]
fraction[:]=0;fraction[ids]=.5;faces[:]=0;faces[11,1]=faces[12,0]=.5
w[:]=0;w[ids]=.0005
A=matrix(w,ids,.36,mesh.NeiElements,mesh.hx,mesh.hy,inside,lookup[mesh.NeiElements[ids]],fraction,faces).tocsr()
flow=A@np.array([2e6,1e6,0.]);exact=.5*.001**3/.36/mesh.hx**2*1e6
assert np.allclose(flow,[-exact,exact],rtol=1e-14,atol=0)
assert abs(float(flow.sum()))<1e-20
original=ROOT.parents[1]/"_外部项目归档/第二章PL3D稳健性补强/20261110_公式与代码核对/源码/续算/equal_volume_v27/wet_flux.py"
candidate=ROOT/"code/numerics_v15/wet_flux_candidate.py"
record={"passed":True,"full_wet_native_operator_relative_difference":relative,
        "constant_pressure_nullspace_max":constant_error,"partial_face_pair_flux":flow.tolist(),
        "partial_face_analytic_flux_m_s":exact,"pair_flux_sum":float(flow.sum()),
        "upstream":str(original),"upstream_sha256":hashlib.sha256(original.read_bytes()).hexdigest(),
        "candidate_sha256":hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "capture_policy":"Reconstruct from actual operator-call width and wet geometry, never substitute returned nonlinear width",
        "scope":"Analytical discrete checks only; transient/grid validation remains required"}
(ROOT/"wet_candidate_checks.json").write_text(json.dumps(record,indent=2),"utf-8")
print(json.dumps(record))
