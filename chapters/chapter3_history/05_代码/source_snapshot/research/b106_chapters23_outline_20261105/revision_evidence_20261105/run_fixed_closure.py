"""Paired stress-isolation control: freeze fracture conductivity stress at lambda=1, t=0.

Geometry, proppant distribution and pressure-dependent matrix permeability remain
scenario-specific. Six lambda=1 controls are recomputed with the same freezing,
in addition to the 24 nonbaseline scenarios, to avoid mixing frozen and dynamic C.
"""
from pathlib import Path
import os,sys,json,dataclasses,hashlib,logging
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2];BASE=PROJECT/'research/b106_dual_sweetspot_20261104'
sys.path[:0]=[str(BASE),str(PROJECT/'research/b106_productivity_20261027')]
import numpy as np
import run_productivity as rp
import case_input
from config import Config
from layer_props import load_layer_table
import pardiso_reuse,recycled_linear

def main(cid,lam):
 tag=f'{cid}_lambda{lam:+.1f}';out=HERE/'runs/fixed_closure'/tag;out.mkdir(parents=True,exist_ok=True)
 case_input.REGISTRY=BASE/f'outputs/contrast/registry/{tag}.json'
 table=BASE/'outputs/geology_tables/layer_table_G1.csv'
 rp.LAYER_TABLE=table;rp.load_layer_table=lambda cfg:load_layer_table(cfg,table)
 baseline_snapshot=BASE/f'outputs/contrast/pl3d/{cid}_lambda+1.0/state_00090.000s.npz'
 with np.load(baseline_snapshot) as z:
  ny,nx=int(z['ny']),int(z['nx'])
  order=np.argsort(z['depth_m'].reshape(ny,nx)[:,0])
  sig=z['stress_pa'].reshape(ny,nx)[order]
  u=z['depth_m'].reshape(ny,nx)[order,0];x=z['x_m'].reshape(ny,nx)[0]
 original_load=rp.load_case
 def load(*args,**kwargs):
  c=original_load(*args,**kwargs)
  assert np.allclose(c.u,u,rtol=0,atol=1e-9) and np.allclose(c.x,x,rtol=0,atol=1e-9)
  assert np.isfinite(sig).all()
  return dataclasses.replace(c,sigma_h=sig.copy())
 rp.load_case=load
 original_build=rp.build_model
 def build(*args,**kwargs):
  b=original_build(*args,**kwargs);f=b.model.fmap;s=b.model.sig0.copy();original_C=f.C(s)
  frozen=dataclasses.replace(f,A_p=f.A_p*np.exp(-f.beta_p*s),A_u=f.A_u*np.exp(-f.beta_u*s),beta_p=0.,beta_u=0.)
  assert np.allclose(frozen.C(s),original_C,rtol=1e-14,atol=0)
  assert np.array_equal(frozen.C(s),frozen.C(s+3e6))
  b=dataclasses.replace(b,model=dataclasses.replace(b.model,fmap=frozen))
  b.meta['fixed_closure_control']={'stress':'sigma_h(lambda=1,x,u)-p_i(MD); fixed throughout production','matrix_stress_coupling_retained':True,'lambda':lam,'baseline_snapshot_sha256':hashlib.sha256(baseline_snapshot.read_bytes()).hexdigest()}
  return b
 rp.build_model=build
 pardiso_reuse.install();recycled_linear.install()
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
 row=rp.run_one(cid,1,Config(),out,BASE/f'outputs/contrast/proppant/{tag}')
 (out/'control_result.json').write_text(json.dumps({'row':row,'lambda':lam,'case_id':cid,'linear_counts':recycled_linear.COUNTS,'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'definition':'Both baseline and altered geometries use the same lambda=1 initial effective closure field; no fracture-conductivity stress feedback, matrix permeability feedback retained.'},ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(row,ensure_ascii=False),flush=True)
if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]))
