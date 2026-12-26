"""Bind verified1965 scalar source to the proven complete component outer.

Preparation constructs properties and elasticity only; no predictor, FMM,
constitutive trial, EHL or linear solve is performed by this entry.
"""
import os,sys,json,hashlib,importlib,faulthandler
from pathlib import Path
from types import SimpleNamespace
A=Path(__file__).resolve().parent;from make_branch import R,O
S=Path('G:/thesis_code/Fortran转Python_sr311/single_fracture')
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
cache=Path('\\\\?\\'+str(A/'tmp/b106_front_20261008_cache'));cache.mkdir(exist_ok=True);os.environ['NUMBA_CACHE_DIR']=str(cache)
sys.path[:0]=[str(R/'code'),str(O/'a122/runtime_revision_06/code'),str(O/'code/accelerated_volume_v63'),str(O/'code/accelerated_volume_v65'),str(O/'a82'),str(O/'code'),str(S)]
import numpy as np
from load_saved_input import module,sha
from bootstrap import load_solver
from geology_factory import load_geology
load_solver()
import lazy_r4_import
native_source=S/'vendor/PyFrac-1d405d09cf41c59bb652df7f35ec2f5d276bc9c5/pyfrac'
lazy_r4_import.install(native_source/'solid/elasticity_isotropic.py')
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
from pyfrac.solid.solid_prop import MaterialProperties
from pyfrac.fluid.fluid_prop import FluidProperties
from pyfrac.properties import SimulationProperties,InjectionProperties
from pyfrac.fracture_obj.fracture import Fracture
from pyfrac.tip import volume_integral
from pyfrac.tip.tip_inversion import StressIntensityFactor

def prepare(output):
 output=Path(output).resolve()
 if output.parent!=A.resolve() or output.exists():raise ValueError('Fresh a221 output required')
 output.mkdir()
 source=A/'source';manifest={'files':json.loads((source/'source_sha256.json').read_text('utf-8'))}
 if not all(sha(source/p)==h for p,h in manifest['files'].items()):raise ValueError('Verified scalar source changed')
 serializer_path=Path('G:/thesis_code/Fortran转Python_sr311/research/b106_scan_20261008/u013_guard_repro/observer.py')
 serializer=module('a221_original_full_serializer',serializer_path)
 checkpoint=source/'capture/checkpoint.npz';schema=checkpoint.with_name(checkpoint.stem+'_schema.json')
 with np.load(checkpoint,allow_pickle=False) as z:restored=serializer.thaw_object({k:z[k].copy() for k in z.files},json.loads(schema.read_text('utf-8')))
 adapter=module('a122_original_canonical_adapter',O/'code/ssd_v15/upstream_v11/implicit_front_adapter.py')
 old=adapter.canonical(restored)
 changed=[n for n,v in vars(restored).items() if isinstance(v,np.ndarray) and (getattr(old,n).dtype!=v.dtype or getattr(old,n).shape!=v.shape or getattr(old,n).tobytes()!=v.tobytes())]
 if any(n!='sgndDist' for n in changed):raise ValueError('Original canonicalization altered a physical field')
 cfgpath=source/'config.json';cfg=json.loads(cfgpath.read_text('utf-8-sig'))
 from mesh_config import make_mesh
 mesh=make_mesh(cfg['mesh'])
 for name,value in vars(old.mesh).items():
  other=getattr(mesh,name)
  equal=(value.dtype==other.dtype and value.shape==other.shape and value.tobytes()==other.tobytes()) if isinstance(value,np.ndarray) else value==other
  if not equal:raise ValueError('Original mesh reconstruction differs: '+name)
 old.mesh=mesh;native_old=object.__new__(Fracture);native_old.__dict__.update(vars(old));old=native_old
 fields=load_geology(cfg,cfgpath).vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
 ep=cfg['young_modulus_pa']/(1-cfg['poisson_ratio']**2)
 mat=MaterialProperties(mesh,ep,toughness=fields['toughness_pa_sqrt_m'],confining_stress=fields['stress_pa'],Carters_coef=fields['carter_m_sqrt_s'],minimum_width=1.e-8)
 fluid=FluidProperties(viscosity=cfg['viscosity_pa_s'])
 sim=SimulationProperties();sim.frontAdvancing='implicit';sim.projMethod='LS_continousfront';sim.useBlockToeplizCompression=True;sim.EHL_iter_lin_solve=False;sim.enableRemeshing=False
 C=load_isotropic_elasticity_matrix_toepliz(mesh,ep,C_precision=np.float64,Kernel='R0')
 from solver_compat import keep_matvec_vector
 keep_matvec_vector(C)
 from volume_schedule import rate_at
 rate=rate_at(cfg,old.time)
 if rate!=.8:raise ValueError('Recorded original q48 required')
 inj=InjectionProperties(rate,mesh,source_coordinates=[0.,0.]);Q=inj.get_injection_rate(old.time,old)
 if float(np.sum(Q))!=rate:raise ValueError('Actual injection mismatch')
 edge=module('a122_original_edge_geometry',O/'code/ssd_v15/upstream_v11/incremental_edge_front.py')
 pressure=module('a122_original_pressure_supply',O/'code/ssd_v15/pressure_supply.py')
 release=module('a122_v77_release_order',O/'code/accelerated_volume_v77/release_consistent_supply.py')
 direct=module('a122_original_direct_observer',O/'code/accelerated_volume_v35/direct_observer.py')
 contact=module('a122_original_contact_cycle',O/'code/accelerated_volume_v77/contact_cycle.py')
 traction=module('a122_original_contact_traction',O/'code/ssd_v15/upstream_v11/contact_traction.py')
 owner=importlib.import_module('pyfrac.systems.sol_sys_EHL')
 frozen=O/'a48/z1965_passive_capture/contact_cycle/effective_ehl.py'
 if sha(frozen)!='6dc57fdaf083547e69345be4c6fe4b23343fbac679c02f24720c8e1c3450c411':raise ValueError('Original effective EHL changed')
 files=[p for p in source.rglob('*') if p.is_file()]+[serializer_path,frozen]
 saved=dict(old=old,original_full_state=restored,serializer=serializer,source=source,dt=float(old.timeStep_last),file_sha256={str(p):sha(p) for p in files})
 runtime=SimpleNamespace(old=old,mat=mat,fluid=fluid,sim=sim,inj=inj,physical_Q=Q,physical_C=C,edge=edge,owner=owner,pressure=pressure,release=release,direct=direct,contact=contact,traction=traction,frozen_source=frozen.read_bytes().decode('utf-8'),native_integrals=volume_integral,native_stress_intensity=StressIntensityFactor)
 report=dict(case_id='z1977',source_time_s=old.time,recorded_previous_dt_s=old.timeStep_last,original_rate_m3_s=rate,canonicalization_changed_arrays=changed,source_files_sha256=saved['file_sha256'],source_scalar_state=True,predictor_skipped=False,PDE_calls=0,FMM_calls=0,linear_solves=0,accepted_steps=0)
 (output/'preparation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
 return saved,None,SimpleNamespace(runtime=runtime),report

sys.path.append(str(R));sys.path.insert(0,str(A))
