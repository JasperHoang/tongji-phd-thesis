from pathlib import Path
import sys,json,hashlib,os
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2]
sys.path.insert(0,str(PROJECT/'single_fracture'))
import run as engine

if __name__=='__main__':
 regime=sys.argv[1];n=int(sys.argv[2]);out=HERE/'runs'/f'radial_{regime}_{n}'
 out.mkdir(parents=True,exist_ok=True)
 cfg=json.loads((PROJECT/'single_fracture/configs/homogeneous.json').read_text('utf-8'))
 cfg.update(name=f'radial_{regime}_{n}',benchmark=regime,strict_final_time=True,enforce_scheduled_times=True,
            compute_backend='cpu_cached',time_step_prefactor=.5,max_time_steps=2000)
 cfg['mesh'].update(nx=n,ny=n)
 if regime=='K':
  cfg['viscosity_pa_s']=1e-6;cfg['layers'][0]['toughness_pa_sqrt_m']=3e6
  cfg['description']='Near-K radial verification; small nonzero viscosity 1e-6 Pa s; zero leakoff.'
 p=out/'input.json';p.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
 original=engine.InitializationParameters
 def initialize(*args,**kwargs):
  if kwargs.get('regime')=='M':kwargs['regime']=regime
  return original(*args,**kwargs)
 engine.InitializationParameters=initialize
 (out/'benchmark_wrapper.json').write_text(json.dumps({'initialization_regime':regime,'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'solver_modification':'none; initializer regime only'},indent=2),encoding='utf-8')
 sys.argv=[str(PROJECT/'single_fracture/run.py'),'--config',str(p),'--output',str(out/'result')]
 result=engine.run_case(p,out/'result')
 print(json.dumps(result,ensure_ascii=False),flush=True)
