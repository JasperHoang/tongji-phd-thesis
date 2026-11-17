from pathlib import Path
import concurrent.futures,subprocess,os,json
HERE=Path(__file__).resolve().parent
def one(item):
 reg,n=item;d=HERE/'runs'/f'radial_{reg}_{n}';d.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy();env.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONUTF8='1')
 with (d/'launch.log').open('w',encoding='utf-8') as f:
  p=subprocess.run(['H:/miniconda3/envs/sr311/python.exe','-X','utf8',str(HERE/'run_radial.py'),reg,str(n)],env=env,stdout=f,stderr=subprocess.STDOUT)
 return {'regime':reg,'n':n,'exit_code':p.returncode}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  res=[]
  for r in ex.map(one,[(reg,n) for reg in ['M','K'] for n in [41,61]]):
   res.append(r);print(r,flush=True)
 (HERE/'runs/radial_status.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
