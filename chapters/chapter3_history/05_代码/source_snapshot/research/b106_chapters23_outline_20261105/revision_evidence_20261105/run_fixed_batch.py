from pathlib import Path
import concurrent.futures,subprocess,os,json
HERE=Path(__file__).resolve().parent
CASES=['u020','u041','u043','u052','u062','u127']
def one(item):
 cid,lam=item;d=HERE/'runs/fixed_closure'/f'{cid}_lambda{lam:+.1f}';d.mkdir(parents=True,exist_ok=True)
 if (d/'control_result.json').exists():return {'case_id':cid,'lambda':lam,'exit_code':0,'resumed':True}
 env=os.environ.copy();env.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
 with (d/'launch.log').open('w',encoding='utf-8') as f:
  p=subprocess.run(['C:/Python314/python.exe','-X','utf8',str(HERE/'run_fixed_closure.py'),cid,str(lam)],env=env,stdout=f,stderr=subprocess.STDOUT)
 return {'case_id':cid,'lambda':lam,'exit_code':p.returncode}
if __name__=='__main__':
 items=[(cid,lam) for lam in [1,.5,0,-.5,-1] for cid in CASES]
 if '--pilot' in __import__('sys').argv:items=[('u020',1)]
 if '--rest' in __import__('sys').argv:items=[it for it in items if it!=('u020',1)]
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
  for future in concurrent.futures.as_completed([ex.submit(one,it) for it in items]):
   r=future.result();rows.append(r);print(r,flush=True)
   (HERE/'runs/fixed_status.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
