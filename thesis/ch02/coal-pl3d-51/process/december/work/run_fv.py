from native import W,P,sys,os,subprocess
import concurrent.futures
def batch(d):
    n=int(sys.argv[2]);label=sys.argv[1];log=W/'supplement'/label/f'z{d}.log'
    log.parent.mkdir(exist_ok=True,parents=True)
    if log.exists():return
    with log.open('w') as f:
        result=subprocess.run([sys.executable,'-B','-u',str(W/'work/fv.py'),str(d),str(n),label],stdout=f,stderr=subprocess.STDOUT,cwd=W,creationflags=subprocess.CREATE_NO_WINDOW)
    print(d,result.returncode,flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        list(ex.map(batch,list(map(int,sys.argv[3:])) or [2019,2034,2040,2043,2061,2064,2067,2070,2022]))

