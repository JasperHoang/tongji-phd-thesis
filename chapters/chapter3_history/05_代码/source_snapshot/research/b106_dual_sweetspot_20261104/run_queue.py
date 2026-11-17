"""Durable bounded queue; numerical work in fresh processes, summary writes serialized."""
from pathlib import Path
import os, sys, json, subprocess, time, argparse
import pandas as pd
import psutil
ROOT=Path(__file__).resolve().parent

def replace_retry(tmp,target):
    # Windows readers may briefly hold a handle without delete sharing.
    # Retain atomic publication and retry only the temporary sharing conflict.
    for attempt in range(60):
        try:
            tmp.replace(target)
            return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in {5,32,33} or attempt==59:
                raise
            time.sleep(.25)

def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    replace_retry(tmp,p)

def merge(jobs):
    batches={}
    for j in jobs:
        r=ROOT/'outputs/jobs'/j['id']/'row.json'
        if r.exists():
            batches.setdefault((j['batch'],j['kind']),[]).append(json.loads(r.read_text('utf-8')))
    for (batch,kind),rows in batches.items():
        d=ROOT/'outputs'/batch
        df=pd.DataFrame(rows).sort_values('u_c_m' if kind=='geo' else 'run')
        tmp=d/('geo_profile.tmp.csv' if kind=='geo' else 'runs_summary.tmp.csv')
        target=d/('geo_profile.csv' if kind=='geo' else 'runs_summary.csv')
        content=df.to_csv(index=False).encode('utf-8-sig')
        if target.exists() and target.read_bytes()==content:
            continue
        tmp.write_bytes(content)
        replace_retry(tmp,target)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--threads',type=int,default=1);a=ap.parse_args()
    running={};attempted=set();start=time.time()
    # Refuse an overlapping manager; adopt still-live children after a manager restart.
    for p in psutil.process_iter(['pid','name','cmdline']):
        argv=p.info['cmdline'] or []
        if p.pid!=os.getpid() and 'python' in (p.info['name'] or '').lower() and any(Path(v).name=='run_queue.py' for v in argv) and any('b106_dual_sweetspot_20261104' in v for v in argv):
            raise RuntimeError(f'Queue manager already exists: {p.pid}')
    class Adopted:
        def __init__(self,p):self.p=p;self.returncode=None
        def poll(self):
            try:
                if self.p.is_running() and self.p.status()!=psutil.STATUS_ZOMBIE:return None
            except psutil.NoSuchProcess:
                pass
            self.returncode=0;return 0
    for p in psutil.process_iter(['pid','cmdline']):
        argv=p.info['cmdline'] or []
        if len(argv)>1 and any(Path(v).name=='compute_job.py' for v in argv):
            path=Path(argv[-1])
            if path.is_file() and path.parent.parent.resolve()==(ROOT/'outputs/jobs').resolve():
                job=json.loads(path.read_text('utf-8'));running[job['id']]=(Adopted(p),None)
                print(f"adopt {job['id']}: {p.pid}",flush=True)
    while True:
        ctrl=json.loads((ROOT/'queue_control.json').read_text('utf-8')) if (ROOT/'queue_control.json').exists() else {}
        limit=int(ctrl.get('workers',a.workers))
        jobs=json.loads((ROOT/'job_manifest.json').read_text('utf-8'))
        by_id={j['id']:j for j in jobs}
        if any(by_id.get(jid,{}).get('kind')=='coupled' for jid in running):
            limit=min(limit,int(ctrl.get('workers_coupled',limit)))
        done={j['id'] for j in jobs if (ROOT/'outputs/jobs'/j['id']/'row.json').exists()}
        pending=[j for j in jobs if j['id'] not in done|set(running)|attempted]
        pending.sort(key=lambda j:j.get('priority',100))
        for jid,(proc,log) in list(running.items()):
            if proc.poll() is not None:
                if log is not None:log.close()
                del running[jid];attempted.add(jid)
                print(f"finished {jid}: exit {proc.returncode}",flush=True)
                merge(jobs)
        while pending and len(running)<limit:
            if pending[0]['kind']=='coupled':
                limit=min(limit,int(ctrl.get('workers_coupled',limit)))
                if len(running)>=limit:break
            j=pending.pop(0);d=ROOT/'outputs/jobs'/j['id'];d.mkdir(parents=True,exist_ok=True)
            dump(d/'job.json',j)
            log=(d/'run.log').open('w',encoding='utf-8')
            threads=int(ctrl.get('threads_'+j['kind'],ctrl.get('threads',a.threads)))
            env=os.environ.copy()
            env.update(MKL_NUM_THREADS=str(threads),OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
            p=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'compute_job.py'),str(d/'job.json')],
                               cwd=ROOT.parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
            running[j['id']]=(p,log)
        dump(ROOT/'outputs/queue_status.json',{'pid':os.getpid(),'elapsed_s':round(time.time()-start),
             'completed':len(done),'total':len(jobs),'running':list(running),'failed_this_run':sorted(attempted-done),
             'control':ctrl})
        if not running and not pending:
            merge(jobs);break
        time.sleep(3)

if __name__=='__main__':main()
