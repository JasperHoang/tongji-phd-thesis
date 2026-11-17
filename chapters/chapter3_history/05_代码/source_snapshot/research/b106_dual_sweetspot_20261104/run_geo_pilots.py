from pathlib import Path
import subprocess,sys,os,json,time,datetime
ROOT=Path(__file__).resolve().parent
paths=[Path(p).resolve() for p in json.loads((ROOT/'evidence/geo_shift_pilot_jobs.json').read_text('utf-8'))]
running={};finished={}
for p in paths:
    j=json.loads(p.read_text('utf-8'))
    if (ROOT/'outputs'/j['batch']/'comparison_provenance.json').exists():finished[j['id']]=0
pending=[p for p in paths if json.loads(p.read_text('utf-8'))['id'] not in finished]
while running or pending:
    for jid,(proc,log) in list(running.items()):
        if proc.poll() is not None:
            log.close();finished[jid]=proc.returncode;del running[jid]
            print(jid,proc.returncode,flush=True)
    while pending and len(running)<2:
        p=pending.pop(0);j=json.loads(p.read_text('utf-8'));log=(p.parent/'pilot.log').open('w',encoding='utf-8')
        env=os.environ.copy();env.update(MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
        process=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'pilot_geo_shift.py'),str(p)],env=env,cwd=ROOT.parents[1],stdout=log,stderr=subprocess.STDOUT)
        running[j['id']]=(process,log)
    (ROOT/'evidence/geo_pilot_status.json').write_text(json.dumps({'time':datetime.datetime.now().isoformat(),'running':list(running),'finished':finished,'pending':len(pending)},indent=2),encoding='utf-8')
    if running:time.sleep(3)
assert all(code==0 for code in finished.values()),finished
