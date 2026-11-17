"""Analyze only complete stages; never fabricate or silently substitute data."""
from pathlib import Path
import json,sys,subprocess,time,os,argparse,hashlib,psutil,csv
from run_queue import replace_retry
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs';STATE=OUT/'postprocess'
STATE.mkdir(exist_ok=True)
STAGES=['geology','main','geo_sensitivity','scenarios','contrast','cu']

def dump(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');replace_retry(tmp,p)
def ready_jobs(jobs,select,n):
    chosen=[j for j in jobs if select(j)]
    if len(chosen)!=n or not all((OUT/'jobs'/j['id']/'row.json').exists() for j in chosen):
        return False
    # The queue writes row.json before it atomically refreshes a batch CSV.
    # Wait for both, otherwise a completed last worker can race the reader.
    batches={}
    for j in chosen:batches.setdefault((j['batch'],j['kind']),set()).add(j['id'])
    for (batch,kind),expected in batches.items():
        summary=OUT/batch/('geo_profile.csv' if kind=='geo' else 'runs_summary.csv')
        if not summary.exists():return False
        with summary.open(encoding='utf-8-sig',newline='') as f:
            present={row.get('job_id') for row in csv.DictReader(f)}
        if not expected.issubset(present):return False
    return True
def stage_commands(stage):
    common=[sys.executable,'-X','utf8']
    def py(script,*args):return common+[str(ROOT/script),*args]
    return {
        'geology':[py('analyze_completed.py','geology'),py('task_env.py','make_figs.py','G1','G2')],
        'main':[py('task_env.py','s4_match_dual.py'),py('analyze_completed.py','production'),
                py('task_env.py','make_figs.py','D1','D2','D3','D4'),py('make_production_figures.py'),
                py('make_additional_results.py','layers')],
        'geo_sensitivity':[py('analyze_completed.py','geo-sensitivity'),py('make_additional_results.py','geology')],
        'scenarios':[py('analyze_extensions.py','scenarios'),py('make_extension_figures.py','scenarios')],
        'contrast':[py('analyze_extensions.py','contrast'),py('make_extension_figures.py','contrast')],
        'cu':[py('analyze_extensions.py','cu'),py('make_extension_figures.py','cu')]
    }[stage]

def cycle():
    jobs=json.loads((ROOT/'job_manifest.json').read_text('utf-8'))
    done={s for s in STAGES if (STATE/f'{s}.json').exists()}
    geo1=ready_jobs(jobs,lambda j:j['batch']=='geo_ref_G1_h2_L30',158)
    full_main=geo1 and ready_jobs(jobs,lambda j:j['batch']=='batch134_G1',268)
    contrast_dirs=list((OUT/'contrast/pl3d').glob('*'))
    valid_contrast=sum((d/'validation.json').exists() and json.loads((d/'validation.json').read_text('utf-8')).get('passed',False) for d in contrast_dirs)
    check={
      'geology':geo1 and ready_jobs(jobs,lambda j:j['batch']=='geo_ref_G0_h2_L30',158),
      'main':full_main,
      'geo_sensitivity':geo1 and ready_jobs(jobs,lambda j:j['kind']=='geo' and j.get('priority')==5,360),
      'scenarios':'main' in done and ready_jobs(jobs,lambda j:j['batch'] in ['geo_ref_G1_S1','geo_ref_G1_S2'],316) and ready_jobs(jobs,lambda j:j['batch'] in ['coupled_G1_S1','coupled_G1_S2'],24),
      'contrast':'main' in done and valid_contrast==30 and ready_jobs(jobs,lambda j:j['id'].startswith('contrast_') and j['kind']=='coupled',60) and all((OUT/'jobs'/j['id']/'row.json').exists() for j in jobs if j['id'].startswith('contrast_extra_geo_')),
      'cu':'main' in done and ready_jobs(jobs,lambda j:j['batch'].startswith('coupled_G1_Cu'),12)
    }
    for stage in STAGES:
        if stage in done or not check[stage] or (STATE/f'{stage}.failure.json').exists():continue
        commands=stage_commands(stage);start=time.time();env=os.environ.copy()
        env.update(MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
        with (STATE/f'{stage}.log').open('w',encoding='utf-8') as log:
            for cmd in commands:
                r=subprocess.run(cmd,cwd=ROOT.parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
                if r.returncode:
                    dump(STATE/f'{stage}.failure.json',{'command':cmd,'exit_code':r.returncode})
                    print(json.dumps({'stage_failed':stage,'exit':r.returncode}),flush=True);break
            else:
                dump(STATE/f'{stage}.json',{'completed':True,'runtime_s':round(time.time()-start,2),'commands':commands})
                done.add(stage);print(json.dumps({'stage_complete':stage}),flush=True)
    status={'pid':os.getpid(),'completed_stages':sorted(done),'ready':check,'required':STAGES,
            'final_document_may_be_built':len(done)==len(STAGES) and all((OUT/'jobs'/j['id']/'row.json').exists() for j in jobs)}
    dump(STATE/'status.json',status)
    return len(done)==len(STAGES)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');a=ap.parse_args()
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid!=os.getpid() and 'python' in (p.info['name'] or '').lower() and any(Path(v).name==Path(__file__).name for v in p.info['cmdline'] or []):raise RuntimeError('Postprocessor already running')
    while True:
        if cycle() or not a.watch:break
        time.sleep(10)
