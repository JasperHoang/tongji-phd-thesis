"""Launch the authorized six-case rate comparison with 15-minute disk reports."""
from pathlib import Path
from datetime import datetime
import argparse,concurrent.futures,csv,hashlib,json,os,subprocess,sys,threading,time,traceback

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'rate_sensitivity_20261111'
LOCK=threading.RLock()
ORDER=('u020_q020','u020_q025','u072_q025','u072_q020','u052_q025','u052_q020')
def now(): return datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default

def prepare():
    if (STUDY/'registry.json').exists(): raise FileExistsError(STUDY/'registry.json')
    cases=[]
    for case in ORDER:
        uid,rate=case.split('_');q={'q020':.02,'q025':.025}[rate]
        parent=ROOT/'configs'/f'{uid}_layered_pi.json'
        cfg=read(parent);cfg.update(name=f'B106_{case}_layered_120s_valve_dt05',
            description='Fresh constant-rate comparison; identical geology, grid, bounded outflow valve, dt cap and seed construction method; no continuation.',
            injection_rate_m3_s=q,actual_max_dt_s=.5,
            leakoff_pressure_model='bounded_outflow_valve',
            leakoff_constraint='bounded_outflow_valve_no_inflow_with_absolute_pressure_guard')
        assert cfg['final_time_s']==120 and cfg['geology']['carter_multiplier']==1
        target=STUDY/'configs'/f'{case}.json';write(target,cfg)
        cases.append({'case':case,'position':uid,'rate_m3_s':q,'target_s':120.,'nominal_injection_m3':120*q,
            'config':str(target),'config_sha256':sha(target),'parent_config':str(parent),'parent_sha256':sha(parent),
            'output':str(ROOT/'runs'/f'rate_{case}_valve_dt05')})
    for uid in ('u020','u052','u072'):
        pair=[read(Path(c['config'])) for c in cases if c['position']==uid]
        diffs=[k for k in pair[0] if pair[0][k]!=pair[1][k]]
        assert set(diffs)=={'name','injection_rate_m3_s'},diffs
    code=[{'path':str(p.relative_to(ROOT/'code')),'sha256':sha(p)} for p in sorted((ROOT/'code').rglob('*.py'))]
    write(STUDY/'registry.json',{'created_local':now(),'user_authorized':True,'formal134':False,'cases':cases,
          'rate_only_pair_differences':['name','injection_rate_m3_s'],'code':code,
          'seed_policy':'Same radial radius and elastic-equilibrated M seed method. Seed time, width and volume depend on Q; actual input includes seed and is reported explicitly.',
          'selected_higher_rate':.025,'upper_rate_030_not_launched':True,'all_runs_from_seed':True,
          'pressure_model_for_all_times':'bounded_outflow_valve','max_attempt_dt_s':.5})
    (STUDY/'task_plan.md').write_text('''# 120秒排量配对试算

用户已授权开展0.025 m³/s代表位置试算。u020/u052/u072各设0.020与0.025 m³/s，从各自一致方法的种子起算至120秒。固定地层、网格、Carter和黏度；全程采用同一有界外滤失模型，实际试步上限0.5秒。旧分段续算只作历史参考。

- [x] 准备六个独立配置，核查每一位置仅名称和排量不同。
- [ ] 运行完整六例并保存拒绝/接受状态及15分钟Markdown。
- [ ] 独立检查每例真实120秒结果与局部/全局收支；失败不进入下游。
- [ ] 对完成者比较共同时间、滤失、前缘开度、接触及源压力；据证据决定额外敏感性。
- [ ] 将合格水力历史接入固定总砂量的运移及产能模拟，事前冻结预测。
- [ ] 更新图件与本地图集，保留失败结局和方法限制。

0.030 m³/s是后续上界候选，本阶段未启动。保持120秒；正式134须另经代表集核查后放行。
''',encoding='utf-8')
    (STUDY/'notes.md').write_text('# 排量试算记录\n\n初始化与排量相关，因此记录各例实际种子液量和时间，不声称不同排量拥有完全相同的种子开度。报告只读取当前接受分支；拒绝试步不计作进度。\n',encoding='utf-8')
    report('prepared')

def report(event):
    with LOCK:
        reg=read(STUDY/'registry.json'); rows=[]
        for c in reg['cases']:
            out=Path(c['output']);exitrow=read(STUDY/'logs'/f"{c['case']}_exit.json")
            launch=read(STUDY/'logs'/f"{c['case']}_launch.json")
            summary=read(out/'summary.json');accept=read(out/'hydraulic_acceptance.json')
            state='待计算' if not launch else '计算中'
            if exitrow:state='120秒核验通过' if accept and accept.get('passed') else ('到达120秒但核验未通过' if summary and summary.get('reached_final_time') else '未达120秒')
            values={};hist=[]
            try:
                hist=list(csv.DictReader((out/'history.csv').open(encoding='utf-8-sig',newline='')))
                if hist:
                    r=hist[-1]
                    values={k:float(r[k]) for k in ('time_s','volume_m3','leakoff_m3','length_m','height_m','mass_relative_error','n_closed_cells')}
                    values['input_including_seed_m3']=float(hist[0]['volume_m3'])+float(r['pumped_since_seed_m3'])
                    values['accepted_states']=len(hist)
            except (OSError,ValueError,KeyError,TypeError): pass
            rows.append({**c,'state':state,'values':values,'exit':exitrow})
        stamp=now();data={'updated_local':stamp,'event':event,'period_seconds':900,'formal134_started':False,'cases':rows}
        write(STUDY/'progress.json',data)
        lines=['# 120秒排量试算实时记录','',f'更新时间：{stamp}；事件：{event}。',
            '','每15分钟更新，启动、结束和异常另存快照。本表为六个代表位置/排量算例，正式134组尚未启动。',
            '','|算例|Q(m³/s)|状态|接受时间(s)|含种子输入(m³)|缝内液量(m³)|滤失(m³)|缝长(m)|缝高(m)|接触格数|收支相对误差|接受状态数|',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        keys=('time_s','input_including_seed_m3','volume_m3','leakoff_m3','length_m','height_m','n_closed_cells','mass_relative_error','accepted_states')
        for r in rows:
            nums=[('—' if k not in r['values'] else f"{r['values'][k]:.6g}") for k in keys]
            lines.append('|'+ '|'.join([r['case'],f"{r['rate_m3_s']:.3f}",r['state']]+nums)+'|')
        lines += ['','不同终止时间的末态不能用来比较120秒滤失效应。各排量从自己的种子状态起算，种子及泵注量均计入收支。']
        md='\n'.join(lines)+'\n'
        dest=STUDY/'排量试算实时记录.md';tmp=dest.with_suffix('.tmp');tmp.write_text(md,encoding='utf-8');tmp.replace(dest)
        history=STUDY/'记录快照';history.mkdir(exist_ok=True)
        token=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        (history/f'{token}_{event}.md').write_text(md,encoding='utf-8')

def run_one(c):
    case=c['case'];out=Path(c['output']);config=Path(c['config'])
    assert sha(config)==c['config_sha256']
    if out.exists():raise FileExistsError(out)
    logdir=STUDY/'logs';logdir.mkdir(exist_ok=True)
    with (logdir/f'{case}.log').open('wb') as stream:
        started=time.monotonic()
        command=[sys.executable,'-I','-B','-X','utf8','-u',str(ROOT/'code/run_rate_case.py'),'--config',str(config),'--output',str(out),'--threads','4']
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        launch={'case':case,'started_local':now(),'pid':process.pid,'command':command,'config_sha256':sha(config)}
        write(logdir/f'{case}_launch.json',launch);report('launch_'+case)
        code=process.wait()
    verification_code=None
    summary=read(out/'summary.json')
    if code==0 and summary and summary.get('reached_final_time'):
        with (logdir/f'{case}_verification.log').open('wb') as stream:
            verification_code=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(ROOT/'code/verify_hydraulic.py'),str(out),'120'],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode
    result={**launch,'ended_local':now(),'returncode':code,'verification_returncode':verification_code,'wall_s':time.monotonic()-started}
    write(logdir/f'{case}_exit.json',result);report('exit_'+case)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result

def run():
    if (STUDY/'launch.json').exists():raise FileExistsError('Batch already launched; do not rerun.')
    reg=read(STUDY/'registry.json');assert reg
    for row in reg['code']:assert sha(ROOT/'code'/row['path'])==row['sha256'],row['path']
    write(STUDY/'launch.json',{'started_local':now(),'pid':os.getpid(),'workers':3,'blas_threads_per_case':4,'report_period_s':900})
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(900):report('periodic_15min')
    t=threading.Thread(target=heartbeat,daemon=True);t.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(run_one,reg['cases']))
        write(STUDY/'completed.json',{'ended_local':now(),'results':results,'all_passed':all(r['returncode']==0 and r['verification_returncode']==0 for r in results)})
    except BaseException as exc:
        write(STUDY/'driver_failure.json',{'local':now(),'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
    finally:
        stop.set();t.join(timeout=5);report('driver_ended')
    return 0 if all(r['returncode']==0 and r['verification_returncode']==0 for r in results) else 1

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--report',action='store_true');args=ap.parse_args()
    if args.prepare:prepare()
    elif args.report:report('manual_check')
    else:raise SystemExit(run())
