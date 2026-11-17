"""Final 134-position transport and prospective productivity chain.

Execution requires all 134 selected hydraulic histories to pass. No failed or
partial state is promoted. PC is frozen only after all 134 transports pass.
"""
from pathlib import Path
from datetime import datetime
import argparse, concurrent.futures, csv, hashlib, json, math, os, subprocess, sys
import threading, time, traceback

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT.parents[1]/'formal134_run_20261112'
TARGET_KG=225.3825
LOCK=threading.RLock()
sys.path.insert(0,str(ROOT/'code'))
from atomic_reports import atomic_json, atomic_text
from transport_eligibility import transport_gate
import selected_inputs as selection
from resource_admission import MAX_WORKERS, THREADS_PER_WORKER, RESERVE_BYTES, STARTUP_PRODUCTION_WORKERS, run_bounded, wait_with_memory

def now():return datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,default=None):
    try:return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default
def write(p,value,critical=True):
    return atomic_json(p,value,critical=critical)
def phi_for_rate(rate):
    if rate != .025:raise ValueError('Formal 134 study requires Q=0.025 m3/s')
    return TARGET_KG/(2650.*rate*70.875)

def load_registry():
    return read(ROOT/'selected_input_registry.json') or selection.original_registry()


def all_positions_qualified(entries, key):
    selection.validate_ids(entries)
    return all(row.get(key) is True for row in entries)


def hydraulic_gate(c):
    """Reuse prior hydraulic eligibility with critical-source fingerprints; replay is new."""
    record=selection.selected_gate(c)
    record.update(design_phi=phi_for_rate(c['rate_m3_s']),target_planned_sand_kg=TARGET_KG)
    return record

def transport_report_state(folder):
    """A failure can hold newer partial-step masses than the last progress row."""
    folder=Path(folder)
    return read(folder/'summary.json') or read(folder/'failure.json') or read(folder/'progress.json') or {}

def report(event):
    with LOCK:
        reg=load_registry();records=[]
        for c in reg['cases']:
            cid=c['case'];stage=read(ROOT/'case_status'/f'{cid}.json',{})
            tr=transport_report_state(ROOT/'transport'/cid)
            chosen=c.get('selection',{})
            item={'case_id':cid,'rate_m3_s':c['rate_m3_s'],'stage':stage.get('stage','waiting_for_final_hydraulic_selection'),
                  'selected_method':chosen.get('selected_method'),'selected_output':chosen.get('selected_output'),
                  'recovery_fraction_of_accepted_tail_time':chosen.get('recovery_fraction_of_accepted_tail_time'),
                  'injection_duration_s':120,'nominal_injection_m3':3.,
                  'transport_method':tr.get('transport_method'),'raw_contraction_excess_m3':tr.get('raw_contraction_excess_m3'),
                  'max_remaining_contraction_excess_m3':tr.get('max_remaining_contraction_excess_m3'),
                  'local_capacity_repair':tr.get('local_capacity_repair'),
                  'target_planned_sand_kg':TARGET_KG,**{k:tr.get(k) for k in ('time_s','t_end_s','planned_sand_kg','admitted_sand_kg','withheld_sand_kg','sand_addition_stopped_at_s')}}
            for mode in ('actual','infinite'):
                result=read(ROOT/'productivity'/f'{cid}_s1_{mode}'/'summary.json') or {}
                item[f'{mode}_Np_30d_m3']=result.get('report',{}).get('30d',{}).get('Np_sc_m3')
            records.append(item)
        data={'updated_local':now(),'event':event,'report_period_s':900,'formal134_started':(STUDY/'launch.json').exists(),'cases':records,
              'selected_input_registry':str(ROOT/'selected_input_registry.json'),
              'selection_final':(ROOT/'selected_input_registry.json').exists(),
              'scope':'Equal planned sand mass; actual admitted mass is separately reported. Original hydraulic verification is reused; all transports are new explicit local contraction rearrangement runs. Single-phase productivity without new water invasion/flowback/water blocking.'}
        write(ROOT/'progress.json',data,critical=False)
        lines=['# 134位置：支撑剂与产能实时记录','',f"更新时间：{data['updated_local']}；事件：{event}。",'',
            '每15分钟及起止/异常写入。全部位置计划120秒、Q=0.025 m³/s、注液3 m³。原通过版本优先；修复/从种子重算版本仅在120秒及原独立核验通过后采用。134位置全部水力合格后统一选版，再运移；134位置全部运移合格后才事前冻结PC/C_init→实际/无限导流30天。计划砂量225.3825 kg、phi=0.048，实际入砂不足时单列，不补注。',
            'front_pause 为暂缓前缘扩展的实用近似；所列比例为其接受时长占续算接受时长，不是调用次数比例。','',
            '|算例|排量(m³/s)|采用版本|暂缓比例|阶段|计划砂量(kg)|实际入砂(kg)|未注入砂(kg)|停加砂时刻(s)|实际导流30d(m³)|无限导流30d(m³)|',
            '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for r in records:
            vals=[r.get(k) for k in ('admitted_sand_kg','withheld_sand_kg','sand_addition_stopped_at_s','actual_Np_30d_m3','infinite_Np_30d_m3')]
            fraction=r['recovery_fraction_of_accepted_tail_time']
            lines.append('|'+ '|'.join([r['case_id'],str(r['rate_m3_s']),r['selected_method'] or '待定',
                '—' if fraction is None else f'{fraction:.4%}',r['stage'],str(TARGET_KG)]+['—' if v is None else f'{v:.6g}' for v in vals])+'|')
        lines+=['','产能沿用单相油藏模型；分层滤失通过新几何和支撑分布影响产能，未新增水侵、返排、水锁机理。']
        md='\n'.join(lines)+'\n';dest=ROOT/'下游实时记录.md';atomic_text(dest,md,critical=False)
        hist=ROOT/'记录快照';hist.mkdir(exist_ok=True)
        atomic_text(hist/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+event+'.md'),md,critical=False)

def set_stage(cid,stage,**extra):
    write(ROOT/'case_status'/f'{cid}.json',{'case_id':cid,'stage':stage,'updated_local':now(),**extra},critical=False)

def checked_subprocess(name,arguments,threads=THREADS_PER_WORKER):
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]=str(threads)
    env['NUMBA_NUM_THREADS']='1'
    command=[sys.executable,'-I','-B','-X','utf8','-u',*map(str,arguments)]
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    path=logs/(name+'.log')
    if path.exists():raise FileExistsError(path)
    began=time.monotonic()
    with path.open('xb') as stream:
        p=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        launch={'started_local':now(),'pid':p.pid,'command':command,'max_threads':threads}
        write(logs/(name+'_launch.json'),launch);report('launch_'+name)
        code,resources=wait_with_memory(p)
    result={**launch,'returncode':code,'ended_local':now(),'wall_s':time.monotonic()-began,'resource_usage':resources}
    write(logs/(name+'_exit.json'),result);report('exit_'+name)
    return code

def run_transport(item):
    cid=item['case_id'];set_stage(cid,'transport_running')
    selection.confirm_sources(item)
    write(ROOT/'case_sources'/f'{cid}.json',item)
    code=checked_subprocess('transport_'+cid,[ROOT/'code/run_proppant_history.py','--hydraulic',item['hydraulic_directory'],
        '--output',ROOT/'transport'/cid,'--case-id',cid,'--design-phi',item['design_phi'],
        '--target-planned-sand-kg',TARGET_KG,'--max-dt',.02,
        '--verified-source-contract',selection.contract_path(cid)])
    tr=read(ROOT/'transport'/cid/'summary.json');ok,reason=transport_gate(tr,ROOT/'transport'/cid)
    item.update(transport_returncode=code,transport_eligible=code==0 and ok,transport_summary=tr)
    if code!=0 or not ok:item['exclusion_reasons'].append(reason or 'transport_execution_failed')
    item['actual_sand_equals_plan']=bool(tr and abs(tr.get('admitted_sand_kg',0)-TARGET_KG)<=1e-6)
    set_stage(cid,'transport_passed' if item['transport_eligible'] else 'transport_excluded',reasons=item['exclusion_reasons'])
    report('transport_outcome_'+cid)
    return item

def production_job(job):
    cid,mode=job
    return {'case_id':cid,'mode':mode,'returncode':checked_subprocess('production_'+cid+'_'+mode,
        [ROOT/'code/run_productivity_job.py','--case',cid,'--mode',mode,'--threads',THREADS_PER_WORKER])}

def preflight():
    selection.preflight()
    reg=selection.original_registry();assert len(reg['cases'])==134
    source_rows=read(ROOT/'source_copy_manifest.json')
    core=[r for r in source_rows if '/code/productivity/' in Path(r['target']).as_posix()]
    for row in core:assert sha(row['target'])==row['source_sha256'],row['target']
    assert len([r for r in core if r['target'].endswith('.py')])==9
    for c in reg['cases']:
        assert sha(c['config'])==c['config_sha256']
        cfg=read(c['config']);assert cfg['final_time_s']==120
        assert cfg['injection_rate_m3_s']==.025 and c['rate_m3_s']==.025 and cfg['actual_max_dt_s']==.5
        Path(c['output']).resolve().relative_to((STUDY/'r').resolve())
        assert cfg['leakoff_pressure_model']=='bounded_outflow_valve'
        assert abs(2650*c['rate_m3_s']*phi_for_rate(c['rate_m3_s'])*70.875-TARGET_KG)<1e-8
    implementation=read(ROOT/'implementation_manifest.json')
    for row in implementation['code']:
        assert sha(ROOT/row['path'])==row['sha256'],'Downstream implementation changed since offline checks: '+row['path']
    for row in implementation['inputs']:
        assert sha(ROOT/row['path'])==row['sha256'],'Downstream input changed since offline checks: '+row['path']
    for row in implementation.get('dependencies',[]):
        assert sha(row['path'])==row['sha256'],'Shared selection dependency changed: '+row['path']
    return {'passed':True,'cases':134,'core_python_files_unchanged':9,'target_planned_sand_kg':TARGET_KG,
            'no_simulation_started':True,'checked_local':now()}

def run(wait):
    preflight()
    if (ROOT/'launch.json').exists():raise FileExistsError('Downstream chain already claimed; inspect outcomes before resuming.')
    claim={'started_local':now(),'pid':os.getpid(),'max_workers':MAX_WORKERS,'max_threads_per_worker':THREADS_PER_WORKER,
        'resource_admission':{'system_reserve_bytes':RESERVE_BYTES,'production_first_real_tasks':STARTUP_PRODUCTION_WORKERS,
            'production_budget':'max(2GiB,1.5*observed peak_wset) after first four real completions','new_task_interval_s':2},
        'hydraulic_registry_sha256':sha(STUDY/'registry.json'),'implementation_manifest_sha256':sha(ROOT/'implementation_manifest.json'),
        'target_planned_sand_kg':TARGET_KG,'report_period_s':900,'selection_source':str(selection.SELECTION),
        'selection_policy':'Exact completed DS11 hydraulic cohort with historical all-134 verification; rerun all 134 transports under the explicit local contraction repair. Freeze PC only after all 134 new transports pass.'}
    with (ROOT/'launch.json').open('x',encoding='utf-8') as handle:
        json.dump(claim,handle,ensure_ascii=False,indent=2)
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(900):report('periodic_15min')
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start();report('driver_started')
    try:
        while True:
            selection_state=selection.load_selection()
            if selection.selection_ready(selection_state):break
            if (selection.RECOVERY/'driver_failure.json').exists():raise RuntimeError('Recovery queue driver failed; final 134-position selection unavailable.')
            if not wait:raise RuntimeError('All-134 passing hydraulic selection incomplete; use --wait-for-hydraulics.')
            time.sleep(10)
        assert sha(STUDY/'registry.json')==claim['hydraulic_registry_sha256'],'Hydraulic registry changed during wait'
        assert sha(ROOT/'implementation_manifest.json')==claim['implementation_manifest_sha256'],'Downstream manifest changed during wait'
        preflight()  # Recheck frozen downstream sources before creating any scientific output.
        reg=selection.selected_registry(selection.load_selection())
        selection.publish_selected(ROOT/'selected_input_registry.json')
        report('hydraulic_versions_selected')
        entries=[hydraulic_gate(c) for c in reg['cases']]
        eligible=[r for r in entries if r['hydraulic_eligible']]
        for r in entries:
            if not r['hydraulic_eligible']:set_stage(r['case_id'],'hydraulic_excluded',reasons=r['exclusion_reasons'])
        selection.publish_eligibility(ROOT/'hydraulic_eligibility.json')
        write(ROOT/'hydraulic_verification_reuse.json',{'reused_from':str(selection.DS11),
            'selected_registry_sha256':sha(ROOT/'selected_input_registry.json'),
            'prior_eligibility_sha256':sha(ROOT/'hydraulic_eligibility.json'),
            'fresh_hydraulic_verification':False,'transport_replay_required_for_all_134':True,
            'scope':'Original DS11 hydraulic checks reused; new transport replay does not re-run the independent hydraulic verifier.'})
        if not all_positions_qualified(entries,'hydraulic_eligible'):
            write(ROOT/'completed.json',{'ended_local':now(),'status':'selected_hydraulics_require_repair','registered_count':134,
                'hydraulic_candidates':len(eligible),'transport_started':False,'productivity_started':False,
                'scientific_chain_complete':False,'excluded_cases':[r for r in entries if not r['hydraulic_eligible']]})
            return 2
        if eligible:
            converted=run_bounded(eligible,run_transport,stage='transport',root=ROOT)
            byid={r['case_id']:r for r in converted}
            entries=[byid.get(r['case_id'],r) for r in entries]
        qualified=[r for r in entries if r.get('transport_eligible')]
        write(ROOT/'transport_outcomes.json',{'resolved':134,'cases':entries,'all_134_transport_eligible':all_positions_qualified(entries,'transport_eligible')})
        if not all_positions_qualified(entries,'transport_eligible'):
            write(ROOT/'completed.json',{'ended_local':now(),'status':'transport_requires_repair_before_pc_freeze','registered_count':134,
                'hydraulic_candidates':134,'transport_qualified':len(qualified),'productivity_started':False,
                'scientific_chain_complete':False,'excluded_cases':[r for r in entries if not r.get('transport_eligible')]})
            return 2
        cohort={'frozen_local':now(),'before_any_new_productivity':True,'registered_cases':entries,
            'qualified_cases':[r['case_id'] for r in qualified],
            'study':'formal134_registered_scientific_sources_v3', 'registered_count':len(reg['cases']),
            'selected_input_registry_sha256':sha(ROOT/'selected_input_registry.json'),
            'eligibility_rule':'Only selected 120s original-verifier-passing hydraulic histories and complete transport qualify; original passing histories take priority. Recovery front-pause approximation and accepted time fraction remain explicit. Failed/resource-stopped positions remain exclusions. Equal planned mass does not imply equal actual admitted mass.',
            'qualified_positions':[r['case_id'] for r in qualified]}
        write(ROOT/'pilot_cohort_frozen.json',cohort)
        assert not list((ROOT/'productivity').glob('*/summary.json')),'Production existed before prediction freeze'
        freeze_code=checked_subprocess('freeze_prediction',[ROOT/'code/freeze_pc.py',*[r['case_id'] for r in qualified]])
        if freeze_code:raise RuntimeError('Prospective PC freeze failed')
        for r in qualified:set_stage(r['case_id'],'productivity_running')
        jobs=[(r['case_id'],mode) for r in qualified for mode in ('actual','infinite')]
        production=run_bounded(jobs,production_job,stage='production',root=ROOT)
        verification=None
        if all(r['returncode']==0 for r in production):
            verification=checked_subprocess('verify_productivity',[ROOT/'code/verify_productivity.py'])
        if verification==0:
            for r in qualified:set_stage(r['case_id'],'complete_chain_verified',actual_sand_equals_plan=r['actual_sand_equals_plan'])
        else:
            for r in qualified:set_stage(r['case_id'],'productivity_requires_review')
        write(ROOT/'completed.json',{'ended_local':now(),'status':'all_134_chains_verified' if verification==0 else 'productivity_failed_or_unverified',
              'all_registered_hydraulic_outcomes_recorded':True,'hydraulic_candidates':len(eligible),'transport_qualified':len(qualified),
              'scientific_chain_complete':len(qualified)==len(reg['cases']) and verification==0,'production':production,'verification_returncode':verification,
              'qualified_positions':cohort['qualified_positions'],'registered_count':len(reg['cases']),'excluded_cases':[r for r in entries if not r.get('transport_eligible')]})
        return 0 if verification==0 else 1
    except BaseException as error:
        write(ROOT/'driver_failure.json',{'failed_local':now(),'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
        raise
    finally:
        stop.set();thread.join(timeout=5);report('driver_ended')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--wait-for-hydraulics',action='store_true');args=ap.parse_args()
    if args.preflight:print(json.dumps(preflight(),ensure_ascii=False,indent=2))
    else:raise SystemExit(run(args.wait_for_hydraulics))
