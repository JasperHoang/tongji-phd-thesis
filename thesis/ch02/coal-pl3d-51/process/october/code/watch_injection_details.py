"""Refresh the existing depth/injected-volume files from certified states only.

No solver or website mutation. Terminal qualification needs the execution,
native validation and independent terminal audit. Polls every 15 seconds.
"""
import csv
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import psutil
import numpy as np
from continuation_publication import read, write, sha
import equal_volume_plot_core as core
from volume_schedule import pumped, rate_at
from parallel_repair_progress import read_progress, markdown as repair_markdown
from injection_recovery_tracking import recovery_groups, merge_formal, restored_prefix
from validated_prefix_reporting import validated_prefix
from validated_component_prefix import validated_component_prefix
from revoked_prefix_reporting import select_revoked_prefix
from accepted_diagnostic_selection import select_terminal
from accepted_component_terminal import select_component_terminal

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'equal_volume_20261030'
ACC=BASE/'accelerated_v29'
DEST=ROOT/'独立清单/逐深度注液时长与注液量_20261030_103243'
STATUS=ROOT/'verification/injection_details_watcher.json'
core.WET_MODES.update('accelerated_volume_v'+str(n) for n in (29,30,31,32))


def alive(x):
    try:
        p=psutil.Process(x['pid'])
        created=x.get('created',x.get('create_time'))
        return created is not None and abs(p.create_time()-created)<.001 and p.cmdline()==x['command']
    except (psutil.Error,KeyError):return False


def atomic_text(path,text):
    p=Path(path);tmp=p.with_name(p.name+'.details.tmp')
    tmp.write_text(text,encoding='utf-8');tmp.replace(p)


def terminal(run):
    files=[run/'execution.json',run/'results/validation.json',run/'independent_continuation_audit.json']
    if not all(p.exists() for p in files):return False
    e,v,a=[read(p) for p in files]
    return bool(e.get('return_code')==0 and e.get('native_reached_target') and e.get('sources_unchanged')
                and e.get('native_validation_passed') and v.get('passed')
                and a.get('passed') and a.get('require_terminal'))


def apply_manual_scope(rows, scope):
    """Presentation only: retain every original numeric, history and evidence field."""
    abandoned=set(scope.get('abandoned_depths_m',[]))
    retained=set(scope.get('stopped_retained_success_depths_m',[]))
    assert not (abandoned & retained)
    assert all(type(d) is int and d in range(1950,2101,3) for d in retained)
    assert all(type(d) is int and d in range(1950,2101,3) for d in abandoned)
    for row in rows:
        row['status_before_manual_scope']=row['status']
        is_abandoned=row['depth_m'] in abandoned
        is_retained=row['depth_m'] in retained
        stopped=is_abandoned or is_retained
        row['manual_scope_abandoned']=is_abandoned
        row['manual_scope_retained_success']=is_retained
        row['planning_status']='不再安排' if stopped else '原分支计划'
        row['tail_rate_display']='不再安排' if stopped else f"{row['tail_rate_m3_min']:g}"
        row['planned_final_elapsed_display']='不再安排' if stopped else f"{row['planned_final_elapsed_s']:.4f}"
        row['planned_schedule_display']='不再安排（原计划保留在JSON/CSV）' if stopped else ' → '.join(f"{s['rate_m3_s']*60:g}" for s in row['planned_schedule'])
        row['switch_elapsed_display']='不再安排（原切换记录保留）' if stopped else (' / '.join(f"{t:.6f}" for t in row['switch_elapsed_s']) or '—')
        if is_abandoned:row['status']='用户放弃／保留结果'
        if is_retained:row['status']='成功保留／已停止'


def manual_scope_lines(scope):
    """Latest manual rule is rendered from the freshly read scope, not a fixed queue."""
    def depths(key):
        values=scope.get(key,[])
        assert isinstance(values,list) and all(type(d) is int for d in values)
        return '、'.join(str(d) for d in values)+' m' if values else '无'
    limit=scope['max_remaining_m3_for_new_case']
    assert isinstance(limit,(int,float)) and not isinstance(limit,bool) and 0<=limit<=3.6
    focus=scope.get('focus_after_depth_m')
    focus_text=f' 后续重点在 {focus:g} m 之后加密。' if focus is not None else ''
    return [
        f"**最新人工安排：**现有计算继续；明确放弃 {depths('abandoned_depths_m')}，保留现有结果，不再安排后续计算。除正在计算的案例外，剩余未注入量大于 {limit:g} m³ 的案例不再新开。"+focus_text,
        f"**成功保留并停止：{depths('stopped_retained_success_depths_m')}。**按用户选择纳入成果图；本明细保留实际时长和注液量。",
        f"**首补：{depths('first_supplement_depths_m')}；后续候选：{depths('later_candidate_depths_m')}。**名单表示安排顺序，不代表已启动或已验收。",'']


def run():
    lock=STATUS.with_suffix('.lock')
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    original=read(DEST.with_suffix('.json'))
    prior={int(x['depth_m']):x for x in original['rows']}
    backup=DEST.parent/'历史快照'/('自动更新前_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    backup.mkdir(parents=True)
    for ext in ('.md','.csv','.json'):shutil.copy2(DEST.with_suffix(ext),backup/DEST.with_suffix(ext).name)
    hash_cache={};state_cache={};prefix_cache={};revoked_cache={};diagnostic_cache={};component_cache={};component_terminal_cache={};last_identity=None;last_complete=set()
    try:
        while True:
            try:
                manual_scope=read(ROOT/'verification/current_manual_scope_latest.json')
                comparison=read(BASE/'comparison.json');base_rows={x['case_id']:x for x in comparison['source_rows']}
                formal={x['case_id']:x for x in read(BASE/'launches.json')}
                accelerated=read(ACC/'launches.json') if (ACC/'launches.json').exists() else []
                merge_formal(formal, accelerated)
                groups=recovery_groups(ROOT)
                for n in groups:
                    path=ROOT/f'a{n}/formal_launches.json'
                    if path.exists():
                        merge_formal(formal, read(path))
                probes=[]
                for name in ('preflight_launches.json','handoff_probe_launches.json','damping_probe_launches.json'):
                    if (ACC/name).exists():probes.extend(x for x in read(ACC/name) if alive(x))
                for n in groups:
                    path=ROOT/f'a{n}/probe_launches.json'
                    if path.exists():probes.extend(x for x in read(path) if alive(x))
                live_probes={x['case_id'] for x in probes};rows=[];errors=[]
                for cid,base in sorted(base_rows.items(),key=lambda kv:kv[1]['depth_m']):
                    depth=int(base['depth_m']);cfg=base['config'];seed=base['seed_time_s']
                    elapsed=base['elapsed_s'];added=base['added_volume_m3'];source=Path(base['source'])
                    source_hash=base['source_sha256'];qualified=bool(base['qualified_volume'])
                    last_accepted=None;current=formal.get(cid);is_live=bool(current and alive(current));revoked=None
                    key=(str(source),source_hash)
                    if key not in hash_cache:
                        assert sha(source)==source_hash
                        hash_cache[key]=True
                    if current and current.get('variant','').startswith('accelerated_volume_'):
                        d=Path(current['output']);qualified=False
                        if (d/'config.json').exists():cfg=read(d/'config.json')
                        entries=core.tail_records(d/'capture/accepted_full_index.jsonl')
                        progress=read(d/'progress.json') if (d/'progress.json').exists() else None
                        if progress:entries=[x for x in entries if x['time_s']<=progress['time_s']+1.e-9]
                        entries,progress,revoked=select_revoked_prefix(ROOT,cid,current,is_live,entries,progress,revoked_cache)
                        if entries:
                            entry=entries[-1];key=(str(d),entry['full_state']['sha256'])
                            if revoked:key=(*key,json.dumps(revoked['original_metadata_sha256'],sort_keys=True))
                            if key not in state_cache:
                                core.WET_MODES.add(read(d/'continuation_manifest.json')['mode'])
                                state,info=core.from_full(d,entry)
                                raw_time=float(state['time_s']);new_added=pumped(cfg,raw_time,info['seed_time_s'])
                                fluid=float(np.sum(state['aperture_m'])*state['hx_m']*state['hy_m'])
                                expected=info['seed_volume_m3']+new_added
                                assert abs(fluid+info['leakoff_m3']-expected)/max(expected,1.e-15)<=1.e-6
                                assert np.min(state['fluid_pressure_pa'][state['active']])>=0
                                state_cache[key]=(raw_time-info['seed_time_s'],new_added,info['source'],info['source_sha256'])
                            elapsed,added,src,source_hash=state_cache[key];source=Path(src)
                            last_accepted=progress.get('updated_utc') if progress else None
                        elif (d/'continuation_manifest.json').exists():
                            elapsed,added,src,source_hash=restored_prefix(d,cfg);source=Path(src)
                        qualified=terminal(d)
                        if revoked:assert not qualified
                        if qualified:
                            assert entries and abs(added-3.6)<1.e-7
                    retained=validated_prefix(ROOT,cid,source_hash,qualified,is_live,prefix_cache,current)
                    component=validated_component_prefix(ROOT,cid,source_hash,qualified,is_live,component_cache,current)
                    if component:retained=component
                    if retained:
                        cfg=retained['cfg'];seed=retained['seed'];elapsed=retained['elapsed'];added=retained['added']
                        source=retained['source'];source_hash=retained['source_hash'];last_accepted=retained['last_accepted']
                        revoked=None  # Retraction remains in the sealed ancestry; this is its audited successor.
                    diagnostic=select_terminal(ROOT,cid,source_hash,current,is_live,diagnostic_cache)
                    if diagnostic:
                        cfg=diagnostic['cfg'];seed=diagnostic['seed'];elapsed=diagnostic['elapsed'];added=diagnostic['added']
                        source=diagnostic['source'];source_hash=diagnostic['source_hash'];last_accepted=diagnostic['last_accepted']
                        qualified=True;retained=None;revoked=None;component=None
                    component_terminal=select_component_terminal(ROOT,cid,source_hash,current,is_live,component_terminal_cache)
                    if component_terminal:
                        assert diagnostic is None
                        cfg=component_terminal['cfg'];seed=component_terminal['seed'];elapsed=component_terminal['elapsed'];added=component_terminal['added']
                        source=component_terminal['source'];source_hash=component_terminal['source_hash'];last_accepted=component_terminal['last_accepted']
                        qualified=True;retained=None;revoked=None;component=None
                    assert -1.e-10<=added<=3.6+1.e-7
                    schedule=cfg.get('injection_schedule',[{'start_time_s':seed,'rate_m3_s':cfg['injection_rate_m3_s']}])
                    actual_time=seed+elapsed
                    executed=[s for s in schedule if s['start_time_s']<actual_time-1.e-10]
                    rates=' → '.join(f"{s['rate_m3_s']*60:g}" for s in executed)
                    switches=[float(s['start_time_s']-seed) for s in schedule[1:]]
                    tail=float(schedule[-1]['rate_m3_s']*60)
                    status='已验收' if qualified else ('正式计算中' if is_live else ('单步核验中' if cid in live_probes else '未完成／待调整'))
                    if not qualified and current and Path(current['output']).joinpath('execution.json').exists():
                        if read(Path(current['output'])/'execution.json').get('return_code')==0:status='已达目标／待独立验收'
                    if retained:status='单步核验中' if cid in live_probes else '有效前缀已核验／待续算'
                    if revoked:status='已撤回超限尾步／有效前缀待续算'
                    old=prior.get(depth,{})
                    row=dict(depth_m=depth,case_id=cid,rate_schedule_m3_min=rates,planned_schedule=schedule,
                        switch_elapsed_s=switches,tail_rate_m3_min=tail,accepted_elapsed_s=elapsed,
                        added_injection_m3=added,remaining_added_injection_m3=max(0.,3.6-added),
                        planned_final_elapsed_s=elapsed if qualified else cfg['final_time_s']-seed,
                        remaining_simulated_time_s=0. if qualified else max(0.,cfg['final_time_s']-actual_time),target_added_injection_m3=3.6,
                        status=status,seed_excluded=True,new_rate_applied=actual_time>schedule[-1]['start_time_s']+1.e-10,
                        last_accepted_utc=last_accepted,evidence=str(source),source_sha256=source_hash,
                        change_from_prior_s=elapsed-old.get('accepted_elapsed_s',elapsed),
                        change_from_prior_m3=added-old.get('added_injection_m3',added),
                        original_failure_category=old.get('failure_category',old.get('original_failure_category')),
                        original_failure_reason=old.get('failure_reason',old.get('original_failure_reason')),
                        live_process={'pid':current['pid'],'created':current.get('created'),'command':current['command']} if is_live else None,
                        revoked_tail_reporting=revoked,
                        component_prefix_manifest=component['info']['component_manifest_sha256'] if component else None,
                        component_terminal_audit=component_terminal['audit_path'] if component_terminal else None,
                        terminal_evidence_kind='accepted_component_terminal' if component_terminal else 'accepted_diagnostic_terminal' if diagnostic else 'adopted_component_nonterminal_prefix' if component else 'existing_qualification_protocol',
                        diagnostic_terminal_audit=diagnostic['audit_path'] if diagnostic else None)
                    rows.append(row)
                assert len(rows)==51 and [x['depth_m'] for x in rows]==list(range(1950,2101,3))
                complete={x['case_id'] for x in rows if x['status']=='已验收'}
                apply_manual_scope(rows,manual_scope)
                repair_progress=read_progress(ROOT)
                identity=hashlib.sha256(json.dumps([rows,repair_progress,manual_scope],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                now=datetime.now(timezone.utc);local=now.astimezone(timezone(timedelta(hours=8)))
                if identity!=last_identity:
                    counts=dict(Counter(x['status'] for x in rows))
                    result=dict(captured_utc=now.isoformat(),captured_beijing=local.isoformat(),document_updated_utc=now.isoformat(),
                        source_snapshot=str(BASE/'comparison.json'),basis='实际种子后注液记录；3.6m³终点验收与用户成功保留分别记录',
                        status_counts=counts,row_count=51,verified_source_hash_count=51,rows=rows,
                        note='经独立原九项核验并完整封存的有效前缀计入实际已注入量，不代表正式运行或终点完成；未通过试算不计入。已验收须有原始执行、验证与独立终点审计。',repair_progress=repair_progress,manual_scope=manual_scope)
                    lines=['# 各深度注液时长与注液量明细','',f'最近更新：**{local:%Y-%m-%d %H:%M:%S}（北京时间）**。每15秒检查一次；已接受结果、验收状态或修复进展变化即更新。','',
                        f'**已验收 {len(complete)}/51 例；正式计算中 {counts.get("正式计算中",0)} 例；单步核验中 {counts.get("单步核验中",0)} 例。**','',
                        '时长从原始种子结束后起算，注液量为种子后的累计泵入量，不含种子体积，也不是当前裂缝储液量。3.6 m³ 为原统一目标；明确放弃的案例保留实测结果，不再续算。',
                        '历史排量保持不变；经原九项独立核验并完整封存的有效前缀计入实际已注入量，尚未达到3.6 m³者不计为终点完成。计划终点是模拟时间，不能据此推算剩余等待时间。未通过试算、撤销步和重复分支不累加。',
                        '“已执行排量”仅列已有正时长的阶段；“后续排量”是仍安排计算的正式分支计划；明确放弃者标为“不再安排”，仍在核验的案例尚未确认新的高排量。相同注液体积不代表相同排量历史或相同裂缝结果。','',
                        '| 深度 / m | 已接受注液时长 / s | 累计新增注液量 / m³ | 剩余 / m³ | 已执行排量 / m³/min | 后续排量 / m³/min | 计划最终时长 / s | 状态 |',
                        '|---:|---:|---:|---:|:---|---:|---:|:---|']
                    lines[4:4]=manual_scope_lines(manual_scope)
                    for x in rows:lines.append(f"| {x['depth_m']} | {x['accepted_elapsed_s']:.4f} | {x['added_injection_m3']:.6f} | {x['remaining_added_injection_m3']:.6f} | {x['rate_schedule_m3_min']} | {x['tail_rate_display']} | {x['planned_final_elapsed_display']} | {x['status']} |")
                    lines+=repair_markdown(repair_progress)
                    lines+=['','## 分段排量切换记录','','切换时刻同样为种子后的模拟时间；尚未越过的切换点属于原计划。明确放弃者不再安排切换，原数值仍完整保留于JSON/CSV。','',
                        '| 深度 / m | 切换时刻 / s | 完整分段排量计划 / m³/min |','|---:|:---|:---|']
                    for x in rows:
                        switches=x['switch_elapsed_display']
                        rates=x['planned_schedule_display']
                        lines.append(f"| {x['depth_m']} | {switches} | {rates} |")
                    lines+=['','原失败原因和旧版数据保存在本目录的历史快照与《24例未完成原因核查》中。CSV、JSON保留完整数值精度和来源证据。原网页显示未被本更新程序改动。','']
                    out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader()
                    for x in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in x.items()})
                    atomic_text(DEST.with_suffix('.json'),json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
                    atomic_text(DEST.with_suffix('.csv'),'\ufeff'+out.getvalue())
                    atomic_text(DEST.with_suffix('.md'),'\n'.join(lines))
                    assert read(DEST.with_suffix('.json'))['row_count']==51
                    with DEST.with_suffix('.csv').open(encoding='utf-8-sig',newline='') as f:assert len(list(csv.DictReader(f)))==51
                    last_identity=identity
                write(STATUS,dict(pid=os.getpid(),created=psutil.Process().create_time(),updated_utc=now.isoformat(),
                    status='running',qualified_count=len(complete),newly_qualified=sorted(complete-last_complete) if last_complete else [],
                    row_count=51,interval_seconds=15,md=str(DEST.with_suffix('.md')),md_sha256=sha(DEST.with_suffix('.md')),
                    actual_formal_count=sum(x['live_process'] is not None for x in rows),actual_probe_count=len(probes),
                    original_website_modified=False,solver_processes_modified=False))
                last_complete=complete
            except Exception as error:
                write(STATUS,dict(pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),status='read_or_validation_retry',
                    error=repr(error),traceback=traceback.format_exc(),previous_valid_documents_retained=True))
            time.sleep(15)
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':run()
