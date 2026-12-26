"""Publish actual accepted states and independently qualified equal-volume results."""
from __future__ import annotations
import argparse, copy, hashlib, html, json, os, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import equal_volume_plot_core as core
from equal_volume_plot_core import np, plt, read, write, sha, ROOT
from maintain_priority_capacity import actual_processes
from volume_schedule import pumped
from live_update import publish_revision

BASE=ROOT/'equal_volume_20261030'
OUT=BASE/'figures'
STATUS=ROOT/'verification/equal_volume_updates_status.json'
MODE='equal_volume_two_rate_continuation_v27'

def utc():return datetime.now(timezone.utc).isoformat()
def atomic_text(path,text):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(text,'utf-8');temporary.replace(path)

def checkpoint_state(job):
    source=Path(job['source']);path=source/job['checkpoint']
    assert sha(path)==job['checkpoint_sha256']
    assert sha(path.with_name(path.stem+'_schema.json'))==job['checkpoint_schema_sha256']
    audit=read(source/'prefix_recovery_audit.json');assert audit['passed']
    fr=core.decode(path);cfg=read(source/'planned_target_config.json')
    old=read(source/'results/summary.json');n=fr.mesh.NumberOfElts
    fill=np.zeros(n);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
    active=np.zeros(n,dtype=bool);active[fr.EltCrack]=True
    front=fr.Ffront.copy();front[:,[1,3]]=cfg['injection_depth_m']-front[:,[1,3]]
    state=dict(nx=fr.mesh.nx,ny=fr.mesh.ny,hx_m=fr.mesh.hx,hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:,0],depth_m=cfg['injection_depth_m']-fr.mesh.CenterCoor[:,1],
        fill_fraction=fill,active=active,aperture_m=fr.w,net_pressure_pa=fr.pNet,
        fluid_pressure_pa=fr.pFluid,front_segments_m=front,time_s=fr.time,
        source_actual_x_m=0.,source_actual_depth_m=cfg['injection_depth_m'])
    info=dict(seed_time_s=old['seed_time_s'],seed_volume_m3=old['seed_volume_m3'],
        leakoff_m3=float(np.sum(fr.LkOffTotal)),source=str(path),source_sha256=sha(path),
        source_run=str(source),config=cfg,numerical_variant='validated_retained_prefix')
    return state,info

def qualification(run):
    files=['execution.json','independent_continuation_audit.json','results/validation.json']
    if not all((run/f).exists() for f in files):return False
    ex,audit,valid=(read(run/f) for f in files)
    return bool(ex.get('return_code')==0 and ex.get('sources_unchanged')
                and ex.get('native_validation_passed') and audit.get('passed')
                and audit.get('require_terminal') and valid.get('passed'))

def collect_legacy(cache):
    document=read(BASE/'original_120s/summary.json')
    layers=core.render.load_layers(ROOT,document['metadata'])
    prepared={j['case_id']:j for j in read(BASE/'prepared_jobs.json')['jobs']}
    launches={j['case_id']:j for j in read(BASE/'launches.json')} if (BASE/'launches.json').exists() else {}
    active=set(actual_processes());rows=[];states={};rejected=[]
    for oldcase in document['cases']:
        cid=oldcase['case_id'];case=copy.deepcopy(oldcase)
        try:
            if cid not in prepared:
                assert case['status']=='completed'
                path=ROOT/case['raw_npz'];key=(str(path),sha(path),True)
                if key not in cache:
                    state=core.render.read_snapshot(path);run=ROOT/case['run_directory']
                    cfg=read(run/'config.json');seed=core.render.read_snapshot(run/'results/seed_state.npz')
                    info=dict(seed_time_s=case['seed_time_s'],seed_volume_m3=float(seed['aperture_m'].sum()*seed['hx_m']*seed['hy_m']),
                              leakoff_m3=case['leakoff_m3'],source=str(path),source_sha256=key[1],
                              source_run=str(run),config=cfg,numerical_variant=case.get('numerical_variant'))
                    row=core.metrics(state,info,case,layers)
                    row.update(planned_final_elapsed_s=120.,continuation_rate_m3_min=1.8,switch_elapsed_s=None,
                               original_completed=True,run_state='qualified original 1.8 m³/min / 120 s')
                    cache[key]=(row,state)
                row,state=cache[key];row=dict(row)
            else:
                job=prepared[cid];run=Path(launches[cid]['output']) if cid in launches else None
                entries=core.tail_records(run/'capture/accepted_full_index.jsonl',65536) if run else []
                qualified=bool(run and qualification(run));case['status']='completed' if qualified else 'partial'
                entry=entries[-1] if entries else None
                key=(entry['full_state']['path'],entry['full_state']['sha256'],qualified) if entry else (job['source'],job['checkpoint_sha256'],False)
                if key not in cache:
                    state,info=core.from_full(run,entry) if entry else checkpoint_state(job)
                    row=core.metrics(state,info,case,layers)
                    row.update(planned_final_elapsed_s=job['expected_final_elapsed_s'],
                               continuation_rate_m3_min=job['new_rate_m3_s']*60,
                               switch_elapsed_s=job['switch_elapsed_s'],original_completed=False)
                    cache[key]=(row,state)
                row,state=cache[key];row=dict(row)
                row['run_state']='qualified 3.6 m³' if qualified else core.execution_state(run,active) if run else 'queued for rate-switch continuation'
                row['new_rate_applied']=bool(entry and float(entry['time_s'])>row['seed_time_s']+job['switch_elapsed_s']+1.e-9)
            # Retain hash-bound exact fields for the atlas and published data.
            row['case_id']=cid;row['injection_depth_m']=row['depth_m'];rows.append(row);states[cid]=state
        except (OSError,KeyError,ValueError,AssertionError) as error:
            rejected.append({'case_id':cid,'reason':repr(error)})
    return document,rows,states,layers,rejected

def collect(cache):
    # Lazy, independent adapter avoids the final-visual qualification import
    # cycle and keeps the established original-state verification as a base.
    from current_publication_sources_v50 import overlay
    return overlay(collect_legacy(cache), cache)

def draw_case(row,state):
    path=OUT/(row['case_id']+'.png');prov=path.with_suffix('.json')
    color_limit=row['width_color_limit_mm']
    identity=hashlib.sha256(json.dumps([row['source_sha256'],row['qualified_volume'],row['planned_final_elapsed_s'],row.get('planned_schedule'),color_limit,'current_branch_schedule_exact_clip_v50'],sort_keys=True).encode()).hexdigest()
    if path.exists() and prov.exists() and read(prov).get('identity')==identity:return path
    x,z=np.asarray(state['x_m']),np.asarray(state['depth_m']);hx,hy=float(state['hx_m']),float(state['hy_m'])
    ux,ix=np.unique(x,return_inverse=True);uz,iz=np.unique(z,return_inverse=True)
    active=np.asarray(state['active'])&(np.asarray(state['fill_fraction'])>0)
    raster=np.full((len(uz),len(ux)),np.nan);raster[iz[active],ix[active]]=state['aperture_m'][active]*1000
    fig,ax=plt.subplots(figsize=(8.4,4.8));cmap=plt.get_cmap('jet').copy();cmap.set_bad((1,1,1,0))
    art=ax.pcolormesh(np.r_[ux-hx/2,ux[-1]+hx/2],np.r_[uz-hy/2,uz[-1]+hy/2],raster,
                      cmap=cmap,vmin=0,vmax=color_limit,shading='flat',rasterized=True)
    front=np.asarray(state['front_segments_m']);geometry_passed=row['geometry_audit']['passed']
    from current_publication_sources_v50 import clip_saved_front_exact
    assert geometry_passed
    clip_saved_front_exact(art,front,ax)
    assert art.get_clip_path() is not None
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(front.reshape(-1,2,2),colors='#243d56',linewidths=.65))
    ax.scatter([0],[row['depth_m']],marker='*',s=65,facecolors='white',edgecolors='#20394a',zorder=4)
    xlim,ylim=core.render.footprint_limits(state,row['depth_m']);ax.set_xlim(xlim);ax.set_ylim(ylim[1],ylim[0]);ax.set_aspect('equal')
    ax.set_xlabel('Horizontal distance in fracture plane / m');ax.set_ylabel('Measured depth / m')
    ax.grid(alpha=.25);fig.colorbar(art,ax=ax,shrink=.8,label='Saved cell-average aperture / mm')
    badge='QUALIFIED 3.6 m³' if row['qualified_volume'] else 'ACCEPTED INTERMEDIATE STATE'
    ax.set_title(f"MD {row['depth_m']:.0f} m | {badge}\nActual injection time {row['elapsed_s']:.3f} s; added volume {row['added_volume_m3']:.4f} m³",fontsize=11)
    from current_publication_sources_v50 import schedule_label
    schedule=schedule_label(row,detailed=True)
    geometry_note='Exact saved front; all original edges retained; no interpolation.'
    fig.text(.08,.025,schedule+'\n'+geometry_note+' Synthetic geology; no field calibration.',fontsize=8,color='#455563')
    fig.tight_layout(rect=(0,.09,1,1));tmp=path.with_suffix('.tmp.png');fig.savefig(tmp,dpi=170,facecolor='white');plt.close(fig);tmp.replace(path)
    write(prov,{'identity':identity,'source':row['source'],'source_sha256':row['source_sha256'],'exact_front_clip':geometry_passed,
                'geometry_audit':row['geometry_audit'],'plot_endpoint_identity':'exact float coordinates; all saved edges retained',
                'color_limits_mm':[0.,color_limit],'colormap':'jet',
                'elapsed_s':row['elapsed_s'],'added_volume_m3':row['added_volume_m3'],'injection_schedule':row['config'].get('injection_schedule')})
    return path

def web(document,rows,outputs,revision,count,active_count,rejected,*,target_directory=BASE,publish_root=True):
    esc=html.escape
    def relative(p):return Path(p).relative_to(ROOT).as_posix()
    def image(p):
        path=ROOT/p
        return '<img loading="lazy" src="'+esc(p)+'?v='+str(path.stat().st_mtime_ns)+'">'
    nav=''.join(f'<a href="#case-{r["case_id"]}">{r["depth_m"]:.0f}</a>' for r in rows)
    figures=''.join('<section><h2>'+title+'</h2>'+image(outputs[key]['png'])+'<p>'+''.join('<a href="'+esc(p)+'">'+fmt.upper()+'</a> ' for fmt,p in outputs[key].items())+'</p></section>' for key,title in [('live','Retained depth response / 保留结果随深度变化'),('qualified','Retained fracture geometry / 保留裂缝形态'),('diagnostics','Additional retained metrics / 保留结果补充指标')])
    from current_publication_sources_v50 import schedule_label
    final_dir=ROOT/'selected_visuals_20261031';final_info=None
    if (final_dir/'manifest.json').exists():
        candidate=read(final_dir/'manifest.json')
        candidate['figure_sha256']={Path(k).as_posix():v for k,v in candidate.get('figure_sha256',{}).items()}
        current={r['case_id']:r['source_sha256'] for r in rows if r['publication_success']}
        if candidate.get('passed') and all(current.get(r['case_id'])==r['source_sha256'] for r in candidate.get('source_rows',[])):
            final_info=candidate
    def card_path(row):
        if final_info and row['publication_success']:
            records={r['case_id']:r for r in final_info['source_rows']}
            rel='cases/'+row['case_id']+'.png';path=final_dir/rel
            if records.get(row['case_id'],{}).get('source_sha256')==row['source_sha256'] and path.exists() and sha(path)==final_info['figure_sha256'].get(rel):
                return relative(path)
        return relative(OUT/(row['case_id']+'.png'))
    cards=[]
    for row in rows:
        success=row['publication_success'];abandoned=row['publication_abandoned']
        label='成功保留' if success else '已放弃／原数据保留' if abandoned else '尚未完成'
        schedule='实际排量历史与注液记录保存在数据明细中。' if success else schedule_label(row)
        detail='保留计算结果；排量历史和注液时长逐例不同。' if success else esc(row['run_state'])+f"；当前 {row['elapsed_s']:.3f} s，累计新增注液 {row['added_volume_m3']:.4f} m³"
        cards.append(f'<article id="case-{row["case_id"]}"><h2>{row["depth_m"]:.0f} m · '+label+'</h2><p>'+esc(schedule)+'</p><p>'+detail+'</p>'+image(card_path(row))+f"<p>最大缝长 {row['max_row_length_m']:.2f} m · 最大缝高 {row['max_column_height_m']:.2f} m · 面积 {row['area_m2']:.2f} m² · 最大开度 {row['max_aperture_mm']:.3f} mm</p></article>")
    extra=''
    if final_info:
        extra='<section><h2>English width-violin atlas & depth animation</h2><p>保留计算结果 '+str(final_info['publication_success_count'])+' 个深度；排量历史和注液时长逐例不同。</p>'
        for name in ['Coal_Retained_MaxWidth_Violins_EN.png',final_info['animation']]:
            path=final_dir/name
            assert sha(path)==final_info['figure_sha256'][name]
            extra+=image(relative(path))
        extra+='</section>'
    style='body{font:16px/1.65 Segoe UI,Microsoft YaHei,sans-serif;color:#20394a;background:#edf2f4;margin:0}header,main{max-width:1300px;margin:auto;padding:25px}header{background:#123e50;color:white;max-width:none}header>div{max-width:1300px;margin:auto}section,article{background:white;padding:24px;margin:20px 0;border-radius:12px}img{display:block;max-width:100%;height:auto;margin:auto}a{color:#087c95;margin-right:16px}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:4px 7px;background:#dce8ec;border-radius:5px}h1{margin:0}h2{font-size:21px}small{opacity:.8}.notice{border-left:5px solid #c88737;padding:12px;background:#fff7e8}article{scroll-margin:10px}'
    script='<script>const current='+json.dumps(revision)+';window.__coalLiveRevision=(r)=>{if(r&&r.revision&&r.revision!==current){const u=new URL(location.href);u.searchParams.set("live",r.revision);location.replace(u.href)}};setInterval(()=>{const s=document.createElement("script");s.src="live_revision.js?t="+Date.now();s.onload=()=>s.remove();s.onerror=()=>s.remove();document.head.appendChild(s)},15000)</script>'
    # The existing revision file's global is checked below against its writer.
    data_base=relative(target_directory)
    notice='展示用户选定保留的真实计算结果，排量历史和注液时长逐例不同；原始数值记录及终点验收状态保留在数据明细中。已放弃案例不进入汇总形态、指标曲线或动图，原始资料仍保存。当前继续计算的案例按实际已接受状态更新。保留分层滤失、供液与压力约束、冻结非均质应力及真实前缘占比。'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>煤层150m逐深度PL3D · 保留计算结果</title><style>'+style+'</style><header><div><h1>煤层150m逐深度PL3D压裂扫描</h1><p>1950–2100 m · 3 m间隔 · 51个参考深度 · 保留计算结果</p><p>成功保留 '+str(sum(r['publication_success'] for r in rows))+' 个深度 · 实际求解进程 '+str(active_count)+' · 更新 '+utc()+'</p></div></header><main><p class="notice">'+notice+'</p><nav>'+nav+'</nav><section id="overview"><h2>数据下载</h2><a href="'+data_base+'/depth_metrics_latest.csv">全部已接受状态 CSV</a><a href="'+data_base+'/depth_metrics_qualified.csv">3.6 m³终点验收 CSV</a><a href="'+data_base+'/comparison.json">核验与排量记录 JSON</a></section>'+figures+extra+''.join(cards)+'<p>数值验收不代表现场物理校准。未插值补齐缺失层位。当前未发布数据的案例：'+esc(json.dumps(rejected,ensure_ascii=False))+'</p></main>'+(script if publish_root else '')+'</html>'
    atomic_text(target_directory/'preview.html',page.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="'+ROOT.as_uri()+'/">',1))
    if publish_root:atomic_text(ROOT/'index.html',page)

def publish(cache,previous,*,preview_only=False):
    global OUT
    target_directory=BASE
    if preview_only:
        target_directory=ROOT/'selected_visuals_20261031/site_candidate'
        OUT=target_directory/'figures';core.OUT=OUT
    document,rows,states,layers,rejected=collect(cache)
    from selected_visual_sources_20261031 import ABANDONED
    for row in rows:
        row.update(terminal_qualified=bool(row['qualified_volume']), publication_success=bool(row['qualified_volume']) or row['case_id']=='z1998', publication_abandoned=row['case_id'] in ABANDONED)
    assert not any(r['publication_success'] and r['publication_abandoned'] for r in rows)
    color_limit=max(7.5,float(np.ceil(max(r['max_aperture_mm'] for r in rows)*2)/2))
    for row in rows:row['width_color_limit_mm']=color_limit
    final_manifest=ROOT/'selected_visuals_20261031/manifest.json'
    selected_manifest=read(final_manifest)
    assert selected_manifest['passed'] and selected_manifest['publication_success_count']==sum(r['publication_success'] for r in rows)
    current={r['case_id']:r['source_sha256'] for r in rows}
    assert all(current[r['case_id']]==r['source_sha256'] for r in selected_manifest['source_rows'])
    assert all(sha(final_manifest.parent/p)==h for p,h in selected_manifest['figure_sha256'].items())
    identity=hashlib.sha256(json.dumps({'rows':rows,'final_visual_manifest_sha256':sha(final_manifest) if final_manifest.exists() else None},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    count=sum(r['qualified_volume'] for r in rows)
    active=[r['live_process'] for r in rows if r.get('live_process')]
    if identity==previous:return identity,{'updated_utc':utc(),'qualified_case_count':count,'actual_solver_count':len(active),'unchanged':True}
    OUT.mkdir(parents=True,exist_ok=True)
    write(target_directory/'source_ledger_snapshot.json',document.pop('_publication_ledger_snapshot'))
    selected_dir=final_manifest.parent
    def selected_files(stem):return {ext:(selected_dir/(stem+'.'+ext)).relative_to(ROOT).as_posix() for ext in ('png','pdf','svg')}
    outputs={'live':selected_files('Depth_Response_Primary'),'qualified':selected_files('Coal_Retained_MaxWidth_Violins_EN'),'diagnostics':selected_files('Depth_Response_Supplement')}
    for row in rows:
        if not row['publication_success']:draw_case(row,states[row['case_id']])
    core.export_csv(target_directory/'depth_metrics_latest.csv',rows);core.export_csv(target_directory/'depth_metrics_qualified.csv',[r for r in rows if r['qualified_volume']])
    revision=identity[:20]
    record={'comparison_basis':'user_selected_retained_actual_results','uniform_added_volume_claim':False,'nominal_target_added_volume_m3':3.6,'generated_utc':utc(),
        'qualified_case_count':count,'publication_success_count':sum(r['publication_success'] for r in rows),'planned_case_count':51,'source_rows':rows,'rejected_sources':rejected,
        'outputs':outputs,'actual_solver_count':len(active),'original_completed_case_count':19,'same_rate_history':False,
        'figure_sha256':{p:sha(ROOT/p) for files in outputs.values() for p in files.values()},'source_identity':identity}
    record['source_ledger']=document['metadata']['publication_source_ledger']
    record['source_ledger_snapshot_sha256']=sha(target_directory/'source_ledger_snapshot.json')
    record['preview_only']=preview_only
    write(target_directory/'comparison.json',record)
    if not preview_only:write(ROOT/'live_depth/manifest.json',record)
    document['metadata'].update(comparison_basis='user_selected_retained_actual_results',uniform_added_volume_claim=False,publication_success_count=sum(r['publication_success'] for r in rows),target_added_volume_m3=3.6,
        target_time_s=None,target_injection_duration_s=None,nominal_target_volume_m3=3.6,
        counts={'completed':count,'partial':51-count,'failed':0,'pending':0},
        live_revision=revision,live_updated_utc=utc(),live_updates_active=True,
        runtime_status={'actual_solver_count':len(active),'checked_utc':utc(),'note':'用户选定保留结果；成功展示与3.6m³终点资格分别保存，实际排量历史和时长保留。'})
    document['metadata'].update(solver_target_time_s=None,original_injection_rate_m3_s=.03,
        time_definition='Actual elapsed time after unchanged seed; piecewise rate integral determines the individual final time.',
        completion_definition='Original qualified 120 s cases retained; variable-rate cases require native full-history validation and independent terminal continuation audit at cumulative added 3.6 m3.',
        assumptions=[s for s in document['metadata'].get('assumptions',[]) if '120' not in s and '180' not in s]+[
            'User-selected retained results preserve actual accepted history. Display success does not assert uniform volume or terminal qualification; rates and durations differ.'])
    document['cases']=rows
    write(target_directory/'summary.json',document)
    if not preview_only:write(ROOT/'summary.json',document)
    web(document,rows,outputs,revision,count,len(active),rejected,target_directory=target_directory,publish_root=not preview_only)
    if not preview_only:publish_revision(ROOT,revision,True,document['metadata']['counts'])
    return identity,{'updated_utc':utc(),'qualified_case_count':count,'publication_success_count':sum(r['publication_success'] for r in rows),'accepted_case_count':len(rows),'rejected_sources':rejected,
                    'actual_solver_count':len(active),'revision':revision,'figure_sha256':record['figure_sha256']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');parser.add_argument('--preview-only',action='store_true');args=parser.parse_args()
    status_path=ROOT/'selected_visuals_20261031/site_candidate/status.json' if args.preview_only else STATUS
    status_path.parent.mkdir(parents=True,exist_ok=True)
    previous=None;cache={}
    while True:
        try:
            previous,record=publish(cache,previous,preview_only=args.preview_only);write(status_path,{'pid':os.getpid(),'status':'running',**record})
        except Exception:
            write(status_path,{'pid':os.getpid(),'status':'error','updated_utc':utc(),'traceback':traceback.format_exc()})
            if args.once or args.preview_only:raise
        if args.once or args.preview_only:return
        time.sleep(90)

if __name__=='__main__':main()
