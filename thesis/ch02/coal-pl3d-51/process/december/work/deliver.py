"""Release a verified page-11 pair and retain the native-only comparison separately."""
from data import *
from PIL import Image
import zipfile
from collections import Counter
def main():
    pub=W/'第11页图件'
    ref=pub/'原程序对照'
    ev=pub/'计算核对'
    for p in (pub,ref,ev):p.mkdir(parents=True,exist_ok=True)
    slide=W/'work/slide11.png'
    assert sha(slide)=='629001480c93874913fc2404b2d99463d8903215ee3e8202345dab6d1ee6e33e'
    def save(f,g):
        shutil.copyfile(f,g);assert sha(f)==sha(g)
    save(slide,ref/'第11页_PPT内嵌原图.png')
    input_rows=read(F/'snapshot/atlas_values.json')['metrics']
    def inspect(variant,folder,tag):
        x=W/'work'/variant
        rows=read(x/'source.json')
        m=read(x/'atlas/render_metadata_width_en.json');anim=read(x/'animation.json')
        assert m['passed'] and m['terminal_qualified_count']==38 and m['displayed_case_count']==45
        assert len(m['insets'])==8 and len(read(x/'clip_checks.json'))==8 and not m['inset_collisions']
        assert m['width_limits_mm']==[0.,8.] and m['plotted_width_vs_raw_row_max_error_mm']<1.e-9
        assert len(rows)==anim['unique_frames']==45 and anim['decoded_match']
        assert Counter(q['category'] for q in rows)=={'native':3,'archived':35,'retained':1,'supplement' if variant=='combined' else 'partial':6}
        png=x/'atlas/Coal_Retained_MaxWidth_Violins_EN.png'; gif=x/'depth.gif'
        assert sha(png)==m['figure_files'][png.name] and sha(gif)==anim['sha256']
        with Image.open(png) as img:assert img.size==(4800,2535);img.verify()
        with Image.open(gif) as img:
            assert img.size==(912,1200) and img.n_frames==45 and img.info['loop']==0
            duration=0
            for i,(r,b) in enumerate(zip(rows,anim['frames'])):
                img.seek(i);img.load();duration+=img.info['duration']
                assert all(v==b[k] for k,v in r.items())
                assert r['field_sha256']==sha(P(r['field'])) and r['raw_sha256']==sha(P(r['raw_state']))
                assert r['field_sha256']==m['source_states'][i]['sha256_before']
                assert abs(m['panel_c_series']['L_max_fill_mean_m'][r['depth_m']//3-650]-r['L_m'])<1e-7 if isinstance(m['panel_c_series'].get('L_max_fill_mean_m'),list) else True
                if r['category'] in ('archived','retained'):
                    q=next(a for a in input_rows if a['case_id']==r['case_id'])
                    assert all(abs(q[k]-r[j])<1.e-8 for k,j in [('L_max_fill_mean_m','L_m'),('H_max_fill_mean_m','H_m'),('max_aperture_mm','W_mm'),('area_fill_m2','area_m2')])
            assert duration==27450
        save(png,folder/f'第11页_{tag}.png');save(gif,folder/f'第11页_{tag}_逐深度.gif')
        save(x/'source.csv',ev/(tag+'_来源.csv'));save(x/'metrics.csv',ev/(tag+'_指标.csv'))
        return rows
    mixed=inspect('combined',pub,'补算对照')
    orig=inspect('native_only',ref,'原程序续算')
    assert sum(abs(r['added_volume_m3']-3.6)<1.e-8 for r in mixed)==44
    assert sum(abs(r['added_volume_m3']-3.6)<1.e-8 for r in orig)==38
    assert {r['depth_m'] for r in mixed if r['category']=='native'}=={1965,2064,2067}
    assert {r['depth_m'] for r in mixed if r['category']=='supplement'}=={2019,2034,2040,2043,2061,2070}
    more=[];table=[];results=[];errors=[]
    for i,(r,t) in enumerate(zip(mixed,orig)):
        assert r['case_id']==t['case_id']
        d=r['depth_m'];tag=r['category']
        if tag=='supplement':
            root=P(r['field']).parent
            q=read(root/'independent_check.json');inp=read(root/'input.json')
            assert inp['root_sha256']==t['raw_sha256'] and abs(q['initial_added_m3']-t['added_volume_m3'])<1e-8
            assert q['full_steps']==256 and q['independent_step_checks_passed'] and q['state_archive_sha256']==sha(root/'trajectory.npz')
            errors.append(q)
            more.append(dict(depth_m=d,start_m3=inp['v0'],steps=q['full_steps'],peak_mass_error=q['mass_error'],cell_mass_residual_m3=q['max_cell_residual_m3'],
                  min_fluid_pressure_Pa=q['pressure_min_pa'],time_step_check_pct_L=q['relative_difference_percent']['L_m'],
                  time_step_check_pct_H=q['relative_difference_percent']['H_m'],time_step_check_pct_W=q['relative_difference_percent']['W_mm'],
                  time_step_check_pct_area=q['relative_difference_percent']['area_m2'],certificate=str(root/'independent_check.json')))
        else:assert r['raw_sha256']==t['raw_sha256']
        note={'supplement':'固定网格补算','native':'原程序续算','retained':'保留停算帧','archived':'原有终态'}[tag]
        results.append({'序号':i+1,'射孔深度_m':d,'图中状态':note,'11月冻结注液量_m3':r['initial_snapshot_m3'],'原程序最新验收注液量_m3':t['added_volume_m3'],
            '图中新增注液量_m3':r['added_volume_m3'],'种子后注液时间_s':r['elapsed_s'],'末段排量_m3_min':r['final_rate_m3_min'],
            '最大缝长_m':r['L_m'],'最大缝高_m':r['H_m'],'最大整格平均开度_mm':r['W_mm'],'面积_m2':r['area_m2'],'缝容_m3':r['volume_m3']})
        if d in DEPTHS:
            table.append(f"| {d} | {r['initial_snapshot_m3']:.6f} | {t['added_volume_m3']:.6f} | {note} | {r['elapsed_s']:.3f} | {r['L_m']:.2f} | {r['H_m']:.2f} | {r['W_mm']:.3f} |")
    base.write_csv(ev/'45个深度与动图帧对照.csv',results)
    base.write_csv(ev/'6例固定网格独立核对.csv',more)
    save(W/'work/replay.csv',ev/'8例已知终态回算.csv')
    maxw=max(abs(x['relative_difference_percent']['W_mm']) for x in errors)
    maxarea=max(abs(x['relative_difference_percent']['area_m2']) for x in errors)
    note=f"""# 第 11 页的裂缝几何与开度

本次沿用会议版的 45 个射孔深度。35 个原有终态和 1998 m 停算帧保持原数据，9 个待续深度均从已接受的原始断点继续计算。原 PPT、计算目录与 11 月 1 日快照均保留。

## 图件选择

- **补算对照图**包含 38 个原程序终态和 6 个固定网格补算终态，共 44 个深度达到新增注液 3.6 m³。橙色菱形标记固定网格补算点，深色方块标记保留在 3.525814 m³ 的 1998 m。
- **原程序对照目录**保留了 PPT 内嵌原图、仅采用原程序验收状态的更新图及其动图。紫色三角形表示 6 个原程序尚未算到终点的深度。该版的 38 个终态可追溯到原程序的验收记录。
- **GIF** 按射孔深度由浅到深播放 45 个独立工况，每个工况一帧。每轮 27.45 秒。黑点表示射孔位置，右侧为岩性柱，红色短条标记目标煤层。开度统一使用 0–8 mm。原样例只含一帧，播放顺序和节奏由本次设置。没有在深度之间插值。
- 图中累计注液量不含种子，注液时间从种子后起算。沿用各例分段排量历史，35 个原有终态中有 19 个全程恒排量，其余算例存在变排量。不能据此解释为仅改变射孔深度的恒排量试验。

## 9 例续算

下表的缝长和缝高按第 11 页的原定义，分别取沿行、沿列按裂缝占据比例积分后的最大值。它们与日志中的前缘外包尺寸可能有差别。开度为整格平均开度的最大值。补算版下表各行均达到 3.6 m³。

| 深度 m | 停算时 m³ | 原程序已验收 m³ | 补算版终点来源 | 时间 s | 缝长 m | 缝高 m | 开度 mm |
|---:|---:|---:|---|---:|---:|---:|---:|
{chr(10).join(table)}

## 计算方法和适用范围

1965、2064、2067 m 经原程序求解和独立终点复核。1965 m 保留双湿区的独立状态。2064 m 调整了试猜开度的迭代和局部步长。2067 m 先在原有框架下处理供液释放，后用前一接受步的开度初始化隐式移动前缘，保留收敛和独立验收要求。1965 m 另查得新增步最大单格连续性残差为 6.13×10⁻⁷ m³。2064 m 新湿格 10051 首次进入时局部余差与该格极小的储液增量同量级。两处都通过原验收，局部相对精度仍有局限。

2019、2034、2040、2043、2061、2070 m 在原程序中出现极小步、接触迭代或尖端供液困难。保留其最新通过核验的原生状态作为补算起点。另行实现的固定网格平面三维续算保留原网格、R0 弹性核、冻结应力场、物性、累计滤失和排量历史，改用单元能量判据推进前缘。导流率取上一步的整格平均开度，压力与开度隐式求解，按供液约束处理分层 Carter 滤失。新格首次进液后从记录的到达时刻开始计滤失。该分支的前缘呈网格状，不能视作原前缘追踪算法的等价解。

6 例各自复算 128 和 256 个等时步，图中使用 256 步结果。两种步长得到的最大缝长、缝高在这些案例中一致，最大开度与面积的最大相对差分别为 {maxw:.3f}% 和 {maxarea:.3f}%。对所有 1536 个补算步，另行按保存的开度、压力和网格重算通量、储液、接触、破裂能量条件与滤失。最大累计质量相对误差为 {max(x['mass_error'] for x in errors):.3g}。这些检查没有覆盖空间网格收敛。

用 1968、1992、2007、2016、2022、2037、2058、2079 m 的既有终态做回算，缝长、缝高、最大开度的最大绝对相对偏差依次为 4.62%、4.00%、1.58%。这些偏差只描述 8 个回算案例，不能当作其余深度的误差上限。若要求原程序同一离散方法，请用原程序对照版，并将 6 个未到终点的算例单列。

[逐深度数据与帧序号](./45个深度与动图帧对照.csv) · [6 例补算核对](./6例固定网格独立核对.csv) · [8 例回算](./8例已知终态回算.csv)

[1965 m 终审](../../solver/z1965/terminal_audit.json) · [2064 m 终审](../../solver/z2064/qualified.json) · [2067 m 终审](../../solver/z2067/direct/independent_continuation_audit.json) · [固定网格计算](../../work/fv.py) · [补算独立复查](../../work/audit_fv.py)
"""
    (ev/'续算与出图说明.md').write_text(note,encoding='utf8')
    files={str(p.relative_to(pub)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in pub.rglob('*') if p.is_file() and p.name!='校验值.json'}
    write(ev/'校验值.json',files)
    print(json.dumps({k:v['bytes'] for k,v in files.items() if k.endswith(('.png','.gif'))},ensure_ascii=False))
    print('All 45 sources and frames checked. Difference across 128 vs 256 steps',maxw,maxarea)
if __name__=='__main__':main()

