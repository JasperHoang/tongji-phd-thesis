"""Publish only the checked 51-case PL3D dataset and the validated native-template PPTX."""
from front51 import *
import zipfile
import xml.etree.ElementTree as ET
from PIL import Image
out=W/'PL3D_51_20261214';proof=out/'核验记录'
inp=W/'work/english51';deck=W/'work/deck'
def copy(src,dest):
    shutil.copyfile(src,dest);assert sha(src)==sha(dest)
def check_slide(file,rr):
    receipt=read(deck/'release/.codex-finalizer/validation.json')
    assert receipt['finalSha256']==sha(file)
    refdata=read(deck/'release/table.json')
    with zipfile.ZipFile(file) as z:
        assert not z.testzip()
        assert [i for i in z.namelist() if i.startswith('ppt/slides/slide') and i.endswith('.xml')]==['ppt/slides/slide1.xml']
        assert all(x not in z.read(n) for n in z.namelist() if n.endswith('.xml') for x in [b'proppant',b'Proppant',b'Quartz',b'Layout preview',b'provisional'])
        media={hashlib.sha256(z.read(n)).hexdigest():n for n in z.namelist() if n.startswith('ppt/media/')}
        assert set(media)=={sha(inp/'projection.png'),sha(inp/'profile.gif')}
        root=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        text=' '.join((t.text or '') for t in root.findall('.//{*}t'))
        if find(rr,1998)['native_endpoint']:assert 'All 51 cases reached 3.6' in text
        else:assert '1998 m' in text and '3.526' in text and '50 reached' in text
        assert not any('\u3400'<=c<='\u9fff' for c in text)
        assert len(root.findall('.//{*}pic'))==2 and len(root.findall('.//{*}tbl'))==1
        rows=[['\n'.join(''.join(t.text or '' for t in p.findall('.//{*}t')) for p in cell.findall('.//{*}p')) for cell in line.findall('{*}tc')] for line in root.findall('.//{*}tr')]
        assert rows[1:]==refdata[1:]
        for i,d in enumerate(GAPS,1):
            q=find(rr,d)
            assert rows[i]==[str(d),f"{q['L_m']:.1f}",f"{q['H_m']:.1f}",f"{q['W_mm']:.2f}"]
        rel=ET.fromstring(z.read('ppt/slides/_rels/slide1.xml.rels'))
        assert not any(t.get('TargetMode')=='External' for t in rel)
    print('Template 1 slide, embedded GIF and PNG verified, native table matched')
    return dict(slide_count=1,media=media,table=rows,slide_sha256=sha(file),validated=True,all_six_matched=True)
def main():
    settings=read(inp/'settings.json');assert not settings['proof'];limit=settings['width_limit_mm']
    rr=read(inp/'source.json');aa=read(inp/'animation.json');cc=read(inp/'checks.json')
    bb=read(inp/'profile_checks.json');meta=read(inp/'atlas/render_metadata_width_en.json')
    extra=settings['extra1998']
    assert len(rr)==51 and len(cc)==6+int(extra) and all(v['terminal'] for v in cc)
    assert sum(q['native_endpoint'] for q in rr)==50+int(extra) and len(aa['frames'])==aa['unique_frames']==51
    assert len(bb['frames'])==51 and aa['sha256']==sha(inp/'depth_en.gif') and bb['gif_sha256']==sha(inp/'profile.gif')
    assert not meta['inset_collisions'] and len(meta['insets'])==8
    assert max(q['W_mm'] for q in rr)<=limit and meta['width_limits_mm']==[0,limit]
    assert len({r['raw_sha256'] for r in rr})==51
    rr0=read(W/'work/english/source.json')
    assert all(find(rr,r['depth_m'])==r for r in rr0 if not (extra and r['depth_m']==1998))
    assert len(rr0)==45
    for i,r in enumerate(rr):
        d=r['depth_m']
        assert d==1950+3*i==bb['frames'][i]['depth_m']==aa['frames'][i]['depth_m']
        assert aa['frames'][i]['field_sha256']==r['field_sha256']==sha(P(r['field']))
        assert r['raw_sha256']==sha(P(r['raw_state'])) and r['W_mm']<=limit
        assert aa['frames'][i]['front_check']['max_endpoint_error_m']==bb['frames'][i]['endpoint_error_m']==0
        assert abs(r['added_volume_m3']-(3.5258142603411304 if d==1998 and not extra else 3.6))<1.e-8
    proof.mkdir(exist_ok=True,parents=True)
    if extra:
        prev=find(rr0,1998)
        assert sha(P(prev['raw_state']))==prev['raw_sha256']
        write(proof/'1998m历史保留帧.json',prev)
        copy(W/'work/english/frame_1998.png',proof/'1998m历史保留帧.png')
        copy(W/'solver/r3_1998/endpoint_delta.json',proof/'1998m新旧终态对照.json')
        copy(W/'solver/r3_1998/accepted_fields_audit.json',proof/'1998m逐步数值检查.json')
    png=inp/'atlas/Coal_Retained_MaxWidth_Violins_EN.png'
    assert Image.open(png).size==(4800,2535)
    for name,sz in [('depth_en.gif',(1116,1560)),('profile.gif',(920,1320))]:
        with Image.open(inp/name) as gif:
            assert gif.n_frames==51 and gif.size==sz and gif.info['loop']==0
            for i,r in enumerate(aa['frames']):
                gif.seek(i);assert gif.info['duration']==r['delay_ms']
    for orig,dst in [(png,'PL3D_Slide11_EN.png'),(inp/'depth_en.gif','PL3D_Fronts_EN.gif')]:copy(orig,out/dst)
    for src,name in [('atlas/render_metadata_width_en.json','主图核验.json'),('source.csv','source.csv'),('checks.json','checks.json'),('animation.json','逐帧前缘核验.json'),('profile_checks.json','投影动画核验.json'),('clip_checks.json','插图前缘核验.json'),('atlas/data/width_violin_rows_en.csv','宽度原始行.csv')]:
        copy(inp/src,proof/name)
    audit=check_slide(out/'PL3D_Fracture_Geometry_EN.pptx',rr)
    write(proof/'PPT核验.json',audit)
    for r in cc:copy(P(r['receipt']),proof/(str(r['depth_m'])+'_qualified.json'))
    steps=list(csv.DictReader((inp/'step_checks.csv').open(encoding='utf-8-sig')))
    assert len(steps)==sum(v['accepted_steps'] for v in cc)-1
    copy(inp/'step_checks.csv',proof/'step_checks.csv')
    copy(W/'solver/r3_2073alt/strict_geometry_and_fmm_audit.json',proof/'2073m前缘与计算范围检查.json')
    copy(W/'work/endpoint_geometry_mc7_mc8.json',proof/'1977m端点投影试算复核.json')
    lineage={P(row['raw']).parent for row in read(P(find(cc,1977)['receipt']))['steps']}
    if W/'solver/r3_1977/mc30/accepted_step_001' in lineage:
        copy(W/'work/full77_mc30.json',proof/'1977m两格全湿体积核验.json')
        copy(W/'solver/r3_1977/audits/mc30_step_001_map_005_multi_transition.json',proof/'1977m两格到达与漏失核验.json')
        copy(W/'solver/r3_1977/audits/mc30_step_001_map_005_finite_births.json',proof/'1977m尖端几何核验.json')
    for r in W.glob('work/quadrature1977_*.json'):
        recs=read(r)
        def target(row):
            p=P(row['file'])
            return p.parents[3]/p.parents[2].name.replace('step_','accepted_step_')
        selected=[rec for rec in recs if target(rec) in lineage]
        if selected:
            assert all(sha(P(row['file']))==row['file_sha256'] for row in selected)
            write(proof/r.name,selected)
    for r in W.glob('work/ledger77_*.json'):
        rec=read(r)
        if P(rec['record']) in lineage:
            assert rec['accepted_sha256']==sha(P(rec['record'])/'COMMITTED.json')
            copy(r,proof/r.name)
    copy(deck/'release-export.png',proof/'PPT预览.png')
    copy(deck/'release/.codex-finalizer/validation.json',proof/'PPT结构与版式核验.json')
    copy(inp/'preview.png',proof/'完整图预览.png')
    with (proof/'51个深度逐帧数据.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerow(['帧号','射孔深度_m','类型','达到终点','起始快照注液量_m3','新增注液量_m3','扣除种子历时_s','末段排量_m3_min','最大长度_m','最大高度_m','峰值开度_mm','面积_m2','前缘线段数','显示时长_ms'])
        for s in aa['frames']:
            d=s['depth_m'];cat='本次补齐' if d in GAPS else '前轮续算' if d in DEPTHS else ('保留帧续算' if extra else '保留停算帧') if d==1998 else '历史完成'
            w.writerow([s['frame'],d,cat,'是' if s['native_endpoint'] else '否',*[s[t] for t in ('initial_snapshot_m3','added_volume_m3','elapsed_s','final_rate_m3_min','L_m','H_m','W_mm','area_m2')],s['front_check']['front_segments'],s['delay_ms']])
    lines=['# 煤层 PL3D 第 11 页与英文展示','',
      '本次补回历史图上中断的 6 个深度。1950–2100 m 每 3 m 一个算例，共 51 个深度。保留上一版 45 个深度的全部原始状态及校验值。原始 PPT、示例 PPT 和过往交付未改动。','',
      '50 个深度达到扣除初始裂缝后的 3.6 m³。1998 m 沿用原先保留帧，新增注液量 3.5258142603 m³。不同深度沿用各自的排量历史和加速尾段，未统一为 1.8 m³/min 恒排量 120 s。图中差异不能单独归因于射孔深度。','',
      '## 六个补回位置','','|射孔深度 (m)|历史注液量 (m³)|终点 (m³)|末段排量 (m³/min)|注液时长 (s)|最大长度 (m)|最大高度 (m)|峰值开度 (mm)|','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in GAPS:
        r=find(rr,d);lines.append('|'+str(d)+'|'+('|'.join(format(r[key],fmt) for key,fmt in [('initial_snapshot_m3','.6f'),('added_volume_m3','.6f'),('final_rate_m3_min','.1f'),('elapsed_s','.5f'),('L_m','.3f'),('H_m','.3f'),('W_mm','.4f')]))+'|')
    lines+=['','## 图件和演示方式','',
      f"完整主图保留原第 11 页的地层、应力、51 条最大宽度剖面、八幅等比例裂缝图及长度和高度曲线。复核 {meta['plotted_depth_rows_checked']} 行开度值，最大绝对偏差 {meta['plotted_width_vs_raw_row_max_error_mm']:.3g} mm。主图与两份动画共用 0–{limit} mm 色标。",
      '',f"独立动图在同一地质坐标系内按射孔深度依次切换 51 帧，单轮 {aa['total_duration_ms']/1000:.2f} 秒。每帧代表一个独立深度的求解结果。PPT 放映时播放内嵌的等比例局部视窗，视窗随射孔深度移动。投影图保留 51 条宽度剖面及长度、高度曲线，放大 2022 m 与 2025 m 两例。表格可直接编辑。",
      '','裂缝轮廓沿原始 Ffront 线段首尾相接，保留短线段、分离分量和凹边界。着色用单元平均开度，在边缘做显示插值并裁剪至实际前缘。全部动画线段与原坐标的最大端点偏差为 0 m。未对轮廓做样条拟合。长度和高度分别取按填充率积分的最大行长度和最大列高度。','','## 求解与验收','',
      '每个新深度核验原始快照、历史前缀、种子外排量积分、质量守恒、非负绝压、填充面积和原始前缘。1977 m 的同一单元含分离湿区，按各分量分别复核压力和开度。未通过供液、接触或前缘几何验收的试步不计入历史。','']
    notes=W/'work/lineage_notes.md'
    assert notes.exists();lines+=[notes.read_text('utf-8-sig').strip(),'',
      '逐帧数据表和 source.csv 给出数值及来源。checks.json 列出历史表、原生验证、独立审计和前缘核验。各深度的 qualified.json 给出终态校验值与具体求解分支。可在工作区的 work 目录按顺序复核 front51.py、chain51.py --final、plot51.py chart gif、slide_chart.py、slide_movie.py、deck/build.mjs 和 release51.py。','']
    doc='\n'.join(lines)
    document=f"\n\n本次共有 {len(steps)} 个新接受步。step_checks.csv 按实际选用的父态逐步复核。2073 m 比原图多出的历史一步不计在本次新接受步中。最大单步相对质量误差为 {max(float(x['local_mass_rel']) for x in steps):.3g}，最大归一化前缘开度残差为 {max(float(x['width_R']) for x in steps):.6g}，验收上限为 1。\n"
    if extra:
        doc=doc.replace('50 个深度达到扣除初始裂缝后的 3.6 m³。1998 m 沿用原先保留帧，新增注液量 3.5258142603 m³。','51 个深度均达到扣除初始裂缝后的 3.6 m³。1998 m 在原保留帧 3.5258142603 m³ 基础上另开分支续算。原帧图像和状态路径保存在核验记录里。')
        v=find(cc,1998)
        document+=f"\n1998 m 另行接续了 {v['accepted_steps']} 步，沿用 768 m³/min 的末段排量。只将已验证的压力受限单元编号用作下一轮初始猜测，并重新求解压力与开度。原生 159 项及独立终审 1662 项通过。运行中出现 NumPy 类型转换警告和时间步提示。逐步回读显示关键数组数值有限，原有未定义区位置不变。详见 1998m逐步数值检查.json。\n"
    longest=max(rr,key=lambda row:row['L_m'])
    widest=max(rr,key=lambda row:row['W_mm'])
    document+=f"\n## 读图提示\n\n最大缝长 {longest['L_m']:.2f} m 出现在射孔深度 {longest['depth_m']} m，注液历时 {longest['elapsed_s']:.2f} s，末段排量 {longest['final_rate_m3_min']:.1f} m³/min。峰值开度最大为 {widest['W_mm']:.2f} mm，出现在射孔深度 {widest['depth_m']} m，注液历时 {widest['elapsed_s']:.2f} s，末段排量 {widest['final_rate_m3_min']:.1f} m³/min。加速排量仅用于复原原有数值算例。\n"
    if (W/'work/compare1977.json').exists():
        test=read(W/'work/compare1977.json')
        assert test['primary']['sha256']==find(rr,1977)['raw_sha256'] and sha(P(test['comparison']['source']))==test['comparison']['sha256']
        copy(W/'work/compare1977.json',proof/'1977m两组时间步对照.json')
        stats=test['differences']
        document+=f"\n## 1977 m 的时间步复核\n\n同一原始断点、网格、排量历史和终止时刻下，另用 {len(test['comparison']['dt'])} 个时间步计算，独立终审通过。相较图件选用的 7 步结果，缝长、缝高、峰值开度的绝对相对差分别为 {stats['L_m']['relative_abs']:.3%}、{stats['H_m']['relative_abs']:.3%}、{stats['W_mm']['relative_abs']:.3%}。两条前缘所围面积的交并比为 {test['intersection_over_union']:.3%}。复算仅作单例核查，绘图与表格均使用同一组 7 步终态。\n"
    (proof/'第11页续算与图件说明.md').write_text(doc+document,'utf8')
    write(proof/'sha256.json',{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='sha256.json'})
    print('PASS',[(p.name,p.stat().st_size) for p in out.iterdir() if p.is_file()])
if __name__=='__main__':main()

