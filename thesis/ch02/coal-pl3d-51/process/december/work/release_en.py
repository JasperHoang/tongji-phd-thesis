from data import *
from PIL import Image
import csv
src=W/'work/english';pub=W/'第11页_英文大字版'
pub.mkdir(exist_ok=True)
out=pub/'核验记录';out.mkdir(exist_ok=True)
png=src/'atlas/Coal_Retained_MaxWidth_Violins_EN.png'
gif=src/'depth_en.gif'
r=read(src/'source.json');ev=read(src/'evidence.json')
m=read(src/'atlas/render_metadata_width_en.json')
anim=read(src/'animation.json')
n0=sum(t['native_endpoint'] for t in r)
assert m['passed'] and m['displayed_case_count']==45 and m['terminal_qualified_count']==n0 and n0 in (43,44)
assert not m['text_clipped_by_canvas'] and not m['inset_collisions'] and m['non_English_CJK_text_count']==0 and len(m['insets'])==8
assert m['plotted_width_vs_raw_row_max_error_mm']<1e-8 and m['width_limits_mm']==[0.,8.]
assert anim['unique_frames']==45 and anim['decoded_match'] and anim['sha256']==sha(gif)
assert m['figure_files'][png.name]==sha(png)
with Image.open(png) as im:assert im.size==(4800,2535);im.verify()
table=[];records=[];dur=0;dig=set()
with Image.open(gif) as im:
    assert im.n_frames==45 and im.size==(1116,1560) and im.info['loop']==0
    for i,(row,frame,identity) in enumerate(zip(r,anim['frames'],m['source_states'])):
        im.seek(i);dig.add(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest());dur+=im.info['duration']
        assert all(v==frame[k] for k,v in row.items()) and row['field_sha256']==identity['sha256_before']==sha(P(row['field']))
        assert sha(P(row['raw_state']))==row['raw_sha256'] and frame['front_check']['max_endpoint_error_m']<1e-7
        d=row['depth_m'];k=(d-1950)//3
        l,h,x,y=(m['panel_c_series'][q][k] for q in ('L_max_fill_mean_m','H_max_fill_mean_m','L_left_fill_mean_m','L_right_fill_mean_m'))
        assert max(abs(l-row['L_m']),abs(h-row['H_m']),abs(x+y-l))<1e-8
        if row['native_endpoint']:assert abs(row['added_volume_m3']-3.6)<1e-9
        else:assert d in (1998,2040)
        kind={'native':'原程序续算终态','archived':'原有终态','partial':'原程序中间态','retained':'保留停算帧'}[row['category']]
        table.append(dict(帧序号=i+1,射孔深度_m=d,状态=kind,新增注液量_m3=row['added_volume_m3'],注液时间_s=row['elapsed_s'],末段排量_m3_min=row['final_rate_m3_min'],
            最大缝长_m=l,最大缝高_m=h,最大开度_mm=row['W_mm'],裂缝面积_m2=row['area_m2'],前缘线段数=frame['front_check']['front_segments'],
            前缘端点最大偏差_m=frame['front_check']['max_endpoint_error_m'],帧时长_ms=frame['delay_ms']))
        if d in DEPTHS:
            records.append(f"| {d} | {row['initial_snapshot_m3']:.6f} | {row['added_volume_m3']:.6f} | {row['elapsed_s']:.3f} | {l:.2f} | {h:.2f} | {row['W_mm']:.3f} | {kind} |")
assert len(dig)==len(table)==45 and dur==46350 and len(records)==9
for a,b in [(png,pub/'PL3D_Slide11_EN.png'),(gif,pub/'PL3D_Fronts_EN.gif'),(src/'source.csv',out/'绘图状态来源.csv'),
            (src/'evidence.json',out/'第二轮验收.json'),(src/'animation.json',out/'逐帧前缘核对.json'),(src/'clip_checks.json',out/'八个插图前缘核对.json'),
            (src/'atlas/render_metadata_width_en.json',out/'主图核验.json')]:
    shutil.copyfile(a,b);assert sha(a)==sha(b)
with (out/'45个深度逐帧数据.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
p=find(r,2040)
addendum=''
if 'mix1' in ev['2040']['accepted']:
    addendum='2040 m 保留 0.135 s 的验收步，从 2.646005 m³ 断点按原末段排量推进。0.912 s 试步在原程序 1 s 上限内，按控制器提议时长推进，未采用剩余时间自动对半的可选调度。末端仍受原终止时间约束。初猜采用同一父态的迭代信息，接纳前重新求解完整方程。另一分支的两次 0.039 s 步未计入本图。'
note='全部 9 个待续深度均通过原程序终点验收。' if n0==44 else f"仍有一个待续工况未到终点。2040 m 取最新通过检查的中间态，新增注液 {p['added_volume_m3']:.6f} m³，距 3.6 m³ 尚差 {3.6-p['added_volume_m3']:.6f} m³。紫色三角形标记此点，动图中显示 PL3D intermediate state。"
manifest=f"""# 第 11 页英文主图和逐深度动画

[主图](../PL3D_Slide11_EN.png) · [动图](../PL3D_Fronts_EN.gif) · [逐帧数据](./45个深度逐帧数据.csv)

本版只使用 PL3D 移动前缘程序已验收的计算结果。45 个历史深度中，{n0} 个达到种子后新增注液 3.6 m³。{note}1998 m 按原停算范围保留在 3.525814 m³，用深色方块标出。原来退出的 6 个深度保持空缺。原 PPT 和历史输入未改动。

## 续算结果

| 射孔深度 m | 11 月停算 m³ | 现用注液量 m³ | 注液时间 s | 缝长 m | 缝高 m | 峰值开度 mm | 所用状态 |
|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(records)}

每个深度保留各自的排量历史，新增注液量剔除种子体积。图中时间为种子后实际注液时长，不能作为恒排量 120 秒、只改变射孔深度的单因素对照。缝长和缝高按原图对网格占据比例分行、分列积分取最大值，峰值开度按整格平均开度取最大值。与程序按前缘外包范围记录的尺寸会有差异。

## 图像与计算核查

动图按深度依次展示 45 个独立算例，单轮 46.35 秒。黑点代表射孔位置，右侧为岩性柱，红条代表目标煤层。裂缝水平和垂向按 1∶1 显示，统一色标 0–8 mm。依据 Ffront 原始端点连接闭合前缘，保留真实的凹陷和各连通区域。只在显示开度颜色时采用双线性插值和抗锯齿。未拟合轮廓，未补造帧，未将固定网格补算数据混入。逐帧回读 45 帧均与绘制帧一致，{sum(f['front_check']['front_segments'] for f in anim['frames'])} 条前缘线段的端点核对通过。第 11 页的 8 个代表性插图按原始前缘裁切。逐深度共核对 {m['plotted_depth_rows_checked']} 个开度行，图上与原始数据的最大绝对差为 {m['plotted_width_vs_raw_row_max_error_mm']:.3g} mm。

第二轮对原来未收敛的 6 个深度改变了试步分配及迭代初值，使用项目中的隐式移动前缘，包括部分工况用前一接受步的开度直接初始化或用 Anderson 加速试猜。失败试算中的开度可用于下一次迭代初猜，所有接受步重新计算，均保留原压力、供液、前缘和守恒检查。原网格、岩性、应力和分段排量历史不变。数值验收不能替代独立的网格收敛检验。第一轮 1965 m 多湿区和 2064 m 新湿格的局部残差限制见[首轮记录](../../第11页图件/计算核对/续算与出图说明.md)。

{addendum}

[本轮六例审计索引](./第二轮验收.json) · [原始断点与校验值](./绘图状态来源.csv) · [逐帧前缘核对](./逐帧前缘核对.json) · [主图核验](./主图核验.json)
"""
(out/'第11页续算说明.md').write_text(manifest,'utf8')
write(out/'sha256.json',{str(f.relative_to(pub)):sha(f) for f in pub.rglob('*') if f.is_file() and f.name!='sha256.json'})
print(pub,n0,dur,'frames',len(dig),'max endpoint error',max(b['front_check']['max_endpoint_error_m'] for b in anim['frames']))

