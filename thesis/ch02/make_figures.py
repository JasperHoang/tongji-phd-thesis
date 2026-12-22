"""Bind v17 figures to their original scientific data and editable SVG source."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil

from lxml import etree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import resvg_py
from PIL import Image


WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
SRC=ROOT/'_外部项目归档/第二章PL3D稳健性补强/20261124_v17修改意见/解包/01_论文用图'
OLD=WORK.parent/'B106_v16_20261120/results'
PUB=ROOT/'_发布打包/第二三章_GitHub_20261118/repository'
DEST=WORK/'论文图件'
QA=WORK/'核查'
DEST.mkdir(exist_ok=True)
SVG='http://www.w3.org/2000/svg'
sv=lambda t:'{'+SVG+'}'+t
FONTS=[str(Path('C:/Windows/Fonts')/f) for f in
       ('times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf','simsun.ttc','simhei.ttf','arial.ttf')]
matplotlib.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':8,
    'mathtext.fontset':'stix','axes.unicode_minus':True,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    'xtick.direction':'out','ytick.direction':'out','legend.frameon':False})


def write_svg(root,path):
    path.write_bytes(ET.tostring(root,xml_declaration=True,encoding='utf-8'))


def corrected(source,out_name,swap=None):
    tree=ET.parse(str(source))
    corrected_count=0
    for node in tree.getroot().iter(sv('text')):
        for s in node.iter():
            if not s.text: continue
            prev=s.text
            for a,b in (swap or {}).items():
                s.text=s.text.replace(a,b)
            corrected_count+=prev!=s.text
    dest=DEST/(out_name+'.svg')
    if corrected_count==0:
        shutil.copyfile(source,dest)
        image=source.with_suffix('.png')
        if image.exists():shutil.copyfile(image,dest.with_suffix('.png'))
    else:
        write_svg(tree.getroot(),dest)
        raster(dest)
    return dest


def raster(path):
    img=resvg_py.svg_to_bytes(svg_path=str(path),width=3750,dpi=96,background='white',
        skip_system_fonts=True,font_files=FONTS,font_family='SimSun',serif_family='SimSun',
        sans_serif_family='SimHei',languages=['zh-CN','en'])
    png=path.with_suffix('.png')
    png.write_bytes(img)
    with Image.open(png) as raw:
        raw.convert('RGB').save(png,dpi=(600,600))


def compose(old_a,new_b):
    a,b=(ET.parse(str(p)).getroot() for p in (old_a,new_b))
    _,_,wa,ha=map(float,a.get('viewBox').split())
    _,_,wb,hb=map(float,b.get('viewBox').split())
    # Source SVG identifiers are local to each matplotlib figure.
    def prefix(root,key):
        ids={x.get('id'):key+x.get('id') for x in root.iter() if x.get('id')}
        for x in root.iter():
            if not isinstance(x.tag,str):continue
            for k,v in list(x.attrib.items()):
                if k=='id':x.set(k,ids[v])
                elif v.startswith('#') and v[1:] in ids:x.set(k,'#'+ids[v[1:]])
                elif 'url(#' in v:x.set(k,re.sub(r'url\(#([^)]+)\)',lambda m:'url(#'+ids.get(m[1],m[1])+')',v))
    prefix(a,'a_'); prefix(b,'b_')
    scale=min(1.22,wa*.78/wb)
    h=ha+hb*scale+18
    root=ET.Element(sv('svg'),nsmap={None:SVG,'xlink':'http://www.w3.org/1999/xlink'},
                    width=f'{wa}pt',height=f'{h}pt',viewBox=f'0 0 {wa} {h}')
    for child in a:root.append(deepcopy(child))
    label=ET.SubElement(root,sv('text'),x='3',y='10',style="font: bold 10px 'Times New Roman'");label.text='(a)'
    group=ET.SubElement(root,sv('g'),transform=f'translate({(wa-wb*scale)/2} {ha+13}) scale({scale})')
    for child in b:group.append(deepcopy(child))
    dest=DEST/'图2.14_网格时间步与计算域敏感性.svg';write_svg(root,dest);raster(dest)
    return dest


def plot_classified(ax,x,y,frame,color,*,size=12,cohort=False):
    long=frame.pause_s.gt(60)
    boundary=frame.boundary_limited
    normal=frame.method.eq('original')
    masks=[(normal,'D',True),(~(normal|long|boundary),'o',False),(long,'^',False),(boundary,'s',False)]
    for mask,marker,filled in masks:
        for bottom in ([False,True] if cohort else [False]):
            visible=(mask&frame.u_m.ge(106).eq(bottom)) if cohort else mask
            if not np.any(visible):continue
            tone='#8c9093' if bottom else color
            ax.scatter(x[visible],y[visible],s=size*(1 if marker=='o' else 1.8),
                       edgecolors=tone,facecolors=tone if filled else 'white',marker=marker,linewidths=.65,zorder=3)


def mark_legend(fig,y):
    entries=[('D','常规求解',True),('o','其他续算',False),('^','暂缓超过 60 s',False),('s','计算域边界暂缓',False)]
    handles=[Line2D([],[],linestyle='',marker=m,color='#263742',markerfacecolor='#263742' if filled else 'white',
                    markeredgewidth=.8,markersize=4) for m,name,filled in entries]
    fig.legend(handles,[name for m,name,filled in entries],ncol=4,loc='lower center',bbox_to_anchor=(.5,y),
               handletextpad=.25,columnspacing=1.1,fontsize=7.7)


def status_figures():
    frame=pd.read_csv(PUB/'atlas/tables/134位置论文统计.csv')
    colors=['#235789','#28786e','#be742e','#76528d','#af4256']
    methods=json.loads((PUB/'atlas/tables/统计摘要.json').read_text('utf-8'))['hydraulic_method_counts']
    names=['面积下限','检查点暂缓','种子起算暂缓','预备续算','同算子后备','迭代耗尽重解','常规求解','下扩后续算','共享边及边界','共享边重解','边界暂缓']
    assert sum(methods.values())==len(frame)
    fig,axes=plt.subplots(1,3,figsize=(6.31,3.08),gridspec_kw={'width_ratios':[1.05,1,1]})
    fig.subplots_adjust(left=.142,right=.98,top=.9,bottom=.25,wspace=.53)
    axes[0].barh(range(len(names)),list(methods.values()),color=colors[0],height=.62)
    axes[0].set(yticks=range(len(names)),yticklabels=names,xlabel='注入位置数');axes[0].invert_yaxis()
    for i,(ax,col,lab) in enumerate(zip(axes[1:],['pause_s','fluid_balance_rel'],['已记录暂缓时长 / s','终态相对体积平衡误差'])):
        sel=frame if i==0 else frame.loc[frame[col].gt(0)]
        ax.axvspan(1923.5,1953,color='#f0f1f2',zorder=0)
        if i==0:
            ax.plot(frame.MD_m,frame[col],lw=.55,c=colors[0],zorder=1)
            ax.axhline(60,color='#777',ls='--',lw=.65)
        else:
            ax.set_yscale('log');ax.axhline(1e-8,color='#777',ls='--',lw=.65)
        plot_classified(ax,sel.MD_m,sel[col],sel,colors[i],size=6)
        ax.set(xlabel='注入点测深 / m',ylabel=lab,xlim=(1814,1954),xticks=[1820,1880,1940])
    for ax,label in zip(axes,'abc'):ax.text(-.04,1.025,'('+label+')',transform=ax.transAxes,weight='bold')
    mark_legend(fig,0)
    dest=DEST/'图2.13_前缘暂缓与体积平衡.svg';fig.savefig(dest);plt.close(fig);raster(dest)
    # Reproduce the two three-panel blocks of figure 3.22, using the status on each location.
    rank_path=WORK/'前列网格补算/结果/储层段前五条件复核.csv'
    accepted_grid=(WORK/'核查/前列网格正文.txt').exists() and rank_path.exists()
    if accepted_grid:
        fig=plt.figure(figsize=(6.31,7.35))
        grid=fig.add_gridspec(3,3,left=.14,right=.985,top=.96,bottom=.12,
                              height_ratios=[1,1,.73],wspace=.43,hspace=.86)
        aa=np.array([[fig.add_subplot(grid[i,j]) for j in range(3)] for i in range(2)])
    else:
        fig,aa=plt.subplots(2,3,figsize=(6.31,4.9))
        fig.subplots_adjust(left=.13,right=.985,top=.93,bottom=.14,wspace=.43,hspace=.72)
    subset=frame.loc[frame.u_m.le(105)]
    for ax,k,lab in zip(aa[0],['area_support_m2','static_I_II_fraction','PC_m3'],
                         ['有效支撑面积 / m²','Ⅰ、Ⅱ类接触面积份额',r'$P_{\mathrm{C}}$ / m³']):
        plot_classified(ax,frame[k],frame.Np30_m3,frame,colors[0],cohort=True,size=8)
        ax.set_xlabel(lab)
        rho=subset[k].corr(subset.Np30_m3,method='spearman')
        ax.text(.04,.95,f'ρ = {rho:.3f}',va='top',transform=ax.transAxes,fontsize=7.5)
    aa[0,0].set_ylabel('30 d 累产 / m³')
    data=pd.read_csv(PUB/'atlas/tables/指标排序与前10检验.csv').query('样本=="储层段106例"').set_index('指标')
    keys=['PC_m3','area_support_m2','Pp_m3','Pall_m3','static_I_II_fraction','injection_g','injection_phi_So']
    names=[r'$P_{\mathrm{C}}$',r'$A_{\mathrm{p}}$',r'$P_{\mathrm{p}}$',r'$P_{\mathrm{all}}$','静态接触率','注入层供液','注入层 φ·Sₒ']
    for i,(ax,k,label) in enumerate(zip(aa[1],['Spearman_rho','前10重合数','相对均值差距_percent'],['秩相关','前十重合数','前十均产差距 / %'])):
        ax.barh(np.arange(7),data.loc[keys,k],height=.60,color=colors[0])
        ax.set(yticks=np.arange(7),yticklabels=names if i==0 else [],xlabel=label);ax.invert_yaxis()
    for ax,label in zip(aa.ravel(),'abcdef'):ax.text(-.04,1.025,'('+label+')',transform=ax.transAxes,weight='bold')
    if accepted_grid:
        rank=pd.read_csv(rank_path,index_col=0)
        checked=rank.loc[rank['已做竖向配对']].sort_index()
        assert len(checked)==8
        delta=100*(checked['仅替换受检点为竖向加密']/checked['仅替换受检点为种子基准']-1)
        depth=[1818+int(key[1:]) for key in checked.index]
        ax=fig.add_subplot(grid[2,:])
        ax.bar(np.arange(8),delta,width=.48,color=colors[0])
        ax.axhline(0,color='#555',linewidth=.7)
        ax.set(xticks=np.arange(8),xticklabels=[str(d) for d in depth],xlabel='注入点测深 / m',
               ylabel='产前指标\n相对变化 / %')
        ax.text(-.02,1.025,'(g)',transform=ax.transAxes,weight='bold')
    mark_legend(fig,0)
    dest=DEST/'图3.22_存档指标与前列档位.svg';fig.savefig(dest);plt.close(fig);raster(dest)


def main():
    changes={'流动联系':'流导','失败':'失效','试算':'试步','单一v17内核':'单一求解内核','随机期望':'同状态参照'}
    source=next(SRC.glob('图2.1_*.svg'))
    # Supplied figure used the preceding accepted width, whereas the pressure came from a rejected trial.
    fig=corrected(source,'图2.1_层界失效及其检验',dict(changes,**{'相邻单元列':'相距 2 m 的列','失效单元列':'失效所在列'}))
    tree=ET.parse(str(fig))
    frame=pd.read_csv(PUB/'atlas/tables/134位置论文统计.csv').sort_values('u_m')
    ax=tree.xpath('//*[@id="axes_14"]')[0]
    patches=[g.find(sv('path')) for g in ax if g.get('id','').startswith('patch_')]
    endpoints=lambda path:[float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',path.get('d'))]
    limits=endpoints(patches[0]);y0=limits[1];y100=limits[5]
    assert len(frame)==134 and abs(endpoints(patches[1])[5]-(y0+(y100-y0)*frame.pause_s.iloc[0]/100))<1e-5
    for bar,seconds in zip(patches[1:135],frame.pause_s):
        x0,y,x1,*_=endpoints(bar);yt=y0+(y100-y0)*seconds/100
        bar.set('d',f'M {x0} {y} L {x1} {y} L {x1} {yt:.6f} L {x0} {yt:.6f} z')
    for node in tree.getroot().iter(sv('text')):
        label=''.join(node.itertext()).strip()
        if '−50.6 MPa' in label or '0.008 mm' in label:
            suffix=ET.SubElement(node,sv('tspan'),{'font-family':'SimSun','font-size':'4.8px'})
            suffix.text='（试步）' if 'MPa' in label else '（起始）'
    write_svg(tree.getroot(),fig);raster(fig)
    for n in range(2,9):
        src=next((OLD/'legacy').glob(f'L2-{n:02d}_*.svg'))
        name=src.stem.split('_',1)[1]
        for old,new in changes.items():name=name.replace(old,new)
        corrected(src,f'图2.{n}_'+name,changes)
    corrected(next(SRC.glob('图2.9_*.svg')),'图2.9_首次失效位置与截面开度',changes)
    corrected(next((OLD/'legacy').glob('L2-09*.svg')),'图2.10_均质径向缝网格误差',changes)
    ids={f'u{i:03d}':str(1818+i) for i in [20,32,42,52,72,75,94,100,101]}
    corrected(next(OLD.glob('F2_13_*.svg')),'图2.11_预备计算的局部供液',ids)
    flow=corrected(next(SRC.glob('图2.12_*.svg')),'图2.12_试步与前缘暂缓续算',changes)
    tree=ET.parse(str(flow))
    retry=next(t for t in tree.getroot().iter(sv('text')) if '0.8' in ''.join(t.itertext()))
    for part in list(retry):retry.remove(part)
    ET.SubElement(retry,sv('tspan'),{'font-family':'SimSun, 宋体, serif'}).text='调整步长后重试'
    write_svg(tree.getroot(),flow);raster(flow)
    status_ids={k:v+('□' if k in ('u094','u100','u101') else '◆' if k=='u072' else '○') for k,v in ids.items()}
    a=corrected(next(OLD.glob('F2_10_*.svg')),'分图_2.14a_末态',status_ids)
    b=corrected(next(SRC.glob('图2.14*.svg')),'分图_2.14b_面积时序')
    compose(a,b)
    corrected(next(OLD.glob('F2_11_*.svg')),'图2.15_前缘与逐层接触',{k:v+' m' for k,v in ids.items()})
    status_figures()
    for file in DEST.glob('*.png'):
        with Image.open(file) as im:
            im.thumbnail((850,950));im.convert('RGB').save(QA/(file.stem+'.jpg'),quality=89)


if __name__=='__main__':
    main()
