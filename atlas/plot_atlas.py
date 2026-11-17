"""Publication plots from frozen case statistics, without scientific reruns."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

BLUE, ORANGE, TEAL, GREY = '#235789', '#C36A28', '#24796D', '#75818C'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.8,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
FIG = ROOT/'figures'
FIG.mkdir(exist_ok=True)
cases = json.loads((ROOT/'tables/case_data.json').read_text('utf-8'))
summary = json.loads((ROOT/'tables/统计摘要.json').read_text('utf-8'))
rank = list(csv.DictReader((ROOT/'tables/指标排序与前10检验.csv').open(encoding='utf-8-sig',newline='')))
layers = list(csv.DictReader((ROOT/'tables/135层滤失输入.csv').open(encoding='utf-8-sig',newline='')))
inventory = []


def v(key: str) -> np.ndarray:
    return np.array([c[key] for c in cases],float)


def finish(fig, stem: str, title: str, caption: str) -> None:
    fig.suptitle(title,fontsize=14,fontweight='bold',y=.98)
    fig.text(.015,.013,caption,ha='left',va='bottom',fontsize=8,color='#46525B',wrap=True)
    fig.tight_layout(rect=(0,.10,1,.94),pad=1.3)
    for ext in ['png','pdf','svg']:
        fig.savefig(FIG/f'{stem}.{ext}',dpi=300)
    plt.close(fig)
    inventory.append({'id':stem,'title':title,'caption':caption,'files':{e:f'figures/{stem}.{e}' for e in ['png','pdf','svg']}})


def scan_axis(ax) -> None:
    ax.axvspan(105.5,133.5,color=ORANGE,alpha=.08)
    ax.set_xlim(-1,134)
    ax.set_xlabel('注入位置 u / m（u000—u133）')
    ax.grid(axis='y',alpha=.15)


def plot_failure() -> None:
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    ids=['u020','u052','u072'];x=np.arange(3)
    need=np.array([8.032425e-7,1.640451e-7,5.853261e-8])*1e7
    supplied=np.array([6.194817e-7,3.703272e-8,3.699766e-8])*1e7
    axs[0].bar(x-.17,need,.34,color=BLUE,label='候选要求的新增储液')
    axs[0].bar(x+.17,supplied,.34,color=TEAL,label='目标单元压力置于1 Pa时的流入')
    axs[0].set(xticks=x,xticklabels=ids,ylabel=r'局部体积 / $10^{-7}$ m³',title='(a) 三例均存在局部供液缺额')
    axs[0].legend(fontsize=8,frameon=False)
    pressures=[-6.547,-79.963,-15.174]
    axs[1].bar(x,pressures,color=ORANGE,width=.55)
    axs[1].axhline(0,color=GREY,lw=.8)
    for a,b in zip(x,pressures):axs[1].text(a,b-2,f'{b:.3f}',ha='center',va='top',fontsize=9)
    axs[1].set(xticks=x,xticklabels=ids,ylabel='候选绝对流体压力 / MPa',ylim=(-95,2),title='(b) 原压力保护拒绝这些候选')
    finish(fig,'F2_01_先导供液与压力诊断','先导试步的局部供液诊断',
           '来源：先导失效原因说明。三例实际外滤失均已降为0；左图为冻结其余变量的局部诊断，非重新求解完整耦合系统。\n负压力属于拒绝候选，不能据此判定机械闭合；该图不是正式134例的失败频率统计。')


def plot_numerics() -> None:
    labels=['部分尖端面积口径修正','检查点续算＋前缘暂缓','种子起算＋前缘暂缓','恢复先导',
            '同算子线性后备／迭代预算','前缘迭代耗尽后同轮廓重解','原方法',
            '数值域下扩＋恢复','共享边＋末段边界暂缓','共享边同轮廓重解','域边界暂缓']
    counts=list(summary['hydraulic_method_counts'].values())
    fig,axs=plt.subplots(1,3,figsize=(15,5.7),gridspec_kw={'width_ratios':[1.4,1,1]})
    y=np.arange(len(labels));axs[0].barh(y,counts,color=BLUE)
    axs[0].set(yticks=y,yticklabels=labels,xlabel='采用该版本的位置数',title='(a) 最终采用版本（互斥分类）');axs[0].invert_yaxis()
    for yi,n in zip(y,counts):axs[0].text(n+.6,yi,str(n),va='center',fontsize=9)
    axs[0].set_xlim(0,max(counts)+8)
    axs[1].scatter(v('u_m'),v('pause_s'),s=13,color=BLUE)
    b=[c for c in cases if c['boundary_limited']]
    axs[1].scatter([c['u_m'] for c in b],[c['pause_s'] for c in b],s=45,facecolors='none',edgecolors=ORANGE,label='含计算域边界暂缓')
    scan_axis(axs[1]);axs[1].set(ylabel='记录的接受暂停时长 / s',title='(b) 前缘暂缓的记录负担');axs[1].legend(fontsize=8,frameon=False)
    axs[2].semilogy(v('u_m'),v('fluid_balance_rel'),'.',ms=4,color=TEAL)
    axs[2].axhline(1e-6,color=ORANGE,ls='--',lw=1,label=r'原方案体积收支要求 $10^{-6}$')
    scan_axis(axs[2]);axs[2].set(ylabel='水力累计相对收支误差',title='(c) 终态收支');axs[2].legend(fontsize=8,frameon=False)
    finish(fig,'F2_02_恢复方法与收支','134个位置的恢复方法、前缘暂缓与体积收支',
           '132例使用恢复版本，2例为原方法。暂停统计沿用各来源所记录的接受区间，不等于整个120 s的完整暂停占比。\n全部到达120 s和体积收支合格均不替代跨层网格收敛验证；橙色背景为底部赋值段注入位置。')


def plot_carter() -> None:
    fig,axs=plt.subplots(1,2,figsize=(11,6),gridspec_kw={'width_ratios':[1.2,1]})
    for label,col in [('砂质层',ORANGE),('泥质层',BLUE),('C73底部',GREY)]:
        rows=[r for r in layers if r['class']==label]
        for r in rows:
            axs[0].plot([float(r['C_L_m_sqrt_s'])]*2,[float(r['top_MD_m']),float(r['bot_MD_m'])],color=col,lw=2)
        axs[0].plot([],[],color=col,lw=3,label=label)
    axs[0].axhline(float(layers[40]['top_MD_m']),color=GREY,ls=':',lw=.9)
    axs[0].axhline(float(layers[132]['top_MD_m']),color=GREY,ls=':',lw=.9)
    axs[0].set(xscale='log',xlabel=r'单面 Carter 系数 / (m·s$^{-1/2}$)',ylabel='近似测深 MD / m',title='(a) 135层实际输入')
    axs[0].invert_yaxis();axs[0].legend(fontsize=9,frameon=False)
    for i,label in enumerate(['泥质层','砂质层']):
        rs=[r for r in layers if 41<=int(r['K'])<=132 and r['class']==label]
        vals=np.array([float(r['C_L_m_sqrt_s']) for r in rs]);jitter=np.linspace(-.1,.1,len(vals))
        axs[1].scatter(i+jitter,vals,s=20,alpha=.65,color=BLUE if i==0 else ORANGE)
        med=np.median(vals);axs[1].plot([i-.2,i+.2],[med,med],color='black',lw=2)
        axs[1].text(i,vals.max()*1.22,f'n={len(vals)}\n中位数 {med:.2e}',ha='center',fontsize=9)
    axs[1].set_ylim(2.5e-6,2.2e-4)
    axs[1].set(xticks=[0,1],xticklabels=['泥质表征组','砂质表征组'],yscale='log',ylabel=r'单面 Carter 系数 / (m·s$^{-1/2}$)',title='(b) 长7原模型层 K41—K132')
    finish(fig,'F3_01_分层滤失输入','分岩性表征组的分层滤失输入',
           '实际输入SHA见来源清单；逐层值为储层压缩控制估算，未实测标定。砂／泥为孔隙度代理分组，不能据此细分泥岩与页岩。\n上覆长6与底部缺测赋值层单列；右图中位数按层等权，不作厚度加权，也不是不确定度区间。')


def plot_budget() -> None:
    fig,axs=plt.subplots(1,3,figsize=(14,4.8));u=v('u_m')
    axs[0].stackplot(u,v('volume_m3'),v('leakoff_m3'),colors=[BLUE,ORANGE],labels=['缝内液体','累计滤失'])
    axs[0].set(ylabel='体积 / m³',title='(a) 相同总输入下的液量分配');axs[0].legend(fontsize=9,frameon=False)
    axs[1].plot(u,100*v('fluid_efficiency'),color=TEAL,lw=1.3)
    axs[1].set(ylabel='缝内液体量 / 含种子总输入 (%)',title='(b) 液体效率',ylim=(0,100))
    axs[2].plot(u,v('area_front_m2'),color=BLUE,label='前缘加权几何面积')
    axs[2].plot(u,v('area_raster_m2'),color=GREY,ls=':',label='油藏整格接触面积')
    axs[2].plot(u,v('area_support_m2'),color=TEAL,label='有效支撑面积')
    axs[2].set(ylabel='面积 / m²',title='(c) 三种面积口径');axs[2].legend(fontsize=8,frameon=False)
    for ax in axs:scan_axis(ax)
    finish(fig,'F3_02_液量与面积','120 s分层滤失工况的液体效率与面积分化',
           'Q=0.025 m³/s；绝对目标时刻120 s；含初始种子的实际总输入约2.999646 m³。有效支撑阈值为0.15 mm。\n前缘面积用于几何统计，整格面积用于油藏离散；不能把支撑区掩膜或其面积再乘入产能。')


def plot_response() -> None:
    fig,axs=plt.subplots(1,3,figsize=(14,4.8));u=v('u_m')
    axs[0].plot(u,100*v('static_I_II_fraction'),color=BLUE,label='全部接触面的Ⅰ、Ⅱ类份额')
    axs[0].plot(u,100*v('supported_I_II_fraction'),color=TEAL,label='有效支撑区的Ⅰ、Ⅱ类份额')
    axs[0].set(ylabel='面积份额 / %',title='(a) 接触与有效支撑的落层');axs[0].legend(fontsize=8,frameon=False)
    axs[1].plot(u,v('Np30_m3'),color=BLUE,label='实际导流模型30 d累产')
    axs[1].plot(u,v('PC_m3'),color=TEAL,ls='--',label='事前冻结 P_C')
    axs[1].set(ylabel='地面体积 / m³',title='(b) 前瞻指标与实际累产');axs[1].legend(fontsize=8,frameon=False)
    axs[2].plot(u,v('etaC'),color=ORANGE)
    axs[2].set(ylabel='实际导流累产 / 高导流参照累产',title='(c) 30 d导流折减',ylim=(0,.45))
    for ax in axs:scan_axis(ax)
    finish(fig,'F3_03_落层与产能','支撑落层、导流折减与产能响应',
           '层段份额由油藏整格与层厚重叠统计；两条面积份额的分母分别为全部接触面积和有效支撑面积。\n高导流参照为固定有限值10⁴ μm²·cm。P_C与实际累产均出自同一模型框架，本检验不属于现场验证。')


def plot_validation() -> None:
    fig,axs=plt.subplots(1,3,figsize=(13,4.7))
    for ax,key,label in zip(axs,['area_support_m2','static_I_II_fraction','PC_m3'],['有效支撑面积 / m²','静态Ⅰ、Ⅱ类接触率','导流折减指标 P_C / m³']):
        for lo,hi,col,lab in [(0,106,BLUE,'储层段106例'),(106,134,ORANGE,'底部赋值段28例')]:
            ax.scatter(v(key)[lo:hi],v('Np30_m3')[lo:hi],s=23,alpha=.8,c=col,label=lab)
        r134=next(r for r in rank if r['样本']=='全134例' and r['指标']==key)
        r106=next(r for r in rank if r['样本']=='储层段106例' and r['指标']==key)
        ax.text(.04,.96,f"ρ（134例）={float(r134['Spearman_rho']):.3f}\nρ（106例）={float(r106['Spearman_rho']):.3f}",transform=ax.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
        ax.set(xlabel=label,ylabel='实际导流30 d累产 / m³');ax.grid(alpha=.15)
    axs[0].legend(loc='lower left',fontsize=8,frameon=False)
    finish(fig,'F3_04_指标前瞻检验','新滤失批次中面积、静态接触与导流指标的比较',
           'Spearman秩相关为描述性统计；同一应力场下相邻位置并非134个独立地质实现。P_C按生产前冻结值检验，未事后调参。\n106例为u000—u105；全批次还含u106—u133。整体相关与前列选点能力需分别评价。')


def plot_top10() -> None:
    keys=['injection_phi_So','injection_g','static_I_II_fraction','area_support_m2','Pp_m3','Pall_m3','PC_m3']
    labels=['注入层 φ·So','注入层 g','Ⅰ、Ⅱ类接触率','有效支撑面积','P_p','P_all','P_C']
    fig,axs=plt.subplots(1,3,figsize=(14,5.2));y=np.arange(len(keys))
    main=[next(r for r in rank if r['样本']=='储层段106例' and r['指标']==k) for k in keys]
    allr=[next(r for r in rank if r['样本']=='全134例' and r['指标']==k) for k in keys]
    axs[0].barh(y-.15,[float(r['Spearman_rho']) for r in main],.3,color=BLUE,label='106例')
    axs[0].barh(y+.15,[float(r['Spearman_rho']) for r in allr],.3,color=ORANGE,label='134例')
    axs[0].set(xlabel='Spearman ρ',title='(a) 整体排序');axs[0].legend(fontsize=8,frameon=False)
    for ax,field,title,xlabel in [(axs[1],'前10重合数','(b) 主样本前10命中','与累产前10重合的位置数'),(axs[2],'相对均值差距_percent','(c) 主样本前10均产差距','相对实际最优前10均值 / %')]:
        vals=[float(r[field]) for r in main];ax.barh(y,vals,.55,color=TEAL)
        for yi,val in zip(y,vals):ax.text(val+.12,yi,f'{val:.0f}' if field=='前10重合数' else f'{val:.2f}',va='center',fontsize=9)
        ax.set(xlabel=xlabel,title=title,xlim=(0,10 if field=='前10重合数' else max(vals)*1.18))
    for ax in axs:ax.set(yticks=y,yticklabels=labels);ax.invert_yaxis()
    finish(fig,'F3_05_排序与前列选择','整体相关较高，不等于前10候选识别更好',
           '同分按case_id升序稳定排序。P_C在106例中的ρ=0.858、前10命中2个、均产差距6.23%；面积分别为0.508、4个、5.27%。\n本批次支持保留P_C解释整体趋势，但不足以宣称其在高产前列优选中优于面积判据。')


def plot_old_new() -> None:
    fig,axs=plt.subplots(1,3,figsize=(14,4.8));u=v('u_m')
    old_volume=np.array([c['old90']['volume_m3'] for c in cases]);old_area=np.array([c['old90']['area_m2'] for c in cases])
    axs[0].plot(u,old_volume,color=GREY,label='历史零滤失90 s')
    axs[0].plot(u,v('volume_m3'),color=BLUE,label='新分层滤失120 s')
    axs[0].set(ylabel='缝内液体量 / m³',title='(a) 剩余液量');axs[0].legend(fontsize=8,frameon=False);scan_axis(axs[0])
    for lo,hi,col,lab in [(0,106,BLUE,'储层段106例'),(106,134,ORANGE,'底部赋值段28例')]:
        axs[1].scatter(old_area[lo:hi],v('area_front_m2')[lo:hi],color=col,s=20,label=lab)
    axs[1].legend(fontsize=8,frameon=False)
    lim=[min(old_area.min(),v('area_front_m2').min())*.95,max(old_area.max(),v('area_front_m2').max())*1.05]
    axs[1].plot(lim,lim,color=GREY,lw=1,ls='--');axs[1].set(xlim=lim,ylim=lim,xlabel='历史90 s前缘面积 / m²',ylabel='新120 s前缘面积 / m²',title='(b) 同位置几何面积')
    axs[2].axhline(0,color=GREY,lw=.8);axs[2].plot(u,v('area_change_percent'),color=TEAL)
    axs[2].set(ylabel='相对于历史面积的变化 / %',title='(c) 综合方案变化');scan_axis(axs[2])
    finish(fig,'F3_06_历史与新方案比较','历史90 s与新120 s的综合方案比较',
           '历史方案Q=0.020 m³/s、零滤失、约1.80 m³；新方案Q=0.025 m³/s、分层滤失、约3.00 m³，数值处理亦不同。\n此图同时含时长、排量、滤失和求解处理的差异，不能解释为单独增加滤失的因果效应。历史来源保留其诊断限制。')


def plot_layer_matrix() -> None:
    rows=list(csv.DictReader((ROOT/'tables/逐层接触支撑与压降加权面积.csv').open(encoding='utf-8-sig',newline='')))
    mats=[np.zeros((95,134)) for _ in range(3)]
    fields=['整格接触面积_m2','有效支撑面积_m2','压降传递系数加权面积_m2']
    for r in rows:
        k=int(r['K']);j=int(r['位置'][1:])
        if 41<=k<=135:
            for m,key in zip(mats,fields):m[k-41,j]=float(r[key])
    fig,axs=plt.subplots(1,3,figsize=(14,6.3),sharey=True)
    norm=PowerNorm(gamma=.4,vmin=0,vmax=max(float(m.max()) for m in mats))
    for ax,m,title in zip(axs,mats,['(a) 全部接触','(b) 有效支撑','(c) 压降传递系数加权']):
        im=ax.imshow(m,origin='upper',interpolation='nearest',aspect='auto',extent=(-.5,133.5,135.5,40.5),norm=norm,cmap='viridis')
        ax.axhline(132.5,color='white',ls='--',lw=.8);ax.axvline(105.5,color='white',ls=':',lw=.8)
        ax.set(xlabel='注入位置 u / m',title=title)
    axs[0].set_ylabel('模型层号 K（各行非等真实厚度）')
    fig.colorbar(im,ax=axs,shrink=.75,pad=.02,label='逐层面积 / m²（色阶幂指数0.4）')
    # A shared colorbar requires explicit positions rather than tight_layout.
    fig.suptitle('落层接触、支撑与压降传递的逐层图版',fontsize=14,fontweight='bold',y=.97)
    fig.subplots_adjust(left=.065,right=.86,bottom=.18,top=.87,wspace=.13)
    fig.axes[-1].set_position([.89,.22,.017,.58])
    caption='共用幂指数0.4的非线性色阶，保留0至全体最大值、不截断高值；面积按整格与层段重叠统计。\nK133—K135为底部赋值层，K135含层表外端值延拓；右图为生产前线性代理的d加权面积，不是30 d压力场或三维波及体积。'
    fig.text(.015,.025,caption,fontsize=8,color='#46525B')
    stem='F3_07_逐层接触与压降传递'
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{stem}.{ext}',dpi=300)
    plt.close(fig)
    inventory.append({'id':stem,'title':'落层接触、支撑与压降传递的逐层图版','caption':caption,'files':{e:f'figures/{stem}.{e}' for e in ['png','pdf','svg']}})


if __name__=='__main__':
    for func in [plot_failure,plot_numerics,plot_carter,plot_budget,plot_response,plot_validation,plot_top10,plot_old_new,plot_layer_matrix]:
        func()
    (ROOT/'figure_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(inventory)} figures exported to PNG/PDF/SVG')
