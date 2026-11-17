"""Publication figures from the audited population and direct-flow tables."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
REV=Path(__file__).resolve().parent;BASE=REV.parent
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
c.setup_style(8);c.FIG=REV/'figures'
T=REV/'tables';S=json.loads((T/'population_results.json').read_text('utf-8'))
d=pd.read_csv(T/'matching_primary106.csv');full=pd.read_csv(T/'matching_full134.csv');flow=pd.read_csv(T/'direct_inflow_134.csv')
COL=['#6c63a8','#cc4555','#e59a41','#c4c8ce'];save=c.savefig

def main():
    fig,axes=plt.subplots(1,2,figsize=(6.3,3.2),layout='constrained')
    for ax,(name,tab,label) in zip(axes,[('primary106',d,'(a) 储层段主样本（106例）'),('full134',full,'(b) 全批次对照（134例）')]):
        base=tab.case_id.str[1:].astype(int)<106
        ax.scatter(tab.loc[base,'P_A_p'],tab.loc[base,'Np_actual_m3'],s=15,color='#337e9e',ec='white',lw=.35,label='储层段注入')
        if (~base).any():ax.scatter(tab.loc[~base,'P_A_p'],tab.loc[~base,'Np_actual_m3'],s=15,color='#a5a5a5',marker='^',label='底部赋值段注入')
        ax.set(xscale='log',yscale='log',xlabel='支撑接触产能势 $P_p$ / m³',ylabel='实际30 d累产 $N_p$ / m³',title=label)
        ax.text(.04,.96,f"ρ = {S[name]['rho_Pp']:.3f}",transform=ax.transAxes,va='top')
        ax.legend(frameon=False,fontsize=6.5,loc='lower right')
    save(fig,'D1_overlap_validation')
    fig,ax=plt.subplots(figsize=(6.3,4.1),layout='constrained');norm=Normalize(d.Np_actual_m3.min(),d.Np_actual_m3.max())
    groups=[(d.inj_class.isin(['Ⅰ','Ⅱ']),'o','注入Ⅰ/Ⅱ类层'),(~d.inj_class.isin(['Ⅰ','Ⅱ']),'^','注入其他层')]
    for mask,marker,label in groups:
        im=ax.scatter(d.loc[mask,'A_p_m2'],d.loc[mask,'g_c'],c=d.loc[mask,'Np_actual_m3'],cmap='viridis',norm=norm,s=24,marker=marker,ec='#333',lw=.35,label=label)
    E=S['primary106']['E_th'];G=S['primary106']['G_th'];Gobs=S['geology_threshold_scope_sensitivity']['observed_K41_132_G']
    ax.axvline(E,c='#d47b17',lw=.9,label=f'工程阈值 {E:.1f} m²');ax.axhline(G,c='#318656',lw=.9,label=f'全背景地质阈值 {G:.4f}')
    ax.axhline(Gobs,c='#888',ls='--',lw=.8,label=f'去底部地质阈值 {Gobs:.4f}')
    xx=np.linspace(285,397,100)
    for pp in [10,25,50]:ax.plot(xx,pp/xx,ls=':',c='#999',lw=.7);ax.text(396,pp/396,f'$P_p$={pp}',ha='right',va='bottom',fontsize=6.5,color='#666')
    dual=d[d.dss_class=='双甜点'];ax.scatter(dual.A_p_m2,dual.g_c,s=70,facecolors='none',edgecolors='#d62728',lw=1)
    ax.annotate('u071、u072、u073',(342,.145),xytext=(356,.46),arrowprops={'arrowstyle':'->','color':'#b52832','lw':.8},fontsize=7,color='#b52832')
    ax.set(xlim=(285,400),ylim=(.00017,.78),yscale='log',xlabel='有效支撑面积 $A_p$ / m²',ylabel=r'支撑区接触平均供液能力 $\bar g_c$ / (m³·m$^{-2}$)')
    ax.legend(frameon=False,fontsize=6.4,loc='lower left',ncol=1)
    cb=fig.colorbar(im,ax=ax,pad=.025);cb.set_label('实际30 d累产 / m³')
    save(fig,'D2_dual_sweetspot_chart')
    fig,axs=plt.subplots(5,1,figsize=(6.3,6.8),sharex=True,layout='constrained')
    data=[(d.g_c,r'$\bar g_c$ / (m³·m$^{-2}$)','(a) 支撑区接触供液能力','#278450'),(d.A_p_m2,'$A_p$ / m²','(b) 有效支撑面积','#b42535'),(d.du_p_m,'形心偏移 / m','(c) 支撑位置（向下为正）','#367d98'),(d.P_A_p,'$P_p$ / m³','(d) 支撑接触产能势','#7662a2'),(d.Np_actual_m3,'30 d累产 / m³','(e) 三维有限导流产量','#222222')]
    for i,(ax,(y,yl,title,col)) in enumerate(zip(axs,data)):
        ax.plot(d.inj_MD_m,y,c=col,lw=.9);ax.set_ylabel(yl);ax.set_title(title,loc='left',fontsize=8)
        for depth in d.nlargest(10,'P_A_p').inj_MD_m:ax.axvspan(depth-.45,depth+.45,color='#c23b45',alpha=.14,lw=0)
        if i in [0,3]:ax.set_yscale('log')
    axs[0].axhline(G,c='#777',ls='--',lw=.6);axs[1].axhline(E,c='#777',ls='--',lw=.6);axs[2].axhline(0,c='#777',ls='--',lw=.6)
    for idx,col in [(3,'P_A_p'),(4,'Np_actual_m3')]:
        top=d.nlargest(10,col);axs[idx].plot(top.inj_MD_m,top[col],'v',mfc='white',mec='#b92538',ms=4,mew=.7)
    axs[-1].set_xlabel('注入测深 MD / m');save(fig,'D3_selection_profile')
    sel=pd.read_csv(T/'selection_comparison.csv');sel=sel[(sel.population=='primary106')&~sel.criterion.str.startswith('四项')].copy()
    fig,axes=plt.subplots(1,2,figsize=(6.3,2.65),sharey=True,layout='constrained');co=['#9ca3ad','#33865a','#e5a431','#7964a7']
    for ax,key,title,xlabel in [(axes[0],'top10_hits','(a) 实际前10重合数','重合位置数'),(axes[1],'relative_regret','(b) 平均累产差距','相对实际前10均值的差距 / %')]:
        val=sel[key].values*(100 if key=='relative_regret' else 1);ax.barh(np.arange(4),val,color=co)
        for i,v in enumerate(val):ax.text(v+(.15 if key=='top10_hits' else .6),i,f'{v:.1f}' if key=='relative_regret' else f'{v:.0f}',va='center',fontsize=7)
        ax.set(title=title,xlabel=xlabel,xlim=(0,10 if key=='top10_hits' else 52))
    axes[0].set_yticks(np.arange(4),sel.criterion);axes[0].invert_yaxis();save(fig,'D4_selection_compare')
    fig,axes=plt.subplots(3,1,figsize=(6.3,5.6),sharex=True,layout='constrained');x=flow.inj_MD_m.to_numpy()
    axes[0].plot(x,flow.near_share,c='#6c63a8',lw=1,label='距注入点≤5 m');axes[0].plot(x,flow.effective_share,c='#cc4555',lw=1,label='有效支撑区')
    axes[0].legend(frameon=False,ncol=2,fontsize=7);axes[0].set(title='(a) 两种交叉口径的累计净入流份额',ylabel='份额',ylim=(0,1))
    axes[1].stackplot(x,*[flow[k] for k in ['near_share','effective_far_share','partial_far_share','unpropped_far_share']],colors=COL,labels=['近井≤5 m','远处有效支撑','远处部分单层','远处无支撑'])
    axes[1].legend(frameon=False,ncol=4,fontsize=6.2,loc='lower left',bbox_to_anchor=(0,1.01));axes[1].set(ylabel='份额',ylim=(0,1))
    axes[1].set_title('(b) 互斥四区的直接累计净入流',loc='left',pad=24)
    axes[2].stackplot(x,flow.effective_share,flow.partial_share,flow.unpropped_share,colors=COL[1:],labels=['有效支撑','部分单层','无支撑'])
    axes[2].legend(frameon=False,ncol=3,fontsize=6.8,loc='lower left',bbox_to_anchor=(0,1.01));axes[2].set(ylabel='份额',ylim=(0,1),xlabel='注入测深 MD / m')
    axes[2].set_title('(c) 支撑三区的直接累计净入流',loc='left',pad=24)
    for ax in axes:ax.axvspan(1923.55,x.max()+.5,color='#808080',alpha=.14,lw=0);ax.axvline(1923.55,c='#666',ls='--',lw=.7)
    save(fig,'P3_direct_inflow')
    con=pd.read_csv(T/'contrast_with_primary_threshold.csv');ids=['u020','u041','u043','u052','u062','u127'];colors=['#2677b5','#e18432','#ab4152','#347a5b','#8461a0','#666']
    fig=plt.figure(figsize=(6.3,5.6),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.2,1]);a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);e=fig.add_subplot(gs[1,1]);cm=plt.get_cmap('coolwarm');norm=Normalize(-1,1)
    for j,(cid,color) in enumerate(zip(ids,colors)):
        sub=con[con.case_id==cid].sort_values('lambda_value');a.plot(sub.A_p_m2,sub.g_c,c='#aaa',lw=.7);a.scatter(sub.A_p_m2,sub.g_c,c=sub.lambda_value,cmap=cm,norm=norm,marker=['o','^','s','D','v','P'][j],s=25,ec='#222',lw=.35)
        base=sub[sub.lambda_value==1].iloc[0];a.annotate(cid,(base.A_p_m2,base.g_c),xytext=(3,3),textcoords='offset points',fontsize=6)
        b.plot(sub.lambda_value,sub.M,'-o',c=color,ms=3,label=cid);e.plot(sub.lambda_value,sub.Np_actual_m3,'-o',c=color,ms=3)
    a.axvline(E,c='#ce8623',lw=.8,ls='--');a.axhline(G,c='#36865d',lw=.8,ls='--');a.set(xlabel='有效支撑面积 / m²',ylabel='接触供液能力 / (m³·m$^{-2}$)',yscale='log',title='(a) 固定106例工程阈值的应力差响应')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),ax=a,pad=.02,label='应力差缩放 λ')
    b.set(xlabel='应力差缩放 λ',ylabel='匹配系数 M',yscale='log',title='(b) 接触位置相对注入层的变化');e.set(xlabel='应力差缩放 λ',ylabel='30 d累产 / m³',title='(c) 实际产量响应');b.axhline(1,c='#999',ls='--',lw=.6)
    for ax in [b,e]:ax.set_xticks([-1,-.5,0,.5,1])
    b.legend(ncol=2,frameon=False,fontsize=6.5);save(fig,'X1_contrast_shift')
    fig,axes=plt.subplots(1,3,figsize=(8.5,3),layout='constrained')
    for ax,name,label in zip(axes,['primary106','full134','native85'],['106例主样本','134例全批次','85例无底部直接接触']):
        s=pd.read_csv(T/f'matching_{name}.csv');ax.scatter(s.Np_hat_blocked_m3,s.Np_actual_m3,s=10,color='#46859c');lo=min(s.Np_hat_blocked_m3.min(),s.Np_actual_m3.min())*.8;hi=max(s.Np_hat_blocked_m3.max(),s.Np_actual_m3.max())*1.2;ax.plot([lo,hi],[lo,hi],c='#999',ls='--',lw=.7);ax.set(xscale='log',yscale='log',xlabel='四项分块预测 / m³',ylabel='实际累产 / m³',title=label);ax.text(.04,.95,f"ρ={S[name]['rho_regression']:.3f}",transform=ax.transAxes,va='top')
    save(fig,'S1_regression_supplement')
if __name__=='__main__':main()
