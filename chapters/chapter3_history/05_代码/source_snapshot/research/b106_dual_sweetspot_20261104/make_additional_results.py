"""Clean final sensitivity and stratified-inflow figures from completed simulations."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import task_env
task_env.setup()
import dss_common as c
ROOT=task_env.ROOT;TAB=c.TAB
c.setup_style(8)
IDS=['u020','u041','u043','u052','u062','u127']
def geology_sensitivity():
    s=pd.read_csv(TAB/'geology_sensitivity.csv')
    labels=['高度1 m','高度4 m','长度60 m',r'$k_v/k_h=0.01$',r'$k_v/k_h=0.2$',
            r'$S_{or}=0.10$',r'$S_{or}=0.20$',r'$n_o=1.5$',r'$n_o=3$']
    colors=['#277da8']*3+['#d78a23']*2+['#3b8c63']*4
    fig,(a,b)=plt.subplots(1,2,figsize=(6.3,3.5),sharey=True,layout='constrained')
    y=np.arange(len(s));a.scatter(s.spearman_g_at_same_depths,y,c=colors,s=24)
    a.axvline(1,color='#aaa',lw=.6);a.set_yticks(y,labels);a.invert_yaxis()
    a.set(xlabel='同深度供液排序的 Spearman ρ',xlim=(min(.8,s.spearman_g_at_same_depths.min()-.03),1.02),title='(a) 供液排序')
    b.scatter(s.high_weighted_Jaccard,y,c=colors,s=24);b.set(xlabel='高供液层的厚度加权交并比',xlim=(0,1.05),title='(b) 高值层位重合')
    c.savefig(fig,'G3_geology_sensitivity')
def layer_inflow():
    tab=c.layers();lo,hi=1815,1975
    # Absolute K boundaries keep different cases directly comparable.
    ed=np.unique(np.r_[lo,tab.top_MD_m[(tab.top_MD_m>lo)&(tab.top_MD_m<hi)],hi])
    centers=(ed[:-1]+ed[1:])/2;idx=c.k_index(centers,tab);k=tab.K.to_numpy()[idx]
    k[(centers<tab.top_MD_m.min())|(centers>tab.bot_MD_m.max())]=0
    E=np.zeros((len(k),6));Q=E.copy();area=E.copy()
    for j,cid in enumerate(IDS):
        lay=pd.read_csv(ROOT/'outputs/batch134_G1'/f'{cid}_s1_actual'/'layers.csv').groupby('K').sum(numeric_only=True)
        for i,key in enumerate(k):
            if key in lay.index:
                r=lay.loc[key];E[i,j]=r['有效支撑_m2']/lay['有效支撑_m2'].sum()
                Q[i,j]=r.inflow_share;area[i,j]=r.contact_m2/lay.contact_m2.sum()
    fig,axes=plt.subplots(1,3,figsize=(6.3,4.3),sharey=True,layout='constrained')
    norm=LogNorm(.001,1);im=None
    for a,data,title in zip(axes,[area,E,Q],['(a) 接触面积份额','(b) 有效支撑面积份额','(c) 30 d入流份额']):
        im=a.pcolormesh(np.arange(7)-.5,ed,np.ma.masked_less_equal(data,0),cmap='YlOrRd',norm=norm,rasterized=True)
        a.set(xticks=range(6),xticklabels=IDS,ylim=(hi,lo),title=title)
        a.tick_params(axis='x',labelrotation=60);a.set_xlabel('代表算例')
        for j,cid in enumerate(IDS):a.plot(j,float(c.to_MD(int(cid[1:]))),'o',ms=2.5,mfc='white',mec='#222',mew=.5)
    axes[0].set_ylabel('测深 MD / m');cb=fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.8,pad=.04,aspect=40)
    cb.set_label('逐层份额');cb.set_ticks([.001,.01,.1,1],labels=['0.001','0.01','0.1','1'])
    c.savefig(fig,'P3_layer_contact_inflow')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['geology','layers']);a=ap.parse_args()
    {'geology':geology_sensitivity,'layers':layer_inflow}[a.stage]()
