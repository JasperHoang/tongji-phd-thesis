"""Figures 2, 5, 7 and 8. Read only the anonymized reanalysis tables."""
import os,csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H=Path(__file__).resolve().parent
F=H.parent/'figures'
os.environ['MPLCONFIGDIR']=str(H/'.mplcache')
os.environ.setdefault('SOURCE_DATE_EPOCH','0')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import patches as pa
from matplotlib.ticker import FixedLocator,NullLocator
from pubfig import save_figure,FigureSpec
spec=FigureSpec(name='Well A',font_family='Arial',double_column_mm=180)
ink='#193746';green='#006e74';red='#b4491a';blue='#396298';gray='#566e77';grid='#dbe6e9'
shallow='#d9ede8';deep='#eee7de';magenta='#81345b'
W=180/25.4
mpl.rcParams.update({'font.family':'Arial','font.size':8.4,'axes.labelsize':8.6,'axes.titlesize':9.0,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'axes.edgecolor':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'text.color':ink,'axes.titlecolor':ink,'axes.titleweight':'bold','xtick.major.size':2.8,'ytick.major.size':2.8,
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.pad':2.5,'ytick.major.pad':2.5,
    'grid.linewidth':.45,'grid.color':grid,'legend.fontsize':8,'legend.frameon':False,
    'svg.hashsalt':'well-a-analysis','svg.fonttype':'none','pdf.fonttype':42,
    'mathtext.fontset':'stix','axes.unicode_minus':True,'hatch.linewidth':.36})
def read(name):
    with (H/name).open('r',encoding='utf-8-sig',newline='') as fh: return list(csv.DictReader(fh))
def arr(rows,key):return np.asarray([float(r[key]) for r in rows])
pos=read('positions_134.csv')
main=pos[:106];layers=read('stratigraphy.csv');beds=read('adjacent_beds.csv')
def title(a,s):
    a.set_title(s,loc='left',pad=6)
def frame(a,axis='both'):
    a.set_axisbelow(True);a.grid(True,axis=axis)
def save(f,j):
    f.canvas.draw()
    for tx in f.findobj(mpl.text.Text):
        if tx.get_visible() and tx.get_text().strip() and tx.get_in_layout():
            b=tx.get_window_extent()
            if b.x0<-.1 or b.y0<-.1 or b.x1>f.bbox.x1+.1 or b.y1>f.bbox.y1+.1:
                print('OUTSIDE',j,tx.get_text(),b)
    save_figure(f,F/f'Fig{j}.png',spec=spec,width=180,height_mm=f.get_size_inches()[1]*25.4,
        raster_dpi=600,trim=False,transparent=False)
    f.savefig(F/f'Fig{j}.svg',dpi=600,facecolor='white',metadata={'Date':None})
    f.savefig(H/f'preview{j}.png',dpi=160,facecolor='white')
    plt.close(f)
    print('Saved',j,flush=True)
def legend(ax,**kwargs):
    return ax.legend(frameon=False,handletextpad=.42,borderaxespad=.1,handlelength=1.3,columnspacing=1.0,**kwargs)
def logticks(a,xy='y'):
    axis=a.yaxis if xy=='y' else a.xaxis
    axis.set_ticks([1e-4,1e-3,1e-2,.1,1]);axis.set_ticklabels(['0.0001','0.001','0.01','0.1','1'])
    axis.set_minor_locator(NullLocator())
def plot2():
    f=plt.figure(figsize=(W,4.70))
    a=f.add_axes([.109,.553,.352,.365]);b=f.add_axes([.617,.553,.36,.365])
    c=f.add_axes([.109,.108,.868,.248])
    dat=layers[:92]
    for j,(label,cl,marker) in enumerate([('I or II',green,'o'),('III',red,'^'),('IV',blue,'s')]):
        part=[r for r in dat if r['static_class'] in (('I','II'),('III',),('IV',))[j]]
        a.scatter(arr(part,'closure_MPa'),arr(part,'g_K_m3_m2'),s=16,lw=.42,fc=cl,
            ec='white',label=label,marker=marker,zorder=3)
    a.set(yscale='log',xlim=(18.7,30.8),ylim=(.00010,1.16),xticks=[20,22,24,26,28,30],
        xlabel='Closure stress, MPa',ylabel='Layer supply, m³/m²')
    logticks(a);frame(a)
    title(a,'(a)  Stress and supply, ρ = 0.593')
    legend(a,loc='upper left',bbox_to_anchor=(-.005,1.003),ncol=1,fontsize=7.8)
    v1=arr(beds,'contrast_upper_MPa');v2=arr(beds,'contrast_lower_MPa')
    y=np.arange(len(v1));b.axvline(0,c=gray,lw=.85,ls='--',zorder=1)
    b.hlines(y,v1,v2,lw=1.05,color='#9cabb6')
    b.scatter(v1,y,s=17,c=blue,ec='white',lw=.4,label='Above',zorder=3)
    b.scatter(v2,y,s=17,c=red,ec='white',lw=.4,marker='D',label='Below',zorder=3)
    ylabels=[str(r['top_K'])+('–'+r['bottom_K'] if r['top_K']!=r['bottom_K'] else '') for r in beds]
    b.set(xlim=(-2.3,4.95),xticks=[-2,-1,0,1,2,3,4],ylim=(9.65,-.6),yticks=y,yticklabels=ylabels,
            xlabel='Stress difference, MPa',ylabel='Class I or II layers')
    b.tick_params(axis='y',length=0);frame(b,'y')
    title(b,'(b)  Stress contrasts')
    legend(b,loc='lower right',bbox_to_anchor=(1.01,1.013),ncol=2,fontsize=7.7)
    win=read('stress_supply.csv')
    moving=np.array([float(r['rho_equal_layer']) for r in win if r['scope'].startswith('window')])
    assert len(moving)==106
    c.axhline(0,color=gray,lw=.65,ls='--')
    for j,unit in enumerate(['C7-1-1','C7-1-2','C7-2-1','C7-2-2']):
        ys=[r for r in dat if r['unit']==unit]
        ini=float(ys[0]['top_u_m']);end=float(ys[-1]['bottom_u_m'])
        g=next(float(r['rho_equal_layer']) for r in win if r['scope']==unit)
        if j%2==0:c.axvspan(ini,end,color='#f0f5f6',lw=0,zorder=0)
        c.hlines(g,ini,end,lw=1.8,color=red,label='Stratigraphic unit' if not j else None,zorder=3)
        if j:c.axvline(ini,color='#9aadb1',lw=.55,ls=':')
        lab=['7$_1^1$','7$_1^2$','7$_2^1$','7$_2^2$'][j]
        c.text((ini+end)/2,-1.00,'Chang '+lab,ha='center',va='center',fontsize=8)
    c.plot(np.arange(106),moving,c=green,lw=1.06,label='10 m window')
    c.set(xlim=(0,105.54),ylim=(-1.24,1.08),xticks=[0,15,30,45,60,75,90,105],
        yticks=[-1,-.5,0,.5,1],xlabel='Relative depth, m',ylabel='Spearman ρ')
    title(c,'(c)  Variation along the profile')
    legend(c,loc='lower right',bbox_to_anchor=(1,1.015),ncol=2,fontsize=7.9)
    save(f,2)
def plot5():
    f=plt.figure(figsize=(W,4.55))
    a=f.add_axes([.092,.581,.883,.298])
    b=f.add_axes([.092,.13,.374,.295]);c=f.add_axes([.607,.13,.368,.295])
    for r in beds:a.axvspan(float(r['top_u_m']),float(r['bottom_u_m']),fc=shallow,lw=0)
    a.axvspan(105.5,133.6,fc=deep,lw=0)
    a.axhline(0,color=gray,lw=.73,ls='--')
    u=arr(pos,'u_m');x=arr(pos,'peak_offset_m');y=arr(pos,'centroid_offset_m')
    a.vlines(u,x,y,color='#8eabb7',lw=.62)
    a.scatter(u,x,marker='^',s=9,c=red,lw=.22,ec='white',zorder=3,label='Row maximum')
    a.scatter(u,y,s=10,c=blue,lw=.22,ec='white',zorder=4,label='Centroid')
    a.set(xlim=(-.5,133.5),ylim=(24.5,-16.5),yticks=[-15,-10,0,10,20],xticks=[0,20,40,60,80,100,120,133],
        xlabel='Perforation depth, m',ylabel='Depth offset, m')
    title(a,'(a)  Aperture offsets')
    hands,labs=a.get_legend_handles_labels()
    f.legend(handles=hands+[pa.Patch(fc=shallow,label='Class I or II'),pa.Patch(fc=deep,label='Basal interval')],
        loc='upper center',bbox_to_anchor=(.538,1.002),ncol=4,handlelength=1.2,columnspacing=1.45,handletextpad=.42)
    labels=[];palette=(blue,green,red,magenta)
    for j,key in enumerate(('Basic','Upper T','Lower T','I-shaped')):
        part=[r for r in main if r['shape']==key];v=np.sort(np.abs(arr(part,'centroid_offset_m')))
        # Deterministic horizontal staggering separates close values without changing the observations.
        dx=((np.arange(len(v))*.61803398875)%1-.5)*.37
        b.scatter(j+dx,v,fc=palette[j],ec='white',lw=.33,s=12)
        b.hlines(np.median(v),j-.26,j+.26,color=ink,lw=1.6,zorder=5)
        labels.append(key+'\n('+str(len(v))+')')
    b.set(xlim=(-.48,3.48),ylim=(-.6,20.6),yticks=[0,5,10,15,20],xticks=np.arange(4),
        xticklabels=labels,ylabel='Absolute offset, m')
    b.tick_params(axis='x',length=0,labelsize=7.9);frame(b,'y')
    title(b,'(b)  Centroid offsets by shape')
    c.plot([0,60],[0,60],c=gray,lw=.8,ls='--')
    fc=100*arr(main,'I_II_contact_fraction');fp=100*arr(main,'I_II_support_fraction')
    m=arr(main,'injection_I_II')>0
    for k,col,marker,label in [(~m,blue,'s','Other starts'),(m,green,'o','Class I or II starts')]:
        c.scatter(fc[k],fp[k],fc=col,marker=marker,s=13,lw=.33,ec='white',zorder=3,label=label)
    c.set(xlim=(-1.5,61.5),ylim=(-2.3,61.5),xticks=[0,15,30,45,60],yticks=[0,15,30,45,60],
        xlabel='Share of contact area, %',ylabel='Share of propped area, %')
    frame(c);title(c,'(c)  Class I or II shares')
    legend(c,loc='upper left',fontsize=7.45)
    save(f,5)
def plot7():
    f=plt.figure(figsize=(W,4.40))
    a=f.add_axes([.090,.137,.316,.786]);b=f.add_axes([.581,.592,.389,.331])
    c=f.add_axes([.581,.137,.389,.292])
    centers=read('reference_centers.csv');stats=read('reference_comparisons.csv')
    def sub(tbl,L,h):return [r for r in tbl if int(r['length_m'])==L and int(r['height_m'])==h]
    ref=sub(centers,30,2);high=sub(centers,30,4)
    z=arr(ref,'u_m');g=arr(ref,'g_30d_m3_m2')
    a.axhspan(105.54,143.32,lw=0,fc=deep)
    for r in beds:a.axhspan(float(r['top_u_m']),float(r['bottom_u_m']),color=shallow,lw=0)
    a.plot(g,z,color=green,lw=.98,marker='o',ms=2.3,mec='white',mew=.2,markevery=1)
    a.set(xlim=(-.02,.825),ylim=(159,-26),xticks=[0,.2,.4,.6,.8],yticks=np.arange(-20,161,20),
        xlabel='Supply, m³/m²',ylabel='Relative depth, m')
    a.axhline(0,lw=.7,ls='--',c=gray);a.axhline(143.32,lw=.7,ls='--',c=gray)
    title(a,'(a)  30 m × 2 m reference at 30 d')
    a.legend(handles=[pa.Patch(fc=shallow,label='Class I or II'),pa.Patch(fc=deep,label='Basal layers')],
       loc='lower right',bbox_to_anchor=(.995,.093),fontsize=7.7,handlelength=1.2,handletextpad=.35,
       frameon=True,framealpha=1,edgecolor='white',facecolor='white')
    ih=arr(high,'in_Chang7').astype(bool);gx=np.interp(arr(high,'u_m'),z,g)[ih]
    gy=arr(high,'g_30d_m3_m2')[ih]
    assert len(gx)==35 and np.max(g)<.825
    b.plot([1e-4,1],[1e-4,1],color=gray,lw=.8,ls='--')
    b.scatter(gx,gy,s=18,c=green,lw=.4,ec='white',zorder=3)
    b.set(xscale='log',yscale='log',xlim=(.0001,1),ylim=(.0001,1),
        xlabel='2 m height, m³/m²',ylabel='4 m height, m³/m²')
    logticks(b,'x');logticks(b);frame(b)
    title(b,'(b)  Matched centers at 30 d')
    b.text(.96,.23,'ρ = 0.885',transform=b.transAxes,ha='right',va='top',fontsize=8.5)
    b.text(.96,.115,'35 centers',transform=b.transAxes,ha='right',va='top',fontsize=8)
    c.axhline(1,color=gray,lw=.8,ls='--')
    for L,h,clr,m in [(30,1,red,'o'),(30,4,green,'s'),(60,2,blue,'^')]:
        rows=sub(stats,L,h)
        t=arr(rows,'days');y=arr(rows,'median_layer_ratio')
        c.plot(t,y,marker=m,color=clr,lw=1.2,ms=4.6,mec='white',mew=.45)
        c.text(32,y[-1],f'{L} × {h} m',color=clr,fontsize=8,ha='left',va='center')
    c.set(xlim=(0,42),ylim=(.59,1.68),xticks=[1,3,7,15,30],yticks=[.7,1,1.3,1.6],
        xlabel='Production time, d',ylabel='Median layer ratio')
    frame(c,'y');title(c,'(c)  Ratio to the 30 m × 2 m reference')
    save(f,7)
def plot8():
    f=plt.figure(figsize=(W,5.76))
    xs=[.088,.413,.738];w=.236
    mats=np.zeros((3,135,106))
    for r in read('layer_area.csv'):
        i=int(r['case'][1:]);k=int(r['K'])-1
        if i<106:mats[:,k,i]=[float(r[t]) for t in ('A_m2','Ap_m2','Ad_m2')]
    cmap=LinearSegmentedColormap.from_list('area',['#edf5f4','#c5e6df','#78c6be','#299392','#085e79','#112b4b'])
    assert not np.any(mats[:,:36,:])
    for j,lab in enumerate(('Contact','Effective support','Drawdown weighted')):
        a=f.add_axes([xs[j],.739,w,.199])
        v=mats[j,36:]
        im=a.imshow(np.ma.masked_where(v<=0,v),origin='upper',extent=[-.5,105.5,135.5,36.5],
            cmap=cmap,norm=LogNorm(.1,1000),interpolation='nearest',aspect='auto')
        a.axhline(132.5,color=red,lw=.6,ls=(0,(4,2)))
        a.set(xticks=[0,25,50,75,100],yticks=[40,60,80,100,120,135])
        if j==0:a.set_ylabel('Layer number')
        else:a.tick_params(labelleft=False)
        title(a,'('+('abc'[j])+')  '+lab)
    f.text(.529,.679,'Perforation depth, m',ha='center',va='center',fontsize=8.5)
    bar=f.colorbar(im,cax=f.add_axes([.39,.629,.53,.016]),orientation='horizontal',ticks=[.1,1,10,100,1000],extend='both')
    bar.set_ticklabels(['0.1','1','10','100','1000']);bar.ax.minorticks_off()
    f.text(.109,.635,'Area per layer, m²',ha='left',va='center',fontsize=8.3)
    prod=arr(main,'Np30_m3')
    for j,(key,label,units,lims,marks,col) in enumerate([
        ('Af_m2','Contact area','Area, m²',(1000,1950),[1100,1450,1800],blue),
        ('gbar_m3_m2','Mean supply','Supply, m³/m²',(0,.25),[0,.10,.20],green),
        ('eta_d','Drawdown fraction','Fraction',(0,.51),[0,.2,.4],red)]):
        y=arr(main,key)
        a=f.add_axes([xs[j],.357,w,.162])
        a.plot(np.arange(106),y,lw=1.03,c=col)
        a.set(xlim=(-.5,105.5),ylim=lims,yticks=marks,xticks=[0,25,50,75,100],ylabel=units)
        frame(a,'y')
        title(a,'('+('def'[j])+')  '+label)
        b=f.add_axes([xs[j],.089,w,.162])
        b.scatter(y,prod,s=11,fc=col,ec='white',lw=.25)
        b.set(xlim=lims,ylim=(12,32.25),xticks=marks,yticks=[15,20,25,30],xlabel=[units,units,'Drawdown fraction'][j])
        frame(b)
        if j==0:b.set_ylabel('30-day oil, m³')
        else:b.tick_params(labelleft=False)
        rval=f'{spearmanr(y,prod).statistic:.3f}'.replace('-','−')
        title(b,'('+('ghi'[j])+')  ρ = '+rval)
    f.text(.529,.305,'Perforation depth, m',ha='center',va='center',fontsize=8.5)
    save(f,8)
if __name__=='__main__':
    for j,plot in [(2,plot2),(5,plot5),(7,plot7),(8,plot8)]:
        if len(sys.argv)==1 or str(j) in sys.argv:plot()
