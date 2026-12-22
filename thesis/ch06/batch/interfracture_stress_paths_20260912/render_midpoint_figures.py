"""Scientific figures from extracted samples; pointwise t intervals, no fitted curves."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from extract_midpoint_paths import R,B,DAYS,T95,read_csv,dump

ANGLES=[0,15,30,45,60,75];CONTRASTS=[-5,0,5,10]
COLORS={-5:'#D34A3A',0:'#88449D',5:'#A5652B',10:'#70777E'}
MARKERS={-5:'o',0:'s',5:'^',10:'D'}
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':11,'axes.titlesize':12,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,
                     'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
F=R/'figures';F.mkdir(exist_ok=True)
DATA={};FIGURES=[]
for p in (R/'data').glob('*_midpoint_paths.npz'):
    with np.load(p) as z:DATA[p.stem.replace('_midpoint_paths','')]={k:z[k] for k in z.files}
METRICS=read_csv(R/'rebound_and_spread.csv')

def ident(contrast,angle):return f'ds_{"m" if contrast<0 else "p"}{abs(contrast):02d}_a{angle:03d}'
def label(c):return f'{c:+d} MPa' if c else '0 MPa'
def save(fig,name,caption,pdf):
    fig.savefig(F/f'{name}.png',dpi=300)
    fig.savefig(F/f'{name}.svg')
    pdf.savefig(fig)
    FIGURES.append(dict(name=name,png=str(F/f'{name}.png'),svg=str(F/f'{name}.svg'),caption=caption))
    plt.close(fig)

def header(fig,title,subtitle):
    height=fig.get_figheight()
    fig.suptitle(title,y=.985,fontsize=16,fontweight='bold',va='top')
    fig.text(.5,.985-.36/height,subtitle,ha='center',va='top',fontsize=10)
    hs=[Line2D([0],[0],color=COLORS[c],marker=MARKERS[c],lw=1.8,label=label(c)) for c in CONTRASTS]
    fig.legend(handles=hs,loc='upper center',bbox_to_anchor=(.5,.985-.63/height),ncol=4,title='Interlayer initial horizontal stress contrast',fontsize=10,title_fontsize=10)

def panel_axes():
    fig,axs=plt.subplots(3,2,figsize=(10.5,11.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.125,top=.85,hspace=.30,wspace=.19)
    for j,(ax,angle) in enumerate(zip(axs.flat,ANGLES)):
        ax.set_title(f'({chr(99+j)})  Well azimuth {angle}\N{DEGREE SIGN}',loc='left',fontweight='bold')
        ax.grid(axis='y',color='#E9E9E9',lw=.6,zorder=0)
        ax.tick_params(direction='out',length=3)
        ax.set_xticks([0,30,90,180,270,365]);ax.set_xlim(-5,374)
        if j>=4:ax.set_xlabel('Production time (days)')
    return fig,axs

def mean_band_figure(pdf,field,name,title,ylabel,*,anchor=None,late=False,ylim=None):
    fig,axs=panel_axes();header(fig,title,'Four fixed midpoints between five fracture / well intersections; z = -30 m')
    bounds=[]
    for ax,angle in zip(axs.flat,ANGLES):
        for c in CONTRASTS:
            d=DATA[ident(c,angle)];a=d[field].copy();days=d['days'];keep=np.ones(len(days),bool)
            if anchor is not None:a=a-a[np.flatnonzero(days==anchor)[0]]
            if late:keep=days>=90
            t=days[keep];a=a[keep];mu=a.mean(1);half=T95*a.std(1,ddof=1)/2
            ax.fill_between(t,mu-half,mu+half,color=COLORS[c],alpha=.13,linewidth=0,zorder=1)
            for k in range(4):ax.plot(t,a[:,k],color=COLORS[c],lw=.65,ls=(0,(2,2)),marker='.',ms=2,alpha=.65,zorder=2)
            ax.plot(t,mu,color=COLORS[c],lw=1.9,marker=MARKERS[c],ms=3.3,zorder=3)
            bounds.extend((mu-half).tolist());bounds.extend((mu+half).tolist())
        if late:ax.set_xlim(86,374);ax.set_xticks([90,180,270,365])
        if anchor is not None or field.startswith('delta'):ax.axhline(0,color='#444444',lw=.7,zorder=0)
    for ax in axs[:,0]:ax.set_ylabel(ylabel)
    if ylim is None:
        span=max(bounds)-min(bounds);ylim=(min(bounds)-.04*span,max(bounds)+.04*span)
    axs[0,0].set_ylim(*ylim)
    fig.text(.5,.061,'Solid: arithmetic mean   |   Dashed: P1-P4   |   Shading: pointwise 95% t interval (n = 4, df = 3)',ha='center',fontsize=9)
    fig.text(.5,.041,'Fixed spatial samples; nominal independent-sample interval. Markers are saved states; connecting lines are visual guides.',ha='center',fontsize=8.4)
    caption=title+'. Four dashed samples, solid arithmetic mean, and mean +/- 3.182446305 * sample_SD / 2. '
    caption+='All six saved times; no monthly interpolation or curve fitting.' if not late else f'Paired changes from each point at day {anchor}; only saved days 90,180,365 are shown.'
    save(fig,name,caption,pdf)

def width_figure(pdf,normalized=False):
    fig,axs=panel_axes();title='Evolution of the 95% interval width'
    if normalized:title+=' relative to day 30'
    header(fig,title,'Width = upper confidence limit - lower confidence limit; the same four fixed points at all times')
    for ax,angle in zip(axs.flat,ANGLES):
        for c in CONTRASTS:
            a=DATA[ident(c,angle)]['Shmin_MPa'];w=T95*a.std(1,ddof=1);days=np.array(DAYS)
            if normalized:w=w/w[2];keep=days>=30
            else:keep=np.ones(len(days),bool)
            ax.plot(days[keep],w[keep],color=COLORS[c],lw=1.8,marker=MARKERS[c],ms=4)
        if normalized:ax.axhline(1,color='#555555',lw=.8,ls='--');ax.set_xlim(25,374)
    for ax in axs[:,0]:ax.set_ylabel('Width / width at day 30' if normalized else '95% interval width (MPa)')
    axs[0,0].set_ylim(bottom=0)
    fig.text(.5,.051,'For fixed n = 4, interval width is 3.182446305 times the four-point sample standard deviation.',ha='center',fontsize=9)
    save(fig,'ci95_width_normalized' if normalized else 'ci95_width',title,pdf)

def location_figure(pdf):
    fig,axs=plt.subplots(3,2,figsize=(10.5,11),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.085,top=.9,hspace=.26,wspace=.17)
    fig.suptitle('Verified sampling positions on the virtual well',y=.977,fontsize=16,fontweight='bold')
    fig.text(.5,.946,'Representative 0 MPa contrast; all 24 coordinate sets are provided in the CSV files',ha='center',fontsize=10)
    for j,(ax,angle) in enumerate(zip(axs.flat,ANGLES)):
        case=ident(0,angle);d=DATA[case]
        with np.load(B/'shmin_xy_zm30_20260911/data'/f'{case}_xy_zm30.npz') as z:
            seg=z['fracture_segments_xy_m'];ids=z['fracture_ids'];well=z['virtual_well_xyz_m']
        ax.add_collection(LineCollection(seg,colors='#246C8E',linewidths=.6,alpha=.8))
        ax.plot(well[:,0],well[:,1],color='#242424',lw=1.5)
        p=d['points_xyz_m'];ip=d['intersections_xyz_m']
        ax.scatter(ip[:,0],ip[:,1],s=16,c='white',edgecolors='#222222',zorder=4)
        ax.scatter(p[:,0],p[:,1],marker='*',s=90,c='#EDB723',edgecolors='#3B3320',lw=.6,zorder=5)
        for k,q in enumerate(p):ax.annotate(f'P{k+1}',q[:2],xytext=(4,6),textcoords='offset points',fontsize=8,weight='bold')
        ax.set_title(f'({chr(97+j)})  {angle}\N{DEGREE SIGN}',loc='left',fontweight='bold')
        ax.set_xlim(88,212);ax.set_ylim(88,212);ax.set_aspect('equal');ax.set_xticks([100,150,200]);ax.set_yticks([100,150,200])
        if j>=4:ax.set_xlabel('X (m), initial Shmin direction')
        if j%2==0:ax.set_ylabel('Y (m), initial SHmax direction')
    fig.text(.5,.037,'Blue: fracture traces at z = -30 m   |   Black: virtual well   |   Stars: exact interfracture midpoints',ha='center',fontsize=9)
    save(fig,'sampling_positions','Geometry audit: exact midpoint positions, not fracture centroids or arbitrary nearest nodes.',pdf)

def closure_figures(pdf):
    rows=read_csv(R/'fracture_closure_summary.csv')
    def series(c,a,scope,field):
        r=[x for x in rows if int(x['contrast_MPa'])==c and int(x['angle_deg'])==a and x['scope']==scope]
        r=sorted(r,key=lambda x:int(x['day']));assert len(r)==6
        return np.array([float(x[field]) for x in r])
    fig,axs=panel_axes();header(fig,'Effective closure stress near the well / fracture intersections','Area-weighted fracture-face values within 3 m of the five intersections; compression is positive')
    for ax,a in zip(axs.flat,ANGLES):
        for c in CONTRASTS:
            v=series(c,a,'all_near_well_patches','effective_normal_MPa')
            ax.plot(DAYS,v,color=COLORS[c],lw=1.9,marker=MARKERS[c],ms=3.5)
    for ax in axs[:,0]:ax.set_ylabel('Effective normal closure stress (MPa)')
    fig.text(.5,.053,'Recovered from the saved fracture spring displacement and fracture pressure; these are not midpoint Shmin values.',ha='center',fontsize=9)
    save(fig,'near_well_effective_closure','Actual modeled effective normal fracture stress in the near-well patches, rather than a matrix horizontal-stress proxy.',pdf)
    fig,axs=plt.subplots(2,2,figsize=(11,8.5),sharex=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.80,hspace=.39,wspace=.27)
    header(fig,'Late-time response depends on where stress is sampled','Change from day 180 to day 365; same saved states and unchanged numerical values')
    scopes=['midpoints','all_near_well_patches','all_near_well_patches_5m','all_fracture_faces']
    titles=['(a) Matrix midpoints: mean Shmin','(b) Fracture patches: radius 3 m','(c) Fracture patches: radius 5 m','(d) All fracture faces']
    for ax,scope,title in zip(axs.flat,scopes,titles):
        for c in CONTRASTS:
            if scope=='midpoints':v=[float(next(x for x in METRICS if int(x['contrast_MPa'])==c and int(x['angle_deg'])==a)['late_change_180_365_MPa']) for a in ANGLES]
            else:v=[series(c,a,scope,'effective_normal_MPa')[-1]-series(c,a,scope,'effective_normal_MPa')[-2] for a in ANGLES]
            ax.plot(ANGLES,v,color=COLORS[c],marker=MARKERS[c],ms=5,lw=1.8)
        ax.axhline(0,color='#333333',lw=.8);ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.set_xticks(ANGLES);ax.grid(axis='y',color='#E8E8E8',lw=.6);ax.set_ylabel('Stress change (MPa)')
    for ax in axs[-1]:ax.set_xlabel('Well azimuth (deg)')
    fig.text(.5,.038,'Panel (a): horizontal principal stress in matrix. Panels (b-d): effective normal stress on fracture faces; area-weighted.',ha='center',fontsize=9)
    save(fig,'late_response_by_sampling_location','Compare small matrix rebound with local fracture closure and whole-fracture relaxation. Different vertical scales are explicitly labeled.',pdf)
    fig,axs=plt.subplots(1,3,figsize=(12.5,5.6))
    fig.subplots_adjust(left=.065,right=.99,bottom=.18,top=.72,wspace=.27)
    header(fig,'Angle dependence of near-well effective closure stress','Fracture-face patches within 3 m of each intersection; area-weighted across all five patches')
    for j,(ax,title,day) in enumerate(zip(axs,['(a) Initial state','(b) Day 365','(c) Change from initial'],[0,-1,-1])):
        for c in CONTRASTS:
            field='delta_effective_normal_MPa' if j==2 else 'effective_normal_MPa'
            ax.plot(ANGLES,[series(c,a,'all_near_well_patches',field)[day] for a in ANGLES],color=COLORS[c],marker=MARKERS[c],lw=1.7,ms=4)
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('Well azimuth (deg)');ax.set_xticks(ANGLES);ax.grid(axis='y',color='#E8E8E8',lw=.6)
        ax.set_ylabel('Effective closure stress (MPa)' if j<2 else 'Effective closure increment (MPa)')
    fig.text(.5,.045,'Absolute late-time stress includes initial geometric stress differences. Initial stress and depletion-induced change are shown separately.',ha='center',fontsize=9)
    save(fig,'closure_initial_final_increment','Separate initial state, final closure stress and depletion-induced increment; no causal identification from the 24 differing geometries alone.',pdf)

def early_response_figure(pdf):
    rows=read_csv(R/'early_stress_pressure_response.csv')
    fig,axs=plt.subplots(1,3,figsize=(12.5,5.6))
    fig.subplots_adjust(left=.07,right=.99,bottom=.18,top=.72,wspace=.28)
    header(fig,'Early stress and pressure responses are different','Arithmetic means at the same four interfracture midpoints; change from the actual saved initial state')
    fs=['delta_Shmin_day2_MPa','delta_p_day2_MPa','delta_p_day30_MPa']
    ts=['(a) Shmin change at day 2','(b) Pressure change at day 2','(c) Pressure change at day 30']
    for ax,field,title in zip(axs,fs,ts):
        for c in CONTRASTS:
            data=sorted([r for r in rows if int(r['contrast_MPa'])==c],key=lambda r:int(r['angle_deg']))
            ax.plot(ANGLES,[float(r[field]) for r in data],color=COLORS[c],lw=1.7,marker=MARKERS[c],ms=4)
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xticks(ANGLES);ax.set_xlabel('Well azimuth (deg)')
        ax.set_ylabel('Stress change (MPa)' if field.startswith('delta_Shmin') else 'Pressure change (MPa)')
        ax.grid(axis='y',color='#E8E8E8',lw=.6)
    axs[1].axhline(0,color='#333333',lw=.8)
    fig.text(.5,.045,'Day 2: appreciable stress unloading while local pressure changes remain small. Day 30: high-angle cases often have greater local drawdown.',ha='center',fontsize=9)
    save(fig,'early_stress_pressure_response','Early stress unloading can precede appreciable local drawdown; this supports testing nonlocal mechanical transfer rather than inferring faster local drainage from Shmin alone.',pdf)

def main():
    with PdfPages(R/'interfracture_stress_figures.pdf') as pdf:
        mean_band_figure(pdf,'Shmin_MPa','shmin_mean_ci95','Minimum horizontal principal stress at interfracture midpoints','Total Shmin (MPa)',ylim=(24,40))
        mean_band_figure(pdf,'delta_Shmin_MPa','delta_shmin_mean_ci95','Change in minimum horizontal principal stress','Shmin(t) - Shmin(0) (MPa)',ylim=(-4.35,.2))
        width_figure(pdf,False);width_figure(pdf,True)
        mean_band_figure(pdf,'Shmin_MPa','late_shmin_paired_ci95','Late-time Shmin changes relative to day 180','Shmin(t) - Shmin(180 d) (MPa)',anchor=180,late=True)
        mean_band_figure(pdf,'p_MPa','pressure_mean_ci95','Pore pressure at the same four midpoints','Pore pressure (MPa)')
        mean_band_figure(pdf,'effective_Shmin_MPa','effective_shmin_mean_ci95','Effective minimum horizontal stress at the same midpoints','Effective Shmin (MPa)')
        location_figure(pdf);closure_figures(pdf);early_response_figure(pdf)
    dump(R/'figure_manifest.json',dict(figures=FIGURES,pdf=str(R/'interfracture_stress_figures.pdf'),pdf_pages=len(FIGURES),
                                      nominal_ci=True,ci_definition='mean +/- t(0.975,3)*sample_SD/2',source_times=DAYS,
                                      nonlinear_fitting=False,simulation_values_modified=False))
    print(json.dumps({'figure_count':len(FIGURES),'pdf_pages':len(FIGURES)},ensure_ascii=False))

if __name__=='__main__':main()
