from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm,SymLogNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import pyvista as pv
import time

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
VTK=ROOT/'vtk';VTK.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titlesize':12,'axes.labelsize':10,'savefig.dpi':220,'pdf.fonttype':42,'axes.unicode_minus':True})
ANGLES=[0,15,30,45,60,75];CONTRASTS=[-5,0,5,10]
COLORS=['#c44b3b','#7b56a0','#a37532','#687781']
catalog=[]

def save(fig,name,purpose,observation,caveat,source):
    fig.savefig(FIG/f'{name}.png',bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    catalog.append(dict(name=name,purpose=purpose,observation=observation,caveat=caveat,source=source))
    print('FIGURE',name,flush=True)

def matrix(df,key):
    return df.pivot(index='contrast_MPa',columns='angle_deg',values=key).loc[CONTRASTS,ANGLES].to_numpy()

def heat(ax,df,key,title,cmap='viridis',limits=None,fmt='.3f',percent=False):
    v=matrix(df,key)*(100 if percent else 1)
    cm=plt.get_cmap(cmap).copy();cm.set_bad('#e1e2e0')
    im=ax.imshow(v,cmap=cm,vmin=limits[0] if limits else None,vmax=limits[1] if limits else None,aspect='auto')
    ax.set(xticks=range(6),xticklabels=[f'{a}°' for a in ANGLES],yticks=range(4),yticklabels=[f'{d:+g}' for d in CONTRASTS],title=title,
           xlabel='Well azimuth',ylabel='Layer stress contrast (MPa)')
    for i in range(4):
        for j in range(6):
            value=v[i,j]
            text=format(value,fmt) if np.isfinite(value) else 'N/A'
            rgb=im.cmap(im.norm(value))[:3] if np.isfinite(value) else (.9,.9,.9)
            color='white' if np.dot(rgb,[.2126,.7152,.0722])<.48 else '#172a35'
            ax.text(j,i,text,ha='center',va='center',fontsize=9,color=color)
    return im

def main():
    t=pd.read_csv(ROOT/'terminal_metrics.csv');end=t[t.scope=='pay_all'].copy()
    h=pd.read_csv(ROOT/'case_cluster_history.csv');hist=h[h.scope=='pay_all']
    stages=pd.read_csv(ROOT/'interval_paths.csv');late=stages[(stages.scope=='pay_all')&(stages.start_day==180)&(stages.end_day==365)]
    manifest=json.loads((ROOT/'extraction_manifest.json').read_text(encoding='utf-8'));assert manifest['status']=='complete'
    fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,key,title,cm in zip(axs.ravel(),['delta_total_MPa','pressure_drop_MPa','delta_effective_MPa','kappa_integral'],
      [r'Total-normal change $\Delta S_n$ (MPa)',r'Fracture pressure drop $D_p$ (MPa)',r'Effective closure change $\Delta S_n^\prime$ (MPa)',r'Integral closure-path coefficient $\kappa_{eq}$'],
      ['Blues_r','YlOrBr','YlOrRd','viridis']):
        im=heat(ax,end,key,title,cm,limits=(0,10) if key=='pressure_drop_MPa' else None);fig.colorbar(im,ax=ax,shrink=.85)
    fig.suptitle('Native fracture stress-path decomposition | Day 0 → 365\nAll reservoir facets; area weighted; compression positive',fontsize=16)
    save(fig,'f01_stress_path_decomposition','Separate mechanical and pore-pressure contributions in all24 cases.',
         'All case means unload in total-normal stress but gain effective closure; integral kappa remains below1.',
         'Ratio of area means; not mean local kappa. Different geometries confound pure angle effects.','terminal_metrics.csv')
    fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,key,title,percent in zip(axs.ravel(),['kappa_integral','recovery_area_fraction','conductivity_retention','floor_area_fraction'],
      [r'Cumulative $\kappa_{eq}$',r'Area with prior decline and recovery (%)','Conductivity diagnostic retained (%)','Area at aperture floor (%)'],[False,True,True,True]):
        im=heat(ax,end,key,title,percent=percent,fmt='.3f' if not percent else '.1f');fig.colorbar(im,ax=ax,shrink=.85)
    fig.suptitle('Local recovery and hydraulic response are distinct metrics\nReservoir fracture facets, day 365',fontsize=16)
    save(fig,'f02_recovery_and_hydraulics','Compare cumulative paths, local recovery and hydraulic state.',
         'Recovery area and final conductivity do not obey a single common angle ranking.',
         'Recovery uses7 saved states and0.01MPa dual excursion/recovery screening. Floor is a constitutive cutoff.','terminal_metrics.csv')
    for kind,key,title in [('total','delta_total_MPa',r'Total-normal stress path $\Delta S_n$'),('effective','delta_effective_MPa',r'Effective-closure stress path $\Delta S_n^\prime$')]:
        fig,axs=plt.subplots(4,6,figsize=(18,11),sharex=True,sharey=True,layout='constrained')
        for i,contrast in enumerate(CONTRASTS):
            for j,angle in enumerate(ANGLES):
                ax=axs[i,j];local=h[(h.contrast_MPa==contrast)&(h.angle_deg==angle)&(h.scope=='pay_cluster')]
                for cluster,g in local.groupby('cluster'):
                    ax.plot(g.pf_MPa_mean,g[key],'.-',lw=.8,ms=2,label=f'F{cluster}',color=plt.get_cmap('tab10')(int(cluster)-1),alpha=.85)
                g=hist[(hist.contrast_MPa==contrast)&(hist.angle_deg==angle)]
                ax.plot(g.pf_MPa_mean,g[key],'o-',color='#172b37',lw=1.6,ms=3,label='All pay facets')
                ax.set_title(f'{contrast:+g} MPa | {angle}°',fontsize=10);ax.grid(alpha=.15)
                if i==3:ax.set_xlabel(r'$p_f$ (MPa)')
                if j==0:ax.set_ylabel('Stress change (MPa)')
                ax.set_xlim(20.4,9.5)
        fig.suptitle(title+' | Five fracture clusters and area mean\nMarkers: actual days0,2,30,90,180,364,365; connecting lines are guides',fontsize=15)
        handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=6,frameon=False)
        save(fig,f'f03_{kind}_stress_paths','Show native pressure-normal-stress trajectories, not only terminal ratios.',
             'Late trajectories are nearly vertical because fracture pressure has almost stabilized while normal load continues evolving.',
             'No interpolation of missing days; normalized increments refer to each face own equilibratedday0.','case_cluster_history.csv')
    # Case spatial quantile envelopes describe heterogeneous facets, not CI.
    fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True,layout='constrained')
    for ax,angle in zip(axs.ravel(),ANGLES):
        for contrast,color in zip(CONTRASTS,COLORS):
            g=hist[(hist.angle_deg==angle)&(hist.contrast_MPa==contrast)&(hist.day>0)]
            ax.plot(g.day,g.kappa_integral,'o-',ms=3,color=color,label=f'{contrast:+g} MPa')
            ax.fill_between(g.day,g.kappa_q05,g.kappa_q95,color=color,alpha=.12)
        ax.axhline(1,color='#777',ls='--',lw=.8);ax.set_title(f'{angle}°');ax.grid(alpha=.15)
        ax.set(xlabel='Time (days)',ylabel=r'$\kappa$')
    fig.suptitle('Cumulative fracture closure paths\nLines: integral coefficient; bands: area-weighted 5th–95th spatial percentiles',fontsize=15)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    save(fig,'f04_kappa_time_spatial_bands','Track cumulative closure loading and spatial heterogeneity.',
         'Integral paths remain below1 while local tails can differ; spatial bands do not measure uncertainty in a mean.',
         'Band and line are distinct estimands: local-area quantiles versus ratio of integrated increments.','case_cluster_history.csv')
    fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    heat(axs[0],late,'pressure_drop_MPa','Late pressure drop (MPa)',fmt='.4f')
    im=heat(axs[1],late,'delta_total_MPa',r'Late $\Delta S_n$ (MPa)','RdBu_r',limits=(-.09,.09),fmt='.3f');fig.colorbar(im,ax=axs[1],shrink=.8)
    heat(axs[2],late,'eligible_area_fraction','Area eligible for stage kappa (%)',percent=True,limits=(0,100),fmt='.0f')
    fig.suptitle('Day 180 → 365: retain dimensional stress changes\nStage kappa requires local pressure drop > 0.05 MPa; missing support is not kappa = 0',fontsize=15)
    save(fig,'f05_late_stage_identifiability','Check whether late interval path ratios have a meaningful pressure denominator.',
         'All24 cases have zero eligible area at0.05MPa, despite measurable late stress changes.',
         'The threshold is an explicit denominator screening choice, not a95% numerical error bound.','interval_paths.csv')
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for contrast,color in zip(CONTRASTS,COLORS):
        g=end[end.contrast_MPa==contrast].sort_values('angle_deg')
        axs[0].plot(g.angle_deg,100*g.conductivity_retention,'o-',color=color,label=f'{contrast:+g} MPa, actual')
        axs[0].plot(g.angle_deg,100*g.pressure_only_C_retention,'x--',color=color,alpha=.75)
        axs[1].plot(g.angle_deg,100*g.mechanical_C_change_normalized_C0,'o-',color=color,label=f'{contrast:+g} MPa')
    for ax in axs:ax.set_xlabel('Well azimuth (degrees)');ax.set_xticks(ANGLES);ax.grid(alpha=.15)
    axs[0].set_ylabel('Mean conductivity / initial mean (%)');axs[0].set_title('Solid: actual | Dashed: fixed total-normal stress')
    axs[1].set_ylabel('Difference / initial mean conductivity (percentage points)');axs[1].set_title('Mechanical evolution relative to pressure-only closure')
    axs[0].legend(fontsize=8);fig.suptitle('Conditional aperture replay | Same actual fracture pressure',fontsize=15)
    save(fig,'f06_pressure_only_constitutive_replay','Quantify the water-aperture effect of net mechanical unloading relative to a fixedSn replay.',
         'All24 actual conductivity diagnostics exceed the fixedSn pressure-only values.',
         'This replay is not mechanically equilibrated and is not a no-arching simulation; C loss is not production loss.','terminal_metrics.csv')
    # Preserve complete native triangle fields for ParaView, including unsupported NaN ratios.
    for c in cases():
        cid=c['case_id']
        with np.load(ROOT/'data'/f'{cid}_native_faces.npz') as z:
            n=len(z['area_m2']);verts=z['vertices'];poly=pv.PolyData(verts.reshape(-1,3),np.c_[np.full(n,3),np.arange(3*n).reshape(n,3)].ravel())
            for field in ('triangle_ids','source_cluster','spatial_cluster','area_m2','pay_mask','b_input_m','recovery_Sn_MPa','min_day_Sn'):
                poly.cell_data[field]=z[field].astype(np.uint8) if z[field].dtype==bool else z[field]
            for j,day in enumerate(DAYS):
                for field in ('Sn_MPa','pf_MPa','Seff_MPa','b_m','C_m3','kappa_cumulative'):
                    poly.cell_data[f'{field}_day{day:03d}']=z[field][j]
            for j,(a,b) in enumerate(z['stage_days']):
                poly.cell_data[f'deltaSn_{a:03d}_{b:03d}_MPa']=z['stage_delta_total_MPa'][j]
                poly.cell_data[f'kappa_{a:03d}_{b:03d}']=z['kappa_stage'][j]
            poly.save(VTK/f'{cid}_fracture_paths.vtp',binary=True)
    for contrast in CONTRASTS:
        for kind in ('kappa','late_total'):
            fig=plt.figure(figsize=(17,11))
            gs=fig.add_gridspec(2,3,left=.025,right=.88,top=.89,bottom=.05,wspace=.27,hspace=.12)
            norm=Normalize(.55,1.1) if kind=='kappa' else SymLogNorm(linthresh=.02,linscale=.8,vmin=-.3,vmax=.3,base=10)
            cm=plt.get_cmap('viridis' if kind=='kappa' else 'RdBu_r')
            for j,c in enumerate(c for c in cases() if c['contrast_MPa']==contrast):
                ax=fig.add_subplot(gs[j//3,j%3],projection='3d')
                with np.load(ROOT/'data'/f'{c["case_id"]}_native_faces.npz') as z:
                    mask=z['pay_mask'];v=z['vertices'][mask].copy();v[:,:,:2]-=150
                    value=z['kappa_cumulative'][-1,mask] if kind=='kappa' else z['stage_delta_total_MPa'][-1,mask]
                    coll=Poly3DCollection(v,facecolors=cm(norm(value)),edgecolors='none',rasterized=True)
                    ax.add_collection3d(coll)
                    angle=np.radians(c['angle_deg']);s=np.array([-60,60]);ax.plot(s*np.cos(angle),-s*np.sin(angle),[-30,-30],color='#161f28',ls='--',lw=1)
                    ax.set(xlim=(-70,70),ylim=(-80,80),zlim=(-44,-16),xlabel='Local x (m)',ylabel='Local y (m)',zlabel='z (m)',title=f'{c["angle_deg"]}°')
                    ax.set_box_aspect((140,160,55));ax.view_init(25,-60);ax.tick_params(labelsize=7,pad=0);ax.set_zticks([-40,-30,-20])
                    ax.xaxis.labelpad=0;ax.yaxis.labelpad=0;ax.zaxis.labelpad=2
            label=r'Cumulative $\kappa_f$, day0 → 365' if kind=='kappa' else r'Late $\Delta S_{n,f}$, day180 → 365 (MPa)'
            scale='Linear color scale' if kind=='kappa' else 'Symmetric log color scale; linear within ±0.02 MPa; values unchanged'
            fig.suptitle(f'Native reservoir fracture facets | Layer stress contrast {contrast:+g} MPa\n'+label+'\n'+scale,fontsize=14,y=.975)
            cax=fig.add_axes([.93,.22,.015,.56])
            cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),cax=cax,label=label)
            if kind!='kappa':cb.set_ticks([-.3,-.1,-.03,0,.03,.1,.3],labels=['−0.3','−0.1','−0.03','0','0.03','0.1','0.3'])
            code=f'm{abs(contrast):02d}' if contrast<0 else f'p{contrast:02d}'
            save(fig,f'f07_{kind}_{code}_native_facets','Locate local path or late stress variations on genuine3D fracture faces.',
                 'Spatial heterogeneity is resolved per native facet; orientation differs between supplied geometries.',
                 'z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.','data/*_native_faces.npz')
    controls=pd.read_csv(ROOT/'mechanical_controls/summary.csv')
    meta=json.loads((ROOT/'mechanical_controls/manifest.json').read_text(encoding='utf-8'));assert meta['status']=='complete'
    fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True,layout='constrained')
    for ax,cid in zip(axs.ravel(),meta['case_ids']):
        g=controls[controls.case_id==cid]
        for radius,col in [(90,'#26778a'),(110,'#b26b32')]:
            s=g[g.radius_m==radius]
            ax.plot(s.day,s.C_gamma_mean_MPa,'o-',color=col,ms=3,label=f'Half-width {radius} m')
            ax.fill_between(s.day,s.C_gamma_q05_MPa,s.C_gamma_q95_MPa,color=col,alpha=.12)
        ax.axhline(0,color='#777',lw=.8);ax.grid(alpha=.15)
        ax.set(title=f'{g.contrast_MPa.iloc[0]:+g} MPa | {g.angle_deg.iloc[0]}°',xlabel='Time (days)',ylabel=r'$C_\Gamma$ (MPa)')
    fig.suptitle('Same-pressure exterior-load controls\nActual evolving interface force minus day0 reference force; line=area mean, band=spatial5th–95th percentile',fontsize=14)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    save(fig,'f08_same_pressure_mechanical_contribution','Test how evolving exterior equivalent forces affect native fracture normal loading at identical pressure.',
         'Evaluate sign and support from mechanically equilibrated conditional comparisons, including dependence on control-domain size.',
         'Actual committed friction history is conditioned at each snapshot; not a complete alternative production history. Bands are spatial ranges, not confidence intervals.','mechanical_controls/summary.csv')
    final=controls[controls.day==365].copy()
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    ids=meta['case_ids'];x=np.arange(len(ids))
    for radius,col,offset in [(90,'#26778a',-.18),(110,'#b26b32',.18)]:
        g=final[final.radius_m==radius].set_index('case_id').loc[ids]
        axs[0].bar(x+offset,g.C_gamma_mean_MPa,width=.34,color=col,label=f'{radius} m')
        diff=100*(g.actual_C_retention-g.reference_C_retention)
        axs[1].bar(x+offset,diff,width=.34,color=col,label=f'{radius} m')
    labels=[f'{final[final.case_id==cid].contrast_MPa.iloc[0]:+g} MPa\n{final[final.case_id==cid].angle_deg.iloc[0]}°' for cid in ids]
    for ax in axs:ax.set_xticks(x,labels);ax.axhline(0,color='#777',lw=.8);ax.grid(axis='y',alpha=.15)
    axs[0].set_ylabel(r'Mean $C_\Gamma$ (MPa)');axs[0].set_title('Effective-closure difference at identical pressure');axs[0].legend(title='Control half-width')
    axs[1].set_ylabel('Difference / initial mean C (percentage points)');axs[1].set_title('Hydraulic diagnostic difference: actual − reference')
    fig.suptitle('Mechanical attribution and hydraulic implication | Day365',fontsize=15)
    save(fig,'f09_mechanical_control_hydraulic_effect','Connect controlled normal-load changes to aperture/conductivity at the same pressure.',
         'The mechanical sign need not match a naive stronger-arching-means-more-closure narrative.',
         'C remains a local conductivity diagnostic; these are not production-rate differences. Domain sizes define different reference questions.','mechanical_controls/summary.csv')
    dump(ROOT/'figure_manifest.json',catalog)
    print('FIGURES COMPLETE',len(catalog),flush=True)

if __name__=='__main__':main()
