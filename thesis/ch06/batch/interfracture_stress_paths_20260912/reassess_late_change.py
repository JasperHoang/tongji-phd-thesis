"""Compare the small late endpoint differences with the preceding depletion drop."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=Path(__file__).resolve().parent
COLORS={-5:'#D34A3A',0:'#88449D',5:'#A5652B',10:'#70777E'}
ANGLES=[0,15,30,45,60,75]
T=3.182446305284263

def read(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    manifest=json.loads((R/'data_manifest.json').read_text(encoding='utf-8'))
    coords=read('probe_coordinates.csv');rows=[];checked=0
    previous={r['case_id']:r for r in read('midpoint_late_stress_decomposition.csv')}
    fig,axs=plt.subplots(1,2,figsize=(12.6,5.5))
    plt.rcParams.update({'font.family':'Arial','font.size':10,'svg.fonttype':'none'})
    fig.subplots_adjust(left=.07,right=.99,bottom=.24,top=.75,wspace=.25)
    fig.suptitle('Overall decline followed by a near plateau',fontsize=17,fontweight='bold',y=.975)
    fig.text(.5,.9,'Four fixed matrix midpoints per case; actual saved states and unchanged numerical values',ha='center',fontsize=10)
    handles=[Line2D([0],[0],color=color,marker='o',label=f'{c:+d} MPa' if c else '0 MPa') for c,color in COLORS.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.865),ncol=4,frameon=False,title='Interlayer stress contrast',fontsize=9,title_fontsize=9)
    intervals=[]
    for c in manifest['cases']:
        case=c['case_id'];run=Path(c['source_run'])
        cr=sorted([r for r in coords if r['case_id']==case],key=lambda r:r['probe'])
        ids=np.array([int(r['cell_id']) for r in cr])
        angle=int(cr[0]['angle_deg']);contrast=int(cr[0]['contrast_MPa']);values={}
        for day in [0,180,365]:
            p=run/f'state_day_{day:03d}.npz'
            assert sha(p)==c['source_state_sha256'][p.name]
            with np.load(p) as z:values[day]=z['Shmin_Pa'][ids]/1e6
            checked+=1
        d=values[365]-values[180];mean=d.mean();half=T*d.std(ddof=1)/2
        np.testing.assert_allclose(mean,float(previous[case]['late_delta_Shmin_MPa']),atol=1e-12,rtol=0)
        drop=(values[0]-values[180]).mean()
        rec=dict(case_id=case,contrast_MPa=contrast,angle_deg=angle,
                 mean_day0_MPa=float(values[0].mean()),mean_day180_MPa=float(values[180].mean()),mean_day365_MPa=float(values[365].mean()),
                 preceding_drop_MPa=float(drop),late_change_MPa=float(mean),late_change_kPa=float(mean*1000),
                 late_change_over_preceding_drop_percent=float(mean/drop*100),
                 paired_ci95_low_kPa=float((mean-half)*1000),paired_ci95_high_kPa=float((mean+half)*1000),
                 positive_point_count=int((d>0).sum()),**{f'P{i+1}_late_change_kPa':float(v*1000) for i,v in enumerate(d)})
        rows.append(rec)
        pos=ANGLES.index(angle);offset=(list(COLORS).index(contrast)-1.5)*.17;x=pos+offset
        axs[0].bar(x,drop,width=.15,color=COLORS[contrast],alpha=.85)
        axs[1].errorbar(x,mean*1000,yerr=half*1000,color=COLORS[contrast],fmt='o',ms=5,capsize=2.5,lw=1.2,zorder=4)
        axs[1].scatter(x+np.array([-.04,-.014,.014,.04]),d*1000,c=COLORS[contrast],s=9,alpha=.55,zorder=3)
        intervals.extend([(mean-half)*1000,(mean+half)*1000])
    for ax in axs:
        ax.set_xticks(range(6),[f'{a}\N{DEGREE SIGN}' for a in ANGLES]);ax.set_xlabel('Well azimuth',fontsize=11)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.grid(axis='y',color='#E8E8E8',lw=.7);ax.set_axisbelow(True)
    axs[0].set_title('(a) Initial to day 180: stress decrease',loc='left',fontweight='bold',fontsize=11)
    axs[0].set_ylabel('Mean stress decrease (MPa)',fontsize=11);axs[0].set_ylim(0,4.5)
    axs[1].set_title('(b) Day 180 to 365: small endpoint changes',loc='left',fontweight='bold',fontsize=11)
    axs[1].set_ylabel('Mean stress change (kPa)',fontsize=11);axs[1].axhline(0,color='#262626',lw=1)
    axs[1].set_ylim(min(intervals)-8,max(intervals)+8)
    fig.text(.5,.135,'Different units: 1 MPa = 1000 kPa. Large dots: four-point mean; small dots: individual points.',ha='center',fontsize=9)
    fig.text(.5,.091,'Error bars: nominal 95% t interval of paired changes (n = 4). Spatial samples are not independent experiments.',ha='center',fontsize=8.7)
    fig.text(.5,.047,'Only two saved late-time states: a sustained physical rebound and its turning time are not established.',ha='center',fontsize=9,fontweight='bold')
    fig.savefig(R/'figures/late_change_scale_check.png',dpi=300)
    fig.savefig(R/'figures/late_change_scale_check.svg')
    plt.close(fig)
    with (R/'late_change_scale_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(checked_original_states=checked,source_hashes_unchanged=True,
                 preceding_drop_range_MPa=[min(r['preceding_drop_MPa'] for r in rows),max(r['preceding_drop_MPa'] for r in rows)],
                 late_change_range_kPa=[min(r['late_change_kPa'] for r in rows),max(r['late_change_kPa'] for r in rows)],
                 recovered_fraction_of_drop_percent=[min(r['late_change_over_preceding_drop_percent'] for r in rows),max(r['late_change_over_preceding_drop_percent'] for r in rows)],
                 cases_with_all_four_points_increasing=sum(r['positive_point_count']==4 for r in rows),
                 positive_points=sum(r['positive_point_count'] for r in rows),
                 cases_paired_nominal_interval_above_zero=sum(r['paired_ci95_low_kPa']>0 for r in rows),
                 no_new_simulation=True,interpretation='Overall decline approaching a plateau, with very small positive endpoint changes. Sustained physical rebound not established.')
    (R/'late_change_reassessment.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Example: 0 MPa contrast, 45 deg')
    print(json.dumps(next(r for r in rows if r['contrast_MPa']==0 and r['angle_deg']==45),indent=2))

if __name__=='__main__':main()
