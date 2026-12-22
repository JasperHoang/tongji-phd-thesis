"""Quantify proposed rebound/convergence mechanism without choosing favorable cases."""
from pathlib import Path
import json
import numpy as np
from extract_midpoint_paths import R,DAYS,T95,read_csv,write_csv,dump

def main():
    met=read_csv(R/'rebound_and_spread.csv');summ=read_csv(R/'midpoint_summary.csv')
    cp=read_csv(R/'fracture_closure_paths.csv');cs=read_csv(R/'fracture_closure_summary.csv')
    terms=[];variance=[];byangle=[];locality=[];counts=[];early=[]
    for m in met:
        ident=m['case_id'];angle=int(m['angle_deg']);contrast=int(m['contrast_MPa'])
        with np.load(R/'data'/f'{ident}_midpoint_paths.npz') as d:
            sh=d['Shmin_MPa'];eff=d['effective_Shmin_MPa'];p=d['p_MPa']
            early.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,
                              delta_Shmin_day2_MPa=float((sh[1]-sh[0]).mean()),delta_p_day2_MPa=float((p[1]-p[0]).mean()),
                              delta_Shmin_day30_MPa=float((sh[2]-sh[0]).mean()),delta_p_day30_MPa=float((p[2]-p[0]).mean()),
                              late_compression_strain_microstrain=float((d['delta_compression_strain'][-1]-d['delta_compression_strain'][-2]).mean()*1e6)))
            dh=sh[-1]-sh[-2];de=eff[-1]-eff[-2];dp=p[-1]-p[-2]
            np.testing.assert_allclose(dh,de+.8*dp,atol=1e-12,rtol=0)
            half=T95*dh.std(ddof=1)/2
            terms.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,
                              late_delta_Shmin_MPa=float(dh.mean()),late_delta_effective_Shmin_MPa=float(de.mean()),
                              late_alpha_delta_p_MPa=float(.8*dp.mean()),paired_ci95_low_MPa=float(dh.mean()-half),
                              paired_ci95_high_MPa=float(dh.mean()+half),raw_positive_points=int((dh>0).sum())))
            for j,day in enumerate(DAYS):
                vp=float(np.var(.8*p[j],ddof=1));ve=float(np.var(eff[j],ddof=1));cross=float(2*np.cov(eff[j],.8*p[j],ddof=1)[0,1])
                vs=float(np.var(sh[j],ddof=1));delta=sh[j]-sh[0]
                v0=float(np.var(sh[0],ddof=1));vd=float(np.var(delta,ddof=1));cov0=float(2*np.cov(sh[0],delta,ddof=1)[0,1])
                assert abs(vs-vp-ve-cross)<1e-12 and abs(vs-v0-vd-cov0)<1e-12
                variance.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,
                                     total_variance_MPa2=vs,effective_variance_MPa2=ve,alpha_p_variance_MPa2=vp,
                                     twice_effective_pressure_covariance_MPa2=cross,initial_variance_MPa2=v0,
                                     increment_variance_MPa2=vd,twice_initial_increment_covariance_MPa2=cov0))
        for scope in ['all_near_well_patches','all_near_well_patches_5m','all_near_well_patches_10m','all_fracture_faces']:
            r={int(x['day']):x for x in cs if x['case_id']==ident and x['scope']==scope}
            de=float(r[365]['effective_normal_MPa'])-float(r[180]['effective_normal_MPa'])
            dn=float(r[365]['total_normal_MPa'])-float(r[180]['total_normal_MPa'])
            dp=float(r[365]['pressure_MPa'])-float(r[180]['pressure_MPa'])
            assert abs(de-(dn-dp))<1e-12
            locality.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,scope=scope,
                                 late_delta_effective_normal_MPa=de,late_delta_total_normal_MPa=dn,late_minus_delta_pf_MPa=-dp,
                                 initial_effective_normal_MPa=float(r[0]['effective_normal_MPa']),final_effective_normal_MPa=float(r[365]['effective_normal_MPa']),
                                 production_delta_effective_normal_MPa=float(r[365]['delta_effective_normal_MPa'])))
        for scope in ['near_well_3m','near_well_5m','near_well_10m','whole_fracture']:
            delta=[]
            for order in range(1,6):
                r={int(x['day']):x for x in cp if x['case_id']==ident and x['scope']==scope and int(x['spatial_fracture'])==order}
                delta.append(float(r[365]['effective_normal_MPa'])-float(r[180]['effective_normal_MPa']))
            counts.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,scope=scope,
                               positive_fractures=int((np.array(delta)>0).sum()),positive_over_0p01_MPa=int((np.array(delta)>.01).sum()),
                               equal_fracture_mean_late_change_MPa=float(np.mean(delta)),minimum_late_change_MPa=float(min(delta)),maximum_late_change_MPa=float(max(delta))))
    for angle in [0,15,30,45,60,75]:
        a=[m for m in met if int(m['angle_deg'])==angle]
        p=[x for x in summ if x['field']=='Shmin_MPa' and int(x['angle_deg'])==angle and int(x['day'])==365]
        byangle.append(dict(angle_deg=angle,case_count=4,
                            late_mean_increase_min_MPa=min(float(x['late_change_180_365_MPa']) for x in a),
                            late_mean_increase_max_MPa=max(float(x['late_change_180_365_MPa']) for x in a),
                            points_over_0p01_MPa=sum(int(x['points_late_increase_over_0p01_MPa']) for x in a),
                            width365_below30_cases=sum(float(x['ci95_width_365_over_30'])<1 for x in a),
                            width365_below180_cases=sum(float(x['ci95_width_day365_MPa'])<float(x['ci95_width_day180_MPa']) for x in a),
                            final_ci_width_min_MPa=min(float(x['ci95_width']) for x in p),final_ci_width_max_MPa=max(float(x['ci95_width']) for x in p)))
    for name,data in [('midpoint_late_stress_decomposition.csv',terms),('variance_decomposition.csv',variance),
                       ('angle_response_summary.csv',byangle),('closure_locality_summary.csv',locality),('fracture_late_counts.csv',counts),
                       ('early_stress_pressure_response.csv',early)]:write_csv(R/name,data)
    result=dict(total_cases=24,mean_rebound_cases=24,minimum_saved_mean_day=180,
                late_mean_rebound_range_MPa=[min(x['late_delta_Shmin_MPa'] for x in terms),max(x['late_delta_Shmin_MPa'] for x in terms)],
                paired_nominal_ci_above_zero_cases=sum(x['paired_ci95_low_MPa']>0 for x in terms),
                width365_below30_cases=sum(x['width365_below30_cases'] for x in byangle),width365_below180_cases=sum(x['width365_below180_cases'] for x in byangle),
                radius3_low_angle_positive_cases=sum(x['late_delta_effective_normal_MPa']>0 for x in locality if x['scope']=='all_near_well_patches' and x['angle_deg']<30),
                radius3_high_angle_positive_cases=sum(x['late_delta_effective_normal_MPa']>0 for x in locality if x['scope']=='all_near_well_patches' and x['angle_deg']>=30),
                radius5_high_angle_positive_cases=sum(x['late_delta_effective_normal_MPa']>0 for x in locality if x['scope']=='all_near_well_patches_5m' and x['angle_deg']>=30),
                radius10_positive_cases=sum(x['late_delta_effective_normal_MPa']>0 for x in locality if x['scope']=='all_near_well_patches_10m'),
                whole_fracture_late_increase_cases=sum(x['late_delta_effective_normal_MPa']>0 for x in locality if x['scope']=='all_fracture_faces'),
                early_drop_0_30_range_MPa=[min(float(x['early_drop_0_30_MPa']) for x in met),max(float(x['early_drop_0_30_MPa']) for x in met)],
                evidence_scope='Deterministic 24-case association, six saved states; no random replication, causal angle isolation or connectivity ablation.')
    dump(R/'mechanism_summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
