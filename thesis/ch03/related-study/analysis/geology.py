"""Reproduce the archived scale comparison, then summarize the layering in Well A."""
from recheck import *
import pandas as pd
DAYS=(1,3,7,15,30)
PROFILES=((30,2),(30,1),(30,4),(60,2))
D=(top-1818)/SCALE
B=(bot-1818)/SCALE
def weighted_average(mask,x):
    return np.average(x[mask],weights=thickness[mask])
def compare():
    primary=reg.parents[1]/'inputs/standard_fracture_geo_profile.csv'
    variants=next(Path('G:/thesis_code/Fortran转Python_sr311/research').glob('*_dual_sweetspot_20261104'))/'outputs'
    old=next((V/'移植图源/project/research').glob('*_dual_sweetspot_20261104'))/'outputs/main/tables/geology_sensitivity.csv'
    original={r['scenario']:r for r in read(old)}
    provenance={'geology_sensitivity.csv':sha(old)}
    centers=[];layers=[];figures=[]
    for L,H in PROFILES:
        label=f'G1_h{H}_L{L}'
        main=(L,H)==PROFILES[0]
        fn=primary if main else variants/('geo_ref_'+label)/'geo_profile.csv'
        provenance[label]=sha(fn)
        # Match the original pandas import of archived g, and separately retain a round-trip check.
        raw=pd.read_csv(fn).sort_values('MD_m').to_dict(orient='records')
        roundtrip=arr(sorted(read(fn),key=lambda x:float(x['MD_m'])),'g_end_m3_per_m2')
        md=arr(raw,'MD_m');u=arr(raw,'u_c_m')
        assert len(raw)==(158 if main else 40) and np.all(np.diff(md)>0)
        assert all(x['status']=='ok' and x['batch']=='geo_ref_'+label and x['t_end']=='30d' for x in raw)
        near(md,1818+u*SCALE);near(arr(raw,'A_ref_m2'),L*H)
        gx={d:arr(raw,f'NG_{d}d_m3')/(L*H) for d in DAYS}
        near(gx[30],arr(raw,'g_end_m3_per_m2'),1e-12)
        assert (np.diff(np.stack(list(gx.values())),axis=0)>=0).all()
        gx[30]=arr(raw,'g_end_m3_per_m2')
        if main: master_depth=md;master_g=gx;master_roundtrip=roundtrip
        ids=(md>=top[40])&(md<=bot[-1])
        for i in range(len(md)):
            centers.append(dict(length_m=L,height_m=H,u_m=u[i],in_Chang7=int(ids[i]),
                **{f'g_{d}d_m3_m2':gx[d][i] for d in DAYS},
                mass_error=raw[i]['mass_err'],boundary_ratio=raw[i]['boundary_D_over_dp'],
                external_inflow_share=raw[i]['inflow_share_beyond_table']))
        nodes=np.linspace(top,bot,25)
        def layer_mean(v):
            return np.trapezoid(np.interp(nodes,md,v),nodes,axis=0)/thickness
        for day in DAYS:
            ref=np.interp(md,master_depth,master_g[day])
            a,b=layer_mean(gx[day]),layer_mean(ref)
            if main and day==30:
                near(a,G,1e-10)
                provenance['max_absolute_g_K_error_m3_m2']=np.max(np.abs(a-G))
            # 35 centers and 95 layer ratios refer to different, pre-existing estimands.
            for i in range(40,135):
                layers.append(dict(length_m=L,height_m=H,days=day,K=i+1,
                    g_K_m3_m2=a[i],matched_reference_m3_m2=b[i],ratio=a[i]/b[i]))
            stat=dict(length_m=L,height_m=H,days=day,n_scan=len(raw),n_centers_Chang7=int(ids.sum()),
                n_layers_Chang7=len(a[40:]),rho_center_g=rho(gx[day][ids],ref[ids]),
                rho_center_g_roundtrip=rho(roundtrip[ids],np.interp(md,master_depth,master_roundtrip)[ids]) if day==30 else '',
                median_layer_ratio=np.median(a[40:]/b[40:]),
                n_layers_primary=len(a[40:132]),median_primary_ratio=np.median(a[40:132]/b[40:132]),
                rho_g_vs_day30_same_geometry=rho(gx[day][ids],gx[30][ids]),
                median_layer_fraction_of_day30=np.median(a[40:]/layer_mean(gx[30])[40:]))
            if not main and day==30:
                r=original[label]
                near([stat['n_scan'],stat['n_centers_Chang7'],stat['rho_center_g'],stat['median_layer_ratio']],
                    [float(r[k]) for k in ['sample_n','long7_sample_n','spearman_g_at_same_depths','median_response_ratio']],1e-10)
                print('Scale',stat)
            figures.append(stat)
    write('reference_centers.csv',centers)
    write('reference_layer_ratios.csv',layers)
    write('reference_comparisons.csv',figures)
    dump('reference_checks.json',provenance)

def strata():
    phi=arr(lay,'por_frac')
    assert np.array_equal((phi>=.06)[reservoir],np.array([x['class']=='砂质层' for x in lay])[reservoir])
    group=np.array([member[r['sub_member']] for r in grows])
    rows=[];comparisons=[];packages=[]
    for i in range(40,135):
        rows.append(dict(K=i+1,unit=group[i],top_u_m=D[i],bottom_u_m=B[i],h_MD_m=thickness[i],
            class_I_II=int(fav[i]),static_class={'Ⅰ':'I','Ⅱ':'II','Ⅲ':'III','Ⅳ':'IV'}[grows[i]['ss_class']],
            phi_pct=phi[i]*100,absolute_k_mD=lay[i]['kh_abs_mD'],oil_saturation_pct=float(grows[i]['So_used'])*100,
            closure_MPa=S[i],g_K_m3_m2=G[i],upper_contrast_MPa=S[i]-S[i-1],
            lower_contrast_MPa=S[i]-S[i+1] if i+1<len(K) else ''))
    write('stratigraphy.csv',rows)
    starts=np.flatnonzero(fav&~np.r_[False,fav[:-1]])
    ends=np.flatnonzero(fav&~np.r_[fav[1:],False])
    for first,last in zip(starts,ends,strict=True):
        idx=np.arange(first,last+1)
        sigma=weighted_average(idx,S)
        packages.append(dict(top_K=first+1,bottom_K=last+1,top_u_m=D[first],bottom_u_m=B[last],
            mean_stress_MPa=sigma,mean_g_K_m3_m2=weighted_average(idx,G),
            upper_K=first,upper_stress_MPa=S[first-1],contrast_upper_MPa=sigma-S[first-1],
            lower_K=last+2,lower_stress_MPa=S[last+1],contrast_lower_MPa=sigma-S[last+1]))
    write('adjacent_beds.csv',packages)
    # Fixed windows use the layer midpoint, equal weight per layer and no resampling.
    def add(label,idx):
        x=S[idx];y=G[idx]
        comparisons.append(dict(scope=label,n_layers=int(idx.sum()),MD_thickness_m=thickness[idx].sum(),
            stress_MPa_h_weighted=weighted_average(idx,S),g_K_h_weighted_m3_m2=weighted_average(idx,G),
            rho_equal_layer=rho(x,y) if len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0 else ''))
    for label,mask in [('K41-132',reservoir),('K41-135',K>=41),('K1-135',K>0),
            ('Porosity_ge_6pct',reservoir&(phi>=.06)),('Porosity_lt_6pct',reservoir&(phi<.06)),
            ('I_and_II',reservoir&fav),('III_and_IV',reservoir&~fav)]:
        add(label,mask)
    for label in units[3:]:add(label,group==label)
    for i in range(106):add(f'window_center_u{i:03d}_plus_minus_5m',reservoir&((D+B)/2>=i-5)&((D+B)/2<i+5))
    write('stress_supply.csv',comparisons)
    print('Stress and supply',comparisons[:2],comparisons[3:5])
    print('Packages',[(p['top_K'],p['bottom_K'],round(p['contrast_upper_MPa'],2),round(p['contrast_lower_MPa'],2)) for p in packages])
    windows=np.array([x['rho_equal_layer'] for x in comparisons if x['scope'].startswith('window')],float)
    print('Local windows',len(windows),five(windows),sum(windows<0))
if __name__=='__main__':
    strata()
    compare()
