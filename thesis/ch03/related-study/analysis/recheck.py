"""Post-processing for Well A. No physical model or optimizer is run."""
import csv, json, hashlib, sys, os
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from scipy.sparse import coo_matrix, diags
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parents[1]/'英文初稿_v1'))
from evidence import read, arr, data, frozen, grows, reg, lay, V, T, G

# Match freeze_pc.py and the production depth conversion.
SCALE=143.38/143.31
MU,BO,TIME,DP=1.35e-3,1.28,30*86400,3e6
top=arr(grows,'top_MD_m')
bot=arr(grows,'bot_MD_m')
thickness=bot-top
K=np.arange(1,len(grows)+1)
fav=np.isin([r['ss_class'] for r in grows],['Ⅰ','Ⅱ'])
units=['C6-1','C6-2','C6-3','C7-1-1','C7-1-2','C7-2-1','C7-2-2','C7-3']
member=dict(zip(dict.fromkeys(x['sub_member'] for x in grows),units,strict=True))
S=arr(grows,'sigma_h_MPa')
reservoir=(K>=41)&(K<=132)
shape_names={'基础扩展':'Basic','上T':'Upper T','下T':'Lower T','工字':'I-shaped'}
shapes={r['case_id']:r for r in read(V/'results/形态分类_120s.csv')}
frz=json.loads((reg/'predictions/prediction_freeze.json').read_text('utf-8-sig'))
ff={r['case_id']:r for r in frz['cases']}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def near(x,y,tol=1e-9): np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def write(name,rows):
    with (HOME/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def dump(name,o):
    (HOME/name).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda v:v.item())+'\n',encoding='utf-8')
def five(a): return np.percentile(a,[0,25,50,75,100]).tolist()
def rho(x,y): return float(spearmanr(x,y).statistic)
def layer(u): return int(np.searchsorted(bot,1818+u*SCALE).clip(0,134))
def true_residual(row,col,c,g,d,perf,hx,hz):
    """Non-Dirichlet rows of the original matrix. Only evaluate A d, never solve."""
    n=len(d)
    lookup={(int(r),int(q)):k for k,(r,q) in enumerate(zip(row,col))}
    I=[];J=[];Vv=[]
    for i,(r,q) in enumerate(zip(row,col)):
        for dr,dc,fac in [(0,1,hz/hx),(1,0,hx/hz)]:
            j=lookup.get((int(r)+dr,int(q)+dc))
            if j is None: continue
            a,b=c[i],c[j]
            t=2*a*b/(a+b)*fac
            I.extend((i,j,i,j));J.extend((j,i,i,j));Vv.extend((-t,-t,t,t))
    A=coo_matrix((Vv,(I,J)),shape=(n,n)).tocsr()+diags(MU*g*BO/(TIME*DP)*(hx*hz))
    free=~perf
    rhs=-A[free][:,perf]@np.ones(perf.sum())
    r=A[free]@d
    absinf=float(np.abs(r).max())
    norm=float(np.abs(rhs).max())
    assert norm>0
    return absinf,norm,absinf/norm
def checks():
    assert len(ff)==len(data)==len(shapes)==134
    assert sha(reg/'inputs/geology_layer_gK.csv')==frz['geological_reference_sha256']
    assert sha(reg/'code/freeze_pc.py')==frz['code_sha256']['freeze_pc.py']
    near([frz['config']['fluid']['mu_mPa_s']*.001,frz['config']['fluid']['B_o'],
        frz['config']['schedule']['days']*86400,frz['config']['schedule']['dp_MPa']*1e6],
        [MU,BO,TIME,DP],1e-15)
    near(top[1:],bot[:-1],1e-8)
    near(S,arr(lay,'sigma_h_MPa'))
    assert (arr(grows,'K')==K).all()
    # For two square cells of conductivity C, choose a sink of C. The free value is 1/2.
    C=1e-15
    test=[[0,0],[0,1],np.full(2,C),np.full(2,C*TIME*DP/(MU*BO)),np.array([1.,.5]),np.array([True,False]),1.,1.]
    assert true_residual(*test)[-1]<1e-14
    test[4][1]=.51
    near(true_residual(*test)[-1],.02,1e-14)
def layer_coverage(z,dz):
    # Split full production cells at true layer boundaries, prolong terminal values for overhang.
    lo=1818+z*SCALE-.5*dz*SCALE
    hi=1818+z*SCALE+.5*dz*SCALE
    overlap=np.maximum(0,np.minimum(hi[:,None],bot)-np.maximum(lo[:,None],top))
    overlap[:,0]+=np.maximum(np.minimum(hi,top[0])-lo,0.)
    overlap[:,-1]+=np.maximum(hi-np.maximum(lo,bot[-1]),0.)
    p=overlap/(dz*SCALE)
    near(p.sum(1),1.,1e-11)
    return p
def measure(i):
    rec=data[i];cid=rec['case_id'];fr=ff[cid];sh=shapes[cid]
    assert cid==f'u{i:03d}' and float(rec['time_s'])==120 and float(rec['rate_m3_s'])==.025
    fid=cid+'_initial_fields.npz'
    assert sha(reg/'predictions'/fid)==frz['initial_field_sha256'][fid]
    f=frozen(i)
    hx,hz=float(f['hx_m']),float(f['hz_m'])
    assert (hx,hz)==(1.,.5)
    cell=hx*hz
    g,d,c,perf,r,q,z=[f[k] for k in ('g_m3_per_m2','d','C_init_um2cm','perf','row','col','u_m')]
    assert np.all(np.isfinite([g,d,c])) and np.all(c>0) and np.all(g>0) and perf.any()
    assert d.min()>=0 and d.max()<=1 and np.all(d[perf]==1)
    residual,rhs,relative=true_residual(r,q,c*1e-14,g,d,perf,hx,hz)
    assert relative<1e-9
    support=f['zone']==2
    assert np.array_equal(support,f['wp_m']>=.00015)
    af,ap=cell*len(g),cell*support.sum()
    pa,pp,pc=cell*g.sum(),cell*np.sum(g*support),cell*np.sum(g*d)
    ga,eta=pa/af,pc/pa
    near([af,ap,pa,pp,pc,af*ga*eta,cell*d.sum(),d.min(),d.max()],
         [fr[k] for k in ['A_raster_m2','A_p_raster_m2','P_all_m3','P_p_m3','P_C_m3','P_C_m3',
         'd_weighted_area_m2','d_min','d_max']],1e-10)
    near([af,ap,pa,pp,pc],[float(rec[k]) for k in ('area_raster_m2','area_support_m2','Pall_m3','Pp_m3','PC_m3')])
    tp=Path(rec['transport_directory'])/'fields.npz'
    assert sha(tp)==fr['proppant_sha256']
    with np.load(tp,allow_pickle=False) as h:
        assert h['t_end_s']==120 and float(h['source_u_m'])==i
        mask=h['fracture'].astype(bool)
        assert np.array_equal(np.nonzero(mask),np.stack((r,q)))
        w=h['width_m'][mask];zz=h['u_m'];fill=h['fill_fraction'][mask]
        near(z,zz[r])
    # The stored aperture is a full-cell average. It already integrates to the hydraulic volume.
    assert np.all(w>=0) and w.sum()>0
    vol=cell*w.sum()
    near(vol,float(rec['volume_m3']),1e-9)
    front=cell*fill.sum()
    near(front,float(rec['area_front_m2']),1e-8)
    near(front,float(sh['A_total']),.000051)
    cent=np.sum(z*w)/np.sum(w)
    peak=zz[np.bincount(r,weights=w*hx).argmax()]
    inj=layer(i);km=layer(peak);kc=layer(cent)
    assert int(rec['injection_K'])==inj+1
    # Summation by row avoids allocating a large cell-by-layer array.
    active,idx=np.unique(z,return_inverse=True)
    W=layer_coverage(active,hz)
    near((W@G)[idx],g,1e-10)
    mats=np.array([cell*np.bincount(idx,weights=v)@W for v in [np.ones(len(z)),support,d]])
    ag,aps,ad=mats[:,fav].sum(1)
    near(mats.sum(1),[af,ap,cell*d.sum()],1e-8)
    near(mats[[0,1,2]]@G,[pa,pp,pc],1e-8)
    near([ag/af,aps/ap],[float(rec[k]) for k in ('static_I_II_fraction','supported_I_II_fraction')])
    row=dict(case=cid,u_m=i,group='Primary' if i<106 else 'Basal',
        shape=shape_names[sh['class_theta0.6']],shape_05=shape_names[sh['class_theta0.5']],
        shape_07=shape_names[sh['class_theta0.7']],neck_above=sh['R_up'],neck_below=sh['R_dn'],
        injection_K=inj+1,injection_I_II=int(fav[inj]),peak_u_m=peak,peak_offset_m=peak-i,
        peak_K=km+1,peak_I_II=int(fav[km]),centroid_u_m=cent,centroid_offset_m=cent-i,
        centroid_K=kc+1,centroid_I_II=int(fav[kc]),sigma_inj_MPa=S[inj],sigma_peak_MPa=S[km],
        sigma_centroid_MPa=S[kc],stress_drop_to_peak_MPa=S[inj]-S[km],
        stress_drop_to_centroid_MPa=S[inj]-S[kc],width_integral_m3=vol,front_area_m2=front,
        length_m=float(rec['length_m']),height_m=float(rec['height_m']),
        Af_m2=af,Ap_m2=ap,Ad_m2=cell*d.sum(),I_II_contact_fraction=ag/af,
        I_II_support_fraction=aps/ap,I_II_d_area_fraction=ad/(cell*d.sum()),
        Pall_m3=pa,Pp_m3=pp,PC_m3=pc,gbar_m3_m2=ga,eta_d=eta,PC_product_m3=af*ga*eta,
        abs_product_error_m3=abs(af*ga*eta-fr['P_C_m3']),Np30_m3=float(rec['Np30_m3']),
        Nh30_m3=float(rec['Np30_reference_m3']),eta_C=float(rec['etaC']),
        cells=len(g),perf_cells=int(perf.sum()),d_min=d.min(),d_max=d.max(),
        residual_inf_m3=residual,rhs_inf_m3=rhs,relative_residual=relative,
        frozen_relative_residual=fr['linear_residual'],initial_fields_SHA256=frz['initial_field_sha256'][fid],
        transport_SHA256=fr['proppant_sha256'],abs_volume_error_m3=abs(vol-float(rec['volume_m3'])))
    return row,mats
def survey():
    checks()
    rows=[];mats=[];layers=[]
    for i in range(134):
        row,m=measure(i);rows.append(row);mats.append(m)
        for j in np.where(m[0]>0)[0]:
            layers.append(dict(case=row['case'],K=j+1,A_m2=m[0,j],Ap_m2=m[1,j],Ad_m2=m[2,j],
                g_K_m3_m2=G[j],PC_K_m3=m[2,j]*G[j],class_I_II=int(fav[j])))
    matrices=np.stack(mats)
    archive=np.zeros_like(matrices)
    for r in read(T/'逐层接触支撑与压降加权面积.csv'):
        archive[int(r['位置'][1:]),:,int(r['K'])-1]+=[float(r[t]) for t in
            ('整格接触面积_m2','有效支撑面积_m2','压降传递系数加权面积_m2')]
    near(matrices,archive,1e-7)
    write('positions_134.csv',rows)
    write('layer_area.csv',layers)
    summary=dict(frozen_utc=frz['created_utc'],cells=int(arr(rows,'cells').sum()),
        min_d=arr(rows,'d_min').min(),max_d=arr(rows,'d_max').max(),
        max_relative_residual=arr(rows,'relative_residual').max(),
        max_original_relative_residual=arr(rows,'frozen_relative_residual').max(),
        max_residual_inf_m3=arr(rows,'residual_inf_m3').max(),
        max_identity_error_m3=arr(rows,'abs_product_error_m3').max(),
        max_width_integral_error_m3=arr(rows,'abs_volume_error_m3').max(),
        max_layer_area_error_m2=np.abs(matrices-archive).max(),geology_SHA256=frz['geological_reference_sha256'],
        equation_SHA256=frz['code_sha256']['freeze_pc.py'])
    for name,part in [('primary',rows[:106]),('basal',rows[106:]),('all',rows),('favorable_starts',[x for x in rows if x['injection_I_II']])]:
        out=dict(n=len(part),shape=Counter(x['shape'] for x in part),
            stable_shape=sum(x['shape_05']==x['shape']==x['shape_07'] for x in part),
            peak_out=sum(x['peak_I_II']==0 for x in part),centroid_out=sum(x['centroid_I_II']==0 for x in part),
            centroid_shallower=sum(x['centroid_offset_m']<0 for x in part),
            support_share_lower=sum(x['I_II_support_fraction']<x['I_II_contact_fraction'] for x in part),
            mean_stress_drop_to_peak_MPa=arr(part,'stress_drop_to_peak_MPa').mean(),
            mean_stress_drop_to_centroid_MPa=arr(part,'stress_drop_to_centroid_MPa').mean(),
            abs_centroid_offset_m=five(np.abs(arr(part,'centroid_offset_m'))),
            abs_peak_offset_m=five(np.abs(arr(part,'peak_offset_m'))))
        stats={};prod=arr(part,'Np30_m3')
        for key in ['Af_m2','Ap_m2','I_II_contact_fraction','I_II_support_fraction','I_II_d_area_fraction',
            'Pall_m3','Pp_m3','PC_m3','gbar_m3_m2','eta_d','eta_C','Np30_m3','centroid_offset_m','peak_offset_m']:
            x=arr(part,key);stats[key]=dict(five=five(x),rho_Np30=rho(x,prod) if np.ptp(x)>0 else None)
        out['metrics']=stats
        out['rho_Af_g']=rho(arr(part,'Af_m2'),arr(part,'gbar_m3_m2'))
        out['rho_Af_eta']=rho(arr(part,'Af_m2'),arr(part,'eta_d'))
        out['rho_g_eta']=rho(arr(part,'gbar_m3_m2'),arr(part,'eta_d'))
        summary[name]=out
    dump('position_checks.json',summary)
    print({k:v for k,v in summary.items() if not isinstance(v,dict)})
    for k in ('primary','favorable_starts','all'): print(k,{a:b for a,b in summary[k].items() if a!='metrics'})
if __name__=='__main__':
    if '--pilot' in sys.argv:
        checks()
        print(measure(42)[0])
    else:
        survey()
