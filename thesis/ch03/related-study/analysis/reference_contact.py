"""Check archived layer budgets for the 35 matched Chang 7 standard-fracture centers."""
from recheck import *
def main():
    sims=next(Path('G:/thesis_code/Fortran转Python_sr311/research').glob('*_dual_sweetspot_20261104'))/'outputs'
    raw=read(HOME/'reference_centers.csv')
    centers=[int(float(r['u_m'])) for r in raw if r['in_Chang7']=='1' and r['height_m']=='4']
    assert len(centers)==35 and len(set(centers))==35
    diagnostics=sha(reg/'code/productivity/diagnostics.py')
    rows=[];catalog=[];table_hashes=set()
    for z in centers:
        for h in (2,4):
            base=sims/f'geo_ref_G1_h{h}_L30/layers'
            f=base/f'u+{z:03d}.0.csv';meta=base/f'u+{z:03d}.0_summary.json'
            snap=json.loads(meta.read_text('utf-8-sig'))
            table_hashes.add(snap['provenance']['table_sha256'])
            assert snap['provenance']['solver_sha256']['diagnostics.py']==diagnostics
            assert snap['provenance']['job']['u']==z and snap['config']['schedule']['days']==30
            assert snap['config']['fracture']['C_inf_um2cm']==10000 and snap['config']['schedule']['dp_MPa']==3
            r=next(t for t in raw if int(t['length_m'])==30 and int(t['height_m'])==h and float(t['u_m'])==z)
            for d in (1,3,7,15,30):near(float(r[f'g_{d}d_m3_m2'])*30*h,snap['report'][f'{d}d']['Np_sc_m3'],1e-10)
            records=read(f);area=arr(records,'contact_m2')
            dep=arr(records,'depletion_share');exchange=arr(records,'inflow_share')
            near(area.sum(),h*30.,1e-8);near(exchange.sum(),1.,1e-10)
            assert np.all(area>=0) and np.all((area>0)|(dep>1e-6))
            # The archived diagnostic keeps every contact and only noncontact entries > 1e-6.
            # Its fractions use the full budget before filtering. Complement is therefore exact.
            no_contact=1-dep[area>0].sum()
            omitted=1-dep.sum()
            assert -1e-12<=omitted<=1e-5
            rows.append(dict(center_u_m=z,height_m=h,area_m2=area.sum(),
                g30_m3_m2=r['g_30d_m3_m2'],contacted_entries=int(np.sum(area>0)),
                depletion_without_contact_fraction=no_contact,
                retained_noncontact_fraction=dep[area==0].sum(),omitted_fraction=omitted,
                depletion_beyond_table_fraction=snap['checks']['depletion_share_beyond_table'],
                inflow_beyond_table_fraction=snap['checks']['inflow_share_beyond_table'],
                layers_SHA256=sha(f),metadata_SHA256=sha(meta)))
            for s in records:
                catalog.append(dict(center_u_m=z,height_m=h,**{k:s[k] for k in
                    ('K','contact_m2','inflow_sc_m3','depletion_sc_m3','inflow_share','depletion_share')}))
    assert len(table_hashes)==1
    write('reference_contact.csv',rows)
    write('reference_budgets.csv',catalog)
    values=arr(rows,'depletion_without_contact_fraction').reshape(35,2)
    checks=dict(g_table_sha256=table_hashes.pop(),diagnostics_sha256=diagnostics,
        median_no_contact_depletion_h2_h4=np.median(values,axis=0).tolist(),
        maximum_unlisted_share=arr(rows,'omitted_fraction').max(),
        n_higher_4m=int(np.sum(arr(rows,'g30_m3_m2').reshape(35,2)[:,1]>arr(rows,'g30_m3_m2').reshape(35,2)[:,0])),
        center36_no_contact_depletion_h2_h4=values[centers.index(36)].tolist())
    print(checks)
    dump('reference_budget_checks.json',checks)
if __name__=='__main__':main()
