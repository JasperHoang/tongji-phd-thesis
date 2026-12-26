"""Check aperture, leakoff, footprint, and mesh for one 0.16 s vs two 0.08 s steps."""
from seal import W,s,Path
import numpy as np
from audit import audit
def main():
    a=s.read(W/'main/first_audit/independent_audit.json')
    b=s.read(W/'refined/audit/independent_audit.json')
    assert a['passed'] and b['passed']
    assert len(a['records'])==1 and len(b['records'])==2
    assert a['records'][0]['parent_full_state']==b['records'][0]['parent_full_state']
    assert abs(a['last_time_s']-b['last_time_s'])<1e-10
    assert abs(a['last_added_volume_m3']-b['last_added_volume_m3'])<1.e-10
    assert abs(a['records'][0]['actual_dt_s']-.16)<1e-12
    assert max(abs(x['actual_dt_s']-.08) for x in b['records'])<1e-12
    f,g=(s.decode(s.verify_full(p['last_state'])[0]) for p in (a,b))
    assert np.array_equal(f.mesh.CenterCoor,g.mesh.CenterCoor)
    def fill(fr):
        z=np.zeros_like(fr.w)
        z[fr.EltChannel]=1.
        z[fr.EltTip]=fr.FillF
        return z
    def geometry(fr):
        from verify_delivery import independent_front_geometry
        mesh=fr.mesh
        geo,check=independent_front_geometry(dict(front_segments_m=fr.Ffront,fill_fraction=fill(fr),
            x_m=mesh.CenterCoor[:,0],depth_m=mesh.CenterCoor[:,1],hx_m=mesh.hx,hy_m=mesh.hy))
        assert check['passed']
        return geo
    ga,gb=geometry(f),geometry(g)
    result=dict(coarse_state=a['last_state'],refined_state=b['last_state'],same_mesh=True,same_parent=True,
                coarse_dt_s=.16,refined_dt_s=[.08,.08],actual_raw_time_s=a['last_time_s'],
                actual_volume_added_m3=a['last_added_volume_m3'],abs_time_difference_s=abs(f.time-g.time),
                relative_aperture_L2=np.linalg.norm(f.w-g.w)/np.linalg.norm(g.w),
                max_abs_aperture_difference_mm=np.max(abs(f.w-g.w))*1.e3,
                symmetric_footprint_difference_m2=ga.symmetric_difference(gb).area,
                relative_symmetric_footprint_difference=ga.symmetric_difference(gb).area/gb.area,
                hausdorff_distance_m=ga.hausdorff_distance(gb),
                note='Local sensitivity only. No claim of convergence in time or space, no combination of branches.')
    fields={}
    for key in ['area_m2','length_m','height_m','volume_m3','leakoff_m3','source_net_pressure_mpa','max_aperture_mm']:
        x,y=(float(z['records'][-1]['history_row'][key]) for z in (a,b))
        fields[key]=dict(coarse=x,refined=y,coarse_minus_refined=x-y,relative_difference=abs(x-y)/abs(y))
    result['fields']=fields
    s.write(W/'step_sensitivity.json',result)
    print(result)
if __name__=='__main__': main()
