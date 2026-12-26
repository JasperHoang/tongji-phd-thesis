"""Retain the actual spatial first-wetting slab and original polygon U1 laws for a newborn quadrilateral."""
from finite_restart import *
import finite_restart
def build_plan(output):
    plan=finite_restart.build_plan(output)
    for f in [A/'audits'/x for x in ('verify_birth.py','newborn_motion.json','angular.py','check_angular.py','angular_motion.json','dry_bound.py','dry_install.py','wide.py','expanded.py','expanded_motion.py','expanded_motion.json','transition_patch.py','channel_patch.py','multi_transition.py','multi_channel.py','transition_test.json','transition_test.py')]:plan['protected_sha256'][str(f)]=sha(f)
    plan['angular_integral']='Two inward nearest finite projections with a shared front vertex, exact competitor exclusion, original Gauss order and affine depth split.'
    plan['newborn_quadrilateral']='Exact positive first-wetting area, no old wet overlap. All advancing thresholds, full U1 finite projection, Carter clock, storage, lineage and native checks retained.'
    return plan
def install_birth():
    import inspect,constitutive_inputs as c
    raw=inspect.getsource(c.prepare_constitutive)
    guard="""        if not triangular and node not in inherited_spatial:
            raise ValueError('Spatial U1 continuation currently supports exact triangular component only')
        if node in inherited_spatial:"""
    update="""        if not triangular and node not in inherited_spatial:
            if len(layout.components[node].polygon.exterior.coords)!=5 or node not in born or layout.predecessors[node]>=0:
                raise ValueError('Exact four-vertex first-wetting component required')
            from inherited_polygon_motion import InheritedPolygonMotion
            patch=layout.components[node].polygon
            slab=ArrivalSlab.create(oldring,newring,patch,old.time,dt)
            slab.verify_identity()
            motion=InheritedPolygonMotion(patch,oldring,newring,plane['segment'],dt,
                    sim.toleranceVStagnant*mesh.cellDiag,zero_point=plane['zero_point'],l=plane['l'])
            aa,bb=map(vec,plane['segment']);rr=[vec(p) for p in oldring]
            lower=min(segment_distance2(aa,bb,a,c) for a,c in zip(rr[:-1],rr[1:]))
            threshold=Fraction.from_float(float(sim.toleranceVStagnant*mesh.cellDiag))
            if lower<=threshold*threshold:raise ValueError('Newborn fails original advancing threshold')
            ledger=ArrivalLedger('z1977:'+str(parents[node])+':'+slab.slab_id,int(parents[node]),[slab])
        elif node in inherited_spatial:"""
    assert raw.count(guard)==1
    raw=raw.replace(guard,update)
    old="""old_lineage=inherited_spatial[node].lineage_id,
                old_slabs=len(inherited_spatial[node].slabs),source_manifest=authority.committed_manifest_sha256)"""
    new="""old_lineage=inherited_spatial[node].lineage_id if node in inherited_spatial else None,
                old_slabs=len(inherited_spatial[node].slabs) if node in inherited_spatial else 0,source_manifest=authority.committed_manifest_sha256,
                newborn_slab_id=None if node in inherited_spatial else slab.slab_id)"""
    assert raw.count(old)==1
    from multi_channel import patch_constitutive
    ns=dict(vars(c));exec(compile(patch_constitutive(raw.replace(old,new)),c.__file__+'[original polygon_U1 and first arrival slab]','exec'),ns)
    c.prepare_constitutive=ns['prepare_constitutive']
if __name__=='__main__':
    convex.sample()
    raw=(A/'component_driver.py').read_text('utf8').replace('from driver_plan import build_plan, optimize','from __main__ import build_plan, optimize')
    marker="    from component_outer_map import prepare_outer_map"
    assert raw.count(marker)==1
    raw=raw.replace(marker,"    sys.path.insert(0,str(A/'audits'))\n    import finite_domain\n    finite_domain.install()\n    import angular\n    angular.install()\n    import dry_install\n    dry_install.install_dry()\n    import wide\n    wide.install()\n    import expanded\n    expanded.install()\n    from __main__ import install_birth\n    install_birth()\n    import multi_channel as transition_patch\n    transition_patch.install_success()\n    transition_patch.bind_output()\n"+marker)
    ns=dict(__file__=str(A/'component_driver.py'),__name__='_polygon_first_arrival')
    exec(compile(raw,str(A/'component_driver.py')+'[polygon_first_arrival]', 'exec'),ns)
    raise SystemExit(ns['main']())








