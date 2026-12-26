"""Derive synchronized native geometry from the offline shared-edge contour.

The contour is not changed here. Partial-tip planes are exact segment planes.
Newly full cells retain the native transition-asymptote partition and receive
an explicitly diagnosed extension of an actual front segment. That extension
is a constitutive approximation, not a proof that the EHL pressure is valid.
This module never changes old widths, masks, fracture state, or runtime code.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from incremental_edge_front import true_sdf, UnsupportedGeometry, verify_all_segments_consumed


def derive_native_fields(old, reconstruction):
    mesh=old.mesh
    poly=orient(reconstruction['polygon'],sign=1.)
    verify_all_segments_consumed(reconstruction['Ffront'], poly)
    raw_cells=np.asarray(reconstruction['front_cells'],int)
    if len(raw_cells)!=len(reconstruction['Ffront']) or len(np.unique(raw_cells))!=len(raw_cells):
        raise UnsupportedGeometry('One unique partial cell is required for each front segment')
    points=np.asarray(poly.exterior.coords)[:-1]
    ordered_segments=np.stack((points,np.roll(points,-1,axis=0)),axis=1)
    # Ordering is semantic: Ffront rows, partial IDs, l/alpha mask and
    # ZeroVertex remain aligned in CCW ring order. Native remeshing also
    # reconstructs a polygon by taking each Ffront row's first point.
    cell_by_segment={frozenset(map(tuple,s)):int(cell) for cell,s in zip(reconstruction['front_cells'],reconstruction['Ffront'].reshape(-1,2,2))}
    partial=np.asarray([cell_by_segment[frozenset(map(tuple,s))] for s in ordered_segments],int)
    front=ordered_segments.copy()
    tangent=front[:,1]-front[:,0]
    lengths=np.linalg.norm(tangent,axis=1)
    if np.any(lengths<=0):
        raise UnsupportedGeometry('Zero length segment')
    normals=np.c_[tangent[:,1],-tangent[:,0]]/lengths[:,None]
    vertices=mesh.VertexCoor[mesh.Connectivity[partial]]
    vertex=np.argmin(np.einsum('ijk,ik->ij',vertices,normals),axis=1)
    l=np.einsum('ij,ij->i',front[:,0]-vertices[np.arange(len(partial)),vertex],normals)
    alpha=np.arctan2(abs(normals[:,1]),abs(normals[:,0]))
    phi=true_sdf(poly,mesh.CenterCoor)
    channel=np.setdiff1d(np.flatnonzero(phi<0),partial)
    c=mesh.CenterCoor[np.r_[partial,channel]]
    cells=shapely.box(c[:,0]-mesh.hx/2,c[:,1]-mesh.hy/2,c[:,0]+mesh.hx/2,c[:,1]+mesh.hy/2)
    fill=np.asarray(shapely.area(shapely.intersection(cells,poly)))/mesh.EltArea
    scale=max(float(np.max(np.abs(mesh.VertexCoor))),mesh.hx,mesh.hy,1.)
    tol=256*np.finfo(float).eps*scale
    area_tol=4*tol*(mesh.hx+mesh.hy)
    if np.any(fill[:len(partial)]<=0) or np.any(fill[:len(partial)]>=1):
        raise UnsupportedGeometry('A partial segment has empty or full cell area')
    if np.any(abs(fill[len(partial):]-1)>area_tol/mesh.EltArea):
        raise UnsupportedGeometry('Channel cell not geometrically full')
    if np.setdiff1d(old.EltChannel,channel).size:
        raise UnsupportedGeometry('Old channel lost')
    fully=np.setdiff1d(channel,old.EltChannel)
    alltip=np.r_[partial,fully]
    all_l=list(l)
    all_alpha=list(alpha)
    all_vertex=list(vertex)
    plane_distance=phi.copy()
    plane_distance[partial]=np.einsum('ij,ij->i',mesh.CenterCoor[partial]-front[:,0],normals)
    extensions=[]
    for cell in fully:
        vv=mesh.VertexCoor[mesh.Connectivity[cell]]
        distances=np.asarray(shapely.distance(shapely.linestrings(front),Point(mesh.CenterCoor[cell])))
        compatible=np.max(np.einsum('ijk,ik->ij',vv[None,:,:]-front[:,0,None,:],normals),axis=1)<=tol
        candidates=np.flatnonzero(compatible)
        if not len(candidates):
            raise UnsupportedGeometry(f'New full cell {cell} has no compatible actual front plane')
        chosen=int(candidates[np.argmin(distances[candidates])])
        n=normals[chosen]
        a=front[chosen,0]
        z=int(np.argmin(vv@n))
        ell=float((a-vv[z])@n)
        all_l.append(ell)
        all_alpha.append(float(np.arctan2(abs(n[1]),abs(n[0]))))
        all_vertex.append(z)
        plane_distance[cell]=float((mesh.CenterCoor[cell]-a)@n)
        x,y=mesh.CenterCoor[cell]
        xx,yy=np.meshgrid(np.linspace(x-mesh.hx/2,x+mesh.hx/2,7),np.linspace(y-mesh.hy/2,y+mesh.hy/2,7))
        probes=np.c_[xx.ravel(),yy.ravel()]
        plane=(probes-a)@n
        real=true_sdf(poly,probes)
        projection=(probes-a)@tangent[chosen]/lengths[chosen]**2
        nearest=np.argmin(np.asarray(shapely.distance(shapely.points(probes)[:,None],shapely.linestrings(front)[None,:])),axis=1)
        extensions.append({'cell':int(cell),'front_cell':int(partial[chosen]),'front_row':chosen,
                           'selected_segment_distance_to_center_m':float(distances[chosen]),
                           'selected_is_nearest_segment_to_center':bool(distances[chosen]<=distances.min()+tol),
                           'minimum_whole_cell_depth_behind_plane_m':float(ell-mesh.hx*abs(n[0])-mesh.hy*abs(n[1])),
                           'all_probe_projections_in_selected_segment':bool(np.all((projection>=0)&(projection<=1))),
                           'probe_fraction_nearest_selected_segment':float(np.mean(nearest==chosen)),
                           'max_probe_plane_vs_true_sdf_m':float(np.max(abs(plane-real))),
                           'center_plane_vs_true_sdf_m':float(plane_distance[cell]-phi[cell]),
                           'probe_count':len(probes),
                           'scope':'Plane is an extension of an actual current front segment and contains the full cell. SDF comparison is sampled, not an exact Voronoi-region certificate.'})
    ribbon=np.intersect1d(np.unique(mesh.NeiElements[partial]),channel)
    crack=np.r_[channel,partial]
    for name,required in (('old occupied',old.EltCrack),('old positive width',np.flatnonzero(old.w>0)),('old closed',old.closed)):
        lost=np.setdiff1d(required,crack)
        if lost.size:
            raise UnsupportedGeometry(f'{name} IDs lost: {lost.tolist()}')
    status=np.zeros(mesh.NumberOfElts,int)
    status[channel]=1
    status[partial]=2
    status[ribbon]=3
    dictionary={'number_of_fronts':1,'crackcells_0':crack.copy(),'crackcells_1':None,
                'TIPcellsONLY_0':partial.copy(),'TIPcellsANDfullytrav_0':alltip.copy(),
                'xint_0':points[:,0].tolist(),'yint_0':points[:,1].tolist()}
    diagnostics={'partial_count':len(partial),'channel_count':len(channel),'fully_traversed_count':len(fully),
        'old_channel_retained':True,'all_old_positive_and_closed_ids_retained':True,
        'ordered_partial_mask_matches_Ffront':bool(np.array_equal(alltip[np.isin(alltip,partial)],partial)),
        'partial_plane_vs_true_sdf_center_max_abs_m':float(np.max(abs(plane_distance[partial]-phi[partial]))),
        'full_channel_polygon_area_max_error_m2':float(np.max(abs(fill[len(partial):]-1))*mesh.EltArea) if len(channel) else 0.,
        'fully_traversed_extensions':extensions,'full_extension_max_probe_sdf_error_m':max((r['max_probe_plane_vs_true_sdf_m'] for r in extensions),default=0.),
        'numerical_coordinate_tolerance_m':tol,
        'native_partition_preserved':'Newly fully traversed cells remain in EltsTipNew and native transition asymptotic integration. No unknown has been reclassified into the ordinary EHL channel system.',
        'ehl_validated':False}
    return {'Ffront':front.reshape(-1,4),'EltTip':partial,'EltChannel':channel,'EltCrack':crack,'EltRibbon':ribbon,
            'EltsTipNew':alltip,'fully_traversed':fully,'l':np.asarray(all_l),'alpha':np.asarray(all_alpha),
            'zero_vertex_all':np.asarray(all_vertex,int),'ZeroVertex':vertex,'FillF':fill[:len(partial)],
            'FillF_all':np.r_[fill[:len(partial)],np.ones(len(fully))],'phi':phi,'geometry_sdf':phi.copy(),
            'tip_plane_distance_array':plane_distance,'CellStatus':status,'fronts_dictionary':dictionary,
            'number_of_fronts':1,'diagnostics':diagnostics}


def as_reconstruction_tuple(result):
    """Native 13-field ABI only; caller must retain all independent guards.

    The current actual geometry distance must not be overwritten by a negative
    velocity repair or by the later tip inversion prediction. Returning this
    tuple is not permission to run EHL without auditing the full-cell closure.
    """
    return (result['EltsTipNew'],result['EltTip'],result['l'],result['alpha'],result['CellStatus'],
            result['EltRibbon'],result['zero_vertex_all'],result['ZeroVertex'],
            [True,False,False,False],result['phi'],result['Ffront'],1,result['fronts_dictionary'])
