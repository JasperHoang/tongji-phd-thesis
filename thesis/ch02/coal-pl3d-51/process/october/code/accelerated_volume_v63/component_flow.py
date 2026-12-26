"""Component extension of original midpoint-wet-area/face discretization.

No solve or native installation. Old components are explicitly assigned to
their current descendants; newborns have no old area/face. Each shared face
has one symmetric conductance, and same-parent disconnected nodes no edge.
"""
from fractions import Fraction
import numpy as np
from component_interfaces import face_overlap,conservative_flux_matrix


def midpoint_flow(new_components,old_components,predecessors,mesh,current_volumes,mu_prime):
    n=len(new_components);pred=np.asarray(predecessors,int);volume=np.asarray(current_volumes,float)
    if pred.shape!=(n,) or volume.shape!=(n,) or not np.all(np.isfinite(volume)) or np.any(volume<0):
        raise ValueError('Finite nonnegative mobility volume per component required')
    if not np.isfinite(mu_prime) or mu_prime<=0:raise ValueError('Positive original Newtonian muPrime required')
    if np.any(pred < -1) or np.any(pred>=len(old_components)) or len(set(pred[pred>=0]))!=np.count_nonzero(pred>=0):
        raise ValueError('Each previous component needs a unique descendant; merges/splits require a reviewed history map')
    areas=[];groups={}
    for i,(new,j) in enumerate(zip(new_components,pred)):
        old=None if j<0 else old_components[j]
        if old is not None and (old.parent_cell!=new.parent_cell or not new.polygon.covers(old.polygon)):
            raise ValueError('Previous component changed parent or wet footprint retreated')
        area=(new.exact_area+(Fraction(0) if old is None else old.exact_area))/2
        if area<=0:raise ValueError('No midpoint wet area')
        areas.append(float(area));groups.setdefault(new.parent_cell,[]).append(i)
    midpoint_area=np.asarray(areas);wet_width=volume/midpoint_area
    if not np.all(np.isfinite(wet_width)):raise ValueError('Nonfinite component wet aperture')
    edges=[];proofs=[]
    for parent,indices in groups.items():
        for face,axis,distance in [(1,0,float(mesh.hx)),(3,1,float(mesh.hy))]:
            neighbor=int(mesh.NeiElements[parent,face])
            if neighbor==parent or neighbor not in groups:continue
            coordinate=float(mesh.CenterCoor[parent,axis])+distance/2
            if float(mesh.CenterCoor[neighbor,axis])-distance/2!=coordinate or mesh.CenterCoor[neighbor,1-axis]!=mesh.CenterCoor[parent,1-axis] or int(mesh.NeiElements[neighbor,face^1])!=parent:
                raise ValueError('Actual shared mesh faces do not agree')
            for i in indices:
                for j in groups[neighbor]:
                    new_length=face_overlap(new_components[i],new_components[j],axis,coordinate)
                    old_length=Fraction(0) if pred[i]<0 or pred[j]<0 else face_overlap(old_components[pred[i]],old_components[pred[j]],axis,coordinate)
                    length=(new_length+old_length)/2
                    if length<=0:continue
                    edge_width=(wet_width[i]+wet_width[j])/2
                    conductance=edge_width**3*float(length)/float(mu_prime)/distance
                    if not np.isfinite(conductance) or conductance<0:raise ValueError('Invalid component mobility')
                    if conductance>0:edges.append((i,j,conductance))
                    proofs.append(dict(nodes=[i,j],parents=[parent,neighbor],face=face,
                        old_wet_length_rational=str(old_length),new_wet_length_rational=str(new_length),
                        midpoint_wet_length_rational=str(length),conductance_m3_s_pa=conductance))
    return dict(operator=conservative_flux_matrix(new_components,edges),midpoint_wet_area_m2=midpoint_area,
        mobility_wet_width_m=wet_width,face_proofs=proofs,
        units='positive component volume-rate Laplacian, Qflow=-L*p',
        original_scheme='current whole-cell-average width / midpoint wet fraction; arithmetic interface width; old/new midpoint wet face',
        no_same_parent_hydraulic_edge=True,accepted_scientific_state=False)
