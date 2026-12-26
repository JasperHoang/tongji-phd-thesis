"""Offline component integral and conservative flux interface; no PDE adapter.

Component volume integrals remain actual native function results. Duplicate
physical-cell IDs are accumulated explicitly; they are never assigned through
NumPy repeated-index writes. Disconnected components never receive an internal
hydraulic edge. A component elastic operator is required separately.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from scipy import sparse
from shapely.geometry import LineString
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

@dataclass(frozen=True)
class Component:
    parent_cell:int
    component_index:int
    polygon:object
    exact_area:Fraction

def fraction(x):return Fraction.from_float(float(x))
def polygon_area_exact(poly):
    points=[tuple(fraction(v) for v in p) for p in poly.exterior.coords]
    if poly.interiors:raise ValueError('Component holes require separate integration')
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points[:-1],points[1:])))/2

def components_in_cell(parent_cell,polygon,rectangle):
    local=polygon.intersection(rectangle)
    if local.is_empty:return []
    parts=list(local.geoms) if hasattr(local,'geoms') else [local]
    parts=[p for p in parts if p.geom_type=='Polygon' and not p.is_empty]
    parts.sort(key=lambda p:(p.bounds,tuple(p.exterior.coords)))
    result=[]
    for index,part in enumerate(parts):
        area=polygon_area_exact(part)
        if not part.is_valid or area<=0:raise ValueError('Invalid wet component')
        result.append(Component(int(parent_cell),index,part,area))
    return result

def component_front_planes(front,front_cells,components,mesh):
    """Associate one actual oriented chord with each rectangular wet component."""
    polygons=list(polygonize([LineString(row.reshape(2,2)) for row in np.asarray(front)]))
    if len(polygons)!=1 or not polygons[0].is_valid or polygons[0].interiors:
        raise ValueError('One valid global front required')
    poly=orient(polygons[0],sign=1.);ring=np.asarray(poly.exterior.coords)
    parent_by_edge={frozenset(map(tuple,row.reshape(2,2))):int(cell) for row,cell in zip(front,front_cells)}
    result=[]
    for component in components:
        vertices=set(map(tuple,component.polygon.exterior.coords))
        candidates=[(a,b) for a,b in zip(ring[:-1],ring[1:]) if parent_by_edge[frozenset([tuple(a),tuple(b)])]==component.parent_cell and tuple(a) in vertices and tuple(b) in vertices]
        if len(candidates)!=1:raise ValueError('Component needs exactly one existing front chord for this offline integral interface')
        a,b=candidates[0];tangent=b-a;length=float(np.linalg.norm(tangent))
        if not length>0:raise ValueError('Zero front chord')
        normal=np.asarray([tangent[1],-tangent[0]])/length
        cell_vertices=mesh.VertexCoor[mesh.Connectivity[component.parent_cell]]
        zero=int(np.argmin(cell_vertices@normal));l=float((a-cell_vertices[zero])@normal)
        result.append(dict(parent_cell=component.parent_cell,component_index=component.component_index,
            segment=np.array([a,b]),normal=normal,zero_vertex=zero,zero_point=cell_vertices[zero].copy(),
            l=l,alpha=float(np.arctan2(abs(normal[1]),abs(normal[0])))))
    return result

def face_intervals(component,axis,coordinate):
    """Exact occupied intervals of a physical face; zero-length contacts vanish."""
    if axis not in (0,1):raise ValueError('axis must be normal direction0/1')
    coordinate=fraction(coordinate);other=1-axis;pieces=[]
    points=[tuple(fraction(v) for v in p) for p in component.polygon.exterior.coords]
    for a,b in zip(points[:-1],points[1:]):
        if a[axis]==coordinate and b[axis]==coordinate and a[other]!=b[other]:
            pieces.append((min(a[other],b[other]),max(a[other],b[other])))
    merged=[]
    for low,high in sorted(pieces):
        if merged and low<=merged[-1][1]:merged[-1]=(merged[-1][0],max(high,merged[-1][1]))
        else:merged.append((low,high))
    return merged

def face_overlap(a,b,axis,coordinate):
    aa=face_intervals(a,axis,coordinate);bb=face_intervals(b,axis,coordinate)
    return sum((max(Fraction(0),min(x1,y1)-max(x0,y0)) for x0,x1 in aa for y0,y1 in bb),Fraction(0))

def parent_aggregation(parent_ids):
    ids=np.asarray(parent_ids,int)
    if ids.ndim!=1:raise ValueError('One parent for each component')
    unique=list(dict.fromkeys(ids.tolist()));lookup={x:i for i,x in enumerate(unique)}
    rows=np.asarray([lookup[x] for x in ids],int)
    matrix=sparse.coo_matrix((np.ones(len(ids)),(rows,np.arange(len(ids)))),shape=(len(unique),len(ids))).tocsr()
    return np.asarray(unique,int),rows,matrix

def native_component_integrals(kernel,parent_ids,alpha,l,mesh,function,**kwargs):
    """Call the unchanged original kernel; all component parameters explicit.

    This returns an offline volume/integral result, never a native Fracture.
    In particular 'Lk' needs a per-component arrival vector and velocities.
    Native stagnant leakoff uses a different function and must be supplied by
    a future adapter; silently substituting its formula is forbidden here.
    """
    ids=np.asarray(parent_ids,int);alpha=np.asarray(alpha);l=np.asarray(l)
    if ids.ndim!=1 or alpha.shape!=ids.shape or l.shape!=ids.shape:raise ValueError('Component geometry shape mismatch')
    if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(l)) or np.any(l<0):raise ValueError('Invalid component geometry')
    unique,rows,aggregate=parent_aggregation(ids)
    split=len(unique)!=len(ids)
    if split:
        for name in ('Vel','Kprime','Eprime','Cprime','KIPrime','stagnant','arrival_t'):
            if name in kwargs and kwargs[name] is not None and np.asarray(kwargs[name]).shape!=ids.shape:
                raise ValueError('Per-component '+name+' is required')
        if function=='Lk':
            if kwargs.get('arrival_t') is None or kwargs.get('Vel') is None or kwargs.get('dt') is None or kwargs.get('frac') is None:
                raise ValueError('Explicit component arrival clock and motion required')
            if np.any(np.asarray(kwargs['Vel'])<=0):
                raise ValueError('Stagnant component Carter integral requires its separate native kernel')
            if kwargs.get('stagnant') is not None and np.any(np.asarray(kwargs['stagnant'])):
                raise ValueError('Stagnant Carter branch cannot use the advancing split-component interface')
            if not np.all(np.isfinite(kwargs['arrival_t'])):
                raise ValueError('Nonfinite component arrival clock')
    values=kernel(ids,alpha,l,mesh,function,**kwargs)
    values=np.asarray(values)
    if values.shape!=ids.shape or not np.all(np.isfinite(values)):
        raise ValueError('Native integral did not return finite component values')
    if not split:
        # Do not re-sum/reorder the normal legacy path.
        totals=values
    else:
        totals=np.zeros(len(unique),dtype=values.dtype)
        np.add.at(totals,rows,values)
    return dict(parent_ids=unique,component_values=values,parent_values=totals,aggregation=aggregate,
                split=split,native_state_admissible=False,physical_model_validated=False)

def conservative_flux_matrix(components,edges):
    """Sparse component Laplacian; each physical shared face appears once.

    Edges are (component_i, component_j, positive conductance). Conductance
    construction must use actual shared-wet-face overlap and a reviewed
    mobility/distance scheme; this algebra never invents connectivity.
    """
    n=len(components);seen=set();row=[];col=[];values=[]
    for i,j,T in edges:
        i=int(i);j=int(j);T=float(T)
        if i==j or not 0<=i<n or not 0<=j<n or not np.isfinite(T) or T<=0:raise ValueError('Invalid hydraulic edge')
        if components[i].parent_cell==components[j].parent_cell:
            raise ValueError('Disconnected wet components cannot share an internal hydraulic edge')
        key=tuple(sorted((i,j)))
        if key in seen:raise ValueError('Duplicate shared hydraulic face')
        seen.add(key);row.extend([i,i,j,j]);col.extend([i,j,i,j]);values.extend([T,-T,-T,T])
    return sparse.coo_matrix((values,(row,col)),shape=(n,n)).tocsr()

def face_conductance(a,b,axis,coordinate,mobility,distance):
    if a.parent_cell==b.parent_cell:raise ValueError('No same-cell wet-component face')
    if not np.isfinite(mobility) or mobility<=0 or not np.isfinite(distance) or distance<=0:raise ValueError('Need positive physical mobility and distance')
    length=face_overlap(a,b,axis,coordinate)
    return float(length)*float(mobility)/float(distance)

def geometry_bound_flux_matrix(components,mesh,mobility):
    """Build each right/top physical face once; no arbitrary graph edges."""
    groups={}
    for i,component in enumerate(components):groups.setdefault(component.parent_cell,[]).append(i)
    edges=[];proofs=[]
    for parent,left_ids in groups.items():
        for face,axis,distance in [(1,0,float(mesh.hx)),(3,1,float(mesh.hy))]:
            neighbor=int(mesh.NeiElements[parent,face])
            if neighbor==parent or neighbor not in groups:continue
            coordinate=float(mesh.CenterCoor[parent,axis])+distance/2
            if (float(mesh.CenterCoor[neighbor,axis])-distance/2!=coordinate
                    or mesh.CenterCoor[neighbor,1-axis]!=mesh.CenterCoor[parent,1-axis]
                    or int(mesh.NeiElements[neighbor,face^1])!=parent):
                raise ValueError('Neighbor grid faces do not match exactly')
            for i in left_ids:
                for j in groups[neighbor]:
                    overlap=face_overlap(components[i],components[j],axis,coordinate)
                    if overlap<=0:continue
                    mu=float(mobility(i,j,face))
                    T=face_conductance(components[i],components[j],axis,coordinate,mu,distance)
                    edges.append((i,j,T));proofs.append(dict(components=[i,j],parents=[parent,neighbor],
                        face=face,coordinate=coordinate,wet_length_rational=str(overlap),conductance=T))
    return conservative_flux_matrix(components,edges),proofs

def legacy_flux_or_components(legacy_kernel,legacy_args,legacy_kwargs,components,mesh,mobility):
    """Normal single-component model returns the untouched original operator."""
    parents=[x.parent_cell for x in components]
    if len(parents)==len(set(parents)):
        return dict(operator=legacy_kernel(*legacy_args,**legacy_kwargs),
                    mode='original_legacy_single_component',units='original_native_width_rate',physical_model_validated=False)
    matrix,faces=geometry_bound_flux_matrix(components,mesh,mobility)
    return dict(operator=matrix,mode='offline_split_component',units='component_volume_rate',
                face_proofs=faces,physical_model_validated=False,native_state_admissible=False)

def balance_components(old_volume,new_volume,leakoff,source_rate,pressure,dt,flux_matrix,parent_ids):
    arrays=[np.asarray(x,float) for x in (old_volume,new_volume,leakoff,source_rate,pressure)]
    n=len(parent_ids)
    if any(a.shape!=(n,) or not np.all(np.isfinite(a)) for a in arrays) or not np.isfinite(dt) or dt<=0:
        raise ValueError('Invalid component balance inputs')
    if flux_matrix.shape!=(n,n):raise ValueError('Component flux matrix size mismatch')
    old,new,leak,source,p=arrays
    residual=(new-old)+dt*(flux_matrix@p-source)+leak
    _,_,S=parent_aggregation(parent_ids)
    return dict(component_residual_m3=residual,parent_residual_m3=np.asarray(S@residual),
                global_residual_m3=float(np.sum(residual)),
                internal_flux_sum_m3_s=float(np.sum(flux_matrix@p)))

def require_component_elastic_modes(matvec,components):
    """Necessary interface check, not a physical elastic-operator validation.

    The old parent-cell projected operator has zero differential stiffness
    for two components in the same cell. Reject that automatic aliasing.
    A future reviewed cut-cell elastic operator must resolve these modes.
    """
    n=len(components);energies=[]
    for i,a in enumerate(components):
        for j in range(i):
            if components[j].parent_cell!=a.parent_cell:continue
            q=np.zeros(n);q[i]=1.;q[j]=-1.
            action=np.asarray(matvec(q),float)
            if action.shape!=(n,) or not np.all(np.isfinite(action)):raise ValueError('Bad component elasticity output')
            energy=float(q@action)
            if not energy>0:raise ValueError('Component pressure modes collapse onto shared parent pressure')
            energies.append(dict(components=[j,i],energy=energy))
    return dict(interface_modes_resolved=True,physical_operator_validated=False,energies=energies)

def assemble_imposed_component_block(parent_ids,parent_area,free_nodes,fixed_component_volumes,
        old_component_volumes,leakoff,source_rate,dt,flux_matrix,free_elastic_parent,free_stress):
    """Offline sparse algebra for advancing components with imposed volumes.

    Free/channel nodes retain the parent-cell elastic rows. Every imposed
    component gets its own fluid-pressure unknown and its own mass row.
    No elastic equality is imposed between two prescribed tip components,
    matching the existing native free-vs-imposed elimination partition.
    A split parent containing a free/stagnant component is unsupported and
    rejected: this function does not silently collapse its elastic modes.
    """
    ids=np.asarray(parent_ids,int);unique,rows,S=parent_aggregation(ids);n=len(ids)
    area=np.asarray(parent_area,float);free=np.asarray(free_nodes,int)
    if area.shape!=(len(unique),) or not np.all(np.isfinite(area)) or np.any(area<=0) or len(np.unique(free))!=len(free) or np.any((free<0)|(free>=n)):
        raise ValueError('Invalid parent area or free partition')
    if any(np.count_nonzero(ids==ids[i])!=1 for i in free):
        raise ValueError('Free/stagnant split parent requires a reviewed component elastic operator')
    fixed=np.setdiff1d(np.arange(n),free)
    C=np.asarray(free_elastic_parent,float);stress=np.asarray(free_stress,float)
    vectors=[np.asarray(x,float) for x in (fixed_component_volumes,old_component_volumes,leakoff,source_rate)]
    if C.shape!=(len(free),len(unique)) or stress.shape!=(len(free),) or any(x.shape!=(n,) or not np.all(np.isfinite(x)) for x in vectors):
        raise ValueError('Invalid component/elastic dimensions')
    prescribed,old,leak,source=vectors
    if not np.isfinite(dt) or dt<=0 or np.any(prescribed[free]!=0) or flux_matrix.shape!=(n,n):
        raise ValueError('Invalid imposed-volume partition')
    if not np.all(np.isfinite(C)) or not np.all(np.isfinite(stress)) or np.any(prescribed<0) or np.any(old<0) or np.any(leak<0):
        raise ValueError('Invalid component storage, Carter or elastic inputs')
    for i in range(n):
        for j in range(i):
            if ids[i]==ids[j] and (flux_matrix[i,j]!=0 or flux_matrix[j,i]!=0):
                raise ValueError('False internal hydraulic path across disconnected components')
    parent_fixed_width=np.asarray(S@prescribed)/area
    Cff=C[:,rows[free]]
    Lfree=flux_matrix[:,free];Lfixed=flux_matrix[:,fixed]
    storage=sparse.coo_matrix((area[rows[free]],(free,np.arange(len(free)))),shape=(n,len(free))).tocsr()
    width_block=storage+dt*sparse.csr_matrix(Lfree@Cff)
    matrix=sparse.hstack([width_block,dt*Lfixed],format='csr')
    fixed_free_pressure=C@parent_fixed_width+stress
    rhs=old+dt*source-leak-prescribed-dt*(Lfree@fixed_free_pressure)
    return dict(matrix=matrix,rhs=rhs,free_nodes=free,imposed_pressure_nodes=fixed,
        free_elastic_width_block=Cff,free_pressure_offset=fixed_free_pressure,
        parent_fixed_width=parent_fixed_width,parent_aggregation=S,
        no_internal_disconnected_component_edge=True,native_state_admissible=False,
        scope='Offline algebra only. Requires reviewed per-component tip kinematics, Carter/contact histories and all original acceptance checks before native integration.')

