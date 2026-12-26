"""Offline multichord topology diagnostics only; no native/EHL installation API.

For four roots on four sides, prove two opposite wet corners are separated
by a strictly dry diagonal using exact binary64-rational segment distances
and a convex bilinear-increment bound. Keep all four original root points.
Native single-tip fields are deliberately not derived or returned.
"""
from fractions import Fraction as F
import ast,copy,hashlib,inspect
from pathlib import Path
import numpy as np

def num(x):return F.from_float(float(x))
def vec(x):return tuple(num(v) for v in x)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def on_segment(p,a,b):
    return cross(sub(p,a),sub(b,a))==0 and all(min(x,y)<=v<=max(x,y) for v,x,y in zip(p,a,b))
def intersects(a,b,c,d):
    ac=cross(sub(b,a),sub(c,a));ad=cross(sub(b,a),sub(d,a))
    ca=cross(sub(d,c),sub(a,c));cb=cross(sub(d,c),sub(b,c))
    return (ac*ad<0 and ca*cb<0) or any((s==0 and on_segment(p,x,y)) for s,p,x,y in [(ac,c,a,b),(ad,d,a,b),(ca,a,c,d),(cb,b,c,d)])
def point_distance2(p,a,b):
    v=sub(b,a);den=dot(v,v)
    if den==0:raise ValueError('Zero old edge')
    u=max(F(0),min(F(1),dot(sub(p,a),v)/den))
    q=tuple(x+u*y for x,y in zip(a,v))
    return dot(sub(p,q),sub(p,q))
def segment_distance2(a,b,c,d):
    if intersects(a,b,c,d):return F(0)
    return min(point_distance2(a,c,d),point_distance2(b,c,d),point_distance2(c,a,b),point_distance2(d,a,b))
def inside(point,ring):
    x,y=point;result=False
    for a,b in zip(ring[:-1],ring[1:]):
        if on_segment(point,a,b):raise ValueError('Ray query lies on old front')
        if (a[1]>y)!=(b[1]>y):
            where=a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
            if x<where:result=not result
    return result
def grid(mesh,delta):
    xx=np.unique(mesh.CenterCoor[:,0]);yy=np.unique(mesh.CenterCoor[:,1])
    expected=np.stack(np.meshgrid(xx,yy),-1).reshape(-1,2)
    if not np.array_equal(expected,mesh.CenterCoor):raise ValueError('Unexpected center ordering')
    return xx,yy,np.asarray(delta).reshape(len(yy),len(xx))
def interval(axis,value):
    i=int(np.searchsorted(axis,float(value),side='right')-1)
    if i==len(axis)-1 and float(value)==axis[-1]:i-=1
    if i<0 or i+1>=len(axis):raise ValueError('Query outside interpolation support')
    return i
def increment(point,mesh,delta):
    xx,yy,z=grid(mesh,delta);x,y=point;i=interval(xx,x);j=interval(yy,y)
    u=(num(x)-num(xx[i]))/(num(xx[i+1])-num(xx[i]));v=(num(y)-num(yy[j]))/(num(yy[j+1])-num(yy[j]))
    a=z[j:j+2,i:i+2]
    if not np.all(np.isfinite(a)):raise ValueError('Nonfinite interpolation support')
    return (1-u)*(1-v)*num(a[0,0])+u*(1-v)*num(a[0,1])+(1-u)*v*num(a[1,0])+u*v*num(a[1,1])
def scalar_sign(d2,was_inside,inc):
    # Compare signed sqrt(distance^2)+increment without irrational rounding.
    if d2<=0:raise ValueError('Corner lies on old front')
    if was_inside:
        if inc<=0:return -1
        return 1 if inc*inc>d2 else -1 if inc*inc<d2 else 0
    if inc>=0:return 1
    return 1 if d2>inc*inc else -1 if d2<inc*inc else 0
def pair_four(cell,roots,mesh,delta,oldpoly):
    if len(roots)!=4:raise ValueError('Only four distinct roots supported offline')
    center=mesh.CenterCoor[cell];x,y=map(float,center);hx=float(mesh.hx);hy=float(mesh.hy)
    corners=np.array([[x-hx/2,y-hy/2],[x+hx/2,y-hy/2],[x+hx/2,y+hy/2],[x-hx/2,y+hy/2]])
    actual=mesh.VertexCoor[mesh.Connectivity[cell]]
    if sorted(map(tuple,corners))!=sorted(map(tuple,actual)):
        raise ValueError('Actual cell vertices differ from interpolation rectangle')
    rr=[vec(p) for p in oldpoly.exterior.coords];cc=[vec(p) for p in corners];segments=list(zip(rr[:-1],rr[1:]))
    signs=[];corner_evidence=[]
    for p in cc:
        d2=min(point_distance2(p,a,b) for a,b in segments);inc=increment(p,mesh,delta);contained=inside(p,rr)
        sign=scalar_sign(d2,contained,inc);signs.append(sign)
        corner_evidence.append(dict(point=list(map(float,p)),old_inside=contained,distance_squared=str(d2),increment=str(inc),strict_psi_sign=sign))
    wet=[i for i,s in enumerate(signs) if s==-1];dry=[i for i,s in enumerate(signs) if s==1]
    if len(wet)!=2 or len(dry)!=2 or (wet[1]-wet[0])%2!=0:
        raise ValueError('Need two opposite strictly wet corners and two opposite dry corners')
    a,b=cc[dry[0]],cc[dry[1]]
    if inside(a,rr) or inside(b,rr):raise ValueError('Separator is not outside old polygon')
    lower=min(segment_distance2(a,b,c,d) for c,d in segments)
    xx,yy,z=grid(mesh,delta)
    ii=[interval(xx,v) for v in [min(a[0],b[0]),max(a[0],b[0])]]
    jj=[interval(yy,v) for v in [min(a[1],b[1]),max(a[1],b[1])]]
    nodes=z[jj[0]:jj[1]+2,ii[0]:ii[1]+2]
    if not np.all(np.isfinite(nodes)):raise ValueError('Separator interpolation support is not finite')
    inc_lower=num(np.min(nodes))
    if lower<=0 or (inc_lower<0 and lower<=inc_lower*inc_lower):
        raise ValueError('Entire dry separator is not strictly certified')
    by_side={}
    for root in roots:
        p=vec(root);sides=[i for i in range(4) if on_segment(p,cc[i],cc[(i+1)%4])]
        if len(sides)!=1 or sides[0] in by_side:raise ValueError('Exactly one distinct interior root per side required')
        by_side[sides[0]]=np.asarray(root).copy()
    pairs=[np.array([by_side[(i-1)%4],by_side[i]]) for i in wet]
    if any(intersects(vec(p[0]),vec(p[1]),a,b) for p in pairs):
        raise ValueError('A proposed chord crosses the certified dry separator')
    all_points=[tuple(p) for pair in pairs for p in pair]
    if sorted(all_points)!=sorted(tuple(p) for p in roots):raise ValueError('Root multiplicity changed')
    return pairs,dict(cell=int(cell),wet_corners=wet,corner_evidence=corner_evidence,
        separator_points=[list(map(float,a)),list(map(float,b))],
        exact_min_separator_old_boundary_distance_squared=str(lower),
        local_bilinear_lower_bound=str(inc_lower),strict_positive_separator_proved=True,
        original_root_coordinates_and_multiplicity_preserved=True,
        paired_segments=[p.tolist() for p in pairs],
        scope='Two straight chords use the same interpolation approximation as the original chord reconstruction. The dry separator proves disconnected local wet sides, not a new EHL or Carter integration.')

def reconstruct_offline(edge_module,old,delta):
    source=inspect.getsource(edge_module.reconstruct_from_increment);tree=ast.parse(source);original=copy.deepcopy(tree);count=0;saved_body=None
    class Replace(ast.NodeTransformer):
        def visit_If(self,node):
            nonlocal count,saved_body
            if ast.unparse(node.test)=='len(roots) > 2':
                count+=1
                saved_body=copy.deepcopy(node.body)
                node.body=ast.parse('''
pairs, proof = _pair_four(cell, roots, mesh, delta, oldpoly)
_multichord_proofs.append(proof)
for pair in pairs:
    front.append(pair.reshape(4))
    front_cells.append(int(cell))
continue
''').body
                return node
            return self.generic_visit(node)
    tree=Replace().visit(tree)
    if count!=1:raise RuntimeError('Original four-root guard changed')
    restored=copy.deepcopy(tree)
    for node in ast.walk(restored):
        if isinstance(node,ast.If) and ast.unparse(node.test)=='len(roots) > 2':node.body=saved_body
    if ast.dump(restored,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise RuntimeError('Unexpected change outside the offline multichord branch')
    proofs=[];namespace=dict(edge_module.reconstruct_from_increment.__globals__)
    namespace.update(_pair_four=pair_four,_multichord_proofs=proofs)
    exec(compile(ast.fix_missing_locations(tree),'<offline-v63-multichord-only>','exec'),namespace)
    result=namespace['reconstruct_from_increment'](old,delta)
    result['diagnostics'].update(no_multiple_segments_in_cell=not bool(proofs),native_single_tip_ABI_compatible=not bool(proofs),
        multichord_proofs=proofs,only_multiroot_branch_body_extended=True,scope='Offline topology only. All root coordinates retained. Native fields/EHL deliberately not provided.')
    result['offline_effective_function_source']=ast.unparse(tree)+'\n'
    return result

