"""Offline common-field diagnostics for a strictly newborn triangular component.

No installation or acceptance API. The affine old/new signed-distance fields
are used only after an exact nearest-feature certificate over the full triangle.
Their time interpolation is an explicit numerical extension, not a claim that
the original solver reconstructs this intermediate trajectory.
"""
from fractions import Fraction as F
import hashlib
import numpy as np
from numpy.polynomial.legendre import leggauss
from shapely.geometry import Polygon
from offline_multichord import vec, sub, dot, cross, inside, intersects


def _mid(a, b):
    return tuple((x+y)/2 for x,y in zip(a,b))


def validate_simple_ccw_ring(ring):
    rr=np.asarray(ring)
    if rr.ndim!=2 or rr.shape[1]!=2 or len(rr)<4 or not np.all(np.isfinite(rr)) or not np.array_equal(rr[0],rr[-1]):
        raise ValueError('Finite closed ring required')
    r=[vec(p) for p in rr]
    area2=sum(cross(a,b) for a,b in zip(r[:-1],r[1:]))
    if area2<=0 or any(a==b for a,b in zip(r[:-1],r[1:])) or not Polygon(rr).is_valid:
        raise ValueError('Simple counterclockwise nonzero ring required')


def _squared_line(p, a, b):
    e=sub(b,a)
    return cross(e,sub(p,a))**2/dot(e,e)


def _projection(p, a, b):
    e=sub(b,a)
    return dot(sub(p,a),e)/dot(e,e)


def _bernstein_nonnegative(fn, triangle):
    """Sufficient exact quadratic nonnegativity, no floating tolerance."""
    f=[fn(p) for p in triangle]
    if min(f)<0:
        return False
    for i,j in ((0,1),(1,2),(2,0)):
        if 2*fn(_mid(triangle[i],triangle[j]))-(f[i]+f[j])/2<0:
            return False
    return True


def certify_nearest_segment(ring, triangle, candidate, max_depth=6):
    """Prove a segment's distance is globally nearest throughout a triangle.

    All inputs are exact rational interpretations of the actual binary64
    vertices. Each competitor's line distance is a lower bound on its segment
    distance; outside its projection range the endpoint distance is exact.
    Recursive Bernstein bounds are sufficient only: unresolved cases reject.
    """
    rr=[vec(p) for p in np.asarray(ring)]
    tt=tuple(vec(p) for p in np.asarray(triangle))
    if len(tt)!=3 or rr[0]!=rr[-1] or cross(sub(tt[1],tt[0]),sub(tt[2],tt[0]))==0:
        raise ValueError('Closed ring and nonzero triangle required')
    segments=list(zip(rr[:-1],rr[1:]))
    candidate=int(candidate)
    if not 0<=candidate<len(segments):
        raise ValueError('Bad nearest-feature index')
    a,b=segments[candidate]
    if a==b or any(not F(0)<=_projection(p,a,b)<=F(1) for p in tt):
        raise ValueError('Candidate support line is not its segment over triangle')
    def visit(tri,c,d,depth):
        if c==d:
            raise ValueError('Zero front segment')
        proj=[_projection(p,c,d) for p in tri]
        if max(proj)<=0:
            fn=lambda p: dot(sub(p,c),sub(p,c))-_squared_line(p,a,b)
        elif min(proj)>=1:
            fn=lambda p: dot(sub(p,d),sub(p,d))-_squared_line(p,a,b)
        else:
            fn=lambda p: _squared_line(p,c,d)-_squared_line(p,a,b)
        if _bernstein_nonnegative(fn,tri):
            return 1
        if depth==max_depth:
            raise ValueError('Nearest feature not certified over complete triangle')
        x,y,z=tri;xy=_mid(x,y);yz=_mid(y,z);zx=_mid(z,x)
        return sum(visit(t,c,d,depth+1) for t in ((x,xy,zx),(xy,y,yz),(zx,yz,z),(xy,yz,zx)))
    leaves=0
    for i,(c,d) in enumerate(segments):
        if i!=candidate:
            leaves+=visit(tt,c,d,0)
    return dict(candidate_index=candidate,competing_segments=len(segments)-1,
                exact_bernstein_leaves=leaves,whole_triangle_proved=True,
                method='Exact binary64-rational quadratic Bernstein lower bounds',
                ring_sha256=hashlib.sha256(np.asarray(ring).tobytes()).hexdigest(),
                triangle_sha256=hashlib.sha256(np.asarray(triangle).tobytes()).hexdigest())


class NewbornAffineMotion:
    """One shared phi(x,s)=(1-s)*d_old(x)+s*d_new(x), strictly newborn.

    triangle ordering: zero corner, first new chord end, second new chord end.
    Signed planes have unit outward normals. State contains relative ages to
    avoid subtracting nearly equal large absolute timestamps during integration.
    """
    def __init__(self, triangle, old_segment, new_segment, dt):
        self.triangle=np.array(triangle,dtype=float,copy=True)
        self.old_segment=np.array(old_segment,dtype=float,copy=True)
        self.new_segment=np.array(new_segment,dtype=float,copy=True)
        self.dt=float(dt)
        if self.triangle.shape!=(3,2) or self.old_segment.shape!=(2,2) or self.new_segment.shape!=(2,2):
            raise ValueError('Triangle/segment shape mismatch')
        if not all(np.all(np.isfinite(x)) for x in (self.triangle,self.old_segment,self.new_segment)) or not np.isfinite(self.dt) or self.dt<=0:
            raise ValueError('Finite geometry and positive dt required')
        self.normals=[]
        for segment in (self.old_segment,self.new_segment):
            e=segment[1]-segment[0];length=np.linalg.norm(e)
            if length<=0:
                raise ValueError('Zero segment')
            self.normals.append(np.array([e[1],-e[0]])/length)
        self.n0,self.n1=self.normals
        self.l=-float((self.triangle[0]-self.new_segment[0])@self.n1)
        self.area=abs(float(np.cross(self.triangle[1]-self.triangle[0],self.triangle[2]-self.triangle[0])))/2
        # Exact orientation, not a tolerance or a displaced front.
        aa,bb=map(vec,self.old_segment)
        if any(cross(sub(bb,aa),sub(vec(p),aa))>=0 for p in self.triangle):
            raise ValueError('Entire component must be strictly dry in old state')
        if not self.l>0 or not self.area>0:
            raise ValueError('Positive newborn triangle required')
        if set(map(tuple,self.triangle[1:]))!=set(map(tuple,self.new_segment)):
            raise ValueError('Triangle must use the unchanged actual new chord')
        self.old_vertex_distance=(self.triangle-self.old_segment[0])@self.n0
        if np.any(self.old_vertex_distance<=0):
            raise ValueError('Old signed distances must be positive')
        self.front_speeds=self.old_vertex_distance[1:]/self.dt

    def at(self, q, s):
        """Duffy coordinates: q=0 new chord; q=1 zero corner; 0<=s<=1."""
        q=np.asarray(q,float);s=np.asarray(s,float)
        if np.any(~np.isfinite(q)) or np.any(~np.isfinite(s)) or np.any((q<0)|(q>1)|(s<0)|(s>1)):
            raise ValueError('Coordinates outside triangle')
        r=1-q*q
        points=(q*q)[...,None]*self.triangle[0]+r[...,None]*((1-s)[...,None]*self.triangle[1]+s[...,None]*self.triangle[2])
        # Use barycentric exact affine definition to avoid cancellation at front.
        d0=q*q*self.old_vertex_distance[0]+r*((1-s)*self.old_vertex_distance[1]+s*self.old_vertex_distance[2])
        d1=-self.l*q*q
        speed_to_wet=(d0-d1)/self.dt
        age=self.dt*(-d1)/(d0-d1)
        arrival_fraction=d0/(d0-d1)
        projection=points+(-d1)[...,None]*self.n1
        v_now=((projection-self.old_segment[0])@self.n0)/self.dt
        jacobian=4*self.area*q*r
        return dict(points=points,d0=d0,d1=d1,age=age,
                    arrival_fraction=arrival_fraction,
                    secant_at_point=speed_to_wet,normal_speed_at_projected_front=v_now,
                    jacobian=jacobian)

    def integrate(self, density, order=16):
        """Bounded offline quadrature, not an acceptance tolerance."""
        if not isinstance(order,int) or order<2 or order>128:
            raise ValueError('Order must be 2..128')
        xx,ww=leggauss(order);xx=(xx+1)/2;ww=ww/2
        q,s=np.meshgrid(xx,xx,indexing='ij');fields=self.at(q,s)
        values=np.asarray(density(fields),float)
        if values.shape!=q.shape or not np.all(np.isfinite(values)):
            raise ValueError('Density must return finite quadrature values')
        return float(np.sum(values*fields['jacobian']*ww[:,None]*ww[None,:]))

    def carter_potential(self, Cprime, order=16):
        if not np.isfinite(Cprime) or Cprime<0:
            raise ValueError('Finite nonnegative Carter coefficient required')
        return 2*float(Cprime)*self.integrate(lambda f:np.sqrt(f['age']),order)


def preserve_native_constant_branch(kernel, *args, **kwargs):
    """Explicit unmodified-kernel delegation; no quadrature replacement."""
    return kernel(*args, **kwargs)


def certify_strictly_old_dry(ring, triangle):
    rr=[vec(p) for p in np.asarray(ring)]
    tt=[vec(p) for p in np.asarray(triangle)]
    if rr[0]!=rr[-1] or len(tt)!=3:
        raise ValueError('Closed polygon and triangle required')
    if any(inside(p,rr) for p in tt):
        raise ValueError('Newborn overlaps old wet interior')
    tr=tt+[tt[0]]
    if inside(rr[0],tr):
        raise ValueError('Old ring enclosed in triangle')
    for a,b in zip(rr[:-1],rr[1:]):
        if any(intersects(a,b,c,d) for c,d in zip(tr[:-1],tr[1:])):
            raise ValueError('Old front intersects newborn triangle')
    return dict(whole_triangle_strictly_dry=True,
                method='Exact binary64-rational polygon parity and all edge intersections',
                ring_sha256=hashlib.sha256(np.asarray(ring).tobytes()).hexdigest(),
                triangle_sha256=hashlib.sha256(np.asarray(triangle).tobytes()).hexdigest())


def unsigned_boundary_distance(points, ring):
    """Full segment minimum; preserve all feature switches and both endpoints."""
    points=np.asarray(points,float);rr=np.asarray(ring,float)
    if points.shape[-1]!=2 or rr.ndim!=2 or rr.shape[1]!=2 or not np.array_equal(rr[0],rr[-1]):
        raise ValueError('Bad distance input')
    shape=points.shape[:-1];pp=points.reshape(-1,2)
    if not np.all(np.isfinite(pp)) or not np.all(np.isfinite(rr)):
        raise ValueError('Finite distance inputs required')
    best=np.full(len(pp),np.inf);feature=np.full(len(pp),-1,dtype=int)
    parameters=np.zeros(len(pp))
    for i,(a,b) in enumerate(zip(rr[:-1],rr[1:])):
        e=b-a;den=float(e@e)
        if den<=0:
            raise ValueError('Zero front segment')
        u=np.clip(((pp-a)@e)/den,0,1)
        displacement=(pp-a)-u[:,None]*e
        d2=np.sum(displacement*displacement,axis=1)
        mask=d2<best;best[mask]=d2[mask];feature[mask]=i;parameters[mask]=u[mask]
    return np.sqrt(best).reshape(shape),feature.reshape(shape),parameters.reshape(shape)


class NewbornSDFMotion(NewbornAffineMotion):
    """True old SDF, certified new local SDF, one interpolated time field.

    Old nearest features can switch. No extrapolated old support plane is used.
    This remains a proposed time interpolation requiring physical review.
    """
    def __init__(self,triangle,old_ring,new_ring,new_segment,dt):
        self.triangle=np.array(triangle,dtype=float,copy=True)
        self.old_ring=np.array(old_ring,dtype=float,copy=True)
        self.new_ring=np.array(new_ring,dtype=float,copy=True)
        self.new_segment=np.array(new_segment,dtype=float,copy=True)
        self.dt=float(dt)
        if self.triangle.shape!=(3,2) or self.new_segment.shape!=(2,2) or not np.isfinite(self.dt) or self.dt<=0:
            raise ValueError('Finite positive step and triangle required')
        if not all(np.all(np.isfinite(a)) for a in (self.triangle,self.old_ring,self.new_ring,self.new_segment)):
            raise ValueError('Nonfinite geometry')
        validate_simple_ccw_ring(self.old_ring)
        validate_simple_ccw_ring(self.new_ring)
        if not inside(vec(self.triangle[0]),[vec(p) for p in self.new_ring]):
            raise ValueError('Zero corner must lie strictly inside actual new wet polygon')
        if set(map(tuple,self.triangle[1:]))!=set(map(tuple,self.new_segment)):
            raise ValueError('Unchanged actual chord endpoints required')
        matches=[i for i,(a,b) in enumerate(zip(self.new_ring[:-1],self.new_ring[1:]))
                 if np.array_equal(np.array([a,b]),self.new_segment)]
        if len(matches)!=1:
            raise ValueError('Oriented new chord is not unique in actual ring')
        self.old_dry_proof=certify_strictly_old_dry(self.old_ring,self.triangle)
        self.new_nearest_proof=certify_nearest_segment(self.new_ring,self.triangle,matches[0])
        e=self.new_segment[1]-self.new_segment[0]
        self.n1=np.array([e[1],-e[0]])/np.linalg.norm(e)
        self.l=-float((self.triangle[0]-self.new_segment[0])@self.n1)
        self.area=abs(float(np.cross(self.triangle[1]-self.triangle[0],self.triangle[2]-self.triangle[0])))/2
        if self.l<=0 or self.area<=0:
            raise ValueError('Positive inward newborn region required')
        self.front_speeds=unsigned_boundary_distance(self.triangle[1:],self.old_ring)[0]/self.dt
        self.old_ring_relative=self.old_ring-self.triangle[0]
        self.triangle_relative=self.triangle-self.triangle[0]

    def at(self,q,s):
        q=np.asarray(q,float);s=np.asarray(s,float)
        if np.any(~np.isfinite(q)) or np.any(~np.isfinite(s)) or np.any((q<0)|(q>1)|(s<0)|(s>1)):
            raise ValueError('Coordinates outside triangle')
        r=1-q*q
        relative=r[...,None]*((1-s)[...,None]*self.triangle_relative[1]+s[...,None]*self.triangle_relative[2])
        points=self.triangle[0]+relative
        d0,features,parameters=unsigned_boundary_distance(relative,self.old_ring_relative)
        d1=-self.l*q*q
        if np.any(d0<=0):
            raise ValueError('Nonpositive old dry distance')
        age=self.dt*(-d1)/(d0-d1)
        projection=relative+(-d1)[...,None]*self.n1
        front_distance,front_features,_=unsigned_boundary_distance(projection,self.old_ring_relative)
        return dict(points=points,d0=d0,d1=d1,age=age,arrival_fraction=d0/(d0-d1),
                    secant_at_point=(d0-d1)/self.dt,
                    normal_speed_at_projected_front=front_distance/self.dt,
                    old_feature=features,old_projection_parameter=parameters,
                    projected_front_old_feature=front_features,
                    jacobian=4*self.area*q*r)
