"""Exact local face certificates for falsely full wet faces near a true cut.

Production inputs/area are unchanged. A face is considered only if the original
kernel returned one and an actual front-segment bounding box overlaps it.
Exact rational intersections and ray parity must then prove a strictly partial
face. Both active cells sharing that physical edge receive the same rounded
length. Each call binds the complete old OR new front and mesh, never time/id.
"""
from collections import OrderedDict
from fractions import Fraction as F
import hashlib,json
from pathlib import Path
import numpy as np


def exact_face(ring,points):
    """Exact face fraction; points and ring are exact binary64 rational values."""
    a,b=[tuple(F(float(v)) for v in p) for p in points]
    if a[0]==b[0]:axis=0
    elif a[1]==b[1]:axis=1
    else:raise ValueError('Only axis-aligned physical faces supported')
    other=1-axis;fixed=a[axis];lo=min(a[other],b[other]);hi=max(a[other],b[other])
    if lo==hi:raise ValueError('Degenerate physical face')
    cuts={lo,hi}
    for p,q in zip(ring,ring[1:]+ring[:1]):
        change=q[axis]-p[axis]
        if change:
            t=(fixed-p[axis])/change
            if 0<=t<=1:
                v=p[other]+t*(q[other]-p[other])
                if lo<v<hi:cuts.add(v)
        elif p[axis]==fixed:
            for v in (p[other],q[other]):
                if lo<v<hi:cuts.add(v)
    if len(cuts)==2:return None
    def covered(point):
        inside=False
        for p,q in zip(ring,ring[1:]+ring[:1]):
            cross=(point[0]-p[0])*(q[1]-p[1])-(point[1]-p[1])*(q[0]-p[0])
            if cross==0 and min(p[0],q[0])<=point[0]<=max(p[0],q[0]) and min(p[1],q[1])<=point[1]<=max(p[1],q[1]):return True
            if (p[1]>point[1])!=(q[1]>point[1]):
                x=p[0]+(point[1]-p[1])*(q[0]-p[0])/(q[1]-p[1])
                if x>point[0]:inside=not inside
        return inside
    cuts=sorted(cuts);length=F(0)
    for low,high in zip(cuts[:-1],cuts[1:]):
        mid=(low+high)/2;point=(fixed,mid) if axis==0 else (mid,fixed)
        if covered(point):length+=high-low
    return length/(hi-lo)


def input_key(front,mesh,ids,faces):
    arrays=[front,ids,mesh.CenterCoor,mesh.VertexCoor,mesh.Connectivityedgesnodes,
        mesh.Connectivityelemedges,mesh.NeiElements,faces]
    return (tuple((np.asarray(x).dtype.str,np.asarray(x).shape,np.asarray(x).tobytes()) for x in arrays),
        float(mesh.hx),float(mesh.hy),int(mesh.NumberOfElts))


def key_hash(key):
    h=hashlib.sha256()
    for dtype,shape,raw in key[0]:h.update(repr((dtype,shape)).encode());h.update(raw)
    h.update(repr(key[1:]).encode());return h.hexdigest()


def certificates(front,mesh,ids,faces):
    ids=np.asarray(ids,int)
    if len(np.unique(ids))!=len(ids):raise ValueError('Repeated active cell ids')
    if faces.shape!=(mesh.NumberOfElts,4) or not np.isfinite(faces).all():raise ValueError('Invalid original face measures')
    conn=np.asarray(mesh.Connectivityelemedges)[ids]
    pts=np.asarray(mesh.VertexCoor)[np.asarray(mesh.Connectivityedgesnodes)[conn]]
    centers=np.asarray(mesh.CenterCoor)[ids]
    expected=[centers[:,0]-mesh.hx/2,centers[:,0]+mesh.hx/2,centers[:,1]-mesh.hy/2,centers[:,1]+mesh.hy/2]
    side=np.full(conn.shape,-1,int)
    for axis,bounds,index in [(0,expected[0],0),(0,expected[1],1),(1,expected[2],2),(1,expected[3],3)]:
        match=(pts[:,:,0,axis]==bounds[:,None])&(pts[:,:,1,axis]==bounds[:,None])
        if np.any((side>=0)&match):raise ValueError('Degenerate or multiply classified mesh face')
        side[match]=index
    if np.any(side<0) or not np.all(np.sort(side,axis=1)==np.arange(4)):
        raise ValueError('Mesh physical edge convention differs')
    is_full=faces[ids[:,None],side]==1.
    candidates=np.unique(conn[is_full])
    if not len(candidates):return []
    ep=np.asarray(mesh.VertexCoor)[np.asarray(mesh.Connectivityedgesnodes)[candidates]]
    elo,ehi=ep.min(axis=1),ep.max(axis=1)
    segments=np.asarray(front).reshape(-1,2,2)
    overlapping=np.zeros(len(candidates),bool)
    # Inclusive comparisons of original endpoints cannot discard an actual
    # segment/face intersection; this is a work filter, not a geometric epsilon.
    for segment in segments:
        slo,shi=segment.min(axis=0),segment.max(axis=0)
        overlapping|=np.all(elo<=shi,axis=1)&np.all(ehi>=slo,axis=1)
    candidates=candidates[overlapping];ep=ep[overlapping]
    if not len(candidates):return []
    # Obtain the same valid simple ring used by original measures.
    from shapely.geometry import LineString
    from shapely.ops import polygonize
    polys=list(polygonize([LineString(s) for s in segments]))
    if len(polys)!=1 or not polys[0].is_valid or polys[0].interiors:raise ValueError('One valid simple ring required')
    ring=[tuple(F(float(v)) for v in p) for p in np.asarray(polys[0].exterior.coords)[:-1]]
    proofs=[]
    for eid,points in zip(candidates,ep):
        ratio=exact_face(ring,points)
        if ratio is None or float(ratio)==1.:continue
        if not 0<ratio<1:raise ValueError('Unexpected fully dry face with original full-wet claim')
        hits=np.argwhere(conn==eid)
        if not 1<=len(hits)<=2:raise ValueError('Physical face must have one or two active sides')
        entries=[{'cell':int(ids[i]),'face_index':int(side[i,j]),'original_fraction':float(faces[ids[i],side[i,j]])} for i,j in hits]
        if len(entries)==2:
            a,b=entries
            if (a['face_index']^1)!=b['face_index'] or mesh.NeiElements[a['cell'],a['face_index']]!=b['cell'] or mesh.NeiElements[b['cell'],b['face_index']]!=a['cell']:
                raise ValueError('Shared face and native neighbor graph disagree')
        proofs.append({'edge':int(eid),'points':points.tolist(),'exact_wet_fraction':str(ratio),
            'correctly_rounded_fraction':float(ratio),'strictly_partial':True,'active_sides':entries,
            'all_active_shared_sides_bound':True})
    return proofs


class ExactWetFaces:
    def __init__(self,module,output,max_entries=2,max_key_bytes=16*1024*1024):
        self.module=module;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.max_entries=max_entries;self.max_key_bytes=max_key_bytes;self.cache=OrderedDict();self.hits=0;self.misses=0
        self.key_bytes=0;self.peak_key_bytes=0
    def install(self):
        self.original=self.module.measures
        owner=self
        def measures(front,mesh,ids):
            fraction,faces=owner.original(front,mesh,ids)
            key=input_key(front,mesh,ids,faces)
            if key in owner.cache:
                proofs=owner.cache.pop(key);owner.cache[key]=proofs;owner.hits+=1
            else:
                proofs=certificates(front,mesh,ids,faces);owner.misses+=1
                size=sum(len(raw) for dtype,shape,raw in key[0])
                if size<=owner.max_key_bytes:
                    owner.cache[key]=proofs;owner.key_bytes+=size
                    while len(owner.cache)>owner.max_entries or owner.key_bytes>owner.max_key_bytes:
                        removed,_=owner.cache.popitem(last=False)
                        owner.key_bytes-=sum(len(raw) for dtype,shape,raw in removed[0])
                    owner.peak_key_bytes=max(owner.peak_key_bytes,owner.key_bytes)
                with (owner.output/'certificates.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps({'input_sha256':key_hash(key),'full_front_shape':list(np.asarray(front).shape),
                        'mesh_number_of_cells':int(mesh.NumberOfElts),'ids_count':len(ids),'faces':proofs,
                        'context':'Complete provided front independently evaluated; applies equally to old and new before midpoint averaging',
                        'front_and_area_modified':False,'PDE_accepted':False},allow_nan=False)+'\n')
            corrected=faces.copy()
            for proof in proofs:
                for entry in proof['active_sides']:
                    corrected[entry['cell'],entry['face_index']]=proof['correctly_rounded_fraction']
            return fraction,corrected
        self.installed=measures;self.module.measures=measures
        (self.output/'installation.json').write_text(json.dumps({'candidate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_measures_source_sha256':hashlib.sha256(Path(self.module.__file__).read_bytes()).hexdigest(),
            'complete_value_key_not_time_or_identity':True,'max_entries':self.max_entries,'max_key_payload_bytes':self.max_key_bytes,
            'shared_physical_faces_updated_on_all_active_sides':True,'pressure_or_width_changed':False,
            'acceptance_changed':False,'formal_authorized':False},indent=2),encoding='utf-8')
        return self
    def uninstall(self):
        assert self.module.measures is self.installed
        self.module.measures=self.original;self.cache.clear();self.key_bytes=0
