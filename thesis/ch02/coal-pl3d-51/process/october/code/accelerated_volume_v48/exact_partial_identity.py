"""Prove partial-cell identity when its correct binary64 fill rounds to one.

The actual front and every numerical array remain unchanged. Only the original
partial-identity rejection can use an exact rational geometric certificate.
True full/empty cells, rounded-zero cells, and unproved cases still reject.
"""
import ast
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import sys
import numpy as np

EXPECTED_CONTRACT_SHA256='a636179d4cb1ed6b0dfa67eec560283c14591fbc569bc7f02c834e6f2c397076'
MESSAGE='A partial segment has empty or full cell area'


def exact_rectangle_intersection(ring, vertices):
    """Exact binary64 inputs, axis-aligned clipping, translated signed area."""
    ring=np.asarray(ring);vertices=np.asarray(vertices)
    if ring.ndim!=2 or ring.shape[1]!=2 or not np.isfinite(ring).all():
        raise ValueError('Invalid ring')
    if vertices.shape!=(4,2) or not np.isfinite(vertices).all():
        raise ValueError('Invalid cell rectangle')
    xmin,xmax=[Fraction(float(v)) for v in (vertices[:,0].min(),vertices[:,0].max())]
    ymin,ymax=[Fraction(float(v)) for v in (vertices[:,1].min(),vertices[:,1].max())]
    corners={(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)}
    if len(corners)!=4 or {tuple(Fraction(float(v)) for v in row) for row in vertices}!=corners:
        raise ValueError('Cell is not a nondegenerate axis-aligned rectangle')
    pts=[tuple(Fraction(float(v)) for v in row) for row in ring]
    if len(pts)>1 and pts[0]==pts[-1]:pts.pop()
    if len(pts)<3:raise ValueError('Degenerate ring')
    for axis,edge,lower in ((0,xmin,True),(0,xmax,False),(1,ymin,True),(1,ymax,False)):
        answer=[]
        for a,b in zip(pts,pts[1:]+pts[:1]):
            ain=a[axis]>=edge if lower else a[axis]<=edge
            bin_=b[axis]>=edge if lower else b[axis]<=edge
            if ain:answer.append(a)
            if ain!=bin_:
                t=(edge-a[axis])/(b[axis]-a[axis])
                answer.append(tuple(a[j]+t*(b[j]-a[j]) for j in (0,1)))
        pts=answer
    translated=[(x-xmin,y-ymin) for x,y in pts]
    twice=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(translated,translated[1:]+translated[:1]))
    return abs(twice)/2,(xmax-xmin)*(ymax-ymin)


def certify_partial_identity(mesh,polygon,partial,fill):
    partial=np.asarray(partial,int);fill=np.asarray(fill)
    bad=np.flatnonzero((fill[:len(partial)]<=0)|(fill[:len(partial)]>=1))
    if not len(bad):raise ValueError('Certificate requested without boundary-valued fill')
    if not polygon.is_valid or polygon.interiors:raise ValueError('Invalid polygon or holes')
    ring=np.asarray(polygon.exterior.coords)
    rows=[]
    for i in bad:
        if fill[i]!=1.0:raise ValueError('Only correctly rounded-one partial cells are supported')
        cell=int(partial[i]);vertices=mesh.VertexCoor[mesh.Connectivity[cell]]
        # Bind the rational rectangle to the exact bounds used by native GEOS.
        x,y=mesh.CenterCoor[cell]
        bounds=np.array([x-mesh.hx/2,x+mesh.hx/2,y-mesh.hy/2,y+mesh.hy/2])
        actual=np.array([vertices[:,0].min(),vertices[:,0].max(),vertices[:,1].min(),vertices[:,1].max()])
        if not np.array_equal(bounds,actual):raise ValueError('Mesh rectangle conventions differ')
        area,whole=exact_rectangle_intersection(ring,vertices)
        if whole!=Fraction(float(mesh.EltArea)):raise ValueError('Stored cell area differs from exact rectangle')
        if not 0<area<whole:raise ValueError('Exact geometry is genuinely empty or full')
        ratio=area/whole
        if float(ratio)!=float(fill[i]):raise ValueError('Stored fill is not the correctly rounded exact area fraction')
        rows.append({'cell':cell,'exact_area_rational':str(area),'exact_cell_area_rational':str(whole),
            'exact_unfilled_area_rational':str(whole-area),'unfilled_area_m2':float(whole-area),
            'correctly_rounded_fill':float(ratio),'stored_fill_unchanged':float(fill[i]),
            'exactly_partial':True,'ring_sha256':hashlib.sha256(ring.tobytes()).hexdigest(),
            'rectangle_sha256':hashlib.sha256(vertices.tobytes()).hexdigest()})
    return rows


def transform(source):
    tree=ast.parse(source);target=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and len(node.body)==1 and isinstance(node.body[0],ast.Raise):
            exc=node.body[0].exc
            if isinstance(exc,ast.Call) and exc.args and isinstance(exc.args[0],ast.Constant) and exc.args[0].value==MESSAGE:
                target.append(node)
    if len(target)!=1:raise RuntimeError('Pinned partial identity guard changed')
    node=target[0];original=node.body
    node.body=ast.parse('_v48_certify_partial_identity(mesh, poly, partial, fill)').body
    changed=ast.unparse(ast.fix_missing_locations(tree))+'\n'
    node.body=original
    if ast.dump(tree,include_attributes=False)!=ast.dump(ast.parse(source),include_attributes=False):
        raise RuntimeError('Unexpected geometry change outside exact-identity guard')
    return changed


class ExactPartialIdentity:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
    def install(self):
        self.module=sys.modules['incremental_front_contract']
        source_file=Path(self.module.__file__)
        if hashlib.sha256(source_file.read_bytes()).hexdigest()!=EXPECTED_CONTRACT_SHA256:
            raise RuntimeError('Pinned native geometry contract changed')
        self.original=self.module.derive_native_fields
        source=inspect.getsource(self.original);updated=transform(source)
        path=self.output/'effective_derive_native_fields.py';path.write_text(updated,encoding='utf-8')
        namespace=dict(self.original.__globals__)
        def guard(mesh,polygon,partial,fill):
            try:rows=certify_partial_identity(mesh,polygon,partial,fill)
            except (ValueError,ArithmeticError) as error:
                raise self.module.UnsupportedGeometry(MESSAGE+'; exact identity not proved: '+str(error)) from error
            with (self.output/'certificates.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'cells':rows,'scientific_arrays_modified':False,'PDE_accepted':False},allow_nan=False)+'\n')
        namespace['_v48_certify_partial_identity']=guard
        exec(compile(updated,str(path),'exec'),namespace)
        self.installed=namespace[self.original.__name__]
        self.module.derive_native_fields=self.installed
        (self.output/'installation.json').write_text(json.dumps({'original_contract_sha256':EXPECTED_CONTRACT_SHA256,
            'candidate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Only partial identity guard; require exact strict partial area and correctly rounded FillF=1',
            'coordinates_fill_and_masks_modified':False,'all_original_function_calls_preserved':True,
            'formal_authorized':False},indent=2),encoding='utf-8')
        return self
    def uninstall(self):
        assert self.module.derive_native_fields is self.installed
        self.module.derive_native_fields=self.original
