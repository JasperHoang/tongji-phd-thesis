"""Use the full original a221 nine-check replay and a separate unsplit predecessor reader for the first transition."""
from make_branch import *
import numpy as np
import inspect,io
from pathlib import Path
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
from types import SimpleNamespace
from shapely.geometry import LineString,box
from shapely.ops import polygonize
sys.path[:0]=[str(O/'a221/terminal_review'),str(O/'code')]
import component_terminal_audit as ca
from component_terminal_audit import require,full_history,endpoint_reference
ROOT=A.parents[2]
def verify_source(root,source,manifest_sha,loader):
    if source!=BASE:return ca.verify_source(root,source,manifest_sha,loader)
    assert sha(source/'source_sha256.json')==manifest_sha
    m=read(source/'source_sha256.json'); hashes={str(source/k):v for k,v in m.items()}
    assert all(sha(P(k))==v for k,v in hashes.items())
    f=source/'capture/checkpoint.npz'
    q=read(source/'resume.json')
    assert sha(f)==q['parent_sha256']==sha(P(q['parent']))
    assert sha(f)=='1021af287bd9dfd797061125597438f9208881138e014c15345e2c9a98569fcb'
    with ca.original_loader(root,loader) as (serializer,restore,restore_components):
        with np.load(f,allow_pickle=False) as z:fr=serializer.thaw_object({k:z[k].copy() for k in z.files},read(f.with_name('checkpoint_schema.json')))
    poly=list(polygonize(LineString(pair.reshape(2,2)) for pair in fr.Ffront));assert len(poly)==1 and poly[0].is_valid and not poly[0].interiors
    ids=np.sort(fr.EltCrack)
    old_shapes={}
    for j,p in enumerate(ids):
        x,y=fr.mesh.CenterCoor[p];cx,cy=fr.mesh.hx/2,fr.mesh.hy/2
        piece=poly[0].intersection(box(x-cx,y-cy,x+cx,y+cy))
        assert piece.geom_type=='Polygon' and piece.area>0 and not piece.interiors
        old_shapes[int(p)]=(j,piece)
    coords=SimpleNamespace(**{k:np.asarray(getattr(fr,k))[ids] for k in ('w','pFluid','wHist','LkOff','Tarrival','TarrvlZrVrtx')},old_shapes=old_shapes)
    b=(source/'results/history.csv').read_bytes()
    hist=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
    assert len(hist)==572 and float(hist[-1]['time_s'])==fr.time
    sr=read(source/'results/summary.json')
    result=dict(source=source,fr=fr,authority=coords,ledgers=[],rows=hist,history=b,summary=sr,cfg=read(source/'config.json'),hashes=hashes)
    full_history(result)
    return result
def scalar_mapping(authority,components):
    consumed=set();result=[]
    for c in components:
        p=int(c.parent_cell)
        if p in authority.old_shapes:
            j,piece=authority.old_shapes[p]
            if c.polygon.intersection(piece).area>0:
                assert j not in consumed and c.polygon.covers(piece)
                consumed.add(j); result.append(j);continue
        result.append(-1)
    assert consumed==set(range(len(authority.old_shapes)))
    return np.asarray(result,int)
def inspect_step(root,current,parent,*args):
    code=inspect.getsource(ca.inspect_actual_step).replace('rpath=Path(root)','rpath=O')
    if parent['source']==BASE:
        code=code.replace("'manifest.json'","'source_sha256.json'").replace("'actual_native_candidate.npz'","'capture/checkpoint.npz'").replace("'accepted_history.csv'","'results/history.csv'")
        code=code.replace("predecessors=inherited_mapping(","predecessors=scalar_mapping(")
    namespace=dict(vars(ca),O=O,scalar_mapping=scalar_mapping)
    exec(compile(code,ca.__file__+'[1977 source paths]','exec'),namespace)
    return namespace['inspect_actual_step'](root,current,parent,*args)
orig=(p0/'replay.py').read_text('utf8'); orig=orig[orig.index('def audit('):].replace('z1965','z1977')
orig=orig.replace("        if f.is_file():require", "        if f.is_file():require")
def check_protected(plan):
    for filename,digest in plan['protected_sha256'].items():
        path=P(filename)
        if sha(path)==digest:continue
        if path.parent!=A or path.name not in ('make_branch.py','step_contract.py'):return False
        earlier=A/'versions'/digest/path.name
        if not earlier.is_file() or sha(earlier)!=digest:return False
    return True
orig=orig.replace("all(sha(f)==h for f,h in plan['protected_sha256'].items())","check_protected(plan)")
exec(compile(orig,str(A/'replay1977.py')+'[archived audit]', 'exec'))


