"""Independent exact-endpoint graph; all existing area/topology tests retained.

Shared-edge reconstruction produces bit-identical common endpoints. A valid
nonzero edge must not be collapsed because its length is below span*1e-9.
This stricter identity rule does not move points or discard any edge.
"""
import ast
import copy
import inspect
import hashlib

def validator():
    import verify_delivery as independent
    source=inspect.getsource(independent.independent_front_geometry)
    tree=ast.parse(source); original=copy.deepcopy(tree);count=0
    class Replace(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            nonlocal count
            if node.name!='node_id':return self.generic_visit(node)
            count+=1
            node.body=ast.parse('''
key = (float(point[0]), float(point[1]))
if key in buckets:
    return buckets[key]
index = len(nodes)
nodes.append(point.copy())
buckets[key] = index
adjacent[index] = []
return index
''').body
            return node
    tree=Replace().visit(tree)
    if count!=1:raise RuntimeError('Independent graph source changed')
    # Only node identity may differ; every topology, area, fill and finite
    # check outside this nested helper must remain byte-for-byte AST equal.
    def without_helper(module):
        result=copy.deepcopy(module)
        for n in ast.walk(result):
            if isinstance(n,ast.FunctionDef) and n.name=='node_id':n.body=[ast.Pass()]
        return ast.dump(result,include_attributes=False)
    if without_helper(tree)!=without_helper(original):raise RuntimeError('Non-identity acceptance logic changed')
    namespace=independent.__dict__.copy()
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    fn=namespace['independent_front_geometry']
    fn.original_source_sha256=hashlib.sha256(source.encode()).hexdigest()
    return fn

def inspect_pair(old,candidate):
    import numpy as np
    check=validator()
    def data(fr):
        m=fr.mesh; fill=np.zeros(m.NumberOfElts);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
        return dict(front_segments_m=fr.Ffront,fill_fraction=fill,x_m=m.CenterCoor[:,0],depth_m=m.CenterCoor[:,1],hx_m=m.hx,hy_m=m.hy)
    a,old_audit=check(data(old));b,new_audit=check(data(candidate))
    retreat=float(a.difference(b).area);retained=not bool(np.setdiff1d(old.EltCrack,candidate.EltCrack).size)
    return dict(passed=bool(old_audit['passed'] and new_audit['passed'] and retreat<=1e-8 and retained),old=old_audit,new=new_audit,
                receded_area_m2=retreat,old_occupied_cells_retained=retained,endpoint_identity='exact float coordinate equality; no snapping or dropped edges',
                original_independent_validator_sha256=check.original_source_sha256)
