"""Equivalent indexing/caching for the component branch. No change to physical equations."""
import inspect,textwrap
from pathlib import Path
from make_branch import A,O,R,sha,write
def rewrite(fn,pairs):
    s=textwrap.dedent(inspect.getsource(fn))
    for a,b in pairs:
        assert s.count(a)==1,(fn,a)
        s=s.replace(a,b)
    ns=dict(fn.__globals__)
    exec(compile(s,"<z1965-local-"+fn.__name__+">","exec"),ns)
    return ns[fn.__name__],s
def install():
    import component_flow as flow
    import component_equations as eq
    import component_native_bridge as br
    original=flow.face_overlap;cache={}
    def overlap(a,b,axis,c):
        key=(id(a),id(b),axis,c)
        v=cache.get(key)
        if v is None:
            v=cache[key]=(a,b,original(a,b,axis,c))
        assert v[0] is a and v[1] is b
        return v[2]
    flow.face_overlap=overlap
    eq.assemble_imposed_component_block,b1=rewrite(eq.assemble_imposed_component_block,[
        ("for i in range(n):\n        for j in range(i):\n            if ids[i]==ids[j] and (flux_matrix[i,j]!=0 or flux_matrix[j,i]!=0):",
         "seen_ids={}\n    for i in range(n):\n        same=seen_ids.setdefault(int(ids[i]),[])\n        for j in same:\n            if flux_matrix[i,j]!=0 or flux_matrix[j,i]!=0:"),
        ("    parent_fixed_width=np.asarray(S@prescribed)/area","        same.append(i)\n    parent_fixed_width=np.asarray(S@prescribed)/area")])
    eq.ComponentEquationSystem.__call__,b2=rewrite(eq.ComponentEquationSystem.__call__,[
        ("A=block['matrix'].tolil();b=block['rhs'].copy()", "A=block['matrix']\n    if len(self.limited) or not A.has_canonical_format:A=A.tolil()\n    b=block['rhs'].copy()")])
    br.NativeComponentEquationBridge.__call__,b3=rewrite(br.NativeComponentEquationBridge.__call__,[
        ("representative=np.array([next(int(i) for i in ids if self.components[i].parent_cell==p) for p in physical_parent_order],int)","first={}\n    for i in ids:first.setdefault(self.components[i].parent_cell,int(i))\n    representative=np.array([first[p] for p in physical_parent_order],int)")])
    return cache,dict(assembly=b1,callback=b2,ordered_bridge=b3)
def test():
    import sys,numpy as np
    sys.path.insert(0,str(O/'code/accelerated_volume_v63'))
    import component_flow as flow,component_equations as eq,component_native_bridge as br
    from types import SimpleNamespace
    from component_interfaces import Component,polygon_area_exact
    from shapely.geometry import box
    from scipy import sparse
    def item(i,k,p):return Component(i,k,p,polygon_area_exact(p))
    comps=[item(0,0,box(-.5,-.5,.5,.5)),item(1,0,box(.5,-.5,.75,-.1)),item(1,1,box(.5,.1,.875,.5))]
    mesh=SimpleNamespace(NeiElements=np.array([[0,1,0,0],[0,1,1,1]]),CenterCoor=np.array([[0.,0.],[1.,0.]]),hx=1.,hy=1.)
    args=dict(components=comps,old_components=comps,predecessors=np.arange(3),mesh=mesh,parent_area=np.ones(2),free_nodes=np.array([0]),fixed_volumes=np.array([0.,1e-5,1.5e-5]),old_volumes=np.array([3e-4,1.e-5,1.5e-5]),leakoff=np.array([1.e-8,2.e-8,3.e-8]),source_rate=np.array([1.e-5,0.,0.]),dt=.1,free_elastic_parent=np.array([[1.e10,-1.e9]]),free_stress=np.array([25.e6]),pressure_origins=np.array([26.e6,27.e6]),mu_prime=.012,minimum_width=1.e-8,width_history=np.array([3.e-4,1e-5,1.5e-5]))
    def run(limited):
        sys=eq.ComponentEquationSystem(**args,limited_nodes=limited)
        A,b,i,j=sys(np.array([1.e-6,2.e5,3.e5]),[None,[],None,None])
        return [A.tobytes(),b.tobytes(),i[1].tobytes(),*[x.tobytes() for x in j],repr(sys.last['flow']['face_proofs']),sys.last['flow']['operator'].toarray().tobytes()]
    before=[run(q) for q in [(),(0,),(1,)]]
    cache,src=install()
    after=[run(q) for q in [(),(0,),(1,)]]
    assert before==after
    assert len(cache)==2
    # Check same-parent rejection, including a non-adjacent duplicate pair.
    M=np.zeros((3,3));M[0,2]=1
    try:eq.assemble_imposed_component_block([1,0,1],np.ones(2),[1],[1.,0.,1.],np.ones(3),np.zeros(3),np.zeros(3),.1,sparse.csr_matrix(M),np.ones((1,2)),np.zeros(1))
    except ValueError as exc:assert 'False internal hydraulic' in str(exc)
    else:raise AssertionError('False hydraulic path was not rejected')
    write(A/'algebra_validation.json',dict(passed=True,reference=sha(__file__),identical_matrices_right_hand_sides_and_face_proofs=True,sets=[[],[0],[1]],rejected_same_parent_hydraulic_edge=True,transformed_sources=src))
    print('Byte-identical test, split cell controls passed')
if __name__=='__main__':test()
