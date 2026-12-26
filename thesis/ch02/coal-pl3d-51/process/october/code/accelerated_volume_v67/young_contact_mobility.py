"""Current-iterate free-cell mobility with the original contact lower bound.

The bound is min(wHist, wc) as in the original young/mature contact equations.
Only the mobility scratch field is extended for inadmissible iterative guesses.
Stale below-wc history does not clamp a subsequently reopened unknown.
Returned widths/pressures, active/tip fields and every acceptance check remain.
This is a discrete consistency correction, not a bitwise-equivalent speedup.
"""
import ast
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import numpy as np


def consistent_young_width(mobility,sol,free,old,mat,fluid,sim,boundary):
    if (boundary is not None or fluid.rheology!='Newtonian' or fluid.turbulence
        or fluid.compressibility!=0 or sim.gravity or not sim.solveDeltaP
        or not sim.solveSparse or sim.solve_monolithic or sim.EHL_iter_lin_solve):
        raise ValueError('Only declared direct incompressible Newtonian deltaP configuration supported')
    free=np.asarray(free,int)
    history=np.asarray(old.wHist)[free]
    if not np.isfinite(history).all() or (history<0).any() or not np.isfinite(mat.wc) or mat.wc<=0:
        raise ValueError('Invalid historical contact bound')
    raw=old.w[free]+np.asarray(sol)[:len(free)]
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite free-cell mobility trial')
    # Use the same lower bound as the original contact equations. This changes
    # iteration-path-dependent mobility, not any returned width or pressure.
    lower=np.minimum(history,mat.wc)
    mobility[free]=np.maximum(raw,lower)
    return mobility


def transform(source):
    tree=ast.parse(source)
    fn=tree.body[0]
    expected='wNplusOne[to_solve[below_wc]] = mat_prop.wc'
    sites=[(i,n) for i,n in enumerate(fn.body) if ast.unparse(n)==expected]
    if len(sites)!=1:raise RuntimeError('Pinned native mobility clamp changed')
    i,_=sites[0]
    extra=ast.parse('wNplusOne = _young_contact_mobility(wNplusOne, solk, to_solve, frac, mat_prop, fluid_prop, sim_prop, Boundary)').body[0]
    fn.body.insert(i+1,extra)
    transformed=ast.unparse(ast.fix_missing_locations(tree))+'\n'
    fn.body.remove(extra)
    if ast.dump(tree,include_attributes=False)!=ast.dump(ast.parse(source),include_attributes=False):
        raise RuntimeError('Unexpected native equation modification')
    return transformed


class YoungContactMobility:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
    def install(self):
        self.owner=importlib.import_module('pyfrac.systems.sol_sys_EHL')
        self.name='MakeEquationSystem_ViscousFluid_pressure_substituted_deltaP_sparse'
        self.original=getattr(self.owner,self.name)
        source=inspect.getsource(self.original);updated=transform(source)
        path=self.output/'effective_direct_assembly.py';path.write_text(updated,encoding='utf-8')
        namespace=dict(self.original.__globals__)
        assert '_young_contact_mobility' not in namespace
        namespace['_young_contact_mobility']=consistent_young_width
        exec(compile(updated,str(path),'exec'),namespace)
        self.installed=namespace[self.name]
        setattr(self.owner,self.name,self.installed)
        (self.output/'installation.json').write_text(json.dumps({
            'native_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'candidate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'All free cells use max(current unknown, min(wHist,wc)); active and imposed-tip widths unchanged',
            'accepted_state_clipping':False,'pressure_clipping':False,'acceptance_relaxed':False,
            'free_mobility':'max(current nonlinear unknown, original contact lower bound); no stale flag dependence',
            'production_authorized':False},indent=2),encoding='utf-8')
        return self
    def uninstall(self):
        assert getattr(self.owner,self.name) is self.installed
        setattr(self.owner,self.name,self.original)
