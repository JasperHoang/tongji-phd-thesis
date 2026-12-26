"""Review-only bridge to the original EHL contact and pressure-supply loops.

Supplies a native equation callback and a coordinate-only old-state view. No
solver is run and no global/native function is installed by this module.
The complete physical original state stays outside this temporary index view.
"""
from types import SimpleNamespace
import copy
import numpy as np
from scipy import sparse
from component_elasticity import ImposedComponentElasticity
from component_equations import ComponentEquationSystem


def validate_mode(sim,fluid,boundary):
    if (boundary is not None or fluid.rheology!='Newtonian' or fluid.turbulence or fluid.compressibility!=0
            or sim.gravity or not sim.solveDeltaP or not sim.solveSparse or sim.solve_monolithic
            or sim.EHL_iter_lin_solve or sim.modelInjLine or not sim.useBlockToeplizCompression):
        raise ValueError('Only reviewed direct incompressible Newtonian deltaP, no injection line/gravity/boundary')


def source_coordinate_view(old,parent_ids,previous_rows,physical_C,mat):
    """Map a full old source to EHL coordinates, not to a new physical state.

    Each previous component is assigned once. A newborn has zero past storage
    and an explicitly nonphysical zero pressure-coordinate origin, never an
    accepted old pressure. Original source arrays are not modified.
    """
    parents=np.asarray(parent_ids,int);n=len(parents)
    if len(previous_rows)!=n or np.any((parents<0)|(parents>=old.mesh.NumberOfElts)):raise ValueError('Incomplete old component mapping')
    area=float(old.mesh.EltArea)
    if not np.isfinite(area) or area<=0:raise ValueError('Original rectangular area required')
    fields={k:np.zeros(n) for k in ('w','wHist','pFluid','LkOff')};arrival=np.full(n,np.nan);channel_arrival=np.full(n,np.nan)
    closed=[];occupied=[];pressure_defined=np.zeros(n,dtype=bool);seen=set()
    for i,(p,row) in enumerate(zip(parents,previous_rows)):
        if int(row['parent_cell'])!=p:raise ValueError('Wrong parent history')
        key=(int(p),row.get('prior_component_index'))
        exists=bool(row['prior_component_exists'])
        if exists:
            if key in seen:raise ValueError('One past component copied to multiple descendants')
            seen.add(key);occupied.append(i);pressure_defined[i]=True
            if row['old_pressure_pa'] is None:raise ValueError('An existing component lost its physical old pressure')
        elif any(row[k]!=0 for k in ('old_volume_m3','width_history_whole_parent_average_m','old_last_leakoff_m3')) or row['old_pressure_pa'] is not None:
            raise ValueError('Newborn has invented old storage/history/pressure')
        fields['w'][i]=row['old_volume_m3']/area;fields['wHist'][i]=row['width_history_whole_parent_average_m'];fields['LkOff'][i]=row['old_last_leakoff_m3']
        fields['pFluid'][i]=row['old_pressure_pa'] if exists else 0.
        if exists:arrival[i]=row['zero_arrival_s']
        if row.get('source_channel_mean_arrival_s') is not None:channel_arrival[i]=row['source_channel_mean_arrival_s']
        if row['old_closed']:closed.append(i)
    if np.setdiff1d(np.asarray(old.EltCrack,int),parents).size or np.setdiff1d(np.flatnonzero(old.w>0),parents).size:
        raise ValueError('An occupied original parent was lost')
    for parent in np.unique(parents):
        selected=np.flatnonzero(parents==parent)
        if np.count_nonzero(pressure_defined[selected])>1:
            raise ValueError('Previously split source requires an audited authoritative component checkpoint; scalar parent history is insufficient')
        if np.sum(fields['w'][selected])!=float(old.w[parent]) or np.sum(fields['LkOff'][selected])!=float(old.LkOff[parent]):
            raise ValueError('Source component migration changed old storage or last leakoff')
        existing=selected[pressure_defined[selected]]
        if len(existing):
            i=int(existing[0])
            if fields['pFluid'][i]!=old.pFluid[parent] or fields['wHist'][i]!=old.wHist[parent]:
                raise ValueError('Source pressure/history changed during component migration')
    view=SimpleNamespace(**fields,time=float(old.time),LkOffTotal=copy.deepcopy(old.LkOffTotal),
        TarrvlZrVrtx=arrival,Tarrival=channel_arrival,closed=np.asarray(closed,int),EltCrack=np.asarray(occupied,int),
        mesh=SimpleNamespace(EltArea=area,NumberOfElts=n,hx=float(old.mesh.hx),hy=float(old.mesh.hy)),
        physical_old_pressure_defined=pressure_defined,
        scope='Internal EHL coordinates only; no accepted physical state or mesh; newborn zero p is unknown-coordinate origin')
    mapped_material=copy.copy(mat)
    for name in ('SigmaO','Kprime','Cprime'):
        value=np.asarray(getattr(mat,name))
        setattr(mapped_material,name,value[parents].copy())
    return view,mapped_material,ImposedComponentElasticity(physical_C,parents)


class NativeComponentEquationBridge:
    """The exact original args tuple can bind into the component equations.

    The original EHL loop chooses free/contact/imposed sets. PressureSupply
    retains its original release/cycle/bound/48-iteration logic. This callback
    sets the actual F/guess context it requires and retains all component data.
    """
    def __init__(self,components,old_components,predecessors,physical_mesh,supply):
        self.components=components;self.old_components=old_components;self.predecessors=np.asarray(predecessors,int)
        self.mesh=physical_mesh;self.supply=supply;self.last=None

    def __call__(self,solk,interItr,*args,return_w=False,dtype=np.float64):
        if len(args)!=18:raise ValueError('Pinned native EHL argument schema changed')
        ids,free,tips,imposed,contact_width,old,fluid,mat,sim,dt,Q,C,boundary,in_crack,Lk,active,neighbors,unused_edges=args
        validate_mode(sim,fluid,boundary)
        ids=np.asarray(ids,int);free=np.asarray(free,int);tips=np.asarray(tips,int);active=np.asarray(active,int)
        if not np.array_equal(ids,np.r_[free,active,tips]) or len(np.unique(ids))!=len(ids):raise ValueError('Native free/contact/imposed ordering changed')
        if len(ids)!=len(self.components) or set(ids.tolist())!=set(range(len(self.components))):raise ValueError('All component equations required')
        C.reject_split_contact(active)
        n=len(ids);nf=len(free);position={int(v):i for i,v in enumerate(ids)}
        components=[self.components[i] for i in ids]
        physical_parent_order=np.array(list(dict.fromkeys(c.parent_cell for c in components)),int)
        representative=np.array([next(int(i) for i in ids if self.components[i].parent_cell==p) for p in physical_parent_order],int)
        # Matrix rows are only original free parents; one representative column
        # per physical parent lets the block aggregate component storage itself.
        elastic=C[np.ix_(free,representative)]
        fixed=np.zeros(n);fixed[nf:nf+len(active)]=np.asarray(contact_width)*old.mesh.EltArea
        fixed[nf+len(active):]=np.asarray(imposed)*old.mesh.EltArea
        system=ComponentEquationSystem(components=components,old_components=self.old_components,predecessors=self.predecessors[ids],mesh=self.mesh,
            parent_area=np.full(len(physical_parent_order),float(old.mesh.EltArea)),free_nodes=np.arange(nf),fixed_volumes=fixed,
            old_volumes=np.asarray(old.w)[ids]*old.mesh.EltArea,leakoff=np.asarray(Lk)[ids],source_rate=np.asarray(Q)[ids],dt=dt,
            free_elastic_parent=elastic,free_stress=np.asarray(mat.SigmaO)[free],pressure_origins=np.asarray(old.pFluid)[np.r_[active,tips]],
            mu_prime=fluid.muPrime,minimum_width=mat.wc,width_history=np.asarray(old.wHist)[ids],closed_nodes=np.arange(nf,nf+len(active)),limited_nodes=())
        AA,bb,inter,indices=system(solk,interItr)
        # Original PressureSupply uses negative width-rate F plus an outside
        # zero-pressure sentinel. This is exactly -component_L/parent_area.
        F=sparse.hstack([-system.last['flow']['operator']/float(old.mesh.EltArea),sparse.csr_matrix((n,1))],format='csc')
        # The unchanged DirectAssemblyObserver consumes the six-value ABI,
        # records the actual F and applies original pressure_rows exactly once.
        # Do not replace pressure rows or create a supply certificate here.
        mobility_width=np.asarray(old.w).copy()
        mobility_width[ids]=system.last['mobility_component_volumes']/float(old.mesh.EltArea)
        half=(np.asarray(old.w)+mobility_width)/2
        self.last=dict(system=system,component_order=ids.copy(),actual_F=F,source_args=args,
            fields_are_EHL_coordinates_not_accepted_state=True)
        result=(AA,bb,inter,indices)
        return (*result,half,F) if return_w else result
