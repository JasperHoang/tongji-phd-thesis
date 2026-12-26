"""Advancing-split equation callback compatible with native nonlinear ABI.

Builds equations only. Does not run an iteration or replace a native return.
Unknowns are original free width increments followed by independent imposed
pressure increments. The latter use an explicit coordinate origin, zero for
a newborn; that origin is not a fabricated previous physical pressure.
"""
import numpy as np
from scipy import sparse
from component_interfaces import parent_aggregation,assemble_imposed_component_block
from component_flow import midpoint_flow


class ComponentEquationSystem:
    def __init__(self,*,components,old_components,predecessors,mesh,parent_area,free_nodes,
            fixed_volumes,old_volumes,leakoff,source_rate,dt,free_elastic_parent,free_stress,
            pressure_origins,mu_prime,minimum_width,width_history,closed_nodes=(),limited_nodes=()):
        self.components=components;self.old_components=old_components;self.predecessors=predecessors;self.mesh=mesh
        self.ids=np.array([x.parent_cell for x in components],int);self.parents,self.rows,self.S=parent_aggregation(self.ids)
        self.area=np.asarray(parent_area,float);self.free=np.asarray(free_nodes,int)
        self.fixed=np.setdiff1d(np.arange(len(components)),self.free);self.closed=np.asarray(closed_nodes,int);self.limited=np.asarray(limited_nodes,int)
        self.prescribed=np.asarray(fixed_volumes,float);self.old=np.asarray(old_volumes,float);self.leak=np.asarray(leakoff,float);self.Q=np.asarray(source_rate,float)
        self.dt=float(dt);self.C=np.asarray(free_elastic_parent,float);self.stress=np.asarray(free_stress,float)
        self.p0=np.asarray(pressure_origins,float);self.mu=float(mu_prime);self.wc=float(minimum_width)
        self.width_history=np.asarray(width_history,float)
        n=len(components)
        if self.area.shape!=(len(self.parents),) or not np.all(np.isfinite(self.area)) or np.any(self.area<=0):raise ValueError('Invalid parent areas')
        if self.p0.shape!=(len(self.fixed),) or not np.all(np.isfinite(self.p0)):raise ValueError('Explicit finite pressure-coordinate origins required')
        if not np.all(np.isin(self.closed,self.fixed)) or len(np.unique(self.closed))!=len(self.closed):raise ValueError('Closed nodes must have imposed widths')
        if len(np.unique(self.limited))!=len(self.limited) or np.any((self.limited<0)|(self.limited>=n)):raise ValueError('Bad pressure active set')
        if not np.isfinite(self.wc) or self.wc<=0:raise ValueError('Original mobility minimum width required')
        if self.width_history.shape!=(n,) or not np.all(np.isfinite(self.width_history)) or np.any(self.width_history<0):raise ValueError('Original historical contact bound required')
        for i in self.closed:
            if np.count_nonzero(self.ids==self.ids[i])>1:raise ValueError('Split contact/stagnant components are not supported')
        if self.old.shape!=(n,) or np.any(self.old<0) or not np.all(np.isfinite(self.old)):raise ValueError('Bad inherited storage')
        self.w0=self.old[self.free]/self.area[self.rows[self.free]]
        self.origin=np.r_[self.w0,self.p0]
        self.last=None

    def fields(self,x):
        x=np.asarray(x,float)
        if x.shape!=self.origin.shape or not np.all(np.isfinite(x)):raise ValueError('Wrong nonlinear unknown shape/value')
        volumes=self.prescribed.copy();width=self.w0+x[:len(self.free)]
        volumes[self.free]=width*self.area[self.rows[self.free]]
        parent_width=np.asarray(self.S@volumes)/self.area
        pressure=np.empty(len(self.ids));pressure[self.free]=self.C@parent_width+self.stress
        pressure[self.fixed]=self.p0+x[len(self.free):]
        return volumes,pressure,parent_width

    def __call__(self,x,interItr,*unused):
        if unused:raise ValueError('Component equation callback already binds its complete source arguments')
        volume,pressure,parent_width=self.fields(x)
        # Match the independently verified v65 correction: all free mobility
        # uses this current unknown and min(wHist,wc), never stale below-wc flags.
        # This only changes the F scratch field; physical volume remains intact.
        previous=np.asarray(interItr[1],int)
        if np.any((previous<0)|(previous>=len(self.free))):raise ValueError('Invalid native sticky-width index')
        trial_width=volume[self.free]/self.area[self.rows[self.free]]
        lower=np.minimum(self.width_history[self.free],self.wc)
        below=np.flatnonzero(trial_width<lower).astype(int)
        mobility_volume=volume.copy();mobility_volume[self.free]=np.maximum(trial_width,lower)*self.area[self.rows[self.free]]
        flow=midpoint_flow(self.components,self.old_components,self.predecessors,self.mesh,mobility_volume,self.mu)
        block=assemble_imposed_component_block(self.ids,self.area,self.free,self.prescribed,self.old,self.leak,self.Q,
            self.dt,flow['operator'],self.C,self.stress)
        A=block['matrix'].tolil();b=block['rhs'].copy()
        # Supply-constrained rows are the exact physical pressure equation.
        # Actual constrained leakage must subsequently be obtained from each
        # unreplaced mass row, as in original PressureSupply.solve.
        for node in self.limited:
            row=np.zeros(len(self.ids))
            if node in self.free:
                j=int(np.flatnonzero(self.free==node)[0]);row[:len(self.free)]=block['free_elastic_width_block'][j]
                rhs=1.-block['free_pressure_offset'][j]
            else:
                j=int(np.flatnonzero(self.fixed==node)[0]);row[len(self.free)+j]=1.;rhs=1.
            A[node,:]=row;b[node]=rhs
        A=A.tocsr();b=b-A@self.origin
        closed_columns=np.array([len(self.free)+int(np.flatnonzero(self.fixed==j)[0]) for j in self.closed],int)
        pressure_columns=np.setdiff1d(np.arange(len(self.free),len(self.ids)),closed_columns)
        indices=[np.arange(len(self.free)),pressure_columns,closed_columns]
        self.last=dict(flow=flow,unconstrained_mass_matrix=block['matrix'],unconstrained_mass_rhs=block['rhs'],
            actual_trial_component_volumes=volume.copy(),actual_trial_component_pressures=pressure.copy(),
            mobility_component_volumes=mobility_volume.copy(),current_below_bound_free_positions=below.copy(),
            mobility_scope='v65 current unknown max(raw,min(wHist,wc)); prior flags do not clamp reopened unknowns',
            numerical_solution_or_acceptance_created=False)
        # Original direct nonlinear ABI consumes a dense A. Sparse operator
        # and its geometry proof remain separately retained above.
        return A.toarray(),np.asarray(b),[interItr[0],below,interItr[2],interItr[3]],indices

    def supply_demand(self,x):
        if self.last is None:raise ValueError('No actually assembled component operator')
        volume,p,_=self.fields(x);L=self.last['flow']['operator']
        demand=self.dt*(self.Q-L@p)-(volume-self.old)
        arithmetic=256*np.finfo(float).eps*max(float(np.sum(self.leak)),float(self.dt*np.sum(self.Q)),1.)
        selected=self.limited
        return dict(required_leakoff_m3=demand,
            limited_infeasible_storage_nodes=selected[demand[selected]<-arithmetic],
            limited_release_nodes=selected[demand[selected]>self.leak[selected]+arithmetic],
            negative_pressure_nodes=np.flatnonzero(p<0),arithmetic_volume_tolerance_m3=arithmetic,
            accepted_scientific_state=False)
