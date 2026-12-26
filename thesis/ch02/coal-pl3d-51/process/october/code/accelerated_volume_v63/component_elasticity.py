"""Parent-elasticity view for original free/contact rows, imposed splits only.

Duplicated columns accumulate physical whole-cell-average widths. A split
parent is never allowed as an elastic-pressure row: its advancing imposed
tip pressures stay independent mass unknowns. No new elastic kernel is used.
"""
import numpy as np


class ImposedComponentElasticity:
    def __init__(self,physical_operator,parent_ids):
        self.physical=physical_operator;self.parents=np.asarray(parent_ids,int)
        if self.parents.ndim!=1 or np.any(self.parents<0):raise ValueError('Invalid component parent mapping')
        unique,counts=np.unique(self.parents,return_counts=True);self.split=set(unique[counts>1].tolist())
        self.domain=None;self.codomain=None

    @property
    def diag_val(self):
        # Same scalar row normalization used by original pressure_rows.
        return self.physical.diag_val

    def rows(self,ids):
        ids=np.asarray(ids,int)
        if ids.ndim!=1 or np.any((ids<0)|(ids>=len(self.parents))):raise ValueError('Bad component elastic row')
        parent=self.parents[ids]
        if any(int(p) in self.split for p in parent):raise ValueError('A split parent cannot be a free/contact elastic-pressure row')
        return parent

    def __getitem__(self,index):
        if not isinstance(index,tuple) or len(index)!=2:raise ValueError('Explicit row/column elastic indexing required')
        rr,cc=index;rr=np.asarray(rr);cc=np.asarray(cc)
        if rr.ndim==2 and rr.shape[1]==1 and cc.ndim==2 and cc.shape[0]==1:
            rows=self.rows(rr[:,0]);cols=np.asarray(cc[0],int)
            if np.any((cols<0)|(cols>=len(self.parents))):raise ValueError('Bad component elastic column')
            return self.physical[np.ix_(rows,self.parents[cols])]
        raise ValueError('Only pinned original np.ix_ elastic slicing supported')

    def _set_domain_and_codomain_IDX(self,domain,codomain):
        domain=np.asarray(domain,int);codomain=np.asarray(codomain,int)
        if domain.ndim!=1 or np.any((domain<0)|(domain>=len(self.parents))) or len(np.unique(domain))!=len(domain):raise ValueError('Invalid component elastic domain')
        rows=self.rows(codomain)
        physical_domain=np.array(list(dict.fromkeys(self.parents[domain].tolist())),int)
        mapping={p:i for i,p in enumerate(physical_domain)}
        self.domain=domain.copy();self.codomain=codomain.copy();self._physical_domain=physical_domain
        self._aggregation_rows=np.array([mapping[p] for p in self.parents[domain]],int)
        self.physical._set_domain_and_codomain_IDX(physical_domain,rows)

    def _matvec(self,width):
        if self.domain is None:raise ValueError('Component elastic domain not selected')
        width=np.asarray(width)
        if width.shape!=self.domain.shape or not np.all(np.isfinite(width)):raise ValueError('Invalid component whole-parent-average width')
        if len(self._physical_domain)==len(self.domain):
            aggregate=width
        else:
            aggregate=np.zeros(len(self._physical_domain),dtype=width.dtype)
            np.add.at(aggregate,self._aggregation_rows,width)
        return self.physical._matvec(aggregate)

    def reject_split_contact(self,closed_component_ids):
        self.rows(closed_component_ids)

